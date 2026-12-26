use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use crate::audiobook::audio::{inspect_audio, read_audio};
use crate::audiobook::tempo::{
    auto_tag, measure_speaking_rate, read_tags, speech_seconds, ClipTempoReport, TempoReport,
};
use crate::{BooksError, Result};
use meais_core::mdl::types::{
    validate_model_id, LicenseInfo, ModelDescriptor, ModelFile, ModelKind, MODEL_DESCRIPTOR_FILE,
    MODEL_SCHEMA,
};
use meais_core::worker::{
    WorkerEnvelope, WorkerEvent, WorkerMessage, WorkerRequest, WorkerSpec, WorkerSupervisor,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const DEFAULT_BASE_MODEL: &str = "mirror-qwen3-tts-12hz-1.7b-base";
pub const DEFAULT_RUSSIAN_TTS_MODEL: &str = "mirror-qwen3-tts-12hz-1.7b-ru-stress-cf";
pub const DEFAULT_ACCENTOR_MODEL: &str = "mirror-ruaccent-accentuator";

pub fn is_russian_language(language: &str) -> bool {
    language
        .split(['-', '_'])
        .next()
        .is_some_and(|language| language.eq_ignore_ascii_case("ru"))
}

pub fn default_tts_model_for_language(language: &str) -> &'static str {
    if is_russian_language(language) {
        DEFAULT_RUSSIAN_TTS_MODEL
    } else {
        DEFAULT_BASE_MODEL
    }
}

pub fn select_voice_tts_model(
    language: &str,
    requested: Option<&str>,
    voice_base_model: Option<&str>,
    russian_stress_available: bool,
) -> Result<String> {
    let requested = requested.filter(|model| !model.trim().is_empty());
    let voice_base_model = voice_base_model.filter(|model| !model.trim().is_empty());
    if let Some(base_model) = voice_base_model {
        if let Some(requested) = requested {
            if requested != base_model {
                return Err(BooksError::invalid_input(
                    "voice LoRA/base model mismatch",
                    format!(
                        "the selected voice LoRA requires base model `{base_model}`, but `{requested}` was selected; omit --tts-model to use the matching base model"
                    ),
                ));
            }
        }
        return Ok(base_model.to_owned());
    }
    Ok(requested.map(str::to_owned).unwrap_or_else(|| {
        if is_russian_language(language) && !russian_stress_available {
            DEFAULT_BASE_MODEL.to_owned()
        } else {
            default_tts_model_for_language(language).to_owned()
        }
    }))
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VoiceTrainingConfig {
    pub voice_name: String,
    pub dataset_dir: PathBuf,
    pub base_model_id: String,
    pub rank: u32,
    pub alpha: u32,
    pub lr: f64,
    pub epochs: u32,
    pub batch_size: u32,
    pub grad_accum: u32,
    pub adapter_scale: f64,
    pub tempo_tags: bool,
}

pub fn adapter_dir(output_dir: &Path) -> PathBuf {
    output_dir.to_path_buf()
}

impl Default for VoiceTrainingConfig {
    fn default() -> Self {
        Self {
            voice_name: String::new(),
            dataset_dir: PathBuf::new(),
            base_model_id: DEFAULT_RUSSIAN_TTS_MODEL.into(),
            rank: 32,
            alpha: 128,
            lr: 1e-5,
            epochs: 2,
            batch_size: 1,
            grad_accum: 8,
            adapter_scale: 0.5,
            tempo_tags: true,
        }
    }
}

impl VoiceTrainingConfig {
    pub fn validate(&self) -> Result<()> {
        if self.voice_name.trim().is_empty() || self.dataset_dir.as_os_str().is_empty() {
            return Err(BooksError::invalid_input(
                "voice training",
                "voice name and dataset directory are required",
            ));
        }
        if !(1..=512).contains(&self.rank)
            || !(1..=1_024).contains(&self.alpha)
            || !self.lr.is_finite()
            || !(1e-6..=0.1).contains(&self.lr)
            || !(1..=200).contains(&self.epochs)
            || !(1..=64).contains(&self.batch_size)
            || !(1..=64).contains(&self.grad_accum)
            || !self.adapter_scale.is_finite()
            || !(0.0..=2.0).contains(&self.adapter_scale)
        {
            return Err(BooksError::invalid_input(
                "voice training",
                "one or more training hyperparameters are outside their supported ranges",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrainingClip {
    pub audio: PathBuf,
    pub transcript: String,
    pub transcript_source: String,
    pub duration_ms: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscriptSources {
    pub txt: usize,
    pub metadata_csv: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoiceTrainingPlan {
    pub schema: String,
    pub dry_run: bool,
    pub started: bool,
    pub voice_name: String,
    pub base_model_id: String,
    pub clips: Vec<TrainingClip>,
    pub clip_count: usize,
    pub transcripts: TranscriptSources,
    pub total_minutes: f64,
    pub optimizer_steps_per_epoch: u64,
    pub optimizer_steps: u64,
    pub needed_models: Vec<String>,
    pub vram_estimate_gb: f32,
    pub tempo: TempoReport,
}

pub fn read_metadata(path: impl AsRef<Path>) -> Result<BTreeMap<String, String>> {
    let path = path.as_ref();
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(BTreeMap::new()),
        Err(error) => return Err(BooksError::io(format!("reading {}", path.display()), error)),
    };
    let mut metadata = BTreeMap::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some((name, text)) = line.split_once('|') {
            metadata.insert(name.trim().to_owned(), text.trim().to_owned());
        }
    }
    Ok(metadata)
}

pub fn scan_dataset(directory: impl AsRef<Path>) -> Result<Vec<TrainingClip>> {
    let directory = directory.as_ref();
    if !directory.is_dir() {
        return Err(BooksError::invalid_input(
            "voice training dataset",
            format!("{} is not a directory", directory.display()),
        ));
    }
    let metadata = read_metadata(directory.join("metadata.csv"))?;
    let mut wavs = fs::read_dir(directory)
        .map_err(|error| BooksError::io(format!("scanning {}", directory.display()), error))?
        .filter_map(std::result::Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.is_file()
                && path.extension().is_some_and(|extension| {
                    ["wav", "flac", "opus"]
                        .iter()
                        .any(|allowed| extension.eq_ignore_ascii_case(allowed))
                })
        })
        .collect::<Vec<_>>();
    wavs.sort_by_key(|path| {
        path.file_name()
            .map(|name| name.to_string_lossy().to_lowercase())
    });
    if wavs.is_empty() {
        return Err(BooksError::invalid_input(
            "voice training dataset",
            "no WAV, FLAC, or Opus clips were found",
        ));
    }
    let mut clips = Vec::new();
    let mut missing = Vec::new();
    for wav in wavs {
        let sidecar = wav.with_extension("txt");
        let (transcript, source) = if sidecar.is_file() {
            (
                fs::read_to_string(&sidecar).map_err(|error| {
                    BooksError::io(format!("reading {}", sidecar.display()), error)
                })?,
                "txt",
            )
        } else {
            let name = wav.file_name().unwrap_or_default().to_string_lossy();
            let stem = wav.file_stem().unwrap_or_default().to_string_lossy();
            match metadata
                .get(name.as_ref())
                .or_else(|| metadata.get(stem.as_ref()))
            {
                Some(text) => (text.clone(), "metadata_csv"),
                None => {
                    missing.push(name.into_owned());
                    continue;
                }
            }
        };
        if transcript.trim().is_empty() {
            missing.push(
                wav.file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned(),
            );
            continue;
        }
        clips.push(TrainingClip {
            duration_ms: inspect_audio(&wav)?.duration_ms,
            audio: wav,
            transcript: transcript.trim().to_owned(),
            transcript_source: source.into(),
        });
    }
    if !missing.is_empty() {
        return Err(BooksError::invalid_input(
            "voice training dataset",
            format!(
                "clips without a nonempty transcript: {}",
                missing.join(", ")
            ),
        ));
    }
    Ok(clips)
}

pub fn total_audio_minutes(clips: &[TrainingClip]) -> f64 {
    clips.iter().map(|clip| clip.duration_ms).sum::<u64>() as f64 / 60_000.0
}

pub fn estimate_vram_gb(config: &VoiceTrainingConfig) -> f32 {
    let estimate = 3.4
        + 1.2
        + 0.25 * (config.batch_size * config.grad_accum) as f32
        + 0.012 * config.rank as f32;
    (estimate * 10.0).round() / 10.0
}

pub fn dry_run(config: &VoiceTrainingConfig) -> Result<VoiceTrainingPlan> {
    config.validate()?;
    let clips = scan_dataset(&config.dataset_dir)?;
    let sources = TranscriptSources {
        txt: clips
            .iter()
            .filter(|clip| clip.transcript_source == "txt")
            .count(),
        metadata_csv: clips
            .iter()
            .filter(|clip| clip.transcript_source == "metadata_csv")
            .count(),
    };
    let script_tags = if config.tempo_tags {
        read_tags(&config.dataset_dir)?
    } else {
        BTreeMap::new()
    };
    let mut tempo_clips = Vec::with_capacity(clips.len());
    let mut measured_rates = Vec::new();
    for clip in &clips {
        let audio = read_audio(&clip.audio)?;
        let seconds = speech_seconds(&audio)?;
        let rate = measure_speaking_rate(&clip.transcript, seconds);
        if rate.chars_per_second > 0.0 {
            measured_rates.push(rate.chars_per_second);
        }
        tempo_clips.push((clip, seconds, rate));
    }
    measured_rates.sort_by(f32::total_cmp);
    let reference = if measured_rates.is_empty() {
        0.0
    } else {
        let middle = measured_rates.len() / 2;
        if measured_rates.len() % 2 == 0 {
            (measured_rates[middle - 1] + measured_rates[middle]) / 2.0
        } else {
            measured_rates[middle]
        }
    };
    let reports = tempo_clips
        .into_iter()
        .map(|(clip, seconds, rate)| {
            let stem = clip.audio.file_stem().unwrap_or_default().to_string_lossy();
            let script_tag = script_tags.get(stem.as_ref()).copied();
            ClipTempoReport {
                audio: clip.audio.clone(),
                speech_seconds: seconds,
                rate,
                tempo: script_tag
                    .unwrap_or_else(|| auto_tag(Some(rate.chars_per_second), reference)),
                tempo_source: if script_tag.is_some() {
                    "script"
                } else {
                    "auto"
                }
                .into(),
            }
        })
        .collect::<Vec<_>>();
    let per_epoch =
        (clips.len() as u64).div_ceil(u64::from(config.batch_size) * u64::from(config.grad_accum));
    let total_minutes = (total_audio_minutes(&clips) * 100.0).round() / 100.0;
    Ok(VoiceTrainingPlan {
        schema: "meais-voice-training-plan-v1".into(),
        dry_run: true,
        started: false,
        voice_name: config.voice_name.clone(),
        base_model_id: config.base_model_id.clone(),
        clip_count: clips.len(),
        clips,
        transcripts: sources,
        total_minutes,
        optimizer_steps_per_epoch: per_epoch,
        optimizer_steps: per_epoch * u64::from(config.epochs),
        needed_models: vec![config.base_model_id.clone()],
        vram_estimate_gb: estimate_vram_gb(config),
        tempo: crate::audiobook::tempo::summarize_tempo(&reports),
    })
}

pub fn write_dry_run_manifest(
    config: &VoiceTrainingConfig,
    output: impl AsRef<Path>,
) -> Result<VoiceTrainingPlan> {
    let plan = dry_run(config)?;
    let output = output.as_ref();
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| BooksError::io(format!("creating {}", parent.display()), error))?;
    }
    fs::write(output, serde_json::to_vec_pretty(&plan)?)
        .map_err(|error| BooksError::io(format!("writing {}", output.display()), error))?;
    Ok(plan)
}

pub fn voice_id(name: &str) -> String {
    let slug = name
        .trim()
        .to_lowercase()
        .chars()
        .map(|character| {
            if character.is_alphanumeric() {
                character
            } else {
                '-'
            }
        })
        .collect::<String>();
    slug.trim_matches('-').to_owned()
}

pub const DEFAULT_VOICE_ASR_MODEL: &str = "mirror-qwen3-asr-0.6b";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VoicePrepareRequest {
    pub input_path: PathBuf,
    pub output_dir: PathBuf,
    pub language: String,
    pub min_sec: f64,
    pub max_sec: f64,
    pub target_minutes: f64,
    pub asr_model: String,
    pub force: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub models_dir: Option<PathBuf>,
}

impl Default for VoicePrepareRequest {
    fn default() -> Self {
        Self {
            input_path: PathBuf::new(),
            output_dir: PathBuf::new(),
            language: "ru".into(),
            min_sec: 6.0,
            max_sec: 15.0,
            target_minutes: 8.0,
            asr_model: DEFAULT_VOICE_ASR_MODEL.into(),
            force: false,
            models_dir: None,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VoicePrepareClip {
    pub audio: PathBuf,
    pub text: String,
    pub duration_sec: f64,
    pub transcript: PathBuf,
    pub language: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VoicePrepareResult {
    pub output_dir: PathBuf,
    pub clips_count: usize,
    pub total_seconds: f64,
    pub transcribed_count: usize,
    pub skipped_count: usize,
    pub metadata_csv: PathBuf,
    pub clips: Vec<VoicePrepareClip>,
    pub artifacts: Vec<PathBuf>,
}

fn is_supported_voice_audio(path: &Path) -> bool {
    path.extension().is_some_and(|extension| {
        ["mp3", "flac", "m4a", "ogg", "opus", "wav"]
            .iter()
            .any(|allowed| extension.eq_ignore_ascii_case(allowed))
    })
}

fn has_nonempty_sidecar(audio: &Path) -> bool {
    let sidecar = audio.with_extension("txt");
    sidecar.is_file()
        && fs::read_to_string(sidecar)
            .map(|text| !text.trim().is_empty())
            .unwrap_or(false)
}

fn collect_files_recursive(directory: &Path, files: &mut Vec<PathBuf>) -> std::io::Result<()> {
    let mut entries = fs::read_dir(directory)?.collect::<std::io::Result<Vec<_>>>()?;
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        let path = entry.path();
        let name = entry.file_name();
        if name.to_string_lossy().starts_with('.') {
            continue;
        }
        if path.is_dir() {
            collect_files_recursive(&path, files)?;
        } else if path.is_file() {
            files.push(path);
        }
    }
    Ok(())
}

pub fn dataset_needs_preparation(path: &Path) -> bool {
    if path.is_file() {
        return is_supported_voice_audio(path);
    }
    if !path.is_dir() {
        return false;
    }
    let mut files = Vec::new();
    if collect_files_recursive(path, &mut files).is_err() {
        return true;
    }
    for file in files {
        if !is_supported_voice_audio(&file) {
            continue;
        }
        let raw_compressed = file.extension().is_some_and(|extension| {
            ["mp3", "m4a", "ogg"]
                .iter()
                .any(|allowed| extension.eq_ignore_ascii_case(allowed))
        });
        if raw_compressed || !has_nonempty_sidecar(&file) {
            return true;
        }
    }
    false
}

fn books_worker_script_path() -> PathBuf {
    if let Some(directory) = std::env::var_os("MEAIS_WORKERS_DIR").filter(|value| !value.is_empty())
    {
        return PathBuf::from(directory).join("books_worker.py");
    }
    let cwd = std::env::current_dir().ok();
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf));
    let manifest_workers = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map(|root| root.join("workers"));
    let mut directories = Vec::new();
    if let Some(directory) = exe_dir {
        directories.push(directory.join("workers"));
        if let Some(parent) = directory.parent() {
            directories.push(parent.join("workers"));
        }
    }
    if let Some(directory) = cwd {
        directories.push(directory.join("workers"));
    }
    if let Some(directory) = manifest_workers {
        directories.push(directory);
    }
    directories
        .iter()
        .map(|directory| directory.join("books_worker.py"))
        .find(|candidate| candidate.is_file())
        .unwrap_or_else(|| PathBuf::from("workers/books_worker.py"))
}

pub fn prepare_voice_dataset(request: &VoicePrepareRequest) -> Result<VoicePrepareResult> {
    prepare_voice_dataset_with_progress(request, |_, _, _| {})
}

pub fn prepare_voice_dataset_with_progress<F>(
    request: &VoicePrepareRequest,
    mut on_progress: F,
) -> Result<VoicePrepareResult>
where
    F: FnMut(f32, Option<String>, Option<String>) + Send,
{
    std::thread::scope(|scope| {
        scope
            .spawn(move || run_voice_prepare_worker(request, &mut on_progress))
            .join()
            .map_err(|_| {
                BooksError::Worker("voice dataset preparation worker thread panicked".into())
            })?
    })
}

fn run_voice_prepare_worker(
    request: &VoicePrepareRequest,
    on_progress: &mut dyn FnMut(f32, Option<String>, Option<String>),
) -> Result<VoicePrepareResult> {
    if request.input_path.as_os_str().is_empty() || !request.input_path.exists() {
        return Err(BooksError::invalid_input(
            "voice dataset preparation",
            format!(
                "input audio path {} does not exist",
                request.input_path.display()
            ),
        ));
    }
    if request.output_dir.as_os_str().is_empty() {
        return Err(BooksError::invalid_input(
            "voice dataset preparation",
            "output directory is required",
        ));
    }
    if !(request.min_sec > 0.0
        && request.min_sec <= request.max_sec
        && request.target_minutes > 0.0
        && request.min_sec.is_finite()
        && request.max_sec.is_finite()
        && request.target_minutes.is_finite())
    {
        return Err(BooksError::invalid_input(
            "voice dataset preparation",
            "min_sec, max_sec, and target_minutes must be positive with min_sec <= max_sec",
        ));
    }

    let mut spec = WorkerSpec::new("python3");
    spec.args
        .push(books_worker_script_path().to_string_lossy().into_owned());
    spec.tab = "books/voices".into();
    spec.model_id = Some(request.asr_model.clone());
    spec.requires_gpu = false;
    if let Some(models_dir) = &request.models_dir {
        spec.env.insert(
            "MEAIS_MODELS_DIR".into(),
            models_dir.to_string_lossy().into_owned(),
        );
    }

    let worker_request = WorkerRequest {
        operation: "books.voice_prepare".into(),
        model_id: None,
        input: serde_json::to_value(request)?,
        parameters: BTreeMap::new(),
    };
    let envelope = WorkerEnvelope::request(worker_request);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|error| {
            BooksError::Worker(format!(
                "could not start voice preparation runtime: {error}"
            ))
        })?;

    runtime.block_on(async move {
        let supervisor = WorkerSupervisor::new(spec);
        let mut handle = supervisor
            .spawn(envelope)
            .await
            .map_err(|error| BooksError::Worker(error.to_string()))?;
        let mut result = None;
        loop {
            match handle.recv().await {
                Some(WorkerEvent::Message(message)) => match message.message {
                    WorkerMessage::Progress(progress) => {
                        on_progress(progress.fraction, progress.stage, progress.message)
                    }
                    WorkerMessage::Result(value) => result = Some(value),
                    WorkerMessage::Error(error) => {
                        return Err(BooksError::Worker(format!(
                            "{}: {}",
                            error.code, error.message
                        )));
                    }
                    WorkerMessage::Cancel(_) => return Err(BooksError::Cancelled),
                    WorkerMessage::Request(_) | WorkerMessage::Log(_) => {}
                },
                Some(WorkerEvent::Exited(code)) => {
                    if !code.is_success() && result.is_none() {
                        return Err(BooksError::Worker(format!(
                            "voice preparation worker exited with code {}",
                            code.code()
                        )));
                    }
                    break;
                }
                None => break,
            }
        }
        let result = result.ok_or_else(|| {
            BooksError::Worker("voice preparation worker returned no result".into())
        })?;
        let mut parsed: VoicePrepareResult = serde_json::from_value(result.output)?;
        if parsed.artifacts.is_empty() {
            parsed.artifacts = result.artifacts;
        }
        Ok(parsed)
    })
}

fn copy_adapter_files(source_root: &Path, current: &Path, target_root: &Path) -> Result<()> {
    let mut entries = fs::read_dir(current)
        .map_err(|error| BooksError::io(format!("reading {}", current.display()), error))?
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|error| BooksError::io(format!("reading {}", current.display()), error))?;
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }
        let relative = path.strip_prefix(source_root).map_err(|error| {
            BooksError::invalid_input("voice LoRA registration", error.to_string())
        })?;
        if relative == Path::new(MODEL_DESCRIPTOR_FILE) {
            continue;
        }
        let destination = target_root.join(relative);
        if path.is_dir() {
            fs::create_dir_all(&destination).map_err(|error| {
                BooksError::io(format!("creating {}", destination.display()), error)
            })?;
            copy_adapter_files(source_root, &path, target_root)?;
        } else if path.is_file() {
            if let Some(parent) = destination.parent() {
                fs::create_dir_all(parent).map_err(|error| {
                    BooksError::io(format!("creating {}", parent.display()), error)
                })?;
            }
            fs::copy(&path, &destination).map_err(|error| {
                BooksError::io(
                    format!("copying {} to {}", path.display(), destination.display()),
                    error,
                )
            })?;
        }
    }
    Ok(())
}

fn collect_mdl_files(root: &Path, current: &Path, out: &mut Vec<ModelFile>) -> Result<()> {
    let mut entries = fs::read_dir(current)
        .map_err(|error| BooksError::io(format!("reading {}", current.display()), error))?
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|error| BooksError::io(format!("reading {}", current.display()), error))?;
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        let path = entry.path();
        if entry.file_name().to_string_lossy().starts_with('.') {
            continue;
        }
        if path.is_dir() {
            collect_mdl_files(root, &path, out)?;
        } else if path.is_file() {
            let relative = path
                .strip_prefix(root)
                .map_err(|error| {
                    BooksError::invalid_input("voice LoRA registration", error.to_string())
                })?
                .to_string_lossy()
                .replace('\\', "/");
            if relative == MODEL_DESCRIPTOR_FILE {
                continue;
            }
            let bytes = fs::read(&path)
                .map_err(|error| BooksError::io(format!("reading {}", path.display()), error))?;
            out.push(ModelFile {
                path: relative,
                sha256: hex::encode(Sha256::digest(&bytes)),
                size_bytes: bytes.len() as u64,
                media_type: None,
                required: true,
            });
        }
    }
    Ok(())
}

pub fn register_voice_lora_in_mdl_store(
    models_dir: &Path,
    source_dir: &Path,
    voice_id: &str,
    name: &str,
    notes: Option<&str>,
    base_model: Option<&str>,
) -> Result<PathBuf> {
    validate_model_id(voice_id)?;
    if !source_dir.is_dir() {
        return Err(BooksError::invalid_input(
            "voice LoRA registration",
            format!("adapter directory {} is not a folder", source_dir.display()),
        ));
    }
    let target_dir = models_dir.join(voice_id);
    fs::create_dir_all(&target_dir)
        .map_err(|error| BooksError::io(format!("creating {}", target_dir.display()), error))?;
    let same_directory = source_dir.canonicalize().ok().is_some()
        && source_dir.canonicalize().ok() == target_dir.canonicalize().ok();
    if !same_directory {
        copy_adapter_files(source_dir, source_dir, &target_dir)?;
    }

    let mut files = Vec::new();
    collect_mdl_files(&target_dir, &target_dir, &mut files)?;
    files.sort_by(|left, right| left.path.cmp(&right.path));

    let mut metadata = BTreeMap::new();
    metadata.insert("family".into(), serde_json::Value::String("tts".into()));
    metadata.insert(
        "voice_id".into(),
        serde_json::Value::String(voice_id.into()),
    );
    if let Some(notes) = notes {
        metadata.insert("notes".into(), serde_json::Value::String(notes.into()));
    }
    if let Some(base_model) = base_model {
        metadata.insert(
            "base_model".into(),
            serde_json::Value::String(base_model.into()),
        );
    }
    metadata.insert(
        "source_adapter_dir".into(),
        serde_json::Value::String(source_dir.to_string_lossy().into_owned()),
    );

    let descriptor = ModelDescriptor {
        schema: MODEL_SCHEMA.into(),
        id: voice_id.into(),
        name: if name.trim().is_empty() {
            voice_id.into()
        } else {
            name.trim().into()
        },
        version: "1.0.0".into(),
        description: notes
            .map(str::to_owned)
            .or_else(|| Some(format!("Custom voice LoRA adapter ({voice_id})"))),
        kind: ModelKind::Lora,
        license: LicenseInfo {
            spdx: "Apache-2.0".into(),
            name: Some("Apache License 2.0".into()),
            url: None,
        },
        files,
        tags: vec!["voice".into(), "lora".into(), "tts".into()],
        metadata,
    };
    descriptor.validate()?;

    let manifest_path = target_dir.join(MODEL_DESCRIPTOR_FILE);
    let mut bytes = serde_json::to_vec_pretty(&descriptor)?;
    bytes.push(b'\n');
    fs::write(&manifest_path, bytes)
        .map_err(|error| BooksError::io(format!("writing {}", manifest_path.display()), error))?;
    Ok(target_dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audiobook::audio::{write_flac, write_wav, AudioBuffer};
    use std::process::Command;
    use uuid::Uuid;

    #[test]
    fn tts_defaults_are_language_aware_and_lora_bases_are_enforced() {
        assert_eq!(
            default_tts_model_for_language("ru-RU"),
            "mirror-qwen3-tts-12hz-1.7b-ru-stress-cf"
        );
        assert_eq!(
            default_tts_model_for_language("en"),
            "mirror-qwen3-tts-12hz-1.7b-base"
        );
        assert!(!default_tts_model_for_language("ru").contains("0.6b"));
        assert!(!default_tts_model_for_language("de").contains("0.6b"));
        assert_eq!(VoiceTrainingConfig::default().lr, 1e-5);
        assert_eq!(
            select_voice_tts_model("ru", None, None, false).unwrap(),
            DEFAULT_BASE_MODEL
        );
        assert_eq!(
            select_voice_tts_model("ru", None, Some("mirror-qwen3-tts-12hz-1.7b-base"), true,)
                .unwrap(),
            DEFAULT_BASE_MODEL
        );
        let error = select_voice_tts_model(
            "ru",
            Some(DEFAULT_RUSSIAN_TTS_MODEL),
            Some(DEFAULT_BASE_MODEL),
            true,
        )
        .unwrap_err();
        assert!(error.to_string().contains("voice LoRA/base model mismatch"));
        assert!(error.to_string().contains(DEFAULT_BASE_MODEL));
    }

    #[test]
    fn dry_run_manifest_is_deterministic_and_complete() {
        let directory = std::env::temp_dir().join(format!("meais-training-{}", Uuid::new_v4()));
        fs::create_dir_all(&directory).unwrap();
        for (name, text, frames) in [
            ("b", "Second clip text.", 8_000),
            ("a", "First clip text.", 4_000),
        ] {
            let samples = (0..frames)
                .map(|index| (index as f32 * 0.1).sin() * 0.2)
                .collect();
            write_wav(
                directory.join(format!("{name}.wav")),
                &AudioBuffer::new(samples, 8_000, 1).unwrap(),
            )
            .unwrap();
            fs::write(directory.join(format!("{name}.txt")), text).unwrap();
        }
        let config = VoiceTrainingConfig {
            voice_name: "Test Voice".into(),
            dataset_dir: directory.clone(),
            ..VoiceTrainingConfig::default()
        };
        let first = dry_run(&config).unwrap();
        let second = dry_run(&config).unwrap();
        assert_eq!(first, second);
        assert!(first.dry_run);
        assert!(!first.started);
        assert_eq!(first.clip_count, 2);
        assert_eq!(first.clips[0].audio.file_stem().unwrap(), "a");
        assert_eq!(first.total_minutes, 0.03);
        assert_eq!(first.optimizer_steps, 2);
        assert_eq!(first.needed_models, vec![DEFAULT_RUSSIAN_TTS_MODEL]);
        assert!(first.vram_estimate_gb > 4.0);
        assert_eq!(voice_id(" Test Voice! "), "test-voice");
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn dataset_scan_accepts_wav_flac_and_opus_with_transcripts() {
        let directory =
            std::env::temp_dir().join(format!("meais-training-formats-{}", Uuid::new_v4()));
        fs::create_dir_all(&directory).unwrap();
        let audio = AudioBuffer::new(
            (0..2_400)
                .map(|index| (index as f32 * 0.1).sin() * 0.2)
                .collect(),
            24_000,
            1,
        )
        .unwrap();
        write_wav(directory.join("one.wav"), &audio).unwrap();
        write_flac(directory.join("two.flac"), &audio).unwrap();
        if let Some(ffmpeg) = crate::audiobook::export_run::discover_ffmpeg() {
            let opus = directory.join("three.opus");
            let status = Command::new(ffmpeg)
                .args([
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:duration=0.1",
                    "-c:a",
                    "libopus",
                ])
                .arg(&opus)
                .status()
                .unwrap();
            assert!(status.success());
            fs::write(directory.join("three.txt"), "Sample transcript for three.").unwrap();
        }
        for stem in ["one", "two"] {
            fs::write(
                directory.join(format!("{stem}.txt")),
                format!("Sample transcript for {stem}."),
            )
            .unwrap();
        }
        let clips = scan_dataset(&directory).unwrap();
        assert_eq!(
            clips.len(),
            2 + usize::from(directory.join("three.opus").exists())
        );
        assert!(clips.iter().all(|clip| clip.duration_ms > 0));
        assert_eq!(
            clips
                .iter()
                .any(|clip| clip.audio.extension().unwrap() == "opus"),
            directory.join("three.opus").exists()
        );
        for clip in clips {
            let decoded = read_audio(clip.audio).unwrap();
            assert_eq!(decoded.frame_count(), 2_400);
        }
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn missing_transcripts_are_rejected() {
        let directory =
            std::env::temp_dir().join(format!("meais-training-missing-{}", Uuid::new_v4()));
        write_wav(
            directory.join("clip.wav"),
            &AudioBuffer::silence(100, 8_000, 1),
        )
        .unwrap();
        let error = scan_dataset(&directory).unwrap_err();
        assert!(error.to_string().contains("transcript"));
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn register_voice_lora_produces_store_valid_manifest_with_exact_hashes() {
        use meais_core::mdl::{verify_file_sha256, ModelStore};

        let root = std::env::temp_dir().join(format!("meais-mdl-voice-{}", Uuid::new_v4()));
        let source = root.join("source-adapter");
        let nested = source.join("nested");
        fs::create_dir_all(&nested).unwrap();
        fs::write(
            source.join("adapter_model.safetensors"),
            b"safetensors-bytes",
        )
        .unwrap();
        fs::write(
            source.join("adapter_config.json"),
            br#"{"r":32,"lora_alpha":128}"#,
        )
        .unwrap();
        fs::write(nested.join("training_meta.json"), br#"{"steps":10}"#).unwrap();
        fs::write(source.join("meais-model.json"), b"{stale or partial").unwrap();

        let models_dir = root.join("models");
        let installed_dir = register_voice_lora_in_mdl_store(
            &models_dir,
            &source,
            "my-voice-lora",
            "My Voice LoRA",
            Some("Trained on a clean dataset"),
            Some(DEFAULT_BASE_MODEL),
        )
        .unwrap();
        assert_eq!(installed_dir, models_dir.join("my-voice-lora"));
        assert!(installed_dir.join("nested/training_meta.json").is_file());

        let store = ModelStore::new(&models_dir);
        let listed = store.list_installed().expect("list installed models");
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].descriptor.id, "my-voice-lora");
        assert_eq!(
            listed[0].descriptor.kind,
            meais_core::mdl::types::ModelKind::Lora
        );
        assert_eq!(listed[0].descriptor.files.len(), 3);
        assert_eq!(
            listed[0]
                .descriptor
                .metadata
                .get("base_model")
                .and_then(|value| value.as_str()),
            Some(DEFAULT_BASE_MODEL)
        );
        for file in &listed[0].descriptor.files {
            let path = installed_dir.join(&file.path);
            let bytes = fs::read(&path).unwrap();
            assert_eq!(file.size_bytes, bytes.len() as u64);
            assert_eq!(file.sha256, hex::encode(Sha256::digest(&bytes)));
            assert!(file.required);
        }
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        for file in &listed[0].descriptor.files {
            let verified = runtime.block_on(verify_file_sha256(
                &installed_dir.join(&file.path),
                &file.sha256,
            ));
            assert!(verified.unwrap());
        }
        assert_eq!(
            store.resolve_model_path("my-voice-lora").unwrap(),
            installed_dir
        );
        assert_eq!(
            store.read_model("my-voice-lora").unwrap(),
            listed[0].descriptor
        );

        let reregistered = register_voice_lora_in_mdl_store(
            &models_dir,
            &installed_dir,
            "my-voice-lora",
            "My Voice LoRA",
            Some("Trained on a clean dataset"),
            Some(DEFAULT_BASE_MODEL),
        )
        .unwrap();
        assert_eq!(reregistered, installed_dir);
        assert_eq!(
            ModelStore::new(&models_dir).list_installed().unwrap().len(),
            1
        );

        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn dataset_needs_preparation_detects_files_and_missing_sidecars() {
        let root = std::env::temp_dir().join(format!("meais-prep-check-{}", Uuid::new_v4()));
        fs::create_dir_all(&root).unwrap();
        let clip = root.join("one.flac");
        fs::write(&clip, b"flac").unwrap();
        assert!(dataset_needs_preparation(&clip));
        assert!(dataset_needs_preparation(&root));

        fs::write(root.join("one.txt"), "Первая реплика").unwrap();
        assert!(!dataset_needs_preparation(&root));

        let raw = root.join("source.mp3");
        fs::write(&raw, b"mp3").unwrap();
        assert!(dataset_needs_preparation(&raw));
        assert!(dataset_needs_preparation(&root));

        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn prepare_voice_dataset_runs_through_worker_runner_for_transcribed_folder() {
        if crate::audiobook::export_run::discover_ffmpeg().is_none() || which_ffprobe().is_none() {
            return;
        }
        let root = std::env::temp_dir().join(format!("meais-vprep-wire-{}", Uuid::new_v4()));
        fs::create_dir_all(&root).unwrap();
        let clip = root.join("sample.flac");
        write_flac(
            &clip,
            &AudioBuffer::new(vec![0.05_f32; 24_000], 24_000, 1).unwrap(),
        )
        .unwrap();
        fs::write(root.join("sample.txt"), "Готовая расшифровка фрагмента.").unwrap();

        let result = prepare_voice_dataset(&VoicePrepareRequest {
            input_path: root.clone(),
            output_dir: root.clone(),
            ..VoicePrepareRequest::default()
        })
        .expect("voice_prepare via worker supervisor");
        assert_eq!(result.clips_count, 1);
        assert_eq!(result.transcribed_count, 0);
        assert_eq!(result.skipped_count, 1);
        assert_eq!(result.clips[0].text, "Готовая расшифровка фрагмента.");
        assert!(!result.artifacts.is_empty());
        let csv_text = fs::read_to_string(&result.metadata_csv).unwrap();
        assert!(csv_text.starts_with("audio,text,duration_sec,language\n"));
        assert_eq!(
            fs::read_dir(&root)
                .unwrap()
                .filter_map(|entry| entry.ok())
                .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "wav"))
                .count(),
            0
        );
        fs::remove_dir_all(root).unwrap();
    }

    fn which_ffprobe() -> Option<PathBuf> {
        std::env::var_os("PATH").and_then(|paths| {
            std::env::split_paths(&paths)
                .map(|dir| dir.join("ffprobe"))
                .find(|candidate| candidate.is_file())
        })
    }
}
