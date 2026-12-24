use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};
use clap::{Args, Subcommand};
use meais_books::audiobook::export_run::discover_ffmpeg;
use meais_books::audiobook::voice_training::{select_voice_tts_model, DEFAULT_RUSSIAN_TTS_MODEL};
use meais_chat_engine::client::CancellationToken;
use meais_core::gpu_lock::GpuLock;
use meais_core::mdl::ModelStore;
use meais_core::worker::PersistentWorkerPool;
use meais_core::MeaisPaths;
use meais_dubbing::cleanup::cleanup_intermediate_audio;
use meais_dubbing::media::{ffprobe_command, parse_ffprobe_json};
use meais_dubbing::{
    DubbingJobConfig, DubbingJobState, DubbingModelIds, DubbingPipeline, DubbingTranslator,
    DubbingWorkerBridge, LanguageCode, PipelineStage, PIPELINE_STAGES,
};
use serde_json::json;
use uuid::Uuid;

use super::python_worker_spec;
use super::voices::DEFAULT_VOICE_ASR_MODEL;
use crate::output::emit;

#[derive(Debug, Args)]
pub struct DubbingArgs {
    #[command(subcommand)]
    command: DubbingCommand,
}

#[derive(Debug, Subcommand)]
enum DubbingCommand {
    Probe {
        input: PathBuf,
        #[arg(long, default_value = "ffprobe")]
        ffprobe: PathBuf,
        #[arg(long, help = "Parse existing ffprobe JSON and include stream metadata")]
        probe_json: Option<PathBuf>,
    },
    Plan {
        input: PathBuf,
        output: PathBuf,
        work_dir: PathBuf,
        #[arg(long, default_value = "ru")]
        target_language: String,
        #[arg(long)]
        source_language: Option<String>,
    },
    Status {
        checkpoint: PathBuf,
    },
    Resume {
        checkpoint: PathBuf,
    },
    Run(Box<DubbingRunArgs>),
}

#[derive(Debug, Args)]
struct DubbingRunArgs {
    #[arg(long)]
    input: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(long, default_value = "en")]
    source_lang: String,
    #[arg(long, default_value = "ru")]
    target_lang: String,
    #[arg(long)]
    voice: Option<String>,
    #[arg(long)]
    reference_audio: Option<PathBuf>,
    #[arg(long)]
    reference_text: Option<String>,
    #[arg(long, default_value = DEFAULT_VOICE_ASR_MODEL)]
    asr_model: String,
    #[arg(long)]
    diarization_model: Option<String>,
    #[arg(long)]
    translation_model: Option<String>,
    #[arg(long, default_value = "mirror-tiger-dnr")]
    separation_model: String,
    #[arg(long, default_value = "mirror-qwen3-forcedaligner-0.6b")]
    forced_aligner_model: String,
    #[arg(long)]
    tts_model: Option<String>,
    #[arg(long, help = "Disable neural Russian stress marking")]
    no_russian_stress: bool,
    #[arg(long)]
    work_dir: Option<PathBuf>,
    #[arg(long)]
    keep_intermediates: bool,
}

pub async fn run(args: DubbingArgs, paths: &MeaisPaths, json_output: bool) -> Result<()> {
    match args.command {
        DubbingCommand::Probe {
            input,
            ffprobe,
            probe_json,
        } => {
            let command = ffprobe_command(ffprobe, &input);
            let probe = probe_json
                .map(|path| {
                    let text = std::fs::read_to_string(&path)
                        .with_context(|| format!("reading {}", path.display()))?;
                    parse_ffprobe_json(&text).context("parsing ffprobe JSON")
                })
                .transpose()?;
            if let Some(probe) = &probe {
                probe
                    .validate_for_dubbing()
                    .context("validating media probe")?;
            }
            let human = format!(
                "Command: {}\nVideo streams: {}\nAudio streams: {}\nSubtitle streams: {}",
                command.display_command(),
                probe.as_ref().map_or(0, |probe| probe.video_streams.len()),
                probe.as_ref().map_or(0, |probe| probe.audio_streams.len()),
                probe
                    .as_ref()
                    .map_or(0, |probe| probe.subtitle_streams.len())
            );
            emit(
                json_output,
                "dubbing probe",
                json!({
                    "input": input,
                    "command": command.display_command(),
                    "program": command.program,
                    "arguments": command.argv,
                    "probe": probe,
                }),
                human,
            )
        }
        DubbingCommand::Plan {
            input,
            output,
            work_dir,
            target_language,
            source_language,
        } => {
            let config = build_config(input, output, work_dir, &target_language, source_language)?;
            let checkpoint = DubbingPipeline::checkpoint_path(&config);
            let state = DubbingJobState::new(config).context("creating dubbing plan")?;
            let human = format!(
                "Job: {}\nInput: {}\nOutput: {}\nTarget: {}\nStages: {}\nCheckpoint: {}\nNext stage: {:?}",
                state.job_id,
                state.config.input_path.display(),
                state.config.output_path.display(),
                state.config.target_language,
                PIPELINE_STAGES.len(),
                checkpoint.display(),
                state.next_pending_stage()
            );
            emit(
                json_output,
                "dubbing plan",
                json!({"state": state, "checkpoint": checkpoint, "stages": PIPELINE_STAGES}),
                human,
            )
        }
        DubbingCommand::Status { checkpoint } => {
            let state = DubbingJobState::load(&checkpoint).context("loading dubbing checkpoint")?;
            let human = status_text(&state, &checkpoint);
            emit(json_output, "dubbing status", state, human)
        }
        DubbingCommand::Resume { checkpoint } => {
            let state = DubbingJobState::load(&checkpoint).context("loading dubbing checkpoint")?;
            let next = state.next_pending_stage();
            let value = json!({
                "checkpoint": checkpoint,
                "job_id": state.job_id,
                "config": state.config,
                "current_stage": state.current_stage,
                "resume_stage": next,
                "completed_stages": state.stages.iter().filter(|record| record.status == meais_dubbing::StageStatus::Completed).count(),
                "progress_percentage": state.progress_percentage(),
                "resumable": next.is_some(),
            });
            let human = format!(
                "{}\nResume stage: {}\nResumable: {}",
                status_text(&state, &checkpoint),
                next.map(|stage| format!("{stage:?}"))
                    .unwrap_or_else(|| "none".into()),
                next.is_some()
            );
            emit(json_output, "dubbing resume", value, human)
        }
        DubbingCommand::Run(options) => {
            let DubbingRunArgs {
                input,
                output,
                source_lang,
                target_lang,
                voice,
                reference_audio,
                reference_text,
                asr_model,
                diarization_model,
                translation_model,
                separation_model,
                forced_aligner_model,
                tts_model,
                no_russian_stress,
                work_dir,
                keep_intermediates,
            } = *options;
            run_dubbing(
                DubbingRunOptions {
                    input,
                    output,
                    source_lang,
                    target_lang,
                    voice,
                    reference_audio,
                    reference_text,
                    asr_model,
                    diarization_model,
                    translation_model,
                    separation_model,
                    forced_aligner_model,
                    tts_model,
                    no_russian_stress,
                    work_dir,
                    keep_intermediates,
                },
                paths,
                json_output,
            )
            .await
        }
    }
}

struct DubbingRunOptions {
    input: PathBuf,
    output: PathBuf,
    source_lang: String,
    target_lang: String,
    voice: Option<String>,
    reference_audio: Option<PathBuf>,
    reference_text: Option<String>,
    asr_model: String,
    diarization_model: Option<String>,
    translation_model: Option<String>,
    separation_model: String,
    forced_aligner_model: String,
    tts_model: Option<String>,
    no_russian_stress: bool,
    work_dir: Option<PathBuf>,
    keep_intermediates: bool,
}

async fn run_dubbing(
    options: DubbingRunOptions,
    paths: &MeaisPaths,
    json_output: bool,
) -> Result<()> {
    if !options.input.is_file() {
        anyhow::bail!("--input video {} does not exist", options.input.display());
    }
    if let Some(reference) = &options.reference_audio {
        if !reference.is_file() {
            anyhow::bail!("--reference-audio {} does not exist", reference.display());
        }
    }
    let target = LanguageCode::new(&options.target_lang).context("parsing target language")?;
    let source = LanguageCode::new(&options.source_lang).context("parsing source language")?;
    let work_dir = options.work_dir.clone().unwrap_or_else(|| {
        paths
            .state()
            .join("dubbing-runs")
            .join(format!("run-{}", Uuid::new_v4()))
    });
    tokio::fs::create_dir_all(&work_dir)
        .await
        .with_context(|| format!("creating work directory {}", work_dir.display()))?;

    let store = ModelStore::new(paths.models());
    let voice_base_model = options.voice.as_deref().and_then(|voice| {
        store.read_model(voice).ok().and_then(|descriptor| {
            descriptor
                .metadata
                .get("base_model")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned)
        })
    });
    let tts_model = select_voice_tts_model(
        &options.target_lang,
        options.tts_model.as_deref(),
        voice_base_model.as_deref(),
        store.read_model(DEFAULT_RUSSIAN_TTS_MODEL).is_ok(),
    )?;
    let mut models = DubbingModelIds {
        tts: tts_model,
        asr: options.asr_model.clone(),
        separation: options.separation_model.clone(),
        forced_aligner: options.forced_aligner_model.clone(),
        ..DubbingModelIds::default()
    };
    if let Some(diarization) = options
        .diarization_model
        .clone()
        .filter(|value| !value.trim().is_empty())
    {
        models.diarization = diarization;
    }
    if let Some(translation) = options
        .translation_model
        .clone()
        .filter(|value| !value.trim().is_empty())
    {
        models.translation = translation;
    }

    let mut config = DubbingJobConfig::new(
        options.input.clone(),
        options.output.clone(),
        work_dir.clone(),
        target.clone(),
    );
    config.source_language = Some(source.clone());
    config.models = models;
    config.russian_stress = !options.no_russian_stress;
    config.validate().context("validating dubbing job")?;

    let mut spec = python_worker_spec("dubbing_worker.py");
    spec.tab = "dubbing".into();
    spec.vram_mb = 8_192;
    spec.env.insert(
        "MEAIS_MODELS_DIR".into(),
        paths.models().to_string_lossy().into_owned(),
    );
    spec.env
        .insert("MEAIS_WORKER_KEEP_ALIVE".into(), "1".into());

    let gpu_lock = GpuLock::from_paths(paths);
    let pool = Arc::new(PersistentWorkerPool::new().with_gpu_lock(gpu_lock.clone()));
    let mut worker = DubbingWorkerBridge::new(spec, gpu_lock)
        .with_persistent_pool(pool.clone())
        .with_voice_options(
            options.voice.clone(),
            options.reference_audio.clone(),
            options.reference_text.clone(),
        );
    if let Some(ffmpeg) = discover_ffmpeg() {
        worker = worker.with_ffmpeg(ffmpeg);
    }
    let translator = DubbingTranslator::worker(worker.clone());
    let pipeline = DubbingPipeline::new(translator, worker).with_auto_cleanup(false);

    let pipeline_result = pipeline.run(config.clone(), CancellationToken::new()).await;
    pool.release_all().await;
    let state = pipeline_result.context("executing dubbing pipeline")?;
    if state.current_stage != PipelineStage::Completed || !options.output.is_file() {
        anyhow::bail!(
            "dubbing pipeline did not complete mux into {}",
            options.output.display()
        );
    }

    let cleaned_files = if options.keep_intermediates {
        0
    } else {
        let mut removed =
            cleanup_intermediate_audio(&state).context("cleaning intermediate dubbing audio")?;
        let mut protected = vec![options.input.clone(), options.output.clone()];
        if let Some(reference) = &options.reference_audio {
            protected.push(reference.clone());
        }
        removed += sweep_intermediate_audio(&work_dir, &work_dir, &protected)?;
        for subdirectory in ["tts", "aligned", "reference-clips"] {
            let path = work_dir.join(subdirectory);
            let _ = std::fs::remove_dir(&path);
        }
        removed
    };

    let segments = state
        .record(PipelineStage::VoiceClonedTts)
        .map(|record| record.artifacts.synthesized_segments.len())
        .unwrap_or(0);
    let aligned_segments = state
        .record(PipelineStage::TimeStretchAlign)
        .map(|record| record.artifacts.aligned_segments.len())
        .unwrap_or(0);
    let transcript_segments = state
        .record(PipelineStage::AsrAndDiarization)
        .and_then(|record| record.artifacts.transcript.as_ref())
        .map(|transcript| transcript.segments.len())
        .unwrap_or(0);
    let output_bytes = std::fs::metadata(&options.output)
        .map(|metadata| metadata.len())
        .unwrap_or(0);
    let checkpoint = DubbingPipeline::checkpoint_path(&config);

    let human = format!(
        "Input: {}\nOutput: {} ({} bytes)\nSource language: {}\nTarget language: {}\nSegments dubbed: {}\nCleaned files: {}\nWork directory: {}\nKeep intermediates: {}",
        options.input.display(),
        options.output.display(),
        output_bytes,
        source.as_str(),
        target.as_str(),
        segments,
        cleaned_files,
        work_dir.display(),
        options.keep_intermediates,
    );
    let value = json!({
        "job_id": state.job_id,
        "input": options.input,
        "output": options.output,
        "output_bytes": output_bytes,
        "source_lang": source.as_str(),
        "target_lang": target.as_str(),
        "voice": options.voice,
        "reference_audio": options.reference_audio,
        "reference_text": options.reference_text,
        "segments": segments,
        "aligned_segments": aligned_segments,
        "transcript_segments": transcript_segments,
        "cleaned_files": cleaned_files,
        "keep_intermediates": options.keep_intermediates,
        "work_dir": work_dir,
        "checkpoint": checkpoint,
        "models": config.models,
        "completed_stages": PIPELINE_STAGES.len(),
    });
    emit(json_output, "dubbing run", value, human)
}

fn sweep_intermediate_audio(
    directory: &Path,
    work_root: &Path,
    protected: &[PathBuf],
) -> Result<usize> {
    if !directory.is_dir() {
        return Ok(0);
    }
    let canonical_root = std::fs::canonicalize(work_root)
        .with_context(|| format!("resolving {}", work_root.display()))?;
    let protected_canonical = protected
        .iter()
        .filter_map(|path| std::fs::canonicalize(path).ok())
        .collect::<Vec<_>>();
    let mut removed = 0;
    for entry in
        std::fs::read_dir(directory).with_context(|| format!("reading {}", directory.display()))?
    {
        let entry = entry?;
        let file_type = entry.file_type()?;
        let path = entry.path();
        if file_type.is_dir() && !file_type.is_symlink() {
            removed += sweep_intermediate_audio(&path, work_root, protected)?;
            continue;
        }
        if !file_type.is_file() || file_type.is_symlink() {
            continue;
        }
        let audio_ext = path.extension().is_some_and(|extension| {
            extension.eq_ignore_ascii_case("flac") || extension.eq_ignore_ascii_case("wav")
        });
        if !audio_ext {
            continue;
        }
        let Some(parent) = path.parent() else {
            continue;
        };
        let Ok(canonical_parent) = std::fs::canonicalize(parent) else {
            continue;
        };
        let canonical = canonical_parent.join(entry.file_name());
        if !canonical.starts_with(&canonical_root) || protected_canonical.contains(&canonical) {
            continue;
        }
        std::fs::remove_file(&path).with_context(|| format!("removing {}", path.display()))?;
        removed += 1;
    }
    Ok(removed)
}

fn build_config(
    input: PathBuf,
    output: PathBuf,
    work_dir: PathBuf,
    target_language: &str,
    source_language: Option<String>,
) -> Result<DubbingJobConfig> {
    let target = LanguageCode::new(target_language).context("parsing target language")?;
    let mut config = DubbingJobConfig::new(input, output, work_dir, target);
    config.source_language = source_language
        .map(LanguageCode::new)
        .transpose()
        .context("parsing source language")?;
    config.validate().context("validating dubbing job")?;
    Ok(config)
}

fn status_text(state: &DubbingJobState, checkpoint: &Path) -> String {
    format!(
        "Job: {}\nCheckpoint: {}\nCurrent stage: {:?}\nNext pending: {:?}\nProgress: {:.1}%\nUpdated: {}",
        state.job_id,
        checkpoint.display(),
        state.current_stage,
        state.next_pending_stage(),
        state.progress_percentage(),
        state.updated_at
    )
}
