use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use crate::audiobook::audio::{inspect_audio, read_audio};
use crate::audiobook::tempo::{
    auto_tag, measure_speaking_rate, read_tags, speech_seconds, ClipTempoReport, TempoReport,
};
use crate::{BooksError, Result};
use serde::{Deserialize, Serialize};

pub const DEFAULT_BASE_MODEL: &str = "mirror-qwen3-tts-12hz-1.7b-base";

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

impl Default for VoiceTrainingConfig {
    fn default() -> Self {
        Self {
            voice_name: String::new(),
            dataset_dir: PathBuf::new(),
            base_model_id: DEFAULT_BASE_MODEL.into(),
            rank: 32,
            alpha: 128,
            lr: 2e-6,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audiobook::audio::{write_flac, write_wav, AudioBuffer};
    use std::process::Command;
    use uuid::Uuid;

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
        assert_eq!(first.needed_models, vec![DEFAULT_BASE_MODEL]);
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
}
