use std::{fmt, path::PathBuf, str::FromStr};

use serde::{Deserialize, Serialize};

use crate::{DubbingError, Result};

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct LanguageCode(String);

impl LanguageCode {
    pub fn new(value: impl Into<String>) -> Result<Self> {
        let value = value.into().trim().to_ascii_lowercase();
        let valid = !value.is_empty()
            && value.len() <= 35
            && value.split('-').all(|part| {
                !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_alphanumeric())
            });
        if !valid {
            return Err(DubbingError::invalid_input(
                "language code",
                format!("`{value}` is not a valid BCP-47-style language code"),
            ));
        }
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Default for LanguageCode {
    fn default() -> Self {
        Self("en".into())
    }
}

impl fmt::Display for LanguageCode {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl FromStr for LanguageCode {
    type Err = DubbingError;

    fn from_str(value: &str) -> Result<Self> {
        Self::new(value)
    }
}

impl TryFrom<String> for LanguageCode {
    type Error = DubbingError;

    fn try_from(value: String) -> Result<Self> {
        Self::new(value)
    }
}

impl From<LanguageCode> for String {
    fn from(value: LanguageCode) -> Self {
        value.0
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", content = "value", rename_all = "snake_case")]
pub enum AudioTrackSelector {
    #[default]
    First,
    Index(u32),
    Language(LanguageCode),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubtitleFormat {
    #[default]
    Srt,
    Ass,
}

impl SubtitleFormat {
    pub fn extension(self) -> &'static str {
        match self {
            Self::Srt => "srt",
            Self::Ass => "ass",
        }
    }

    pub fn ffmpeg_codec(self) -> &'static str {
        match self {
            Self::Srt => "srt",
            Self::Ass => "ass",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MixConfig {
    pub accompaniment_gain: f32,
    pub ducking_db: f32,
    pub target_lufs: f32,
}

impl MixConfig {
    pub fn validate(&self) -> Result<()> {
        if !self.accompaniment_gain.is_finite()
            || !(0.0..=4.0).contains(&self.accompaniment_gain)
            || self.accompaniment_gain == 0.0
        {
            return Err(DubbingError::invalid_input(
                "mix config",
                "accompaniment gain must be finite and greater than zero and at most 4.0",
            ));
        }
        if !self.ducking_db.is_finite() || !(0.0..=36.0).contains(&self.ducking_db) {
            return Err(DubbingError::invalid_input(
                "mix config",
                "ducking must be between 0 and 36 dB",
            ));
        }
        if !self.target_lufs.is_finite() || !(-40.0..=-5.0).contains(&self.target_lufs) {
            return Err(DubbingError::invalid_input(
                "mix config",
                "target loudness must be between -40 and -5 LUFS",
            ));
        }
        Ok(())
    }
}

impl Default for MixConfig {
    fn default() -> Self {
        Self {
            accompaniment_gain: 1.0,
            ducking_db: 9.0,
            target_lufs: -16.0,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimeStretchMode {
    #[default]
    PureRust,
    Worker,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TimeFitConfig {
    pub min_rate: f32,
    pub max_rate: f32,
    pub max_shift_ms: u64,
    pub silence_padding_ms: u64,
}

impl TimeFitConfig {
    pub fn validate(&self) -> Result<()> {
        if !self.min_rate.is_finite()
            || !self.max_rate.is_finite()
            || self.min_rate < 0.25
            || self.max_rate > 4.0
            || self.min_rate > self.max_rate
        {
            return Err(DubbingError::invalid_input(
                "time fit config",
                "rates must satisfy 0.25 <= min_rate <= max_rate <= 4.0",
            ));
        }
        if self.max_shift_ms > 10_000 || self.silence_padding_ms > 5_000 {
            return Err(DubbingError::invalid_input(
                "time fit config",
                "maximum shift must be at most 10000 ms and silence padding at most 5000 ms",
            ));
        }
        Ok(())
    }
}

impl Default for TimeFitConfig {
    fn default() -> Self {
        Self {
            min_rate: 0.75,
            max_rate: 1.6,
            max_shift_ms: 500,
            silence_padding_ms: 80,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct DubbingModelIds {
    pub separation: String,
    pub asr: String,
    pub forced_aligner: String,
    pub diarization: String,
    pub tts: String,
    pub translation: String,
}

impl DubbingModelIds {
    pub fn validate(&self) -> Result<()> {
        for (kind, value) in [
            ("separation", &self.separation),
            ("ASR", &self.asr),
            ("forced aligner", &self.forced_aligner),
            ("diarization", &self.diarization),
            ("TTS", &self.tts),
            ("translation", &self.translation),
        ] {
            if kind == "separation" && value.is_empty() {
                continue;
            }
            meais_core::mdl::types::validate_model_id(value).map_err(|_| {
                DubbingError::invalid_input(
                    "model identifiers",
                    format!("the {kind} model identifier `{value}` is invalid"),
                )
            })?;
        }
        Ok(())
    }
}

impl Default for DubbingModelIds {
    fn default() -> Self {
        Self {
            separation: "mirror-tiger-dnr".into(),
            asr: "mirror-qwen3-asr-0.6b".into(),
            forced_aligner: "mirror-qwen3-forcedaligner-0.6b".into(),
            diarization: "pyannote-speaker-diarization-community-1".into(),
            tts: "mirror-qwen3-tts-12hz-1.7b-ru-stress-cf".into(),
            translation: "mirror-opus-mt-en-ru".into(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DubbingJobConfig {
    pub input_path: PathBuf,
    pub output_path: PathBuf,
    pub work_dir: PathBuf,
    pub source_language: Option<LanguageCode>,
    pub target_language: LanguageCode,
    #[serde(default)]
    pub audio_track: AudioTrackSelector,
    #[serde(default)]
    pub subtitle_format: SubtitleFormat,
    #[serde(default)]
    pub mix: MixConfig,
    #[serde(default)]
    pub time_fit: TimeFitConfig,
    #[serde(default)]
    pub time_stretch_mode: TimeStretchMode,
    #[serde(default)]
    pub models: DubbingModelIds,
    #[serde(default = "default_russian_stress")]
    pub russian_stress: bool,
    pub dubbed_audio_title: String,
}

impl DubbingJobConfig {
    pub fn new(
        input_path: impl Into<PathBuf>,
        output_path: impl Into<PathBuf>,
        work_dir: impl Into<PathBuf>,
        target_language: LanguageCode,
    ) -> Self {
        let mut models = DubbingModelIds::default();
        if !target_language
            .as_str()
            .split('-')
            .next()
            .is_some_and(|code| code == "ru")
        {
            models.tts = "mirror-qwen3-tts-12hz-1.7b-base".into();
        }
        Self {
            input_path: input_path.into(),
            output_path: output_path.into(),
            work_dir: work_dir.into(),
            source_language: None,
            target_language,
            audio_track: AudioTrackSelector::First,
            subtitle_format: SubtitleFormat::Srt,
            mix: MixConfig::default(),
            time_fit: TimeFitConfig::default(),
            time_stretch_mode: TimeStretchMode::default(),
            models,
            russian_stress: true,
            dubbed_audio_title: "Dubbed dialogue".into(),
        }
    }

    pub fn validate(&self) -> Result<()> {
        for (kind, path) in [
            ("input path", &self.input_path),
            ("output path", &self.output_path),
            ("working directory", &self.work_dir),
        ] {
            if path.as_os_str().is_empty() {
                return Err(DubbingError::invalid_input(
                    "dubbing job config",
                    format!("the {kind} must be populated"),
                ));
            }
        }
        if self.input_path == self.output_path {
            return Err(DubbingError::invalid_input(
                "dubbing job config",
                "input and output paths must differ",
            ));
        }
        if self.dubbed_audio_title.trim().is_empty() {
            return Err(DubbingError::invalid_input(
                "dubbing job config",
                "the dubbed audio title must not be empty",
            ));
        }
        self.mix.validate()?;
        self.time_fit.validate()?;
        self.models.validate()
    }
}

fn default_russian_stress() -> bool {
    true
}

#[cfg(test)]
mod tests {
    use super::{
        AudioTrackSelector, DubbingJobConfig, DubbingModelIds, LanguageCode, MixConfig,
        SubtitleFormat, TimeFitConfig, TimeStretchMode,
    };

    #[test]
    fn language_codes_are_normalized_and_validated() {
        assert_eq!(LanguageCode::new(" RU ").expect("language").as_str(), "ru");
        assert_eq!(
            LanguageCode::new("en-US").expect("language").as_str(),
            "en-us"
        );
        assert!(LanguageCode::new("bad language").is_err());
        assert!(LanguageCode::new("").is_err());
    }

    #[test]
    fn language_code_json_uses_plain_codes() {
        let language = LanguageCode::new("ru").expect("language");
        assert_eq!(serde_json::to_string(&language).expect("JSON"), "\"ru\"");
        let decoded: LanguageCode = serde_json::from_str("\"en-US\"").expect("language");
        assert_eq!(decoded.as_str(), "en-us");
    }

    #[test]
    fn defaults_are_suitable_for_spoken_dubbing() {
        let models = DubbingModelIds::default();
        assert_eq!(models.separation, "mirror-tiger-dnr");
        assert_eq!(models.asr, "mirror-qwen3-asr-0.6b");
        assert_eq!(models.forced_aligner, "mirror-qwen3-forcedaligner-0.6b");
        assert_eq!(
            models.diarization,
            "pyannote-speaker-diarization-community-1"
        );
        assert_eq!(models.tts, "mirror-qwen3-tts-12hz-1.7b-ru-stress-cf");
        assert!(!models.tts.contains("0.6b"));
        assert_eq!(models.translation, "mirror-opus-mt-en-ru");
        assert_eq!(SubtitleFormat::default().extension(), "srt");
        assert_eq!(AudioTrackSelector::default(), AudioTrackSelector::First);
        MixConfig::default().validate().expect("valid mix");
        TimeFitConfig::default().validate().expect("valid time fit");
        assert_eq!(TimeStretchMode::default(), TimeStretchMode::PureRust);
    }

    #[test]
    fn invalid_rates_and_loudness_are_rejected() {
        let time = TimeFitConfig {
            min_rate: 2.0,
            max_rate: 1.0,
            ..TimeFitConfig::default()
        };
        assert!(time.validate().is_err());
        let mix = MixConfig {
            target_lufs: 0.0,
            ..MixConfig::default()
        };
        assert!(mix.validate().is_err());
    }

    #[test]
    fn job_validation_checks_paths_and_models() {
        let language = LanguageCode::new("ru").expect("language");
        let job = DubbingJobConfig::new("movie.mkv", "dubbed.mkv", "job", language);
        job.validate().expect("valid job");
        assert!(job.russian_stress);
        assert_eq!(job.models.tts, "mirror-qwen3-tts-12hz-1.7b-ru-stress-cf");
        let english = DubbingJobConfig::new(
            "movie.mkv",
            "dubbed.mkv",
            "job",
            LanguageCode::new("en").expect("language"),
        );
        assert_eq!(english.models.tts, "mirror-qwen3-tts-12hz-1.7b-base");
        let mut invalid = job;
        invalid.models.tts = "not a model".into();
        assert!(invalid.validate().is_err());
    }
}
