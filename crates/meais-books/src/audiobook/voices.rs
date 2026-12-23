use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use meais_core::MeaisPaths;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::{BooksError, Result};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoiceProfile {
    pub id: Uuid,
    pub name: String,
    pub language: String,
    #[serde(default)]
    pub description: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_voice: Option<String>,
    #[serde(default)]
    pub reference_samples: Vec<VoiceCloneSample>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

impl VoiceProfile {
    pub fn new(name: impl Into<String>, language: impl Into<String>) -> Self {
        let now = Utc::now();
        Self {
            id: Uuid::new_v4(),
            name: name.into(),
            language: language.into(),
            description: String::new(),
            engine_voice: None,
            reference_samples: Vec::new(),
            created_at: now,
            updated_at: now,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.name.trim().is_empty() || self.language.trim().is_empty() {
            return Err(BooksError::invalid_input(
                "voice profile",
                "name and language must not be empty",
            ));
        }
        for sample in &self.reference_samples {
            sample.validate_metadata()?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoiceCloneSample {
    pub id: Uuid,
    pub path: PathBuf,
    pub duration_ms: u64,
    pub sample_rate: u32,
    pub channels: u16,
    pub quality: SampleQualityMetadata,
    pub added_at: DateTime<Utc>,
}

impl VoiceCloneSample {
    pub fn new(
        path: impl Into<PathBuf>,
        duration_ms: u64,
        sample_rate: u32,
        channels: u16,
        quality: SampleQualityMetadata,
    ) -> Self {
        Self {
            id: Uuid::new_v4(),
            path: path.into(),
            duration_ms,
            sample_rate,
            channels,
            quality,
            added_at: Utc::now(),
        }
    }

    pub fn validate_metadata(&self) -> Result<()> {
        if self.duration_ms == 0 {
            return Err(BooksError::invalid_input(
                "voice sample",
                "duration must be greater than zero",
            ));
        }
        if !(8_000..=384_000).contains(&self.sample_rate) {
            return Err(BooksError::invalid_input(
                "voice sample",
                "sample rate must be between 8000 and 384000 Hz",
            ));
        }
        if self.channels == 0 || self.channels > 8 {
            return Err(BooksError::invalid_input(
                "voice sample",
                "channel count must be between one and eight",
            ));
        }
        self.quality.validate()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SampleQualityMetadata {
    pub quality_score: f32,
    pub snr_db: Option<f32>,
    pub clipping_ratio: Option<f32>,
    pub noise_floor_lufs: Option<f32>,
    pub notes: String,
}

impl Default for SampleQualityMetadata {
    fn default() -> Self {
        Self {
            quality_score: 0.0,
            snr_db: None,
            clipping_ratio: None,
            noise_floor_lufs: None,
            notes: String::new(),
        }
    }
}

impl SampleQualityMetadata {
    pub fn validate(&self) -> Result<()> {
        if !self.quality_score.is_finite() || !(0.0..=1.0).contains(&self.quality_score) {
            return Err(BooksError::invalid_input(
                "voice sample quality",
                "quality score must be between zero and one",
            ));
        }
        if self
            .snr_db
            .is_some_and(|value| !value.is_finite() || value < 0.0)
        {
            return Err(BooksError::invalid_input(
                "voice sample quality",
                "signal-to-noise ratio must be a finite nonnegative value",
            ));
        }
        if self
            .clipping_ratio
            .is_some_and(|value| !value.is_finite() || !(0.0..=1.0).contains(&value))
        {
            return Err(BooksError::invalid_input(
                "voice sample quality",
                "clipping ratio must be between zero and one",
            ));
        }
        if self
            .noise_floor_lufs
            .is_some_and(|value| !value.is_finite())
        {
            return Err(BooksError::invalid_input(
                "voice sample quality",
                "noise floor must be finite",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceRegistry {
    #[serde(default)]
    profiles: BTreeMap<Uuid, VoiceProfile>,
    #[serde(skip)]
    storage_path: PathBuf,
}

impl Default for VoiceRegistry {
    fn default() -> Self {
        Self {
            profiles: BTreeMap::new(),
            storage_path: PathBuf::new(),
        }
    }
}

impl VoiceRegistry {
    pub fn registry_path(paths: &MeaisPaths) -> PathBuf {
        paths.state().join("books/voices.json")
    }

    pub fn load(paths: &MeaisPaths) -> Result<Self> {
        let path = Self::registry_path(paths);
        match Self::load_from(&path) {
            Err(BooksError::Io { source, .. }) if source.kind() == std::io::ErrorKind::NotFound => {
                Ok(Self {
                    profiles: BTreeMap::new(),
                    storage_path: path,
                })
            }
            result => result,
        }
    }

    pub fn load_from(path: impl Into<PathBuf>) -> Result<Self> {
        let path = path.into();
        let bytes = fs::read(&path)
            .map_err(|error| BooksError::io(format!("reading {}", path.display()), error))?;
        let mut registry: Self = serde_json::from_slice(&bytes)?;
        registry.storage_path = path;
        for profile in registry.profiles.values() {
            profile.validate()?;
        }
        Ok(registry)
    }

    pub fn save(&self) -> Result<()> {
        if self.storage_path.as_os_str().is_empty() {
            return Err(BooksError::InvalidState(
                "the voice registry has no persistence path".into(),
            ));
        }
        self.save_to(&self.storage_path)
    }

    pub fn save_to(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|error| BooksError::io(format!("creating {}", parent.display()), error))?;
        }
        let bytes = serde_json::to_vec_pretty(self)?;
        fs::write(path, bytes)
            .map_err(|error| BooksError::io(format!("writing {}", path.display()), error))
    }

    pub fn create(&mut self, mut profile: VoiceProfile) -> Result<Uuid> {
        profile.validate()?;
        let id = profile.id;
        if self.profiles.contains_key(&id) {
            return Err(BooksError::invalid_input(
                "voice profile",
                format!("a profile with ID {id} already exists"),
            ));
        }
        profile.updated_at = Utc::now();
        self.profiles.insert(id, profile);
        Ok(id)
    }

    pub fn update(&mut self, mut profile: VoiceProfile) -> Result<()> {
        profile.validate()?;
        if !self.profiles.contains_key(&profile.id) {
            return Err(BooksError::not_found("voice profile", profile.id));
        }
        profile.updated_at = Utc::now();
        self.profiles.insert(profile.id, profile);
        Ok(())
    }

    pub fn remove(&mut self, id: Uuid) -> Result<VoiceProfile> {
        self.profiles
            .remove(&id)
            .ok_or_else(|| BooksError::not_found("voice profile", id))
    }

    pub fn get(&self, id: Uuid) -> Option<&VoiceProfile> {
        self.profiles.get(&id)
    }

    pub fn get_mut(&mut self, id: Uuid) -> Option<&mut VoiceProfile> {
        self.profiles.get_mut(&id)
    }

    pub fn list(&self) -> impl Iterator<Item = &VoiceProfile> {
        self.profiles.values()
    }

    pub fn add_reference_sample(
        &mut self,
        profile_id: Uuid,
        sample: VoiceCloneSample,
    ) -> Result<()> {
        validate_reference_audio(&sample)?;
        let profile = self
            .profiles
            .get_mut(&profile_id)
            .ok_or_else(|| BooksError::not_found("voice profile", profile_id))?;
        profile.reference_samples.push(sample);
        profile.updated_at = Utc::now();
        Ok(())
    }

    pub fn remove_reference_sample(&mut self, profile_id: Uuid, sample_id: Uuid) -> Result<()> {
        let profile = self
            .profiles
            .get_mut(&profile_id)
            .ok_or_else(|| BooksError::not_found("voice profile", profile_id))?;
        let original_length = profile.reference_samples.len();
        profile
            .reference_samples
            .retain(|sample| sample.id != sample_id);
        if profile.reference_samples.len() == original_length {
            return Err(BooksError::not_found("voice sample", sample_id));
        }
        profile.updated_at = Utc::now();
        Ok(())
    }
}

pub fn validate_reference_audio(sample: &VoiceCloneSample) -> Result<()> {
    sample.validate_metadata()?;
    let extension = sample
        .path
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or_default()
        .to_lowercase();
    if !matches!(
        extension.as_str(),
        "wav" | "flac" | "mp3" | "ogg" | "opus" | "m4a" | "m4b"
    ) {
        return Err(BooksError::invalid_input(
            "voice sample",
            format!("unsupported reference audio extension `{extension}`"),
        ));
    }
    let metadata = fs::metadata(&sample.path).map_err(|error| {
        BooksError::io(
            format!("reading reference audio {}", sample.path.display()),
            error,
        )
    })?;
    if !metadata.is_file() || metadata.len() == 0 {
        return Err(BooksError::invalid_input(
            "voice sample",
            "reference audio must be a nonempty regular file",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voice_datasets_accept_flac_opus_and_wav() {
        let root = std::env::temp_dir().join(format!("meais-voice-formats-{}", Uuid::new_v4()));
        fs::create_dir_all(&root).unwrap();
        let mut voices = VoiceRegistry::default();
        let profile = VoiceProfile::new("Test", "en");
        voices.create(profile.clone()).unwrap();
        for extension in ["wav", "flac", "opus"] {
            let path = root.join(format!("voice.{extension}"));
            fs::write(&path, [1, 2, 3]).unwrap();
            let mut sample = VoiceCloneSample::new(&path, 10, 24_000, 1, Default::default());
            voices
                .add_reference_sample(profile.id, sample.clone())
                .unwrap();
            assert!(validate_reference_audio(&sample).is_ok());
            sample.path.set_extension("txt");
            assert!(validate_reference_audio(&sample).is_err());
        }
        voices.save_to(root.join("voices.json")).unwrap();
        assert_eq!(
            VoiceRegistry::load_from(root.join("voices.json"))
                .unwrap()
                .get(profile.id)
                .unwrap()
                .reference_samples
                .len(),
            3
        );
        fs::remove_dir_all(root).unwrap();
    }
}
