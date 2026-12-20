use std::{fs, path::Path};

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::{voices::VoiceGender, DubbingError, Result};

pub const DEFAULT_ACTOR_WEIGHT: f32 = 0.5;
pub const MIN_ACTOR_REFERENCE_SEC: f64 = 4.0;
pub const MIN_ACTOR_REFERENCE_SNR_DB: f32 = 12.0;
pub const ACTOR_VOICE_RECORD_FILE: &str = "actor_voice.json";

pub type SpeakerEmbedding = Vec<f32>;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActorVoiceCandidate {
    pub id: String,
    pub gender: VoiceGender,
    #[serde(default = "full_adapter_scale")]
    pub adapter_scale: f32,
    #[serde(default)]
    pub centroid: Option<SpeakerEmbedding>,
    #[serde(default = "invalid_similarity")]
    pub score: f32,
}

impl ActorVoiceCandidate {
    pub fn new(id: impl Into<String>, gender: VoiceGender) -> Self {
        Self {
            id: id.into(),
            gender,
            adapter_scale: 1.0,
            centroid: None,
            score: -1.0,
        }
    }

    pub fn with_centroid(mut self, centroid: SpeakerEmbedding) -> Self {
        self.centroid = Some(centroid);
        self
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActorVoiceBlend {
    pub actor: SpeakerEmbedding,
    pub library: Option<SpeakerEmbedding>,
    pub blended: SpeakerEmbedding,
    pub weight: f32,
    pub adapter_scale: f32,
    pub used_fallback: bool,
}

impl ActorVoiceBlend {
    pub fn new(
        actor: &[f32],
        library: Option<&[f32]>,
        weight: f32,
        library_adapter_scale: f32,
        reference_is_usable: bool,
    ) -> Self {
        let library = library.filter(|embedding| embedding.len() == actor.len());
        let used_fallback = !reference_is_usable || library.is_none();
        let weight = if used_fallback { 0.0 } else { weight };
        Self {
            actor: actor.to_vec(),
            library: library.map(<[f32]>::to_vec),
            blended: blend_embeddings(actor, library, weight),
            weight,
            adapter_scale: compute_adapter_scale(library_adapter_scale, weight),
            used_fallback,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ActorVoiceRecord {
    pub schema: u32,
    pub speaker_id: String,
    pub library_id: String,
    pub base_model: String,
    pub reference_audio: String,
    pub reference_text: String,
    pub weight: f32,
    pub adapter_scale: f32,
    pub actor_embedding: Option<SpeakerEmbedding>,
    pub blended_embedding: Option<SpeakerEmbedding>,
    pub created_at: String,
}

impl ActorVoiceRecord {
    pub fn new(speaker_id: impl Into<String>, library_id: impl Into<String>) -> Self {
        Self {
            speaker_id: speaker_id.into(),
            library_id: library_id.into(),
            created_at: chrono::Utc::now().format("%Y-%m-%dT%H:%M:%SZ").to_string(),
            ..Self::default()
        }
    }

    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)? + "\n")
    }

    pub fn from_json(text: &str) -> Result<Self> {
        let record: Self = serde_json::from_str(text)?;
        if record.schema != 1 {
            return Err(DubbingError::parse(
                "actor voice record",
                format!("unsupported schema version {}", record.schema),
            ));
        }
        Ok(record)
    }

    pub fn save(&self, directory: impl AsRef<Path>) -> Result<()> {
        let directory = directory.as_ref();
        fs::create_dir_all(directory)
            .map_err(|error| DubbingError::io(format!("creating {}", directory.display()), error))?;
        let destination = directory.join(ACTOR_VOICE_RECORD_FILE);
        let temporary = directory.join(format!(
            ".{ACTOR_VOICE_RECORD_FILE}.{}.tmp",
            Uuid::new_v4().simple()
        ));
        fs::write(&temporary, self.to_json()?)
            .map_err(|error| DubbingError::io(format!("writing {}", temporary.display()), error))?;
        if let Err(error) = fs::rename(&temporary, &destination) {
            let _ = fs::remove_file(&temporary);
            return Err(DubbingError::io(
                format!("publishing {}", destination.display()),
                error,
            ));
        }
        Ok(())
    }

    pub fn load(directory: impl AsRef<Path>) -> Result<Self> {
        let path = directory.as_ref().join(ACTOR_VOICE_RECORD_FILE);
        let text = fs::read_to_string(&path)
            .map_err(|error| DubbingError::io(format!("reading {}", path.display()), error))?;
        Self::from_json(&text)
    }
}

impl Default for ActorVoiceRecord {
    fn default() -> Self {
        Self {
            schema: 1,
            speaker_id: String::new(),
            library_id: String::new(),
            base_model: String::new(),
            reference_audio: String::new(),
            reference_text: String::new(),
            weight: DEFAULT_ACTOR_WEIGHT,
            adapter_scale: DEFAULT_ACTOR_WEIGHT,
            actor_embedding: None,
            blended_embedding: None,
            created_at: String::new(),
        }
    }
}

pub fn cosine_similarity(left: &[f32], right: &[f32]) -> f32 {
    if left.len() != right.len() || left.is_empty() {
        return -1.0;
    }
    let mut dot = 0.0_f64;
    let mut left_norm = 0.0_f64;
    let mut right_norm = 0.0_f64;
    for (&left, &right) in left.iter().zip(right) {
        if !left.is_finite() || !right.is_finite() {
            return -1.0;
        }
        dot += f64::from(left) * f64::from(right);
        left_norm += f64::from(left) * f64::from(left);
        right_norm += f64::from(right) * f64::from(right);
    }
    if left_norm < 1e-16 || right_norm < 1e-16 {
        return -1.0;
    }
    (dot / (left_norm.sqrt() * right_norm.sqrt())) as f32
}

pub fn compute_centroid(embeddings: &[SpeakerEmbedding]) -> Option<SpeakerEmbedding> {
    let first = embeddings.first()?;
    if first.is_empty()
        || embeddings.iter().any(|embedding| {
            embedding.len() != first.len()
                || embedding.iter().any(|value| !value.is_finite())
        })
    {
        return None;
    }
    let mut centroid = vec![0.0_f32; first.len()];
    for embedding in embeddings {
        for (target, value) in centroid.iter_mut().zip(embedding) {
            *target += *value / embeddings.len() as f32;
        }
    }
    Some(centroid)
}

pub fn score_actor_candidates(
    actor: &[f32],
    candidates: &[ActorVoiceCandidate],
    gender: VoiceGender,
) -> Vec<ActorVoiceCandidate> {
    let filtered: Vec<_> = candidates
        .iter()
        .filter(|candidate| {
            gender == VoiceGender::Unknown
                || candidate.gender == VoiceGender::Unknown
                || candidate.gender == gender
        })
        .collect();
    let pool = if filtered.is_empty() {
        candidates.iter().collect::<Vec<_>>()
    } else {
        filtered
    };
    let mut scored: Vec<_> = pool
        .into_iter()
        .cloned()
        .map(|mut candidate| {
            candidate.score = candidate
                .centroid
                .as_deref()
                .map_or(-1.0, |centroid| cosine_similarity(actor, centroid));
            candidate
        })
        .collect();
    scored.sort_by(|left, right| right.score.total_cmp(&left.score));
    scored
}

pub fn pick_closest_actor_voice(
    actor: Option<&[f32]>,
    candidates: &[ActorVoiceCandidate],
    gender: VoiceGender,
) -> Option<ActorVoiceCandidate> {
    if let Some(actor) = actor {
        return score_actor_candidates(actor, candidates, gender).into_iter().next();
    }
    let filtered: Vec<_> = candidates
        .iter()
        .filter(|candidate| {
            gender == VoiceGender::Unknown
                || candidate.gender == VoiceGender::Unknown
                || candidate.gender == gender
        })
        .collect();
    let selected = if filtered.is_empty() {
        candidates.first()
    } else {
        filtered.first().copied()
    };
    selected.cloned()
}

pub fn blend_embeddings(
    actor: &[f32],
    library: Option<&[f32]>,
    weight: f32,
) -> SpeakerEmbedding {
    let Some(library) = library.filter(|library| library.len() == actor.len()) else {
        return actor.to_vec();
    };
    let weight = if weight.is_finite() {
        weight.clamp(0.0, 1.0)
    } else {
        DEFAULT_ACTOR_WEIGHT
    };
    let actor_norm = vector_norm(actor);
    let library_norm = vector_norm(library);
    let mut mixed: Vec<_> = actor
        .iter()
        .zip(library)
        .map(|(&actor, &library)| {
            weight * actor / actor_norm.max(1e-9)
                + (1.0 - weight) * library / library_norm.max(1e-9)
        })
        .collect();
    let mixed_norm = vector_norm(&mixed);
    for value in &mut mixed {
        *value = *value / mixed_norm.max(1e-9) * actor_norm;
    }
    mixed
}

pub fn compute_adapter_scale(library_scale: f32, weight: f32) -> f32 {
    ((library_scale * (1.0 - weight)).max(0.0) * 1_000.0).round() / 1_000.0
}

pub fn actor_folder(project_folder: impl AsRef<Path>, speaker_id: &str) -> std::path::PathBuf {
    project_folder
        .as_ref()
        .join("voices")
        .join(format!("actor_{speaker_id}"))
}

pub fn reference_quality(samples: &[f32], sample_rate: u32) -> (f64, f32, bool) {
    let seconds = if sample_rate == 0 {
        0.0
    } else {
        samples.len() as f64 / f64::from(sample_rate)
    };
    if sample_rate == 0 {
        return (seconds, 0.0, false);
    }
    let hop = ((0.02 * f64::from(sample_rate)) as usize).max(1);
    let frames = samples.len() / hop;
    if frames < 10 {
        return (seconds, 0.0, false);
    }
    let mut energies: Vec<f32> = samples[..frames * hop]
        .chunks_exact(hop)
        .map(crate::audio::rms)
        .collect();
    energies.sort_by(f32::total_cmp);
    let low = energies[((frames - 1) as f64 * 0.1).round() as usize].max(1e-6);
    let high = energies[((frames - 1) as f64 * 0.9).round() as usize];
    let snr = 20.0 * ((high + 1e-12) / low).log10();
    (
        seconds,
        snr,
        seconds >= MIN_ACTOR_REFERENCE_SEC && snr >= MIN_ACTOR_REFERENCE_SNR_DB,
    )
}

fn vector_norm(vector: &[f32]) -> f32 {
    vector
        .iter()
        .map(|value| f64::from(*value) * f64::from(*value))
        .sum::<f64>()
        .sqrt() as f32
}

const fn full_adapter_scale() -> f32 {
    1.0
}

const fn invalid_similarity() -> f32 {
    -1.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_rejects_invalid_vectors_and_scores_direction() {
        assert!((cosine_similarity(&[1.0, 0.0], &[2.0, 0.0]) - 1.0).abs() < 1e-6);
        assert!((cosine_similarity(&[1.0, 0.0], &[0.0, 1.0])).abs() < 1e-6);
        assert_eq!(cosine_similarity(&[1.0], &[1.0, 0.0]), -1.0);
        assert_eq!(cosine_similarity(&[0.0], &[0.0]), -1.0);
        assert_eq!(cosine_similarity(&[f32::NAN], &[1.0]), -1.0);
    }

    #[test]
    fn centroid_is_the_mean_and_checks_dimensions() {
        let centroid = compute_centroid(&[vec![1.0, 0.0], vec![0.0, 2.0]])
            .expect("centroid");
        assert_eq!(centroid, vec![0.5, 1.0]);
        assert!(compute_centroid(&[]).is_none());
        assert!(compute_centroid(&[vec![1.0], vec![1.0, 2.0]]).is_none());
    }

    #[test]
    fn candidate_scoring_filters_gender_and_sorts_by_similarity() {
        let mut low = ActorVoiceCandidate::new("low", VoiceGender::Female)
            .with_centroid(vec![0.0, 1.0]);
        low.adapter_scale = 0.8;
        let high = ActorVoiceCandidate::new("high", VoiceGender::Female)
            .with_centroid(vec![1.0, 0.1]);
        let other = ActorVoiceCandidate::new("other", VoiceGender::Male)
            .with_centroid(vec![1.0, 0.0]);
        let scored = score_actor_candidates(
            &[1.0, 0.0],
            &[low, high, other],
            VoiceGender::Female,
        );
        assert_eq!(scored.len(), 2);
        assert_eq!(scored[0].id, "high");
        assert!(scored[0].score > scored[1].score);
    }

    #[test]
    fn candidate_gender_filter_falls_back_when_no_match_exists() {
        let candidate = ActorVoiceCandidate::new("only", VoiceGender::Male)
            .with_centroid(vec![1.0]);
        let scored = score_actor_candidates(&[1.0], &[candidate], VoiceGender::Female);
        assert_eq!(scored.len(), 1);
        assert_eq!(scored[0].id, "only");
    }

    #[test]
    fn blending_preserves_actor_norm_and_clamps_weight() {
        let blended = blend_embeddings(&[3.0, 0.0], Some(&[0.0, 4.0]), 0.5);
        assert!((vector_norm(&blended) - 3.0).abs() < 1e-5);
        assert!(blended[0] > 0.0 && blended[1] > 0.0);
        assert_eq!(blend_embeddings(&[1.0], Some(&[1.0, 2.0]), 0.5), vec![1.0]);
        assert_eq!(blend_embeddings(&[1.0], None, 0.5), vec![1.0]);
        let actor_only = blend_embeddings(&[2.0, 0.0], Some(&[0.0, 1.0]), 2.0);
        assert!((actor_only[0] - 2.0).abs() < 1e-6);
    }

    #[test]
    fn adapter_scale_and_fallback_match_blend_policy() {
        assert_eq!(compute_adapter_scale(0.8, 0.25), 0.6);
        assert_eq!(compute_adapter_scale(1.0, 1.5), 0.0);
        let blend = ActorVoiceBlend::new(
            &[1.0, 0.0],
            Some(&[0.0, 1.0]),
            0.5,
            0.8,
            false,
        );
        assert!(blend.used_fallback);
        assert_eq!(blend.weight, 0.0);
        assert_eq!(blend.adapter_scale, 0.8);
    }

    #[test]
    fn actor_record_json_and_disk_round_trip() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let mut record = ActorVoiceRecord::new("speaker-1", "library-1");
        record.actor_embedding = Some(vec![1.0, 2.0]);
        record.reference_text = "A reference".into();
        record.save(directory.path()).expect("save record");
        assert_eq!(ActorVoiceRecord::load(directory.path()).expect("load"), record);
        assert!(ActorVoiceRecord::from_json(&record.to_json().expect("JSON")).is_ok());
        assert!(ActorVoiceRecord::from_json("{\"schema\":2}").is_err());
    }

    #[test]
    fn reference_quality_requires_duration_and_dynamic_range() {
        let samples = [vec![0.0001_f32; 100], vec![1.0_f32; 100]].concat().repeat(50);
        let (_, snr, usable) = reference_quality(&samples, 1_000);
        assert!(snr > MIN_ACTOR_REFERENCE_SNR_DB);
        assert!(usable);
        assert!(!reference_quality(&[0.0; 100], 1_000).2);
    }
}
