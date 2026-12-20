use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::{ImagesError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvaluationVariant {
    Portrait,
    FullFigure,
    NudePortrait,
    NudeFullFigure,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PersonLikenessPreset {
    pub id: Uuid,
    pub name: String,
    pub reference_images: Vec<PathBuf>,
    pub evaluation_variants: Vec<EvaluationVariant>,
}

impl PersonLikenessPreset {
    pub fn new(name: impl Into<String>, reference_images: Vec<PathBuf>) -> Self {
        Self {
            id: Uuid::new_v4(),
            name: name.into(),
            reference_images,
            evaluation_variants: vec![
                EvaluationVariant::Portrait,
                EvaluationVariant::FullFigure,
                EvaluationVariant::NudePortrait,
                EvaluationVariant::NudeFullFigure,
            ],
        }
    }

    pub fn supports_variant(&self, variant: EvaluationVariant) -> bool {
        self.evaluation_variants.contains(&variant)
    }

    pub fn validate(&self) -> Result<()> {
        if self.name.trim().is_empty() || self.reference_images.is_empty() {
            return Err(ImagesError::invalid_input(
                "person likeness preset",
                "a name and at least one reference image are required",
            ));
        }
        if self
            .reference_images
            .iter()
            .any(|path| path.as_os_str().is_empty())
            || self.evaluation_variants.is_empty()
        {
            return Err(ImagesError::invalid_input(
                "person likeness preset",
                "reference paths and evaluation variants must be populated",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct QualityGateConfig {
    pub sface_similarity_threshold: f32,
    pub full_figure_score_threshold: f32,
    pub auto_pick_best_checkpoint: bool,
    pub reject_failed: bool,
}

impl Default for QualityGateConfig {
    fn default() -> Self {
        Self {
            sface_similarity_threshold: 0.55,
            full_figure_score_threshold: 0.70,
            auto_pick_best_checkpoint: true,
            reject_failed: true,
        }
    }
}

impl QualityGateConfig {
    pub fn validate(&self) -> Result<()> {
        for (name, value) in [
            ("SFace similarity", self.sface_similarity_threshold),
            ("full-figure score", self.full_figure_score_threshold),
        ] {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(ImagesError::QualityGate(format!(
                    "{name} threshold must be between zero and one"
                )));
            }
        }
        if !self.reject_failed {
            return Err(ImagesError::QualityGate(
                "reject_failed must remain enabled".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LikenessSample {
    pub preview_path: PathBuf,
    pub variant: EvaluationVariant,
    pub sface_similarity: f32,
    pub full_figure_score: f32,
}

impl LikenessSample {
    pub fn validate(&self) -> Result<()> {
        if self.preview_path.as_os_str().is_empty() {
            return Err(ImagesError::QualityGate(
                "sample preview path must be populated".into(),
            ));
        }
        for (name, value) in [
            ("SFace similarity", self.sface_similarity),
            ("full-figure score", self.full_figure_score),
        ] {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(ImagesError::QualityGate(format!(
                    "{name} must be between zero and one"
                )));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckpointEvaluation {
    pub checkpoint_path: PathBuf,
    pub samples: Vec<LikenessSample>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QualityFailure {
    NoSamples,
    SFaceBelowThreshold,
    FullFigureBelowThreshold,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckpointQualityReport {
    pub checkpoint_path: PathBuf,
    pub sample_count: usize,
    pub mean_sface_similarity: f32,
    pub mean_full_figure_score: f32,
    pub quality_score: f32,
    pub passed: bool,
    pub failures: Vec<QualityFailure>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QualityGateReport {
    pub checkpoints: Vec<CheckpointQualityReport>,
    pub selected_checkpoint: Option<PathBuf>,
    pub rejected_checkpoints: Vec<PathBuf>,
}

impl QualityGateReport {
    pub fn retained_checkpoints(&self) -> impl Iterator<Item = &Path> {
        self.checkpoints
            .iter()
            .filter(|checkpoint| checkpoint.passed)
            .map(|checkpoint| checkpoint.checkpoint_path.as_path())
    }

    pub fn exportable_checkpoint(&self) -> Option<&Path> {
        let selected = self.selected_checkpoint.as_deref()?;
        self.checkpoints
            .iter()
            .find(|checkpoint| {
                checkpoint.passed && checkpoint.checkpoint_path.as_path() == selected
            })
            .map(|checkpoint| checkpoint.checkpoint_path.as_path())
    }
}

pub fn evaluate_checkpoints(
    evaluations: &[CheckpointEvaluation],
    config: &QualityGateConfig,
) -> Result<QualityGateReport> {
    config.validate()?;
    let mut checkpoints = Vec::with_capacity(evaluations.len());
    for evaluation in evaluations {
        if evaluation.checkpoint_path.as_os_str().is_empty() {
            return Err(ImagesError::QualityGate(
                "checkpoint path must be populated".into(),
            ));
        }
        for sample in &evaluation.samples {
            sample.validate()?;
        }
        let count = evaluation.samples.len();
        let mean_sface_similarity = evaluation
            .samples
            .iter()
            .map(|sample| sample.sface_similarity)
            .sum::<f32>()
            / count.max(1) as f32;
        let mean_full_figure_score = evaluation
            .samples
            .iter()
            .map(|sample| sample.full_figure_score)
            .sum::<f32>()
            / count.max(1) as f32;
        let mut failures = Vec::new();
        if count == 0 {
            failures.push(QualityFailure::NoSamples);
        }
        if evaluation
            .samples
            .iter()
            .any(|sample| sample.sface_similarity < config.sface_similarity_threshold)
        {
            failures.push(QualityFailure::SFaceBelowThreshold);
        }
        if evaluation
            .samples
            .iter()
            .any(|sample| sample.full_figure_score < config.full_figure_score_threshold)
        {
            failures.push(QualityFailure::FullFigureBelowThreshold);
        }
        checkpoints.push(CheckpointQualityReport {
            checkpoint_path: evaluation.checkpoint_path.clone(),
            sample_count: count,
            mean_sface_similarity,
            mean_full_figure_score,
            quality_score: (mean_sface_similarity + mean_full_figure_score) / 2.0,
            passed: failures.is_empty(),
            failures,
        });
    }

    let rejected_checkpoints = checkpoints
        .iter()
        .filter(|checkpoint| !checkpoint.passed)
        .map(|checkpoint| checkpoint.checkpoint_path.clone())
        .collect();
    let selected_checkpoint = if config.auto_pick_best_checkpoint {
        checkpoints
            .iter()
            .filter(|checkpoint| checkpoint.passed)
            .min_by(|left, right| {
                right
                    .quality_score
                    .total_cmp(&left.quality_score)
                    .then_with(|| left.checkpoint_path.cmp(&right.checkpoint_path))
            })
            .map(|checkpoint| checkpoint.checkpoint_path.clone())
    } else {
        None
    };
    Ok(QualityGateReport {
        checkpoints,
        selected_checkpoint,
        rejected_checkpoints,
    })
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::{
        evaluate_checkpoints, CheckpointEvaluation, EvaluationVariant, LikenessSample,
        PersonLikenessPreset, QualityGateConfig,
    };

    fn sample(face: f32, figure: f32, variant: EvaluationVariant) -> LikenessSample {
        LikenessSample {
            preview_path: PathBuf::from("preview.webp"),
            variant,
            sface_similarity: face,
            full_figure_score: figure,
        }
    }

    #[test]
    fn default_preset_includes_clothed_and_nude_variants() {
        let preset = PersonLikenessPreset::new("subject", vec![PathBuf::from("face.webp")]);
        preset.validate().expect("valid preset");
        assert!(preset.supports_variant(EvaluationVariant::NudePortrait));
        assert!(preset.supports_variant(EvaluationVariant::NudeFullFigure));
    }

    #[test]
    fn auto_pick_selects_only_the_best_passing_checkpoint() {
        let evaluations = vec![
            CheckpointEvaluation {
                checkpoint_path: PathBuf::from("good.safetensors"),
                samples: vec![
                    sample(0.8, 0.85, EvaluationVariant::Portrait),
                    sample(0.82, 0.83, EvaluationVariant::NudeFullFigure),
                ],
            },
            CheckpointEvaluation {
                checkpoint_path: PathBuf::from("better.safetensors"),
                samples: vec![sample(0.9, 0.9, EvaluationVariant::NudePortrait)],
            },
            CheckpointEvaluation {
                checkpoint_path: PathBuf::from("failed.safetensors"),
                samples: vec![sample(0.95, 0.2, EvaluationVariant::FullFigure)],
            },
        ];
        let report = evaluate_checkpoints(&evaluations, &QualityGateConfig::default())
            .expect("quality report");
        assert_eq!(
            report.selected_checkpoint,
            Some(PathBuf::from("better.safetensors"))
        );
        assert_eq!(report.retained_checkpoints().count(), 2);
        assert_eq!(
            report.rejected_checkpoints,
            vec![PathBuf::from("failed.safetensors")]
        );
    }

    #[test]
    fn failed_checkpoints_are_never_exportable() {
        let evaluations = vec![CheckpointEvaluation {
            checkpoint_path: PathBuf::from("failed.safetensors"),
            samples: vec![sample(0.1, 0.9, EvaluationVariant::Portrait)],
        }];
        let report = evaluate_checkpoints(&evaluations, &QualityGateConfig::default())
            .expect("quality report");
        assert!(report.selected_checkpoint.is_none());
        assert!(report.exportable_checkpoint().is_none());
        assert_eq!(report.retained_checkpoints().count(), 0);
    }

    #[test]
    fn failed_checkpoint_rejection_cannot_be_disabled() {
        let config = QualityGateConfig {
            reject_failed: false,
            ..QualityGateConfig::default()
        };
        assert!(evaluate_checkpoints(&[], &config).is_err());
    }
}
