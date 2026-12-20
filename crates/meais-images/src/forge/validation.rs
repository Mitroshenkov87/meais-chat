use serde::{Deserialize, Serialize};

use super::{DatasetManifest, LoraTrainingConfig, LoraTrainingMode, QualityGateConfig};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ValidationStatus {
    Pending,
    Pass,
    Warn,
    Fail,
}

impl ValidationStatus {
    pub fn label(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Pass => "pass",
            Self::Warn => "warn",
            Self::Fail => "fail",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidationRow {
    pub label: String,
    pub status: ValidationStatus,
    pub reason: Option<String>,
    pub fix_hint: Option<String>,
}

impl ValidationRow {
    pub fn new(label: impl Into<String>, status: ValidationStatus) -> Self {
        Self {
            label: label.into(),
            status,
            reason: None,
            fix_hint: None,
        }
    }

    pub fn reason(mut self, reason: impl Into<String>) -> Self {
        self.reason = Some(reason.into());
        self
    }

    pub fn fix_hint(mut self, hint: impl Into<String>) -> Self {
        self.fix_hint = Some(hint.into());
        self
    }
}

pub fn forge_validation_rows(
    config: &LoraTrainingConfig,
    likeness: &QualityGateConfig,
    dataset: Option<&DatasetManifest>,
    attempted: bool,
) -> Vec<ValidationRow> {
    let mut rows = vec![
        validation_result_row("Training configuration", attempted, config.validate()),
        validation_result_row("Likeness quality gates", attempted, likeness.validate()),
    ];
    if let Some(dataset) = dataset {
        let issues = dataset.entries_with_issues().count();
        let restricted = is_restricted(config);
        let image_count = dataset.training_images().count();
        if restricted && image_count < 20 {
            rows.push(
                ValidationRow::new("Dataset scan", ValidationStatus::Fail)
                    .reason(format!(
                        "Restricted datasets need at least 20 images; found {image_count}"
                    ))
                    .fix_hint("Add at least 20 suitable images to the dataset."),
            );
        } else if issues == 0 {
            rows.push(
                ValidationRow::new("Dataset scan", ValidationStatus::Pass)
                    .reason(format!("{} images scanned", dataset.entries.len())),
            );
        } else {
            rows.push(
                ValidationRow::new("Dataset scan", ValidationStatus::Warn)
                    .reason(format!("{issues} entries have technical issues"))
                    .fix_hint("Review the listed image issues before training."),
            );
        }
    } else {
        let failed = attempted && config.mode == LoraTrainingMode::MakeUncensored;
        rows.push(
            ValidationRow::new(
                "Dataset scan",
                if failed {
                    ValidationStatus::Fail
                } else {
                    ValidationStatus::Pending
                },
            )
            .reason("No scanned dataset is available")
            .fix_hint("Choose a dataset directory and run Scan + caption plan."),
        );
    }
    let restricted = is_restricted(config);
    let adult_age = matches!(config.model_age, Some(age) if age >= 18);
    let policy = if !attempted {
        ValidationRow::new("Restricted-content policy", ValidationStatus::Pending)
            .reason("Run Validate to evaluate the declared model age")
    } else if restricted && !adult_age {
        ValidationRow::new("Restricted-content policy", ValidationStatus::Fail)
            .reason("NSFW LoRA requires Model age 18 or more")
            .fix_hint("Set Model age to 18 or more.")
    } else if restricted {
        ValidationRow::new("Restricted-content policy", ValidationStatus::Pending)
            .reason("Declared age passed; photo age thresholds and the 15% tolerance run during training preflight")
    } else {
        ValidationRow::new("Restricted-content policy", ValidationStatus::Pass)
            .reason("General policy gate is ready")
    };
    rows.push(policy);
    rows
}

fn is_restricted(config: &LoraTrainingConfig) -> bool {
    config.mode == LoraTrainingMode::MakeUncensored || config.adult_context.is_sexual()
}

fn validation_result_row<E: std::fmt::Display>(
    label: &str,
    attempted: bool,
    result: Result<(), E>,
) -> ValidationRow {
    if !attempted {
        return ValidationRow::new(label, ValidationStatus::Pending)
            .reason("Run Validate to evaluate this check");
    }
    match result {
        Ok(()) => ValidationRow::new(label, ValidationStatus::Pass),
        Err(error) => {
            let reason = error.to_string();
            let hint = validation_fix_hint(&reason);
            let row = ValidationRow::new(label, ValidationStatus::Fail).reason(&reason);
            if hint.is_empty() {
                row
            } else {
                row.fix_hint(hint)
            }
        }
    }
}

fn validation_fix_hint(reason: &str) -> String {
    let reason = reason.to_ascii_lowercase();
    if reason.contains("model age") || reason.contains("nsfw") {
        "Set Model age to 18 or more.".into()
    } else if reason.contains("dataset") {
        "Choose and scan a valid dataset; restricted datasets need at least 20 images.".into()
    } else if reason.contains("output") {
        "Choose an output directory different from the source LoRA.".into()
    } else if reason.contains("source") || reason.contains("rank") {
        "Read the source LoRA and match its base model and rank.".into()
    } else if reason.contains("face or full-figure") {
        "Enable face training, full-figure training, or both.".into()
    } else if reason.contains("threshold") {
        "Set quality thresholds between zero and one.".into()
    } else {
        "Review the highlighted training fields.".into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restricted_policy_requires_an_adult_model_age() {
        let mut config = LoraTrainingConfig::new("dataset", "output");
        config.mode = LoraTrainingMode::MakeUncensored;
        config.model_age = Some(17);
        let rows = forge_validation_rows(&config, &QualityGateConfig::default(), None, true);
        let policy = rows.last().expect("policy row");
        assert_eq!(policy.status, ValidationStatus::Fail);
        assert_eq!(
            policy.reason.as_deref(),
            Some("NSFW LoRA requires Model age 18 or more")
        );
    }
}
