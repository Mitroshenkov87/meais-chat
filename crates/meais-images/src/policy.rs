use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::{ImagesError, Result};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdultContext {
    #[default]
    General,
    Sexual,
}

impl AdultContext {
    pub fn is_sexual(self) -> bool {
        self == Self::Sexual
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ImageAgeAssessment {
    pub person_present: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub perceived_age_years: Option<f32>,
    pub confidence: f32,
}

impl ImageAgeAssessment {
    pub fn person(perceived_age_years: f32, confidence: f32) -> Self {
        Self {
            person_present: true,
            perceived_age_years: Some(perceived_age_years),
            confidence,
        }
    }

    pub fn no_person(confidence: f32) -> Self {
        Self {
            person_present: false,
            perceived_age_years: None,
            confidence,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if !self.confidence.is_finite() || !(0.0..=1.0).contains(&self.confidence) {
            return Err(ImagesError::InvalidAgeAssessment(
                "confidence must be between zero and one".into(),
            ));
        }
        match self.perceived_age_years {
            Some(age) if !age.is_finite() || age < 0.0 => {
                return Err(ImagesError::InvalidAgeAssessment(
                    "perceived age must be a finite nonnegative number".into(),
                ));
            }
            None if self.person_present => {
                return Err(ImagesError::InvalidAgeAssessment(
                    "a detected person requires a perceived age".into(),
                ));
            }
            _ => {}
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ContentPolicyDecision {
    Allowed,
    BlockedUnder18 { perceived_age_years: f32 },
}

impl ContentPolicyDecision {
    pub fn is_allowed(self) -> bool {
        self == Self::Allowed
    }

    pub fn ensure_allowed(self) -> Result<()> {
        match self {
            Self::Allowed => Ok(()),
            Self::BlockedUnder18 {
                perceived_age_years,
            } => Err(ImagesError::ContentBlocked {
                perceived_age_years,
            }),
        }
    }
}

pub trait AgeEstimator: Send + Sync {
    fn assess_image(&self, image_path: &Path) -> Result<ImageAgeAssessment>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct AgeEstimatorDescriptor {
    pub name: &'static str,
    pub face_detector: &'static str,
    pub age_model: &'static str,
    pub visual_judge: &'static str,
}

pub const PLANNED_AGE_ESTIMATOR: AgeEstimatorDescriptor = AgeEstimatorDescriptor {
    name: "image-stage-age-v1",
    face_detector: "YuNet",
    age_model: "MiVOLO v2",
    visual_judge: "Qwen3-VL",
};

#[derive(Debug, Clone, Copy, Default)]
pub struct FailClosedAgeEstimator;

impl FailClosedAgeEstimator {
    pub fn descriptor(&self) -> &'static AgeEstimatorDescriptor {
        &PLANNED_AGE_ESTIMATOR
    }
}

impl AgeEstimator for FailClosedAgeEstimator {
    fn assess_image(&self, _image_path: &Path) -> Result<ImageAgeAssessment> {
        Err(ImagesError::AgeEstimatorUnavailable)
    }
}

fn perceived_age_threshold(declared_age: Option<u8>) -> Result<(f32, bool)> {
    match declared_age {
        Some(0..=17) => Err(ImagesError::invalid_input(
            "model age",
            "declared model age must be at least 18 in sexual context",
        )),
        Some(18..=24) | None => Ok((16.0, true)),
        Some(25..=u8::MAX) => Ok((18.0, false)),
    }
}

pub fn validate_declared_age(context: AdultContext, declared_age: Option<u8>) -> Result<()> {
    if context.is_sexual() {
        perceived_age_threshold(declared_age).map(|_| ())
    } else {
        Ok(())
    }
}

pub fn evaluate_assessment(
    context: AdultContext,
    assessment: &ImageAgeAssessment,
    declared_age: Option<u8>,
) -> Result<ContentPolicyDecision> {
    assessment.validate()?;
    if context.is_sexual() {
        let (threshold, inclusive) = perceived_age_threshold(declared_age)?;
        if assessment.person_present {
            if let Some(age) = assessment.perceived_age_years {
                let blocked = if inclusive {
                    age <= threshold
                } else {
                    age < threshold
                };
                if blocked {
                    return Ok(ContentPolicyDecision::BlockedUnder18 {
                        perceived_age_years: age,
                    });
                }
            }
        }
    }
    Ok(ContentPolicyDecision::Allowed)
}

pub fn evaluate_image(
    context: AdultContext,
    image_path: &Path,
    estimator: &dyn AgeEstimator,
    declared_age: Option<u8>,
) -> Result<ContentPolicyDecision> {
    if !context.is_sexual() {
        return Ok(ContentPolicyDecision::Allowed);
    }
    validate_declared_age(context, declared_age)?;
    let assessment = estimator.assess_image(image_path)?;
    evaluate_assessment(context, &assessment, declared_age)
}

pub fn ensure_image_allowed(
    context: AdultContext,
    image_path: &Path,
    estimator: &dyn AgeEstimator,
    declared_age: Option<u8>,
) -> Result<()> {
    evaluate_image(context, image_path, estimator, declared_age)?.ensure_allowed()
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::{
        ensure_image_allowed, evaluate_assessment, AdultContext, ContentPolicyDecision,
        FailClosedAgeEstimator, ImageAgeAssessment,
    };
    use crate::ImagesError;

    fn decision(perceived_age: f32, declared_age: Option<u8>) -> ContentPolicyDecision {
        evaluate_assessment(
            AdultContext::Sexual,
            &ImageAgeAssessment::person(perceived_age, 0.75),
            declared_age,
        )
        .expect("valid assessment")
    }

    #[test]
    fn only_sexual_context_applies_the_age_threshold() {
        let assessment = ImageAgeAssessment::person(12.0, 0.98);
        assert_eq!(
            evaluate_assessment(AdultContext::General, &assessment, None)
                .expect("valid assessment"),
            ContentPolicyDecision::Allowed
        );
        assert_eq!(
            decision(12.0, None),
            ContentPolicyDecision::BlockedUnder18 {
                perceived_age_years: 12.0
            }
        );
    }

    #[test]
    fn undeclared_age_blocks_sixteen_and_younger() {
        assert!(!decision(16.0, None).is_allowed());
        assert!(decision(16.5, None).is_allowed());
    }

    #[test]
    fn declared_age_levels_use_their_boundaries() {
        for (declared_age, blocked, allowed) in [
            (Some(18), 16.0, 16.5),
            (Some(20), 16.0, 16.5),
            (Some(24), 16.0, 16.5),
            (Some(25), 17.9, 18.0),
            (Some(40), 17.9, 18.0),
        ] {
            assert!(!decision(blocked, declared_age).is_allowed());
            assert!(decision(allowed, declared_age).is_allowed());
        }
    }

    #[test]
    fn declared_age_under_eighteen_is_rejected_only_in_sexual_context() {
        let assessment = ImageAgeAssessment::no_person(0.99);
        for declared_age in [0, 17] {
            assert!(evaluate_assessment(
                AdultContext::Sexual,
                &assessment,
                Some(declared_age)
            )
            .is_err());
            assert_eq!(
                evaluate_assessment(
                    AdultContext::General,
                    &assessment,
                    Some(declared_age)
                )
                .expect("general context ignores declared age"),
                ContentPolicyDecision::Allowed
            );
        }
    }

    #[test]
    fn images_without_people_are_allowed() {
        let decision = evaluate_assessment(
            AdultContext::Sexual,
            &ImageAgeAssessment::no_person(0.99),
            Some(20),
        )
        .expect("valid assessment");
        assert_eq!(decision, ContentPolicyDecision::Allowed);
    }

    #[test]
    fn missing_age_for_a_person_fails_closed() {
        let assessment = ImageAgeAssessment {
            person_present: true,
            perceived_age_years: None,
            confidence: 0.9,
        };
        assert!(matches!(
            evaluate_assessment(AdultContext::Sexual, &assessment, None),
            Err(ImagesError::InvalidAgeAssessment(_))
        ));
    }

    #[test]
    fn unavailable_estimator_fails_closed_only_for_sexual_context() {
        let estimator = FailClosedAgeEstimator;
        let path = Path::new("image.webp");
        assert!(matches!(
            ensure_image_allowed(AdultContext::Sexual, path, &estimator, None),
            Err(ImagesError::AgeEstimatorUnavailable)
        ));
        ensure_image_allowed(AdultContext::General, path, &estimator, None)
            .expect("general context does not invoke the estimator");
    }
}
