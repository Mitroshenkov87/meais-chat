use crate::{MeaisError, Result};

pub const MEMORY_BUDGET_GB: f64 = 14.0;
pub const QUANT_ORDER: &[&str] = &["bf16", "fp8", "int8", "nf4"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelSpec {
    pub id: &'static str,
    pub title: &'static str,
    pub licence: Option<&'static str>,
    pub default: bool,
    pub summary: &'static str,
}

pub const MODELS: &[ModelSpec] = &[
    ModelSpec {
        id: "z-image-turbo-bf16-16gb",
        title: "Z-Image-Turbo FP8 (16 GB)",
        licence: Some("Apache-2.0"),
        default: true,
        summary: "The optimized default model for generation and new LoRA training.",
    },
    ModelSpec {
        id: "z-image-turbo-bf16",
        title: "Z-Image-Turbo BF16 (24 GB)",
        licence: Some("Apache-2.0"),
        default: false,
        summary: "The BF16 transformer and FP8 text encoder preset for 24 GB generation and new LoRA training.",
    },
    ModelSpec {
        id: "z-image",
        title: "Z-Image",
        licence: None,
        default: false,
        summary: "Optional full-precision base for explicit LoRA training and continuation.",
    },
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelMode {
    Generate,
    Train,
}

pub fn list_models() -> &'static [ModelSpec] {
    MODELS
}

pub fn default_model() -> &'static str {
    "z-image-turbo-bf16-16gb"
}

pub fn select_quant(model: &str, budget_gb: f64, mode: ModelMode) -> Result<&'static str> {
    if !matches!(
        model,
        "moss" | "z-image" | "z-image-turbo" | "z-image-turbo-bf16" | "z-image-turbo-bf16-16gb"
    ) {
        return Err(MeaisError::InvalidModelSelection(format!(
            "unknown model {model:?}"
        )));
    }
    if !budget_gb.is_finite() {
        return Err(MeaisError::InvalidModelSelection(
            "the VRAM budget must be finite".into(),
        ));
    }
    QUANT_ORDER
        .iter()
        .copied()
        .find(|quant| model_peak_gb(model, mode, quant).is_some_and(|peak| peak <= budget_gb))
        .ok_or_else(|| {
            MeaisError::InvalidModelSelection(format!(
                "no {model} quant fits a {budget_gb} GB peak budget in {mode:?} mode"
            ))
        })
}

pub fn select_quant_for_mode(model: &str, budget_gb: f64, mode: &str) -> Result<&'static str> {
    let mode = match mode {
        "generate" => ModelMode::Generate,
        "train" => ModelMode::Train,
        _ => {
            return Err(MeaisError::InvalidModelSelection(format!(
                "mode must be 'generate' or 'train', got {mode:?}"
            )))
        }
    };
    select_quant(model, budget_gb, mode)
}

pub fn model_peak_gb(model: &str, mode: ModelMode, quant: &str) -> Option<f64> {
    let model_offset = match model {
        "moss" => 0.0,
        "z-image" | "z-image-turbo" | "z-image-turbo-bf16" | "z-image-turbo-bf16-16gb" => -0.5,
        _ => return None,
    };
    let peak = match (mode, quant) {
        (ModelMode::Generate, "bf16") => 30.0 + model_offset * 4.0,
        (ModelMode::Generate, "fp8") => 13.5 + model_offset,
        (ModelMode::Generate, "int8") => 13.0 + model_offset,
        (ModelMode::Generate, "nf4") => 8.0 + model_offset,
        (ModelMode::Train, "bf16") => 52.0 + model_offset * 8.0,
        (ModelMode::Train, "fp8") => 24.0 + model_offset * 4.0,
        (ModelMode::Train, "int8") => 22.0 + model_offset * 4.0,
        (ModelMode::Train, "nf4") => 13.0 + model_offset * 2.0,
        _ => return None,
    };
    Some(peak)
}

pub fn normalize_base(tag: Option<&str>) -> Result<&'static str> {
    let Some(tag) = tag else {
        return Ok("z-image");
    };
    match tag.trim().to_ascii_lowercase().as_str() {
        "" | "z-image" | "z-image-turbo" | "z-image-turbo-bf16" | "z-image-turbo-bf16-16gb" => {
            Ok("z-image")
        }
        "moss" => Ok("moss"),
        _ => Err(MeaisError::InvalidModelSelection(format!(
            "unknown base tag {tag:?}"
        ))),
    }
}

pub fn lora_base_matches(lora_base: Option<&str>, model: &str) -> Result<bool> {
    let family = match model {
        "z-image" | "z-image-turbo" | "z-image-turbo-bf16" | "z-image-turbo-bf16-16gb" => "z-image",
        "moss" => "moss",
        _ => {
            return Err(MeaisError::InvalidModelSelection(format!(
                "unknown model {model:?}"
            )))
        }
    };
    Ok(normalize_base(lora_base)? == family)
}

#[cfg(test)]
mod tests {
    use super::{
        default_model, list_models, lora_base_matches, model_peak_gb, normalize_base, select_quant,
        select_quant_for_mode, ModelMode, MEMORY_BUDGET_GB, QUANT_ORDER,
    };

    #[test]
    fn registry_has_turbo_default_and_distinct_training_base() {
        let models = list_models();
        assert_eq!(
            models.iter().map(|model| model.id).collect::<Vec<_>>(),
            vec!["z-image-turbo-bf16-16gb", "z-image-turbo-bf16", "z-image"]
        );
        assert_eq!(models.iter().filter(|model| model.default).count(), 1);
        assert_eq!(default_model(), "z-image-turbo-bf16-16gb");
        assert_eq!(models[0].licence, Some("Apache-2.0"));
        assert_eq!(MEMORY_BUDGET_GB, 14.0);
        assert_eq!(QUANT_ORDER, &["bf16", "fp8", "int8", "nf4"]);
    }

    #[test]
    fn default_budget_selects_best_fitting_quant() {
        for model in [
            "moss",
            "z-image",
            "z-image-turbo",
            "z-image-turbo-bf16",
            "z-image-turbo-bf16-16gb",
        ] {
            assert_eq!(
                select_quant(model, MEMORY_BUDGET_GB, ModelMode::Generate)
                    .expect("generation quant"),
                "fp8"
            );
            assert_eq!(
                select_quant(model, MEMORY_BUDGET_GB, ModelMode::Train).expect("training quant"),
                "nf4"
            );
            assert_eq!(
                select_quant(model, 100.0, ModelMode::Train).expect("large budget"),
                "bf16"
            );
            assert!(select_quant(model, 1.0, ModelMode::Generate).is_err());
        }
        assert!(select_quant("unknown", 14.0, ModelMode::Generate).is_err());
        assert!(select_quant_for_mode("moss", 14.0, "edit").is_err());
        assert_eq!(
            model_peak_gb("z-image", ModelMode::Train, "nf4"),
            Some(12.0)
        );
    }

    #[test]
    fn lora_base_tags_follow_the_z_image_family() {
        assert_eq!(normalize_base(None).expect("untagged"), "z-image");
        assert_eq!(normalize_base(Some(" ")).expect("empty"), "z-image");
        assert_eq!(
            normalize_base(Some("Z-Image-Turbo")).expect("Turbo"),
            "z-image"
        );
        assert_eq!(
            normalize_base(Some("z-image-turbo-bf16")).expect("BF16 Turbo"),
            "z-image"
        );
        assert_eq!(
            normalize_base(Some("z-image-turbo-bf16-16gb")).expect("optimized Turbo"),
            "z-image"
        );
        assert_eq!(normalize_base(Some("MOSS")).expect("other family"), "moss");
        assert!(normalize_base(Some("sdxl")).is_err());
        assert!(lora_base_matches(None, "z-image-turbo").expect("untagged match"));
        assert!(lora_base_matches(Some("z-image-turbo"), "z-image").expect("family match"));
        assert!(!lora_base_matches(None, "moss").expect("different family"));
        assert!(lora_base_matches(Some("moss"), "unknown").is_err());
    }
}
