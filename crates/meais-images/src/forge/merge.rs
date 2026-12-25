use std::path::PathBuf;

use meais_core::worker::WorkerRequest;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::{ImagesError, Result};

pub const MERGE_LORA_OPERATION: &str = "forgecraft.forge.merge_lora";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoraMergeInput {
    pub path: PathBuf,
    pub weight: f64,
}

impl LoraMergeInput {
    pub fn new(path: impl Into<PathBuf>, weight: f64) -> Self {
        Self {
            path: path.into(),
            weight,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LoraMergeContentRating {
    #[default]
    Auto,
    Sfw,
    Nsfw,
}

impl LoraMergeContentRating {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Sfw => "sfw",
            Self::Nsfw => "nsfw",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LoraMergeConfig {
    pub loras: Vec<LoraMergeInput>,
    pub output_path: PathBuf,
    pub rank: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub alpha: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub content_rating: LoraMergeContentRating,
}

impl Default for LoraMergeConfig {
    fn default() -> Self {
        Self {
            loras: Vec::new(),
            output_path: PathBuf::new(),
            rank: 16,
            alpha: None,
            name: None,
            content_rating: LoraMergeContentRating::Auto,
        }
    }
}

impl LoraMergeConfig {
    pub fn new(loras: Vec<LoraMergeInput>, output_path: impl Into<PathBuf>) -> Self {
        Self {
            loras,
            output_path: output_path.into(),
            ..Self::default()
        }
    }

    pub fn validate(&self) -> Result<()> {
        validate_lora_merge_config(self)
    }

    pub fn worker_request(&self) -> Result<WorkerRequest> {
        self.validate()?;
        Ok(WorkerRequest {
            operation: MERGE_LORA_OPERATION.into(),
            model_id: None,
            input: json!({"config": self}),
            parameters: Default::default(),
        })
    }
}

pub fn validate_lora_merge_config(config: &LoraMergeConfig) -> Result<()> {
    if config.loras.len() < 2 {
        return Err(ImagesError::invalid_input(
            "LoRA merge",
            "at least two --lora inputs are required",
        ));
    }
    if config.rank == 0 {
        return Err(ImagesError::invalid_input(
            "LoRA merge",
            "rank must be greater than zero",
        ));
    }
    if config.alpha == Some(0) {
        return Err(ImagesError::invalid_input(
            "LoRA merge",
            "alpha must be greater than zero",
        ));
    }
    for input in &config.loras {
        if !input.weight.is_finite() {
            return Err(ImagesError::invalid_input(
                "LoRA merge",
                format!("weight for {} must be finite", input.path.display()),
            ));
        }
        if !input.path.is_file() {
            return Err(ImagesError::invalid_input(
                "LoRA merge",
                format!(
                    "input LoRA must be an existing file: {}",
                    input.path.display()
                ),
            ));
        }
    }
    if config.output_path.as_os_str().is_empty() {
        return Err(ImagesError::invalid_input(
            "LoRA merge",
            "output path must not be empty",
        ));
    }
    if let Some(parent) = config
        .output_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        if !parent.is_dir() {
            return Err(ImagesError::invalid_input(
                "LoRA merge",
                format!("output directory must already exist: {}", parent.display()),
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixtures() -> (tempfile::TempDir, LoraMergeConfig) {
        let directory = tempfile::tempdir().expect("temporary merge inputs");
        let first = directory.path().join("first.safetensors");
        let second = directory.path().join("second.safetensors");
        std::fs::write(&first, b"first").expect("first input");
        std::fs::write(&second, b"second").expect("second input");
        let config = LoraMergeConfig::new(
            vec![
                LoraMergeInput::new(first, 1.0),
                LoraMergeInput::new(second, 0.5),
            ],
            directory.path().join("merged.safetensors"),
        );
        (directory, config)
    }

    #[test]
    fn worker_request_uses_exact_merge_protocol_and_defaults() {
        let (_directory, config) = fixtures();
        let request = config.worker_request().expect("valid request");
        assert_eq!(request.operation, MERGE_LORA_OPERATION);
        assert!(request.model_id.is_none());
        assert_eq!(request.input["config"]["rank"], 16);
        assert_eq!(request.input["config"]["content_rating"], "auto");
        assert!(request.input["config"].get("alpha").is_none());
        assert!(request.input["config"].get("name").is_none());
        assert_eq!(request.input["config"]["loras"][1]["weight"], 0.5);
    }

    #[test]
    fn validation_rejects_bad_counts_files_ratios_and_output_directories() {
        let (_directory, mut config) = fixtures();
        config.loras.pop();
        assert!(config.validate().is_err());
        let (_directory, mut config) = fixtures();
        config.rank = 0;
        assert!(config.validate().is_err());
        let (_directory, mut config) = fixtures();
        config.alpha = Some(0);
        assert!(config.validate().is_err());
        let (_directory, mut config) = fixtures();
        config.loras[0].weight = f64::NAN;
        assert!(config.validate().is_err());
        let (_directory, mut config) = fixtures();
        config.loras[0].path = "missing.safetensors".into();
        assert!(config.validate().is_err());
        let (directory, mut config) = fixtures();
        config.output_path = directory.path().join("missing/output.safetensors");
        assert!(config.validate().is_err());
    }
}
