use std::{path::PathBuf, time::Duration};

use serde::{Deserialize, Serialize};

pub const DEFAULT_MODEL_ID: &str = "t-lite-it-2.1";

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MoeOffloadMode {
    #[default]
    NCpuMoe,
    TensorOverride,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SidecarConfig {
    pub binary_path: PathBuf,
    pub host: String,
    pub port: u16,
    pub ctx_size: u32,
    pub gpu_layers: i32,
    pub threads: u32,
    pub batch_size: u32,
    pub flash_attn: bool,
    pub vram_estimate_mb: u64,
    pub startup_timeout: Duration,
    pub auto_vram_plan: bool,
    pub vram_budget_percent: Option<u32>,
    pub vram_total_mb: Option<u64>,
    pub vram_free_mb: Option<u64>,
    pub ctx_size_override: Option<u32>,
    pub gpu_layers_override: Option<i32>,
    pub batch_size_override: Option<u32>,
    pub ubatch_size_override: Option<u32>,
    pub cache_type_override: Option<String>,
    #[serde(alias = "n_cpu_moe")]
    pub cpu_moe_override: Option<u32>,
    pub tensor_override: Option<String>,
    pub moe_offload_mode: MoeOffloadMode,
    pub mmap: Option<bool>,
    pub draft_model_path: Option<PathBuf>,
    pub draft_max: Option<u32>,
    pub fit: bool,
}

impl Default for SidecarConfig {
    fn default() -> Self {
        Self {
            binary_path: PathBuf::from("llama-server"),
            host: "127.0.0.1".into(),
            port: 8080,
            ctx_size: 16_384,
            gpu_layers: 99,
            threads: 8,
            batch_size: 512,
            flash_attn: true,
            vram_estimate_mb: 9_216,
            startup_timeout: Duration::from_secs(60),
            auto_vram_plan: true,
            vram_budget_percent: None,
            vram_total_mb: None,
            vram_free_mb: None,
            ctx_size_override: None,
            gpu_layers_override: None,
            batch_size_override: None,
            ubatch_size_override: None,
            cache_type_override: None,
            cpu_moe_override: None,
            tensor_override: None,
            moe_offload_mode: MoeOffloadMode::default(),
            mmap: None,
            draft_model_path: None,
            draft_max: None,
            fit: false,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SamplingPreset {
    #[default]
    Balanced,
    Creative,
    Precise,
    Translation,
    Drafting,
    Custom,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub max_tokens: u32,
    pub stop_tokens: Vec<String>,
    pub seed: Option<u64>,
}

impl SamplingParams {
    pub fn for_preset(preset: SamplingPreset) -> Self {
        match preset {
            SamplingPreset::Creative => Self {
                temperature: 0.95,
                top_p: 0.95,
                top_k: 80,
                min_p: 0.05,
                repeat_penalty: 1.05,
                max_tokens: 1_536,
                stop_tokens: Vec::new(),
                seed: None,
            },
            SamplingPreset::Precise => Self {
                temperature: 0.2,
                top_p: 0.85,
                top_k: 20,
                min_p: 0.05,
                repeat_penalty: 1.1,
                max_tokens: 1_024,
                stop_tokens: Vec::new(),
                seed: None,
            },
            SamplingPreset::Translation => Self {
                temperature: 0.1,
                top_p: 0.9,
                top_k: 20,
                min_p: 0.0,
                repeat_penalty: 1.05,
                max_tokens: 2_048,
                stop_tokens: Vec::new(),
                seed: None,
            },
            SamplingPreset::Drafting => Self {
                temperature: 0.65,
                top_p: 0.9,
                top_k: 40,
                min_p: 0.05,
                repeat_penalty: 1.08,
                max_tokens: 2_048,
                stop_tokens: Vec::new(),
                seed: None,
            },
            SamplingPreset::Balanced | SamplingPreset::Custom => Self::default(),
        }
    }
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 40,
            min_p: 0.05,
            repeat_penalty: 1.1,
            max_tokens: 1_024,
            stop_tokens: Vec::new(),
            seed: None,
        }
    }
}
