use meais_core::automode::{generation_preset, lora_preset, HardwareCapacity};
use serde::{Deserialize, Serialize};

use crate::canvas::CanvasJobSpec;
use crate::forge::training::{BaseModelKind, LoraTrainingConfig};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QualityPreset {
    #[default]
    Optimal,
    Low,
    Medium,
    High,
}

impl QualityPreset {
    pub const ALL: [Self; 4] = [Self::Optimal, Self::Low, Self::Medium, Self::High];

    pub fn label(self) -> &'static str {
        match self {
            Self::Optimal => "Optimal for your hardware",
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::High => "High",
        }
    }

    pub fn apply_lora(
        self,
        config: &mut LoraTrainingConfig,
        capacity: HardwareCapacity,
        dataset_size: Option<usize>,
    ) {
        match self {
            Self::Optimal => {
                let preset = lora_preset(
                    capacity.tier(),
                    capacity.memory_budget_gib(),
                    capacity.total_ram_gib,
                    dataset_size,
                    &[],
                );
                if let Ok(base_model) = BaseModelKind::custom(preset.base_model) {
                    config.base_model = base_model;
                }
                config.rank = preset.rank;
                config.grad_accum = preset.grad_accum;
                config.apply_automatic_preset(preset.steps, preset.learning_rate);
            }
            Self::Low => {
                config.rank = 16;
                config.grad_accum = 4;
                config.apply_automatic_preset(800, 0.00008);
            }
            Self::Medium => {
                config.rank = 32;
                config.grad_accum = 2;
                config.apply_automatic_preset(1_200, 0.0001);
            }
            Self::High => {
                config.rank = 64;
                config.grad_accum = 1;
                config.apply_automatic_preset(2_000, 0.0001);
            }
        }
    }

    pub fn apply_canvas(self, job: &mut CanvasJobSpec, capacity: HardwareCapacity) {
        match self {
            Self::Optimal => {
                let preset = generation_preset(
                    capacity.tier(),
                    capacity.memory_budget_gib(),
                    capacity.total_ram_gib,
                    &[],
                );
                job.base_model_id = preset.model_id.to_owned();
                job.sampler.steps = preset.steps;
                job.sampler.guidance_scale = preset.guidance;
                job.parameters.insert(
                    "precision".into(),
                    serde_json::Value::String(preset.precision.to_owned()),
                );
                job.parameters.insert(
                    "cpu_offload".into(),
                    serde_json::Value::Bool(preset.cpu_offload),
                );
            }
            Self::Low => {
                job.sampler.steps = 4;
                job.sampler.guidance_scale = 1.0;
                job.parameters
                    .insert("cpu_offload".into(), serde_json::Value::Bool(true));
            }
            Self::Medium => {
                job.sampler.steps = 8;
                job.sampler.guidance_scale = 1.0;
            }
            Self::High => {
                job.sampler.steps = 16;
                job.sampler.guidance_scale = 1.0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn capacity(vram_gib: f64, ram_gib: f64) -> HardwareCapacity {
        HardwareCapacity {
            total_vram_gib: vram_gib,
            free_vram_gib: vram_gib,
            total_ram_gib: ram_gib,
        }
    }

    #[test]
    fn lora_presets_map_to_distinct_valid_training_knobs() {
        let mut config = LoraTrainingConfig::new("dataset", "output");
        QualityPreset::Low.apply_lora(&mut config, capacity(8.0, 16.0), Some(20));
        assert_eq!(config.rank, 16);
        assert!(config.steps >= 1);
        let low_steps = config.steps;

        QualityPreset::High.apply_lora(&mut config, capacity(24.0, 64.0), Some(20));
        assert_eq!(config.rank, 64);
        assert!(config.steps > low_steps);
        config
            .validate()
            .expect("preset config stays valid when dataset set");
    }

    #[test]
    fn optimal_canvas_preset_uses_hardware_preset() {
        let mut job = CanvasJobSpec::default();
        QualityPreset::Low.apply_canvas(&mut job, capacity(8.0, 16.0));
        assert_eq!(job.sampler.steps, 4);
        QualityPreset::High.apply_canvas(&mut job, capacity(24.0, 64.0));
        assert_eq!(job.sampler.steps, 16);
    }
}
