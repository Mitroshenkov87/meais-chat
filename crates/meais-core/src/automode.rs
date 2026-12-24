use crate::hardware::HardwareProfile;
use crate::mdl::base_models::{select_quant, ModelMode};
use crate::mdl::suite_index::SuiteModelDescriptor;

// Presets are deliberately centralized: VRAM boundaries use total GiB, systems below
// 8 GiB RAM are capped at the conservative tier, and quantization uses free VRAM.
pub const VRAM_8_GIB_MB: u64 = 8 * 1024;
pub const VRAM_12_GIB_MB: u64 = 12 * 1024;
pub const VRAM_16_GIB_MB: u64 = 16 * 1024;
pub const VRAM_24_MIN_MB: u64 = 23_000;
pub const LOW_RAM_THRESHOLD_MB: u64 = 8 * 1024;
pub const BF16_RAM_MIN_GIB: u64 = 64;
pub const BF16_RAM_MIN_MB: u64 = BF16_RAM_MIN_GIB * 1024;
pub const TURBO_16GB_MODEL: &str = "z-image-turbo-bf16-16gb";
// The 16 GB pack ships FP8 shards despite the legacy `bf16` segment in its id.
pub const TURBO_16GB_PRECISION: &str = "fp8";
pub const TURBO_BF16_MODEL: &str = "z-image-turbo-bf16";
pub const TURBO_BF16_PRECISION: &str = "bf16";
pub const LORA_BASE_MODEL: &str = TURBO_16GB_MODEL;
pub const FULL_PRECISION_TURBO_MODEL: &str = "z-image-turbo";
pub const SMALL_TTS_MODEL: &str = "mirror-qwen3-tts-12hz-0.6b-base";
pub const LARGE_TTS_MODEL: &str = "mirror-qwen3-tts-12hz-1.7b-base";

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HardwareTier {
    CpuOnly,
    Vram8,
    Vram12,
    Vram16,
    Vram24Plus,
}

impl HardwareTier {
    pub fn label(self) -> &'static str {
        match self {
            Self::CpuOnly => "CPU / low memory",
            Self::Vram8 => "Up to 8 GiB VRAM",
            Self::Vram12 => "12 GiB VRAM",
            Self::Vram16 => "16 GiB VRAM",
            Self::Vram24Plus => "24+ GiB VRAM",
        }
    }

    pub fn vram_gib(self) -> f64 {
        match self {
            Self::CpuOnly => 0.0,
            Self::Vram8 => 8.0,
            Self::Vram12 => 12.0,
            Self::Vram16 => 16.0,
            Self::Vram24Plus => 24.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HardwareCapacity {
    pub total_vram_gib: f64,
    pub free_vram_gib: f64,
    pub total_ram_gib: f64,
}

impl HardwareCapacity {
    pub fn from_profile(profile: &HardwareProfile) -> Self {
        let gpu = profile.gpus.iter().max_by_key(|gpu| gpu.total_vram_mb);
        Self {
            total_vram_gib: gpu
                .map(|gpu| gpu.total_vram_mb as f64 / 1024.0)
                .unwrap_or(0.0),
            free_vram_gib: gpu
                .map(|gpu| gpu.free_vram_mb as f64 / 1024.0)
                .unwrap_or(0.0),
            total_ram_gib: profile.ram.total_mb as f64 / 1024.0,
        }
    }

    pub fn tier(self) -> HardwareTier {
        classify_hardware(
            (self.total_vram_gib * 1024.0).round() as u64,
            (self.total_ram_gib * 1024.0).round() as u64,
        )
    }

    pub fn memory_budget_gib(self) -> f64 {
        if self.total_vram_gib > 0.0 {
            self.free_vram_gib
        } else {
            self.total_ram_gib
        }
    }
}

pub fn classify_hardware(total_vram_mb: u64, total_ram_mb: u64) -> HardwareTier {
    if total_vram_mb == 0 {
        return HardwareTier::CpuOnly;
    }
    let vram_tier = if total_vram_mb <= VRAM_8_GIB_MB {
        HardwareTier::Vram8
    } else if total_vram_mb <= VRAM_12_GIB_MB {
        HardwareTier::Vram12
    } else if total_vram_mb < VRAM_24_MIN_MB {
        HardwareTier::Vram16
    } else {
        HardwareTier::Vram24Plus
    };
    if total_ram_mb > 0 && total_ram_mb < LOW_RAM_THRESHOLD_MB {
        vram_tier.min(HardwareTier::Vram8)
    } else {
        vram_tier
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct LoraPreset {
    pub base_model: &'static str,
    pub precision: &'static str,
    pub rank: u32,
    pub steps: u32,
    pub grad_accum: u32,
    pub learning_rate: f64,
    pub reason: String,
}

#[derive(Debug, Clone, Copy)]
struct LoraTierPreset {
    rank: u32,
    default_steps: u32,
    steps_per_image: u32,
    min_steps: u32,
    max_steps: u32,
    grad_accum: u32,
    learning_rate: f64,
}

const CPU_LORA: LoraTierPreset = LoraTierPreset {
    rank: 16,
    default_steps: 600,
    steps_per_image: 30,
    min_steps: 400,
    max_steps: 1_200,
    grad_accum: 8,
    learning_rate: 0.00005,
};
const VRAM_8_LORA: LoraTierPreset = LoraTierPreset {
    rank: 16,
    default_steps: 900,
    steps_per_image: 50,
    min_steps: 600,
    max_steps: 1_800,
    grad_accum: 4,
    learning_rate: 0.00008,
};
const VRAM_12_LORA: LoraTierPreset = LoraTierPreset {
    rank: 32,
    default_steps: 1_200,
    steps_per_image: 70,
    min_steps: 800,
    max_steps: 2_400,
    grad_accum: 2,
    learning_rate: 0.0001,
};
const VRAM_16_LORA: LoraTierPreset = LoraTierPreset {
    rank: 64,
    default_steps: 1_600,
    steps_per_image: 90,
    min_steps: 1_000,
    max_steps: 3_000,
    grad_accum: 2,
    learning_rate: 0.0001,
};
const VRAM_24_LORA: LoraTierPreset = LoraTierPreset {
    rank: 64,
    default_steps: 2_000,
    steps_per_image: 100,
    min_steps: 1_200,
    max_steps: 3_200,
    grad_accum: 1,
    learning_rate: 0.0001,
};

fn use_turbo_bf16(tier: HardwareTier, total_ram_gib: f64) -> bool {
    tier == HardwareTier::Vram24Plus && total_ram_gib * 1024.0 >= BF16_RAM_MIN_MB as f64
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImageMemoryPreset {
    pub model_id: &'static str,
    pub precision: &'static str,
    pub steps: u32,
    pub guidance: f32,
    pub cpu_offload: bool,
}

pub fn image_memory_preset(
    tier: HardwareTier,
    memory_budget_gib: f64,
    total_ram_gib: f64,
    mode: ModelMode,
) -> ImageMemoryPreset {
    let bf16 = use_turbo_bf16(tier, total_ram_gib);
    let model_id = if bf16 {
        TURBO_BF16_MODEL
    } else {
        TURBO_16GB_MODEL
    };
    let precision = if tier == HardwareTier::CpuOnly {
        "nf4"
    } else if bf16 {
        TURBO_BF16_PRECISION
    } else {
        select_quant(model_id, memory_budget_gib, mode).unwrap_or("nf4")
    };
    ImageMemoryPreset {
        model_id,
        precision,
        steps: 8,
        guidance: 1.0,
        cpu_offload: tier < HardwareTier::Vram16,
    }
}

pub fn lora_preset(
    tier: HardwareTier,
    memory_budget_gib: f64,
    total_ram_gib: f64,
    dataset_size: Option<usize>,
    descriptors: &[SuiteModelDescriptor],
) -> LoraPreset {
    let values = match tier {
        HardwareTier::CpuOnly => CPU_LORA,
        HardwareTier::Vram8 => VRAM_8_LORA,
        HardwareTier::Vram12 => VRAM_12_LORA,
        HardwareTier::Vram16 => VRAM_16_LORA,
        HardwareTier::Vram24Plus => VRAM_24_LORA,
    };
    let steps = dataset_size
        .filter(|size| *size > 0)
        .map(|size| {
            (size as u32)
                .saturating_mul(values.steps_per_image)
                .clamp(values.min_steps, values.max_steps)
        })
        .unwrap_or(values.default_steps);
    let shared = image_memory_preset(tier, memory_budget_gib, total_ram_gib, ModelMode::Train);
    let base_model = shared.model_id;
    let precision = shared.precision;
    let descriptor_reason = descriptors
        .iter()
        .find(|descriptor| descriptor.id == base_model)
        .map(|descriptor| format!(
            " Its descriptor asks for {:.1} GiB minimum; {precision} and gradient accumulation reduce the active memory load.",
            descriptor.tier.min_vram_gib
        ))
        .unwrap_or_default();
    LoraPreset {
        base_model,
        precision,
        rank: values.rank,
        steps,
        grad_accum: values.grad_accum,
        learning_rate: values.learning_rate,
        reason: format!(
            "{} gets rank {}, {} steps, and accumulation {} for a stable {} workload.{descriptor_reason}",
            tier.label(), values.rank, steps, values.grad_accum, precision
        ),
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct VoicePreset {
    pub base_model_id: &'static str,
    pub rank: u32,
    pub alpha: u32,
    pub lr: f64,
    pub epochs: u32,
    pub batch_size: u32,
    pub grad_accum: u32,
    pub reason: String,
}

#[derive(Debug, Clone, Copy)]
struct VoiceTierPreset {
    large_model: bool,
    rank: u32,
    alpha: u32,
    lr: f64,
    epochs: u32,
    batch_size: u32,
    grad_accum: u32,
}

const CPU_VOICE: VoiceTierPreset = VoiceTierPreset {
    large_model: false,
    rank: 16,
    alpha: 32,
    lr: 0.000002,
    epochs: 2,
    batch_size: 1,
    grad_accum: 16,
};
const VRAM_8_VOICE: VoiceTierPreset = VoiceTierPreset {
    grad_accum: 8,
    ..CPU_VOICE
};
const VRAM_12_VOICE: VoiceTierPreset = VoiceTierPreset {
    large_model: true,
    rank: 32,
    alpha: 64,
    lr: 0.000003,
    epochs: 2,
    batch_size: 1,
    grad_accum: 8,
};
const VRAM_16_VOICE: VoiceTierPreset = VoiceTierPreset {
    large_model: true,
    rank: 64,
    alpha: 128,
    lr: 0.000005,
    epochs: 3,
    batch_size: 1,
    grad_accum: 4,
};
const VRAM_24_VOICE: VoiceTierPreset = VoiceTierPreset {
    batch_size: 2,
    ..VRAM_16_VOICE
};

pub fn voice_preset(tier: HardwareTier) -> VoicePreset {
    let values = match tier {
        HardwareTier::CpuOnly => CPU_VOICE,
        HardwareTier::Vram8 => VRAM_8_VOICE,
        HardwareTier::Vram12 => VRAM_12_VOICE,
        HardwareTier::Vram16 => VRAM_16_VOICE,
        HardwareTier::Vram24Plus => VRAM_24_VOICE,
    };
    let base_model_id = if values.large_model {
        LARGE_TTS_MODEL
    } else {
        SMALL_TTS_MODEL
    };
    VoicePreset {
        base_model_id,
        rank: values.rank,
        alpha: values.alpha,
        lr: values.lr,
        epochs: values.epochs,
        batch_size: values.batch_size,
        grad_accum: values.grad_accum,
        reason: format!(
            "{} uses the mirrored {} TTS base, rank {}, batch {}, and {} epochs to balance quality and memory.",
            tier.label(),
            if values.large_model { "1.7B" } else { "0.6B" },
            values.rank,
            values.batch_size,
            values.epochs
        ),
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct GenerationPreset {
    pub model_id: String,
    pub precision: &'static str,
    pub steps: u32,
    pub guidance: f32,
    pub cpu_offload: bool,
    pub reason: String,
}

pub fn generation_preset(
    tier: HardwareTier,
    memory_budget_gib: f64,
    total_ram_gib: f64,
    descriptors: &[SuiteModelDescriptor],
) -> GenerationPreset {
    let shared = image_memory_preset(tier, memory_budget_gib, total_ram_gib, ModelMode::Generate);
    let model_id = shared.model_id;
    let precision = shared.precision;
    let steps = shared.steps;
    let guidance = shared.guidance;
    let minimum = descriptors
        .iter()
        .find(|descriptor| descriptor.id == model_id)
        .map(|descriptor| {
            format!(
                "{:.1} GiB minimum in its descriptor",
                descriptor.tier.min_vram_gib
            )
        })
        .unwrap_or_else(|| "a compact quantized configuration".into());
    GenerationPreset {
        model_id: model_id.into(),
        precision,
        steps,
        guidance,
        cpu_offload: shared.cpu_offload,
        reason: format!(
            "{} selects {model_id} with {minimum}. {precision} fits the available memory budget; {steps} steps and guidance {guidance:.1} suit this distilled model.",
            tier.label(),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::{
        classify_hardware, generation_preset, lora_preset, voice_preset, HardwareTier,
        BF16_RAM_MIN_MB, FULL_PRECISION_TURBO_MODEL, LARGE_TTS_MODEL, LOW_RAM_THRESHOLD_MB,
        SMALL_TTS_MODEL, TURBO_16GB_MODEL, TURBO_BF16_MODEL, VRAM_12_GIB_MB, VRAM_16_GIB_MB,
        VRAM_24_MIN_MB, VRAM_8_GIB_MB,
    };
    use crate::mdl::suite_index::{SuiteModelDescriptor, SuiteTier};

    const TIERS: [HardwareTier; 5] = [
        HardwareTier::CpuOnly,
        HardwareTier::Vram8,
        HardwareTier::Vram12,
        HardwareTier::Vram16,
        HardwareTier::Vram24Plus,
    ];

    fn descriptor(id: &str, minimum: f64) -> SuiteModelDescriptor {
        SuiteModelDescriptor {
            schema: "meais-model/1".into(),
            id: id.into(),
            display_name: id.into(),
            task: "text-to-image".into(),
            license: "apache-2.0".into(),
            files: Vec::new(),
            mirrors: Vec::new(),
            magnet: None,
            tier: SuiteTier {
                min_vram_gib: minimum,
                recommended_vram_gib: minimum,
                gpu_min_cc: 8.0,
            },
        }
    }

    fn image_descriptors() -> Vec<SuiteModelDescriptor> {
        vec![
            descriptor(FULL_PRECISION_TURBO_MODEL, 15.5),
            descriptor(TURBO_16GB_MODEL, 15.5),
            descriptor(TURBO_BF16_MODEL, 23.5),
            descriptor("z-image", 15.5),
        ]
    }

    #[test]
    fn hardware_tiers_cover_cpu_vram_boundaries_and_low_ram() {
        assert_eq!(classify_hardware(0, 32 * 1024), HardwareTier::CpuOnly);
        assert_eq!(
            classify_hardware(VRAM_8_GIB_MB, 32 * 1024),
            HardwareTier::Vram8
        );
        assert_eq!(
            classify_hardware(VRAM_8_GIB_MB + 1, 32 * 1024),
            HardwareTier::Vram12
        );
        assert_eq!(
            classify_hardware(VRAM_12_GIB_MB, 32 * 1024),
            HardwareTier::Vram12
        );
        assert_eq!(
            classify_hardware(VRAM_12_GIB_MB + 1, 32 * 1024),
            HardwareTier::Vram16
        );
        assert_eq!(
            classify_hardware(VRAM_16_GIB_MB, 32 * 1024),
            HardwareTier::Vram16
        );
        assert_eq!(
            classify_hardware(VRAM_16_GIB_MB + 1, 32 * 1024),
            HardwareTier::Vram16
        );
        assert_eq!(
            classify_hardware(VRAM_24_MIN_MB - 1, 32 * 1024),
            HardwareTier::Vram16
        );
        assert_eq!(
            classify_hardware(VRAM_24_MIN_MB, 32 * 1024),
            HardwareTier::Vram24Plus
        );
        assert_eq!(
            classify_hardware(24 * 1024, LOW_RAM_THRESHOLD_MB - 1),
            HardwareTier::Vram8
        );
    }

    #[test]
    fn lora_presets_are_valid_and_dataset_aware_for_every_tier() {
        for tier in TIERS {
            let preset = lora_preset(tier, 24.0, 64.0, Some(20), &image_descriptors());
            let expected_base = if tier == HardwareTier::Vram24Plus {
                TURBO_BF16_MODEL
            } else {
                TURBO_16GB_MODEL
            };
            assert_eq!(preset.base_model, expected_base);
            assert_ne!(preset.base_model, "z-image");
            assert!(preset.rank > 0 && preset.steps > 0 && preset.grad_accum > 0);
            assert!(preset.learning_rate > 0.0);
            assert!(["bf16", "fp8", "int8", "nf4"].contains(&preset.precision));
            let larger = lora_preset(tier, 24.0, 64.0, Some(24), &image_descriptors());
            assert!(larger.steps >= preset.steps);
            let unknown = lora_preset(tier, 24.0, 64.0, None, &image_descriptors());
            assert!(unknown.steps > 0);
        }
        assert_eq!(
            lora_preset(HardwareTier::Vram8, 8.0, 64.0, None, &image_descriptors()).precision,
            "nf4"
        );
        let twenty_four = lora_preset(
            HardwareTier::Vram24Plus,
            24.0,
            64.0,
            None,
            &image_descriptors(),
        );
        assert_eq!(twenty_four.base_model, TURBO_BF16_MODEL);
        assert_eq!(twenty_four.precision, "bf16");
    }

    #[test]
    fn voice_presets_choose_mirrored_bases_and_valid_ranges() {
        for tier in TIERS {
            let preset = voice_preset(tier);
            let expected = if matches!(tier, HardwareTier::CpuOnly | HardwareTier::Vram8) {
                SMALL_TTS_MODEL
            } else {
                LARGE_TTS_MODEL
            };
            assert_eq!(preset.base_model_id, expected);
            assert!(preset.rank > 0 && preset.alpha >= preset.rank);
            assert!(preset.lr >= 0.000001 && preset.epochs > 0);
            assert!(preset.batch_size > 0 && preset.grad_accum > 0);
        }
    }

    #[test]
    fn generation_presets_use_optimized_turbo_and_quant_budgets() {
        let descriptors = image_descriptors();
        for tier in [
            HardwareTier::CpuOnly,
            HardwareTier::Vram8,
            HardwareTier::Vram12,
        ] {
            let preset = generation_preset(tier, 8.0, 64.0, &descriptors);
            assert_eq!(preset.model_id, TURBO_16GB_MODEL);
            assert_eq!(preset.precision, "nf4");
            assert_eq!(preset.steps, 8);
        }
        let sixteen = generation_preset(HardwareTier::Vram16, 16.0, 64.0, &descriptors);
        assert_eq!(sixteen.model_id, TURBO_16GB_MODEL);
        assert_eq!(sixteen.precision, "fp8");
        let twenty_four = generation_preset(HardwareTier::Vram24Plus, 24.0, 64.0, &descriptors);
        assert_eq!(twenty_four.model_id, TURBO_BF16_MODEL);
        assert_eq!(twenty_four.precision, "bf16");
        assert_eq!(twenty_four.steps, 8);
        assert_eq!(twenty_four.guidance, 1.0);

        let restricted = vec![
            descriptor(TURBO_16GB_MODEL, 20.0),
            descriptor(FULL_PRECISION_TURBO_MODEL, 15.5),
        ];
        assert_eq!(
            generation_preset(HardwareTier::Vram16, 16.0, 64.0, &restricted).model_id,
            TURBO_16GB_MODEL
        );
    }

    #[test]
    fn bf16_requires_24gb_vram_and_64gb_system_ram() {
        let descriptors = image_descriptors();
        for (vram_mb, ram_mb, expected_model, expected_precision) in [
            (24 * 1024, 32 * 1024, TURBO_16GB_MODEL, "fp8"),
            (24 * 1024, 64 * 1024, TURBO_BF16_MODEL, "bf16"),
            (16 * 1024, 64 * 1024, TURBO_16GB_MODEL, "fp8"),
        ] {
            let tier = classify_hardware(vram_mb, ram_mb);
            let ram_gib = ram_mb as f64 / 1024.0;
            let generation = generation_preset(tier, 24.0, ram_gib, &descriptors);
            assert_eq!(generation.model_id, expected_model);
            assert_eq!(generation.precision, expected_precision);
            let lora = lora_preset(tier, 24.0, ram_gib, None, &descriptors);
            assert_eq!(lora.base_model, expected_model);
            assert_eq!(lora.precision, expected_precision);
        }
        assert_eq!(BF16_RAM_MIN_MB, 64 * 1024);
    }

    #[test]
    fn shared_image_preset_drives_generation_and_lora_with_matching_precision_labels() {
        use super::{image_memory_preset, ModelMode, BF16_RAM_MIN_GIB};
        for (vram_mb, ram_mb, budget_gib) in [
            (12 * 1024, 32 * 1024, 12.0),
            (16 * 1024, 64 * 1024, 16.0),
            (23_028, BF16_RAM_MIN_MB - 1024, 22.0),
            (24 * 1024, BF16_RAM_MIN_GIB * 1024, 24.0),
        ] {
            let tier = classify_hardware(vram_mb, ram_mb);
            let generation = generation_preset(
                tier,
                budget_gib,
                ram_mb as f64 / 1024.0,
                &image_descriptors(),
            );
            let shared = image_memory_preset(
                tier,
                budget_gib,
                ram_mb as f64 / 1024.0,
                ModelMode::Generate,
            );
            assert_eq!(generation.model_id, shared.model_id);
            assert_eq!(generation.precision, shared.precision);
            assert_eq!(generation.cpu_offload, shared.cpu_offload);
            assert!(!matches!(generation.precision, "fp32" | "float32"));
            assert_ne!(generation.precision, "float32");
            let lora = lora_preset(
                tier,
                budget_gib,
                ram_mb as f64 / 1024.0,
                None,
                &image_descriptors(),
            );
            assert_eq!(
                lora.precision == "bf16",
                lora.base_model == TURBO_BF16_MODEL
            );
        }
        let sixteen = image_memory_preset(HardwareTier::Vram16, 16.0, 64.0, ModelMode::Generate);
        assert_eq!(sixteen.model_id, TURBO_16GB_MODEL);
        assert_eq!(sixteen.precision, "fp8");
        assert!(!sixteen.cpu_offload);
    }

    #[test]
    fn generation_never_selects_full_precision_at_setup_vram_boundaries() {
        let descriptors = image_descriptors();
        for (vram_mb, memory_budget_gib, expected) in [
            (8 * 1024, 8.0, TURBO_16GB_MODEL),
            (16 * 1024 - 1, 15.0, TURBO_16GB_MODEL),
            (16 * 1024, 16.0, TURBO_16GB_MODEL),
            (22 * 1024, 22.0, TURBO_16GB_MODEL),
            (23_000, 23.0, TURBO_BF16_MODEL),
            (23_028, 24.0, TURBO_BF16_MODEL),
        ] {
            let preset = generation_preset(
                classify_hardware(vram_mb, 64 * 1024),
                memory_budget_gib,
                64.0,
                &descriptors,
            );
            assert_eq!(preset.model_id, expected);
            assert_ne!(preset.model_id, "z-image-turbo");
            assert_ne!(preset.model_id, "z-image");
        }
    }
}
