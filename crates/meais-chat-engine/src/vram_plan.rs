use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const VRAM_HEADROOM_GB: f64 = 2.0;
pub const VRAM_HEADROOM_FRACTION: f64 = 0.08;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VramTier {
    OlderSmall,
    Primary16,
    Large24,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ServerPlan {
    pub n_gpu_layers: u32,
    pub context: u32,
    pub fit_target_mib: u64,
    pub n_cpu_moe: u32,
    pub cache_type: String,
    pub batch: u32,
    pub ubatch: u32,
    pub spilled: bool,
    pub vram_tier: VramTier,
    /// Present only when the selected GPU tier places MoE experts in system RAM.
    pub moe_ram: Option<MoeRamPlan>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RamPressure {
    Unknown,
    Tight,
    Balanced,
    Comfortable,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MoeRamPlan {
    pub offloaded_expert_mib: u64,
    pub planned_vram_mib: u64,
    pub planned_ram_mib: u64,
    pub available_ram_mib: Option<u64>,
    pub pressure: RamPressure,
    pub over_budget: bool,
}

pub const PREFLIGHT_MIN_CONTEXT: u32 = 2_048;
const CONTEXT_KIB_PER_TOKEN: u64 = 32;
const RUNTIME_OVERHEAD_MIB: u64 = 768;
const RAM_RESERVE_MIB: u64 = 2_048;

fn context_mib(context: u32) -> u64 {
    (u64::from(context) * CONTEXT_KIB_PER_TOKEN).div_ceil(1024)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreflightDecision {
    pub required_mib: u64,
    pub available_mib: u64,
    pub context: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error(
    "insufficient RAM+VRAM for this GGUF: required {required_mib} MiB (including a {min_context}-token minimum context), available {available_mib} MiB. Use a smaller quantization, a smaller context, or free more memory before retrying."
)]
pub struct MemoryShortfall {
    pub required_mib: u64,
    pub available_mib: u64,
    pub min_context: u32,
}

/// Fail before model loading only when both the available memory and the model size are known.
/// The KV estimate is intentionally conservative; llama-server still performs its exact checks.
pub fn preflight_memory(
    model_mib: u64,
    planned_context: u32,
    vram_free_mib: Option<u64>,
    available_ram_mib: Option<u64>,
) -> Result<Option<PreflightDecision>, MemoryShortfall> {
    let Some(vram_free_mib) = vram_free_mib.filter(|vram| *vram > 0) else {
        return Ok(None);
    };
    let Some(available_ram_mib) = available_ram_mib.filter(|available| *available > 0) else {
        return Ok(None);
    };
    if model_mib == 0 {
        return Ok(None);
    }
    let available_mib =
        vram_free_mib.saturating_add(available_ram_mib.saturating_sub(RAM_RESERVE_MIB));
    let fixed_mib = model_mib.saturating_add(RUNTIME_OVERHEAD_MIB);
    let minimum_required_mib = fixed_mib.saturating_add(context_mib(PREFLIGHT_MIN_CONTEXT));
    if minimum_required_mib > available_mib {
        return Err(MemoryShortfall {
            required_mib: minimum_required_mib,
            available_mib,
            min_context: PREFLIGHT_MIN_CONTEXT,
        });
    }
    let budgeted_context = available_mib
        .saturating_sub(fixed_mib)
        .saturating_mul(1024)
        .checked_div(CONTEXT_KIB_PER_TOKEN)
        .and_then(|tokens| u32::try_from(tokens).ok())
        .unwrap_or(u32::MAX);
    let context = planned_context
        .max(PREFLIGHT_MIN_CONTEXT)
        .min(budgeted_context);
    Ok(Some(PreflightDecision {
        required_mib: fixed_mib.saturating_add(context_mib(context)),
        available_mib,
        context,
    }))
}

impl ServerPlan {
    pub fn account_moe_ram(
        &mut self,
        model_mib: u64,
        cpu_layers: u32,
        all_experts_on_cpu: bool,
        available_ram_mib: Option<u64>,
        block_count: usize,
    ) {
        self.moe_ram = None;
        if !matches!(self.vram_tier, VramTier::Primary16 | VramTier::Large24)
            || (cpu_layers == 0 && !all_experts_on_cpu)
        {
            return;
        }
        let fraction = if all_experts_on_cpu {
            1.0
        } else {
            f64::from(cpu_layers) / block_count.max(1) as f64
        }
        .clamp(0.0, 1.0);
        let offloaded_expert_mib = (model_mib as f64 * fraction).round() as u64;
        let planned_ram_mib = offloaded_expert_mib
            .saturating_add(context_mib(self.context))
            .saturating_add(RUNTIME_OVERHEAD_MIB);
        let pressure = match available_ram_mib.filter(|available| *available > 0) {
            Some(available) if available <= 16 * 1024 => RamPressure::Tight,
            Some(available) if available >= 32 * 1024 => RamPressure::Comfortable,
            Some(_) => RamPressure::Balanced,
            None => RamPressure::Unknown,
        };
        self.moe_ram = Some(MoeRamPlan {
            offloaded_expert_mib,
            planned_vram_mib: model_mib.saturating_sub(offloaded_expert_mib),
            planned_ram_mib,
            available_ram_mib,
            pressure,
            over_budget: available_ram_mib.is_some_and(|available| {
                available > 0 && planned_ram_mib.saturating_add(RAM_RESERVE_MIB) > available
            }),
        });
    }
}

fn vram_tier(total_gb: f64) -> VramTier {
    if total_gb <= 12.0 {
        VramTier::OlderSmall
    } else if total_gb <= 16.0 {
        VramTier::Primary16
    } else {
        VramTier::Large24
    }
}

pub fn vram_headroom_gb(total_gb: f64) -> f64 {
    VRAM_HEADROOM_GB.max(VRAM_HEADROOM_FRACTION * total_gb.max(0.0))
}

pub fn vram_budget_gb(free_gb: f64, total_gb: f64, fraction: Option<f64>) -> f64 {
    let mut budget = (free_gb - vram_headroom_gb(total_gb)).max(0.0);
    if let Some(fraction) = fraction.filter(|value| *value > 0.0 && *value <= 1.0) {
        budget = budget.min(fraction * total_gb.max(0.0));
    }
    budget
}

#[allow(clippy::too_many_arguments)]
pub fn plan_server(
    weight_gb: f64,
    budget_gb: f64,
    total_gb: f64,
    block_count: usize,
    expert_count: usize,
    desired_ctx: u32,
) -> ServerPlan {
    let headroom_mib = (vram_headroom_gb(total_gb) * 1024.0) as u64;
    let reserve = 1.5_f64.min(0.4_f64.max(budget_gb * 0.15));
    let weight_budget = (budget_gb - reserve).max(0.0);
    let spilled = (weight_gb > weight_budget && weight_budget > 0.0)
        || (weight_gb > 0.0 && weight_budget <= 0.0);
    let blocks = if block_count > 0 { block_count } else { 64 };
    let tier = vram_tier(total_gb);
    let (n_gpu_layers, n_cpu_moe) = if expert_count > 0 && spilled {
        let cold_fraction = if weight_gb > 0.0 {
            (1.0 - weight_budget / weight_gb).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let cpu_layers = ((blocks as f64 * cold_fraction).ceil() as u32).clamp(1, blocks as u32);
        (999, cpu_layers)
    } else if spilled {
        let fraction = if weight_gb <= 0.0 {
            0.0
        } else {
            (weight_budget / weight_gb).min(1.0)
        };
        (((blocks as f64 * fraction) as u32).max(1), 0)
    } else {
        (999, 0)
    };
    let context = if spilled {
        (desired_ctx / 2).max(4096)
    } else {
        desired_ctx
    };
    let cache_type = match tier {
        VramTier::OlderSmall | VramTier::Primary16 | VramTier::Large24 => "q8_0",
    };
    ServerPlan {
        n_gpu_layers,
        context,
        fit_target_mib: headroom_mib.max(1),
        n_cpu_moe,
        cache_type: cache_type.into(),
        batch: if spilled { 256 } else { 2048 },
        ubatch: if spilled { 128 } else { 512 },
        spilled,
        vram_tier: tier,
        moe_ram: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fully_resident_model_uses_q8_and_full_context() {
        let plan = plan_server(8.0, 20.0, 24.0, 32, 0, 8192);
        assert_eq!(plan.n_gpu_layers, 999);
        assert_eq!(plan.context, 8192);
        assert_eq!(plan.cache_type, "q8_0");
        assert_eq!(plan.vram_tier, VramTier::Large24);
        assert_eq!(plan.fit_target_mib, 2048);
        assert_eq!(plan.batch, 2048);
        assert_eq!(plan.ubatch, 512);
        assert!(!plan.spilled);
    }

    #[test]
    fn dense_spill_reduces_layers_context_and_batch() {
        let plan = plan_server(20.0, 10.0, 16.0, 64, 0, 8192);
        assert!(plan.spilled);
        assert!(plan.n_gpu_layers < 64);
        assert_eq!(plan.context, 4096);
        assert_eq!(plan.batch, 256);
        assert_eq!(plan.ubatch, 128);
        assert_eq!(plan.cache_type, "q8_0");
        assert_eq!(plan.vram_tier, VramTier::Primary16);
    }

    #[test]
    fn moe_spill_keeps_layers_and_moves_a_proportional_share_to_cpu() {
        let plan = plan_server(20.0, 10.0, 16.0, 48, 8, 16_384);
        assert_eq!(plan.n_gpu_layers, 999);
        assert_eq!(plan.n_cpu_moe, 28);
        assert!(plan.n_cpu_moe < 48);
        assert_eq!(plan.context, 8192);

        let tighter = plan_server(20.0, 4.0, 16.0, 48, 8, 16_384);
        assert!(tighter.n_cpu_moe > plan.n_cpu_moe);
        assert!(tighter.n_cpu_moe <= 48);
    }

    #[test]
    fn preflight_rejects_only_when_minimum_context_cannot_fit() {
        let error = preflight_memory(20 * 1024, 16_384, Some(2 * 1024), Some(16 * 1024))
            .expect_err("20 GiB model cannot fit combined memory with runtime and KV");
        assert!(error.required_mib > 20 * 1024);
        assert_eq!(error.available_mib, 16 * 1024);
        assert_eq!(error.min_context, PREFLIGHT_MIN_CONTEXT);

        let fits = preflight_memory(4 * 1024, 16_384, Some(12 * 1024), Some(16 * 1024))
            .expect("combined VRAM and RAM fits")
            .expect("probes available");
        assert_eq!(fits.context, 16_384);
        assert_eq!(fits.available_mib, 26 * 1024);
    }

    #[test]
    fn preflight_scales_context_and_skips_unknown_stats() {
        let decision = preflight_memory(4 * 1024, 65_536, Some(2 * 1024), Some(6 * 1024))
            .expect("minimum context fits combined memory")
            .expect("known capacities");
        assert!(decision.context >= PREFLIGHT_MIN_CONTEXT);
        assert!(decision.context < 65_536);
        assert!(decision.required_mib <= decision.available_mib);

        assert_eq!(
            preflight_memory(100 * 1024, 16_384, Some(24 * 1024), None),
            Ok(None)
        );
        assert_eq!(
            preflight_memory(100 * 1024, 16_384, None, Some(0)),
            Ok(None)
        );
        assert_eq!(
            preflight_memory(4 * 1024, 65_536, None, Some(6 * 1024)),
            Ok(None)
        );
        assert_eq!(preflight_memory(0, 16_384, None, Some(32 * 1024)), Ok(None));
    }

    #[test]
    fn moe_ram_split_flags_tight_ram_without_affecting_dense_models() {
        let mut dense = plan_server(8.0, 20.0, 24.0, 32, 0, 8192);
        dense.account_moe_ram(8 * 1024, 0, false, Some(16 * 1024), 32);
        assert!(dense.moe_ram.is_none());

        let mut moe = plan_server(32.0, 10.0, 16.0, 48, 8, 16_384);
        let layers = moe.n_cpu_moe;
        moe.account_moe_ram(32 * 1024, layers, false, Some(16 * 1024), 48);
        let tight = moe.moe_ram.as_ref().expect("MoE RAM plan");
        assert!(tight.offloaded_expert_mib > 0);
        assert_eq!(tight.pressure, RamPressure::Tight);
        assert!(tight.over_budget);
        assert_eq!(
            tight.planned_vram_mib + tight.offloaded_expert_mib,
            32 * 1024
        );

        moe.account_moe_ram(32 * 1024, layers, false, Some(64 * 1024), 48);
        let comfortable = moe.moe_ram.as_ref().expect("MoE RAM plan");
        assert_eq!(comfortable.pressure, RamPressure::Comfortable);
        assert!(!comfortable.over_budget);

        moe.account_moe_ram(20 * 1024, layers, false, None, 48);
        let unknown = moe.moe_ram.as_ref().expect("MoE RAM plan");
        assert_eq!(unknown.pressure, RamPressure::Unknown);
        assert!(!unknown.over_budget);
    }
}
