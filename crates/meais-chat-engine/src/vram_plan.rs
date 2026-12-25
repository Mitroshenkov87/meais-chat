use serde::{Deserialize, Serialize};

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
}
