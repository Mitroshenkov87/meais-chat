use serde::{Deserialize, Serialize};

pub const VRAM_HEADROOM_GB: f64 = 2.0;
pub const VRAM_HEADROOM_FRACTION: f64 = 0.08;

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
    let (n_gpu_layers, n_cpu_moe) = if expert_count > 0 && spilled {
        (999, blocks as u32)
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
    let cache_type = if !spilled && budget_gb - weight_gb > 3.0 {
        "q8_0"
    } else {
        "q4_0"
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
        assert_eq!(plan.cache_type, "q4_0");
    }

    #[test]
    fn moe_spill_keeps_layers_and_moves_experts_to_cpu() {
        let plan = plan_server(20.0, 10.0, 16.0, 48, 8, 16_384);
        assert_eq!(plan.n_gpu_layers, 999);
        assert_eq!(plan.n_cpu_moe, 48);
        assert_eq!(plan.context, 8192);
    }
}
