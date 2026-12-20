use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::Args;
use meais_core::gpu_lock::GpuLock;
use meais_core::hardware::HardwareProfile;
use meais_core::MeaisPaths;
use serde_json::json;

use crate::commands::models::paths_value;
use crate::output::emit;

#[derive(Debug, Args)]
pub struct DoctorArgs {}

pub async fn run(_args: DoctorArgs, paths: &MeaisPaths, json_output: bool) -> Result<()> {
    let hardware = HardwareProfile::probe().context("probing hardware")?;
    let gpu_lock = GpuLock::from_paths(paths)
        .state()
        .context("reading GPU lock")?;
    let directories = [
        ("home", paths.home()),
        ("models", paths.models()),
        ("runtime", &paths.runtime()),
        ("cache", &paths.cache()),
        ("state", &paths.state()),
    ]
    .into_iter()
    .map(|(name, path)| {
        json!({
            "name": name,
            "path": path,
            "exists": path.exists(),
            "is_directory": path.is_dir(),
        })
    })
    .collect::<Vec<_>>();
    let workers = ["python3", "ffmpeg", "ffprobe", "llama-server"]
        .into_iter()
        .map(|program| {
            let path = executable_on_path(program);
            json!({"program": program, "available": path.is_some(), "path": path})
        })
        .collect::<Vec<_>>();
    let healthy = directories.iter().all(|directory| {
        !directory["exists"].as_bool().unwrap_or(false)
            || directory["is_directory"].as_bool().unwrap_or(false)
    });
    let human = format!(
        "Hardware: {} GPU(s), {} MiB RAM available\nGPU lock: {}\nPaths: {}\nWorkers:\n{}",
        hardware.gpus.len(),
        hardware.ram.available_mb,
        gpu_lock
            .as_ref()
            .map(|lock| format!(
                "held by {} / {} (PID {})",
                lock.holder.app, lock.holder.tab, lock.holder.pid
            ))
            .unwrap_or_else(|| "free".into()),
        if healthy { "valid" } else { "invalid" },
        workers
            .iter()
            .map(|worker| format!(
                "  {}: {}",
                worker["program"].as_str().unwrap_or_default(),
                worker["path"].as_str().unwrap_or("not found")
            ))
            .collect::<Vec<_>>()
            .join("\n")
    );
    emit(
        json_output,
        "doctor",
        json!({
            "healthy": healthy,
            "hardware": hardware,
            "gpu_lock": gpu_lock.map(|lock| json!({"holder": lock.holder, "waiting": lock.waiting})),
            "paths": paths_value(paths),
            "directories": directories,
            "workers": workers,
        }),
        human,
    )
}

fn executable_on_path(program: &str) -> Option<PathBuf> {
    let candidate = Path::new(program);
    if candidate.components().count() > 1 {
        return candidate.is_file().then(|| candidate.to_path_buf());
    }
    std::env::var_os("PATH")
        .into_iter()
        .flat_map(|path| std::env::split_paths(&path).collect::<Vec<_>>())
        .map(|directory| directory.join(program))
        .find(|candidate| candidate.is_file())
}
