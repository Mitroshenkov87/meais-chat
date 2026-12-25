use anyhow::Result;
use clap::{Args, Subcommand};
use meais_core::hardware::HardwareProfile;
use meais_core::sd_cli::{
    current_sd_cli_asset, discover_managed_sd_cli, ensure_sd_cli_with_force, SdCliBackend,
};
use meais_core::setup::{
    model_download_plan, recommendation_for_profile, SetupMarkerStore, SetupOutcome,
};
use meais_core::MeaisPaths;
use serde_json::{json, Value};

use crate::output::emit;

#[derive(Debug, Args)]
pub struct SetupArgs {
    #[command(subcommand)]
    command: SetupCommand,
}

#[derive(Debug, Subcommand)]
enum SetupCommand {
    Status,
    Reset,
    Plan,
    SdCli {
        #[arg(long, default_value = "vulkan")]
        backend: SdCliBackend,
        #[arg(long)]
        force: bool,
    },
}

pub async fn run(args: SetupArgs, paths: &MeaisPaths, json_output: bool) -> Result<()> {
    match args.command {
        SetupCommand::Status => {
            let store = SetupMarkerStore::new(paths);
            let marker = store.load()?;
            let should_show = marker.is_none();
            let data = json!({
                "should_show": should_show,
                "completed": marker.as_ref().is_some_and(|marker| marker.outcome == SetupOutcome::Completed),
                "skipped": marker.as_ref().is_some_and(|marker| marker.outcome == SetupOutcome::Skipped),
                "marker": marker,
                "path": store.path(),
            });
            let human = format!(
                "First-run wizard: {}\nOutcome: {}\nMarker: {}",
                if should_show {
                    "will open"
                } else {
                    "will not open"
                },
                data["marker"]["outcome"].as_str().unwrap_or("none"),
                store.path().display(),
            );
            emit(json_output, "setup status", data, human)
        }
        SetupCommand::Reset => {
            let store = SetupMarkerStore::new(paths);
            store.reset()?;
            emit(
                json_output,
                "setup reset",
                json!({"reset": true, "should_show": true, "path": store.path()}),
                format!(
                    "Setup marker reset; the wizard will open on next launch\nMarker: {}",
                    store.path().display()
                ),
            )
        }
        SetupCommand::SdCli { backend, force } => {
            let installed = ensure_sd_cli_with_force(
                paths.tools(),
                backend,
                std::future::pending::<()>(),
                force,
            )
            .await?;
            let data = json!({
                "program": "sd-cli",
                "backend": backend.as_str(),
                "release": meais_core::sd_cli::SD_CPP_RELEASE,
                "path": installed,
                "forced": force,
            });
            let human = format!(
                "sd-cli: installed ({} backend, release {})\nPath: {}",
                backend.as_str(),
                meais_core::sd_cli::SD_CPP_RELEASE,
                data["path"].as_str().unwrap_or("unknown path")
            );
            emit(json_output, "setup sd-cli", data, human)
        }
        SetupCommand::Plan => {
            let (profile, detection_error) = match HardwareProfile::probe() {
                Ok(profile) => (Some(profile), None),
                Err(error) => (None, Some(error.to_string())),
            };
            let recommendation = recommendation_for_profile(profile.as_ref());
            let models = model_download_plan(paths, &recommendation);
            let ffmpeg = meais_dubbing::ffmpeg::discover_ffmpeg(&paths.tools());
            let sd_cli = discover_managed_sd_cli(&paths.tools());
            let sd_cli_backend = SdCliBackend::default();
            let sd_cli_asset = current_sd_cli_asset(sd_cli_backend);
            let sd_cli_asset_name = sd_cli_asset.as_ref().ok().map(|asset| asset.archive_name);
            let sd_cli_asset_size = sd_cli_asset.as_ref().ok().map(|asset| asset.archive_bytes);
            let sd_cli_asset_error = sd_cli_asset.err().map(|error| error.to_string());
            let data = json!({
                "hardware": profile,
                "detection_error": detection_error,
                "recommendation": recommendation,
                "models": models,
                "ffmpeg": {
                    "installed": ffmpeg.is_some(),
                    "path": ffmpeg,
                    "size_bytes": Value::Null,
                },
                "sd_cli": {
                    "installed": sd_cli.is_some(),
                    "path": sd_cli,
                    "install_directory": meais_core::sd_cli::managed_sd_cli_dir(&paths.tools()),
                    "backend": sd_cli_backend.as_str(),
                    "asset": sd_cli_asset_name,
                    "size_bytes": sd_cli_asset_size,
                    "error": sd_cli_asset_error,
                },
                "downloads_started": false,
            });
            emit(json_output, "setup plan", data.clone(), plan_text(&data))
        }
    }
}

fn plan_text(data: &Value) -> String {
    let mut lines = Vec::new();
    if let Some(hardware) = data["hardware"].as_object() {
        let gpus = hardware["gpus"].as_array();
        if let Some(gpus) = gpus.filter(|gpus| !gpus.is_empty()) {
            for gpu in gpus {
                lines.push(format!(
                    "GPU: {} · VRAM: {} MiB total / {} MiB free",
                    gpu["name"].as_str().unwrap_or("unknown"),
                    gpu["total_vram_mb"].as_u64().unwrap_or(0),
                    gpu["free_vram_mb"].as_u64().unwrap_or(0)
                ));
            }
        } else {
            lines.push("GPU: none detected; CPU-only recommendations".into());
        }
    } else {
        lines.push(format!(
            "GPU: detection failed ({})",
            data["detection_error"].as_str().unwrap_or("unknown error")
        ));
    }
    let recommendation = &data["recommendation"];
    lines.push(format!(
        "VRAM tier: {}\nImages: {} ({}, {} steps, CPU offload {})\nChat: {}",
        recommendation["tier"].as_str().unwrap_or("unknown"),
        recommendation["image_model_id"]
            .as_str()
            .unwrap_or("unknown"),
        recommendation["image_precision"]
            .as_str()
            .unwrap_or("unknown"),
        recommendation["image_steps"].as_u64().unwrap_or(0),
        recommendation["cpu_offload"].as_bool().unwrap_or(false),
        recommendation["chat_model_id"]
            .as_str()
            .unwrap_or("unknown")
    ));
    for note in recommendation["notes"].as_array().into_iter().flatten() {
        lines.push(format!("Note: {}", note.as_str().unwrap_or_default()));
    }
    for model in data["models"].as_array().into_iter().flatten() {
        let size = model["size_bytes"]
            .as_u64()
            .map(|size| format!("{size} bytes"))
            .unwrap_or_else(|| "size unknown".into());
        lines.push(format!(
            "Model: {} · {} · {} · {} · download source {}",
            model["id"].as_str().unwrap_or("unknown"),
            model["purpose"].as_str().unwrap_or("unknown"),
            if model["installed"].as_bool().unwrap_or(false) {
                "installed"
            } else {
                "not installed"
            },
            size,
            if model["download_available"].as_bool().unwrap_or(false) {
                "available"
            } else {
                "unavailable"
            }
        ));
    }
    lines.push(format!(
        "ffmpeg: {}",
        if data["ffmpeg"]["installed"].as_bool().unwrap_or(false) {
            data["ffmpeg"]["path"].as_str().unwrap_or("installed")
        } else {
            "not installed; size unknown"
        }
    ));
    lines.push(format!(
        "sd-cli: {}",
        if data["sd_cli"]["installed"].as_bool().unwrap_or(false) {
            data["sd_cli"]["path"]
                .as_str()
                .unwrap_or("installed")
                .to_owned()
        } else if let Some(asset) = data["sd_cli"]["asset"].as_str() {
            let size = data["sd_cli"]["size_bytes"].as_u64().unwrap_or(0);
            format!(
                "not installed; planned {asset}, {:.1} MiB",
                size as f64 / (1024.0 * 1024.0)
            )
        } else {
            format!(
                "not installed; {}",
                data["sd_cli"]["error"].as_str().unwrap_or("unavailable")
            )
        }
    ));
    lines.push("No downloads started.".into());
    lines.join("\n")
}
