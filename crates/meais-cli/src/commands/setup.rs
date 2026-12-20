use anyhow::Result;
use clap::{Args, Subcommand};
use meais_core::hardware::HardwareProfile;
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
        SetupCommand::Plan => {
            let (profile, detection_error) = match HardwareProfile::probe() {
                Ok(profile) => (Some(profile), None),
                Err(error) => (None, Some(error.to_string())),
            };
            let recommendation = recommendation_for_profile(profile.as_ref());
            let models = model_download_plan(paths, &recommendation);
            let ffmpeg = meais_dubbing::ffmpeg::discover_ffmpeg(&paths.tools());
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
    lines.push("No downloads started.".into());
    lines.join("\n")
}
