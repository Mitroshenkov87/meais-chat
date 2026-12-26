use anyhow::{anyhow, Result};
use clap::{Args, Subcommand};
use meais_core::full_setup::{
    compute_full_setup_plan, detect_full_setup_statuses, full_model_plan, FullModelPlan,
    FullModelPlanEntry, FullSetupPlan, FullSetupStatuses, RuntimeComponent, RuntimeDetection,
    RuntimePlanAction,
};
use meais_core::hardware::HardwareProfile;
use meais_core::llama_server::{
    current_llama_server_asset, discover_llama_server, ensure_llama_server_with_force,
    managed_llama_server_dir, LLAMA_CPP_RELEASE,
};
use meais_core::mdl::{DownloadJob, DownloadQueue};
use meais_core::python_venvs::{
    ensure_worker_venv_with_force, ensure_worker_venvs_with_force, managed_worker_venv_dir,
    venv_python_path, WORKER_REQUIREMENTS,
};
use meais_core::sd_cli::{
    current_sd_cli_asset, discover_managed_sd_cli, ensure_sd_cli_with_force, SdCliBackend,
};
use meais_core::setup::{
    finalize_model_if_ready, recommend_for_vram, recommendation_for_profile,
    runtime_backend_for_profile, sd_cli_backend_candidates, SetupMarkerStore, SetupOutcome,
};
use meais_core::MeaisPaths;
use meais_dubbing::ffmpeg::{discover_ffmpeg, discover_ffprobe};
use serde_json::{json, Value};

use crate::output::emit;

#[derive(Debug, Args)]
pub struct SetupArgs {
    #[command(subcommand)]
    pub(crate) command: Option<SetupCommand>,
    /// Print the full installation plan without starting downloads.
    #[arg(long, default_value_t = false)]
    pub(crate) dry_run: bool,
}

#[derive(Debug, Subcommand)]
pub(crate) enum SetupCommand {
    /// Install missing managed runtimes and all required primary/companion models.
    Install {
        #[arg(long, default_value_t = false)]
        dry_run: bool,
    },
    Status,
    Reset,
    Plan,
    SdCli {
        #[arg(long, default_value = "vulkan")]
        backend: SdCliBackend,
        #[arg(long, default_value_t = false)]
        force: bool,
    },
    /// Install the official prebuilt llama.cpp llama-server into the managed runtime directory.
    LlamaServer {
        #[arg(long)]
        backend: Option<SdCliBackend>,
        #[arg(long, default_value_t = false)]
        force: bool,
    },
}

pub async fn run(args: SetupArgs, paths: &MeaisPaths, json_output: bool) -> Result<()> {
    match args.command {
        None => full_install(paths, json_output, args.dry_run).await,
        Some(SetupCommand::Install { dry_run }) => full_install(paths, json_output, dry_run).await,
        Some(SetupCommand::Status) => {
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
        Some(SetupCommand::Reset) => {
            let store = SetupMarkerStore::new(paths);
            store.reset()?;
            emit(
                json_output,
                "setup reset",
                json!({"reset": true, "should_show": true, "path": store.path()}),
                format!(
                    "Setup marker reset; the wizard will open in the next launch\nMarker: {}",
                    store.path().display()
                ),
            )
        }
        Some(SetupCommand::SdCli { backend, force }) => {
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
        Some(SetupCommand::LlamaServer { backend, force }) => {
            let backend = match backend {
                Some(backend) => backend,
                None => {
                    let profile = HardwareProfile::probe().ok();
                    runtime_backend_for_profile(profile.as_ref())
                }
            };
            let path = install_llama_server_runtime(paths, backend, force)
                .await
                .map_err(|error| anyhow!(error))?;
            let data = json!({
                "program": "llama-server",
                "managed": true,
                "backend": backend.as_str(),
                "release": LLAMA_CPP_RELEASE,
                "path": path,
                "forced": force,
            });
            let human = format!(
                "llama-server: installed ({} backend, release {})\nPath: {}",
                backend.as_str(),
                LLAMA_CPP_RELEASE,
                path.display(),
            );
            emit(json_output, "setup llama-server", data, human)
        }
        Some(SetupCommand::Plan) => {
            // Planning is offline with respect to hardware discovery. A real
            // install probes hardware below and selects its primary presets.
            let profile: Option<HardwareProfile> = None;
            let detection_error: Option<String> = None;
            let recommendation = recommend_for_vram(0, 0);
            let models = full_model_plan(paths, &recommendation);
            let statuses = detect_runtime_statuses(paths);
            let runtime_plan = compute_full_setup_plan(&statuses);
            let ffmpeg = discover_ffmpeg(&paths.tools());
            let sd_cli = discover_managed_sd_cli(&paths.tools());
            let sd_cli_backend = SdCliBackend::default();
            let sd_cli_asset = current_sd_cli_asset(sd_cli_backend);
            let sd_cli_asset_name = sd_cli_asset.as_ref().ok().map(|asset| asset.archive_name);
            let sd_cli_asset_size = sd_cli_asset.as_ref().ok().map(|asset| asset.archive_bytes);
            let sd_cli_asset_error = sd_cli_asset.err().map(|error| error.to_string());
            let llama_backend = SdCliBackend::Cpu;
            let llama_asset = current_llama_server_asset(llama_backend);
            let llama_asset_name = llama_asset.as_ref().ok().map(|asset| asset.archive_name);
            let llama_asset_size = llama_asset.as_ref().ok().map(|asset| asset.archive_bytes);
            let llama_asset_error = llama_asset.err().map(|error| error.to_string());
            let llama_path = discover_llama_server(&paths.tools());
            let data = json!({
                "hardware": profile,
                "detection_error": detection_error,
                "recommendation": recommendation,
                "models": models.models().collect::<Vec<_>>(),
                "model_groups": models,
                "runtime_components": runtime_plan,
                "ffmpeg": {
                    "installed": ffmpeg.is_some() && discover_ffprobe(&paths.tools()).is_some(),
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
                "llama_server": {
                    "installed": llama_path.is_some(),
                    "path": llama_path,
                    "install_directory": managed_llama_server_dir(&paths.tools()),
                    "backend": llama_backend.as_str(),
                    "release": LLAMA_CPP_RELEASE,
                    "asset": llama_asset_name,
                    "size_bytes": llama_asset_size,
                    "error": llama_asset_error,
                },
                "worker_venvs": WORKER_REQUIREMENTS.iter().map(|(worker, requirement)| {
                    json!({
                        "worker": worker,
                        "requirement": requirement,
                        "venv_dir": managed_worker_venv_dir(paths, worker),
                        "python": venv_python_path(&managed_worker_venv_dir(paths, worker)),
                    })
                }).collect::<Vec<_>>(),
                "downloads_started": false,
            });
            emit(json_output, "setup plan", data.clone(), plan_text(&data))
        }
    }
}

pub(crate) fn detect_runtime_statuses(paths: &MeaisPaths) -> FullSetupStatuses {
    let ffmpeg = discover_ffmpeg(&paths.tools());
    let ffprobe = discover_ffprobe(&paths.tools());
    let ffmpeg = match (ffmpeg, ffprobe) {
        (Some(ffmpeg), Some(_)) => RuntimeDetection::installed(ffmpeg),
        _ => RuntimeDetection::missing(),
    };
    let mut statuses = detect_full_setup_statuses(paths, ffmpeg);
    statuses.sd_cli = RuntimeDetection::from_path(meais_images::sd_cpp::detect_sd_cli_at(
        None,
        Some(&paths.tools()),
    ));
    if !statuses.python.installed {
        statuses.python.unavailable_reason = Some(if cfg!(windows) {
            "Python is missing. Open the GUI setup wizard to run its verified Windows installer."
                .into()
        } else {
            "Install 64-bit Python 3.11+ with your operating system package manager.".into()
        });
    }
    statuses
}

async fn full_install(paths: &MeaisPaths, json_output: bool, dry_run: bool) -> Result<()> {
    let statuses = detect_runtime_statuses(paths);
    let plan = compute_full_setup_plan(&statuses);
    let (profile, detection_error, recommendation) = if dry_run {
        (None, None, recommend_for_vram(0, 0))
    } else {
        let (profile, detection_error) = match HardwareProfile::probe() {
            Ok(profile) => (Some(profile), None),
            Err(error) => (None, Some(error.to_string())),
        };
        let recommendation = recommendation_for_profile(profile.as_ref());
        (profile, detection_error, recommendation)
    };
    let models = full_model_plan(paths, &recommendation);
    if dry_run {
        let data = json!({
            "components": plan,
            "models": models.models().collect::<Vec<_>>(),
            "model_groups": models,
            "recommendation": recommendation,
            "dry_run": true,
            "downloads_started": false,
        });
        return emit(
            json_output,
            "setup install",
            data.clone(),
            install_plan_text(&plan, &models),
        );
    }

    let runtime_backend = runtime_backend_for_profile(profile.as_ref());
    let mut results = Vec::new();
    let mut managed_failure = false;
    for step in &plan.steps {
        let mut result = json!({
            "component": step.component.as_str(),
            "name": step.name,
            "managed": step.managed,
            "worker": step.worker,
        });
        match step.action {
            RuntimePlanAction::AlreadyInstalled => {
                result["outcome"] = Value::String("already-installed".into());
                result["path"] = json!(step.path);
            }
            RuntimePlanAction::Unavailable => {
                if matches!(
                    step.component,
                    RuntimeComponent::Python | RuntimeComponent::WorkerVenv
                ) {
                    result["outcome"] = Value::String("unavailable".into());
                } else {
                    managed_failure = true;
                    result["outcome"] = Value::String("failed".into());
                }
                result["error"] = json!(step.reason);
            }
            RuntimePlanAction::NeedsInstall => match step.component {
                RuntimeComponent::SdCli => match sd_cli_install(paths, profile.as_ref()).await {
                    Ok(path) => {
                        result["outcome"] = Value::String("installed-now".into());
                        result["path"] = json!(path);
                    }
                    Err(error) => {
                        managed_failure = true;
                        result["outcome"] = Value::String("failed".into());
                        result["error"] = Value::String(error);
                    }
                },
                RuntimeComponent::Ffmpeg => {
                    match meais_dubbing::ffmpeg::ensure_ffmpeg_at(
                        paths.tools(),
                        meais_chat_engine::CancellationToken::new(),
                    )
                    .await
                    {
                        Ok(path) => {
                            result["outcome"] = Value::String("installed-now".into());
                            result["path"] = json!(path);
                        }
                        Err(error) => {
                            managed_failure = true;
                            result["outcome"] = Value::String("failed".into());
                            result["error"] = Value::String(error.to_string());
                        }
                    }
                }
                RuntimeComponent::Python => {
                    // The only existing verified installer is owned by the GUI's
                    // background Windows flow. Do not fork it into the CLI.
                    result["outcome"] = Value::String("not-managed".into());
                    result["error"] = Value::String(if cfg!(windows) {
                        "Python is missing. Open the GUI setup wizard to run its verified Windows installer."
                            .into()
                    } else {
                        "Install 64-bit Python 3.11+ with your operating system package manager."
                            .into()
                    });
                }
                RuntimeComponent::WorkerVenv => {
                    let Some(worker) = step.worker.clone() else {
                        managed_failure = true;
                        result["outcome"] = Value::String("failed".into());
                        result["error"] =
                            Value::String("worker venv step has no worker name".into());
                        results.push(result);
                        continue;
                    };
                    let venv_paths = paths.clone();
                    let outcome = tokio::task::spawn_blocking(move || {
                        ensure_worker_venv_with_force(
                            &venv_paths,
                            &worker,
                            runtime_backend,
                            false,
                            |_, _| {},
                        )
                    })
                    .await;
                    match outcome {
                        Ok(Ok(path)) => {
                            result["outcome"] = Value::String("installed-now".into());
                            result["path"] = json!(path);
                        }
                        Ok(Err(error)) => {
                            managed_failure = true;
                            result["outcome"] = Value::String("failed".into());
                            result["error"] = Value::String(error.to_string());
                        }
                        Err(error) => {
                            managed_failure = true;
                            result["outcome"] = Value::String("failed".into());
                            result["error"] = Value::String(format!(
                                "worker venv installer task failed: {error}"
                            ));
                        }
                    }
                }
                RuntimeComponent::LlamaServer => {
                    match install_llama_server_runtime(paths, runtime_backend, false).await {
                        Ok(path) => {
                            result["outcome"] = Value::String("installed-now".into());
                            result["path"] = json!(path);
                        }
                        Err(error) => {
                            managed_failure = true;
                            result["outcome"] = Value::String("failed".into());
                            result["error"] = Value::String(error);
                        }
                    }
                }
            },
        }
        results.push(result);
    }
    let (model_results, model_failure) = install_models(paths, &models).await;
    let data = json!({
        "components": results,
        "models": model_results,
        "model_groups": models,
        "hardware": profile,
        "detection_error": detection_error,
        "recommendation": recommendation,
        "dry_run": false,
        "managed_runtime_failed": managed_failure,
        "required_model_failed": model_failure,
    });
    emit(
        json_output,
        "setup install",
        data.clone(),
        install_result_text(&data),
    )?;
    if managed_failure || model_failure {
        Err(anyhow!(
            "one or more managed runtimes or required models failed to install"
        ))
    } else {
        Ok(())
    }
}

async fn install_models(paths: &MeaisPaths, models: &FullModelPlan) -> (Vec<Value>, bool) {
    let queue = DownloadQueue::new();
    let mut results = Vec::new();
    let mut failed = false;
    for model in models.models() {
        let result = download_model(paths, model, &queue).await;
        if result["outcome"] == "failed" {
            failed = true;
        }
        results.push(result);
    }
    (results, failed)
}

async fn download_model(
    paths: &MeaisPaths,
    model: &FullModelPlanEntry,
    queue: &DownloadQueue,
) -> Value {
    let mut result = json!({"id": model.id, "group": model.group, "purpose": model.purpose});
    if model.installed {
        result["outcome"] = Value::String("already-installed".into());
    } else if !model.download_available {
        result["outcome"] = Value::String("unavailable".into());
        result["error"] = json!(model.error);
    } else {
        let mut errors = Vec::new();
        for file in &model.files {
            let job = DownloadJob::new(
                model.id.clone(),
                file.url.clone(),
                file.destination.clone(),
                file.sha256.clone(),
                Some(file.size_bytes),
            )
            .with_p2p_fallback(file.p2p_fallback.clone());
            let id = queue.enqueue(job).await;
            if let Err(error) = queue.run(id, None).await {
                errors.push(format!("{}: {error}", file.path));
            }
        }
        match finalize_model_if_ready(paths, &model.id) {
            Ok(true) if errors.is_empty() => {
                result["outcome"] = Value::String("installed-now".into());
            }
            Ok(true) => {
                result["outcome"] = Value::String("failed".into());
                result["error"] = Value::String(format!(
                    "Some required files failed verification: {}",
                    errors.join("; ")
                ));
            }
            Ok(false) => {
                result["outcome"] = Value::String("failed".into());
                result["error"] = Value::String(format!(
                    "Required verified files are incomplete: {}",
                    errors.join("; ")
                ));
            }
            Err(error) => {
                result["outcome"] = Value::String("failed".into());
                result["error"] = Value::String(format!(
                    "Model finalization failed: {error}; {}",
                    errors.join("; ")
                ));
            }
        }
    }
    result
}

pub(crate) async fn install_llama_server_runtime(
    paths: &MeaisPaths,
    backend: SdCliBackend,
    force: bool,
) -> std::result::Result<std::path::PathBuf, String> {
    ensure_llama_server_with_force(paths.tools(), backend, std::future::pending::<()>(), force)
        .await
        .map_err(|error| error.to_string())
}

pub(crate) fn python_venv_result_json(
    worker: &str,
    result: std::result::Result<std::path::PathBuf, String>,
) -> Value {
    match result {
        Ok(path) => json!({
            "worker": worker,
            "managed": true,
            "outcome": "ready",
            "path": path,
        }),
        Err(error) => json!({
            "worker": worker,
            "managed": true,
            "outcome": "failed",
            "error": error,
        }),
    }
}

pub(crate) fn python_venv_results_text(results: &[Value]) -> String {
    let mut lines = vec!["Managed Python worker environments:".to_owned()];
    for result in results {
        lines.push(format!(
            "  {} · {}{}",
            result["worker"].as_str().unwrap_or("unknown"),
            result["outcome"].as_str().unwrap_or("unknown"),
            result["path"]
                .as_str()
                .map(|path| format!(" ({path})"))
                .unwrap_or_default()
        ));
        if let Some(error) = result["error"].as_str() {
            lines.push(format!("    {error}"));
        }
    }
    lines.join("\n")
}

pub(crate) async fn run_worker_venvs_command(
    paths: &MeaisPaths,
    worker: Option<String>,
    force: bool,
    json_output: bool,
) -> Result<()> {
    let profile = HardwareProfile::probe().ok();
    let backend = runtime_backend_for_profile(profile.as_ref());
    let venv_paths = paths.clone();
    let raw = tokio::task::spawn_blocking(move || {
        if let Some(worker) = worker {
            vec![(
                worker.clone(),
                ensure_worker_venv_with_force(&venv_paths, &worker, backend, force, |_, _| {})
                    .map_err(|error| error.to_string()),
            )]
        } else {
            ensure_worker_venvs_with_force(&venv_paths, backend, force, |_, _| {})
                .into_iter()
                .map(|(worker, result)| (worker, result.map_err(|error| error.to_string())))
                .collect()
        }
    })
    .await
    .map_err(|error| anyhow!("worker venv installer task failed: {error}"))?;
    let failed = raw.iter().any(|(_, result)| result.is_err());
    let results = raw
        .iter()
        .map(|(worker, result)| python_venv_result_json(worker, result.clone()))
        .collect::<Vec<_>>();
    let data = json!({
        "managed": true,
        "backend": backend.as_str(),
        "venvs": results,
    });
    emit(
        json_output,
        "models venvs",
        data,
        python_venv_results_text(&results),
    )?;
    if failed {
        Err(anyhow!(
            "one or more Python worker environments failed to install"
        ))
    } else {
        Ok(())
    }
}

async fn sd_cli_install(
    paths: &MeaisPaths,
    profile: Option<&HardwareProfile>,
) -> std::result::Result<std::path::PathBuf, String> {
    let mut errors = Vec::new();
    for backend in sd_cli_backend_candidates(profile) {
        match ensure_sd_cli_with_force(paths.tools(), backend, std::future::pending::<()>(), false)
            .await
        {
            Ok(path) => return Ok(path),
            Err(error) => errors.push(format!("{}: {error}", backend.as_str())),
        }
    }
    Err(errors.join("; "))
}

fn install_plan_text(plan: &FullSetupPlan, models: &FullModelPlan) -> String {
    let mut lines = vec!["Full runtime and model setup (dry run):".into()];
    for step in &plan.steps {
        lines.push(format!("{}: {}", step.name, step.action.as_str()));
        if let Some(reason) = &step.reason {
            lines.push(format!("  {reason}"));
        }
        if let Some(path) = &step.path {
            lines.push(format!("  Path: {}", path.display()));
        }
    }
    lines.push(model_plan_text(models));
    lines.push("No downloads started.".into());
    lines.join("\n")
}

fn model_plan_text(models: &FullModelPlan) -> String {
    let mut lines = vec!["Models (hardware selects primary presets only):".into()];
    for (heading, entries) in [
        ("Primary", models.primary.as_slice()),
        ("Auxiliary", models.auxiliary.as_slice()),
    ] {
        lines.push(format!("{heading}:"));
        for model in entries {
            lines.push(format!(
                "  {} · {} · {} · {} · {} · {}",
                model.id,
                model.purpose,
                if model.installed {
                    "installed"
                } else {
                    "missing"
                },
                model
                    .size_bytes
                    .map(|bytes| format!("{bytes} bytes"))
                    .unwrap_or_else(|| "size unknown".into()),
                if model.download_available {
                    "download available"
                } else {
                    "unavailable"
                },
                model.error.as_deref().unwrap_or("no error"),
            ));
        }
    }
    lines.join("\n")
}

fn model_result_text(data: &Value) -> String {
    let mut lines = vec!["Model downloads:".to_owned()];
    for model in data["models"].as_array().into_iter().flatten() {
        lines.push(format!(
            "  {} ({}) · {}",
            model["id"].as_str().unwrap_or("unknown"),
            model["group"].as_str().unwrap_or("unknown"),
            model["outcome"].as_str().unwrap_or("unknown"),
        ));
        if let Some(error) = model["error"].as_str() {
            lines.push(format!("    {error}"));
        }
    }
    lines.join("\n")
}
fn install_result_text(data: &Value) -> String {
    let mut lines = vec!["Full runtime and model setup:".into()];
    for component in data["components"].as_array().into_iter().flatten() {
        lines.push(format!(
            "{}: {}",
            component["name"].as_str().unwrap_or("unknown"),
            component["outcome"].as_str().unwrap_or("unknown")
        ));
        if let Some(path) = component["path"].as_str() {
            lines.push(format!("  Path: {path}"));
        }
        if let Some(error) = component["error"].as_str() {
            lines.push(format!("  {error}"));
        }
    }
    lines.push(model_result_text(data));
    lines.join("\n")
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
    } else if let Some(error) = data["detection_error"].as_str() {
        lines.push(format!("GPU: detection failed ({error})"));
    } else {
        lines.push("GPU: not probed for planning; CPU-only fallback recommendations".into());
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
    for (heading, field) in [("Primary", "primary"), ("Auxiliary", "auxiliary")] {
        lines.push(format!("{heading} model group:"));
        for model in data["model_groups"][field].as_array().into_iter().flatten() {
            lines.push(format!(
                "  {} · {} · {} · {} · {}{}",
                model["id"].as_str().unwrap_or("unknown"),
                model["purpose"].as_str().unwrap_or("unknown"),
                if model["installed"].as_bool().unwrap_or(false) {
                    "installed"
                } else {
                    "missing"
                },
                model["size_bytes"]
                    .as_u64()
                    .map(|size| format!("{size} bytes"))
                    .unwrap_or_else(|| "size unknown".into()),
                if model["download_available"].as_bool().unwrap_or(false) {
                    "available"
                } else {
                    "unavailable"
                },
                model["error"]
                    .as_str()
                    .map(|error| format!(" · {error}"))
                    .unwrap_or_default(),
            ));
        }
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
    lines.push("Runtime components:".into());
    for step in data["runtime_components"]["steps"]
        .as_array()
        .into_iter()
        .flatten()
    {
        lines.push(format!(
            "  {}: {}{}",
            step["name"].as_str().unwrap_or("unknown"),
            step["action"].as_str().unwrap_or("unknown"),
            step["reason"]
                .as_str()
                .map(|reason| format!(" ({reason})"))
                .unwrap_or_default()
        ));
    }
    lines.push("No downloads started.".into());
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use meais_core::full_setup::ModelGroup;
    use meais_core::setup::{recommend_for_vram, SetupModelPlan};

    fn offline_full_plan() -> FullModelPlan {
        meais_core::full_setup::full_model_plan_with(
            &recommend_for_vram(16 * 1024, 64 * 1024),
            |id, purpose| SetupModelPlan {
                id: id.into(),
                purpose: purpose.into(),
                installed: false,
                size_bytes: Some(1024),
                download_available: false,
                download_error: Some("offline fixture error".into()),
                files: Vec::new(),
            },
            meais_core::full_setup::unavailable_full_model_entry,
        )
    }

    #[test]
    fn dry_run_and_plan_text_include_every_model_group_without_downloads() {
        let models = offline_full_plan();
        let runtime = compute_full_setup_plan(&FullSetupStatuses::default());
        let dry_run = install_plan_text(&runtime, &models);
        assert!(dry_run.contains("Primary:"));
        assert!(dry_run.contains("Auxiliary:"));
        assert!(dry_run.contains("mirror-opus-mt-en-ru"));
        assert!(dry_run.contains("No downloads started."));
        assert!(dry_run.contains("offline fixture error"));

        let data = serde_json::to_value(&models).expect("serializable model groups");
        let text = plan_text(&json!({
            "hardware": null,
            "detection_error": "injected probe failure",
            "recommendation": recommend_for_vram(16 * 1024, 64 * 1024),
            "model_groups": data,
            "models": models.models().collect::<Vec<_>>(),
            "runtime_components": runtime,
        }));
        assert!(text.contains("Primary model group:"));
        assert!(text.contains("Auxiliary model group:"));
        assert!(text.contains("qwen3-4b-writer"));
        assert!(text.contains("Required by default dubbing"));
    }

    #[test]
    fn bundled_companion_set_and_venv_results_are_deterministic_offline() {
        let models = meais_core::full_setup::full_model_plan_with(
            &recommend_for_vram(16 * 1024, 64 * 1024),
            |id, purpose| SetupModelPlan {
                id: id.into(),
                purpose: purpose.into(),
                installed: false,
                size_bytes: Some(1024),
                download_available: true,
                download_error: None,
                files: Vec::new(),
            },
            meais_core::full_setup::unavailable_full_model_entry,
        );
        for required in [
            "zimage-turbo-training-adapter",
            "z-image-turbo-nsfw-base-lora",
        ] {
            assert!(models
                .models()
                .any(|model| model.id == required && model.download_available));
        }
        let tiger = models
            .models()
            .find(|model| model.id == "mirror-tiger-dnr")
            .expect("mirror-tiger-dnr listed");
        assert!(!tiger.download_available);

        let ready =
            python_venv_result_json("tts", Ok(std::path::PathBuf::from("/tmp/venv/bin/python")));
        assert_eq!(ready["outcome"], "ready");
        let failed = python_venv_result_json("images", Err("offline pip error".into()));
        assert_eq!(failed["outcome"], "failed");
        let text = python_venv_results_text(&[ready, failed]);
        assert!(text.contains("offline pip error"));
        assert!(text.contains("/tmp/venv/bin/python"));
    }

    #[test]
    fn unavailable_models_are_reported_without_failing_other_models() {
        let plan = FullModelPlan {
            primary: vec![FullModelPlanEntry {
                id: "first-unavailable".into(),
                group: ModelGroup::Primary,
                purpose: "injected failure".into(),
                installed: false,
                size_bytes: None,
                download_available: false,
                error: Some("offline source unavailable".into()),
                download_plan: None,
                files: Vec::new(),
            }],
            auxiliary: vec![FullModelPlanEntry {
                id: "later-installed".into(),
                group: ModelGroup::Auxiliary,
                purpose: "must still be visited".into(),
                installed: true,
                size_bytes: Some(1),
                download_available: true,
                error: None,
                download_plan: None,
                files: Vec::new(),
            }],
        };
        let runtime = tokio::runtime::Runtime::new().expect("test runtime");
        let directory = tempfile::tempdir().expect("temporary model paths");
        let (results, failed) = runtime.block_on(install_models(
            &MeaisPaths::from_home(directory.path()),
            &plan,
        ));
        assert!(
            !failed,
            "an explicitly unavailable catalog entry is skipped, not a download failure"
        );
        assert_eq!(results[0]["outcome"], "unavailable");
        assert_eq!(results[1]["outcome"], "already-installed");
        assert!(install_result_text(&json!({
            "components": [],
            "models": results,
        }))
        .contains("later-installed (auxiliary) · already-installed"));
    }
}
