use anyhow::{Context, Result};
use clap::{Args, Subcommand};
use meais_core::automode::HardwareCapacity;
use meais_core::hardware::HardwareProfile;
use meais_core::license_gate::LicenseGate;
use meais_core::mdl::{verify_file_sha256, ModelStore};
use meais_core::MeaisPaths;
use serde_json::json;

use crate::output::emit;

#[derive(Debug, Args)]
pub struct ModelsArgs {
    #[command(subcommand)]
    command: ModelsCommand,
}

#[derive(Debug, Subcommand)]
enum ModelsCommand {
    List,
    Verify {
        model_id: String,
    },
    Paths,
    /// Create or repair the managed Python worker virtual environments (images, tts, dubbing).
    Venvs {
        /// Restrict installation to one worker environment (images, tts, or dubbing).
        #[arg(long)]
        worker: Option<String>,
        /// Re-run dependency installation even when the venv already exists.
        #[arg(long, default_value_t = false)]
        force: bool,
    },
}

pub async fn run(args: ModelsArgs, paths: &MeaisPaths, json_output: bool) -> Result<()> {
    match args.command {
        ModelsCommand::List => {
            let installed = ModelStore::new(paths.models())
                .list_installed()
                .context("listing installed MDL models")?;
            let vram_gib = HardwareProfile::probe()
                .ok()
                .as_ref()
                .map(HardwareCapacity::from_profile)
                .map(|capacity| capacity.total_vram_gib)
                .unwrap_or(0.0);
            let human = if installed.is_empty() {
                "No installed MDL models".to_owned()
            } else {
                installed
                    .iter()
                    .map(|model| {
                        format!(
                            "{}\t{}\t{:?}\t{}\t{}\t{}",
                            model.descriptor.id,
                            model.descriptor.name,
                            model.descriptor.kind,
                            model.descriptor.version,
                            model.root.display(),
                            model.descriptor.fit(vram_gib).label()
                        )
                    })
                    .collect::<Vec<_>>()
                    .join("\n")
            };
            let records = installed
                .iter()
                .map(|model| {
                    json!({
                        "root": model.root,
                        "descriptor": model.descriptor,
                        "views": model.views,
                        "vram_fit": model.descriptor.fit(vram_gib).label(),
                        "vram_gib": vram_gib,
                    })
                })
                .collect::<Vec<_>>();
            emit(json_output, "models list", records, human)
        }
        ModelsCommand::Verify { model_id } => verify(paths, model_id, json_output).await,
        ModelsCommand::Paths => print_paths(paths, json_output),
        ModelsCommand::Venvs { worker, force } => {
            crate::commands::setup::run_worker_venvs_command(paths, worker, force, json_output)
                .await
        }
    }
}

async fn verify(paths: &MeaisPaths, model_id: String, json_output: bool) -> Result<()> {
    let store = ModelStore::new(paths.models());
    let descriptor = store
        .read_model(&model_id)
        .context("reading MDL descriptor")?;
    descriptor.validate().context("validating MDL descriptor")?;
    let root = store
        .resolve_model_path(&model_id)
        .context("resolving MDL root")?;
    let mut files = Vec::new();
    for file in descriptor.required_files() {
        let path = root.join(&file.path);
        let verified = verify_file_sha256(&path, &file.sha256)
            .await
            .with_context(|| format!("verifying {}", path.display()))?;
        files.push(json!({
            "path": path,
            "expected_sha256": file.sha256,
            "verified": verified,
            "expected_size": file.size_bytes,
            "actual_size": std::fs::metadata(&path).ok().map(|metadata| metadata.len()),
        }));
    }
    let verified = files.iter().all(|file| file["verified"] == true);
    let license_allowed = LicenseGate::default().allows(&descriptor.license.spdx);
    if !verified {
        anyhow::bail!("one or more required MDL checksums do not match");
    }
    let human = format!(
        "Model: {}\nRoot: {}\nRequired files: {}\nChecksums verified: {}\nLicense: {}\nLicense gate: {}",
        descriptor.id,
        root.display(),
        files.len(),
        verified,
        descriptor.license.spdx,
        license_allowed
    );
    emit(
        json_output,
        "models verify",
        json!({"descriptor": descriptor, "root": root, "files": files, "verified": verified, "license_allowed": license_allowed}),
        human,
    )
}

fn print_paths(paths: &MeaisPaths, json_output: bool) -> Result<()> {
    let value = paths_value(paths);
    let human = format!(
        "Home: {}\nModels: {}\nRuntime: {}\nCache: {}\nState: {}\nGPU lock: {}",
        paths.home().display(),
        paths.models().display(),
        paths.runtime().display(),
        paths.cache().display(),
        paths.state().display(),
        paths.gpu_lock_file().display()
    );
    emit(json_output, "models paths", value, human)
}

pub fn paths_value(paths: &MeaisPaths) -> serde_json::Value {
    json!({
        "home": paths.home(),
        "models": paths.models(),
        "runtime": paths.runtime(),
        "cache": paths.cache(),
        "state": paths.state(),
        "gpu_lock": paths.gpu_lock_file(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn models_venvs_subcommand_parses_worker_and_force() {
        #[derive(Debug, Parser)]
        struct Harness {
            #[command(subcommand)]
            command: ModelsCommand,
        }

        let parsed = Harness::try_parse_from(["models", "venvs"]).expect("default venvs");
        assert!(matches!(
            parsed.command,
            ModelsCommand::Venvs {
                worker: None,
                force: false
            }
        ));
        let parsed = Harness::try_parse_from(["models", "venvs", "--worker", "dubbing", "--force"])
            .expect("filtered venvs");
        assert!(matches!(
            parsed.command,
            ModelsCommand::Venvs {
                worker: Some(ref worker),
                force: true
            } if worker == "dubbing"
        ));
    }
}
