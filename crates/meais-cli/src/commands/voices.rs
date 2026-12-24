use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::{Args, Subcommand};
use meais_books::audiobook::voice_training::{
    dataset_needs_preparation, default_tts_model_for_language, prepare_voice_dataset,
    register_voice_lora_in_mdl_store, VoicePrepareRequest, DEFAULT_BASE_MODEL,
    DEFAULT_RUSSIAN_TTS_MODEL,
};
use meais_core::gpu_lock::GpuLock;
use meais_core::mdl::types::{validate_model_id, ModelKind, MODEL_DESCRIPTOR_FILE};
use meais_core::mdl::{InstalledModel, ModelStore};
use meais_core::worker::{
    WorkerEnvelope, WorkerEvent, WorkerExitCode, WorkerMessage, WorkerRequest, WorkerSupervisor,
};
use meais_core::MeaisPaths;
use serde_json::{json, Value};

use super::python_worker_spec;
use crate::output::emit;

pub const DEFAULT_VOICE_TTS_MODEL: &str = DEFAULT_RUSSIAN_TTS_MODEL;
pub const DEFAULT_NON_RUSSIAN_TTS_MODEL: &str = DEFAULT_BASE_MODEL;
pub const DEFAULT_VOICE_ASR_MODEL: &str = "mirror-qwen3-asr-0.6b";

#[derive(Debug, Args)]
pub struct VoicesArgs {
    #[command(subcommand)]
    pub command: VoicesCommand,
}

#[derive(Debug, Subcommand)]
pub enum VoicesCommand {
    Prepare {
        #[arg(long, help = "Source audio file or directory")]
        input: PathBuf,
        #[arg(long, help = "Destination dataset directory")]
        output: PathBuf,
        #[arg(long, default_value = "ru")]
        language: String,
        #[arg(long, default_value_t = 6.0)]
        min_sec: f32,
        #[arg(long, default_value_t = 15.0)]
        max_sec: f32,
        #[arg(long, default_value_t = 8.0)]
        target_minutes: f32,
        #[arg(long, default_value = DEFAULT_VOICE_ASR_MODEL)]
        asr_model: String,
        #[arg(long)]
        force: bool,
    },
    Train {
        #[arg(long, help = "Voice LoRA model identifier in the MDL store")]
        id: String,
        #[arg(long)]
        name: String,
        #[arg(long)]
        notes: Option<String>,
        #[arg(long, help = "Prepared dataset directory or raw audio file/folder")]
        dataset: PathBuf,
        #[arg(long)]
        base_model: Option<String>,
        #[arg(
            long,
            help = "Training clip steps; defaults to at least 512 optimizer updates"
        )]
        steps: Option<u32>,
        #[arg(long, default_value = "ru")]
        language: String,
        #[arg(long)]
        auto_prepare: bool,
        #[arg(long, default_value = DEFAULT_VOICE_ASR_MODEL)]
        asr_model: String,
    },
    List,
}

pub async fn run(args: VoicesArgs, paths: &MeaisPaths, json_output: bool) -> Result<()> {
    match args.command {
        VoicesCommand::Prepare {
            input,
            output,
            language,
            min_sec,
            max_sec,
            target_minutes,
            asr_model,
            force,
        } => {
            prepare(
                paths,
                PrepareOptions {
                    input,
                    output,
                    language,
                    min_sec,
                    max_sec,
                    target_minutes,
                    asr_model,
                    force,
                },
                json_output,
            )
            .await
        }
        VoicesCommand::Train {
            id,
            name,
            notes,
            dataset,
            base_model,
            steps,
            language,
            auto_prepare,
            asr_model,
        } => {
            let base_model = base_model.unwrap_or_else(|| {
                let preferred = default_tts_model_for_language(&language);
                if preferred == DEFAULT_VOICE_TTS_MODEL
                    && ModelStore::new(paths.models())
                        .read_model(preferred)
                        .is_err()
                {
                    DEFAULT_NON_RUSSIAN_TTS_MODEL.into()
                } else {
                    preferred.into()
                }
            });
            train(
                paths,
                TrainOptions {
                    id,
                    name,
                    notes,
                    dataset,
                    base_model,
                    steps,
                    language,
                    auto_prepare,
                    asr_model,
                },
                json_output,
            )
            .await
        }
        VoicesCommand::List => list(paths, json_output),
    }
}

struct PrepareOptions {
    input: PathBuf,
    output: PathBuf,
    language: String,
    min_sec: f32,
    max_sec: f32,
    target_minutes: f32,
    asr_model: String,
    force: bool,
}

async fn prepare(paths: &MeaisPaths, options: PrepareOptions, json_output: bool) -> Result<()> {
    let request = VoicePrepareRequest {
        input_path: options.input.clone(),
        output_dir: options.output.clone(),
        language: options.language.clone(),
        min_sec: f64::from(options.min_sec),
        max_sec: f64::from(options.max_sec),
        target_minutes: f64::from(options.target_minutes),
        asr_model: options.asr_model.clone(),
        force: options.force,
        models_dir: Some(paths.models().to_path_buf()),
    };
    let result = tokio::task::spawn_blocking(move || prepare_voice_dataset(&request))
        .await
        .context("voice preparation task failed")?
        .context("preparing voice dataset")?;
    let human = format!(
        "Dataset directory: {}\nClips: {}\nTotal seconds: {:.2}\nTranscribed: {}\nSkipped (existing transcripts): {}\nMetadata: {}",
        result.output_dir.display(),
        result.clips_count,
        result.total_seconds,
        result.transcribed_count,
        result.skipped_count,
        result.metadata_csv.display()
    );
    let value = json!({
        "output_dir": result.output_dir,
        "input": options.input,
        "language": options.language,
        "min_sec": options.min_sec,
        "max_sec": options.max_sec,
        "target_minutes": options.target_minutes,
        "asr_model": options.asr_model,
        "force": options.force,
        "clips_count": result.clips_count,
        "total_seconds": result.total_seconds,
        "transcribed_count": result.transcribed_count,
        "skipped_count": result.skipped_count,
        "metadata_csv": result.metadata_csv,
        "clips": result.clips,
        "artifacts": result.artifacts,
    });
    emit(json_output, "voices prepare", value, human)
}

struct TrainOptions {
    id: String,
    name: String,
    notes: Option<String>,
    dataset: PathBuf,
    base_model: String,
    steps: Option<u32>,
    language: String,
    auto_prepare: bool,
    asr_model: String,
}

async fn train(paths: &MeaisPaths, options: TrainOptions, json_output: bool) -> Result<()> {
    validate_model_id(&options.id).context("validating --id")?;
    if options.name.trim().is_empty() {
        anyhow::bail!("--name must not be empty");
    }
    if options.steps == Some(0) {
        anyhow::bail!("--steps must be at least 1");
    }
    if !options.dataset.exists() {
        anyhow::bail!("--dataset {} does not exist", options.dataset.display());
    }

    let needs_preparation = options.auto_prepare
        || options.dataset.is_file()
        || dataset_needs_preparation(&options.dataset);
    let mut prepare_summary = None;
    let dataset_dir = if needs_preparation {
        let target = if options.dataset.is_dir() && directory_is_writable(&options.dataset) {
            options.dataset.clone()
        } else {
            paths.state().join("voice-datasets").join(&options.id)
        };
        let request = VoicePrepareRequest {
            input_path: options.dataset.clone(),
            output_dir: target.clone(),
            language: options.language.clone(),
            asr_model: options.asr_model.clone(),
            models_dir: Some(paths.models().to_path_buf()),
            ..VoicePrepareRequest::default()
        };
        let prepared = tokio::task::spawn_blocking(move || prepare_voice_dataset(&request))
            .await
            .context("dataset preparation task failed")?
            .context("preparing training dataset")?;
        let dir = prepared.output_dir.clone();
        prepare_summary = Some(prepared);
        dir
    } else {
        options.dataset.clone()
    };

    if !dataset_dir.is_dir() {
        anyhow::bail!("dataset directory {} does not exist", dataset_dir.display());
    }

    let work_root = paths.state().join("voice-adapters").join(&options.id);
    let adapter_output_dir = work_root.join("adapter");
    let training_manifest_path = work_root.join("voice-training-manifest.json");
    tokio::fs::create_dir_all(&adapter_output_dir)
        .await
        .with_context(|| format!("creating {}", adapter_output_dir.display()))?;

    let mut spec = python_worker_spec("books_worker.py");
    spec.tab = "books/voices".into();
    spec.model_id = Some(options.base_model.clone());
    spec.requires_gpu = true;
    spec.vram_mb = 12_288;
    spec.env.insert(
        "MEAIS_MODELS_DIR".into(),
        paths.models().to_string_lossy().into_owned(),
    );

    let worker_request = WorkerRequest {
        operation: "books.voice_train".into(),
        model_id: Some(options.base_model.clone()),
        input: json!({
            "dataset": dataset_dir.to_string_lossy().into_owned(),
            "output_dir": adapter_output_dir.to_string_lossy().into_owned(),
            "output_path": training_manifest_path.to_string_lossy().into_owned(),
            "voice_id": options.id,
            "voice_name": options.name,
            "notes": options.notes,
            "description": options.notes,
            "models_dir": paths.models().to_string_lossy().into_owned(),
            "base_model_id": options.base_model,
            "model_id": options.base_model,
            "steps": options.steps.unwrap_or(0),
            "language": options.language,
        }),
        parameters: Default::default(),
    };

    let supervisor = WorkerSupervisor::new(spec).with_gpu_lock(GpuLock::from_paths(paths));
    let output = run_train_worker(supervisor, worker_request).await?;
    let adapter_dir = output
        .get("adapter_dir")
        .and_then(Value::as_str)
        .map(PathBuf::from)
        .unwrap_or(adapter_output_dir);
    if !adapter_dir.is_dir() {
        anyhow::bail!(
            "voice training worker did not produce adapter directory {}",
            adapter_dir.display()
        );
    }

    let mdl_model_dir = register_voice_lora_in_mdl_store(
        paths.models(),
        &adapter_dir,
        &options.id,
        &options.name,
        options.notes.as_deref(),
        Some(&options.base_model),
    )
    .context("registering voice LoRA in MDL store")?;
    let store = ModelStore::new(paths.models());
    let descriptor = store
        .read_model(&options.id)
        .context("reading registered voice LoRA descriptor")?;
    descriptor
        .validate()
        .context("validating registered voice LoRA descriptor")?;
    let manifest_path = mdl_model_dir.join(MODEL_DESCRIPTOR_FILE);
    let steps_completed = output
        .get("steps_completed")
        .and_then(Value::as_u64)
        .unwrap_or_else(|| options.steps.map_or(0, u64::from));
    let final_loss = output.get("final_loss").and_then(Value::as_f64);

    let human = format!(
        "Voice ID: {}\nName: {}\nDataset directory: {}\nAdapter directory: {}\nMDL model directory: {}\nModel manifest: {}\nSteps completed: {}{}\nBase model: {}",
        options.id,
        options.name,
        dataset_dir.display(),
        adapter_dir.display(),
        mdl_model_dir.display(),
        manifest_path.display(),
        steps_completed,
        final_loss
            .map(|loss| format!("\nFinal loss: {loss:.6}"))
            .unwrap_or_default(),
        options.base_model,
    );
    let value = json!({
        "voice_id": options.id,
        "name": options.name,
        "notes": options.notes,
        "dataset_dir": dataset_dir,
        "prepared_dataset": needs_preparation,
        "prepare_result": prepare_summary,
        "adapter_dir": adapter_dir,
        "mdl_model_dir": mdl_model_dir,
        "manifest_path": manifest_path,
        "mdl_manifest_path": manifest_path,
        "training_manifest_path": training_manifest_path,
        "steps": options.steps,
        "steps_completed": steps_completed,
        "final_loss": final_loss,
        "base_model": options.base_model,
        "language": options.language,
        "asr_model": options.asr_model,
        "worker_output": output,
    });
    emit(json_output, "voices train", value, human)
}

fn directory_is_writable(directory: &Path) -> bool {
    fs_metadata_readonly(directory).is_some_and(|readonly| !readonly)
}

fn fs_metadata_readonly(directory: &Path) -> Option<bool> {
    std::fs::metadata(directory)
        .ok()
        .map(|metadata| metadata.permissions().readonly())
}

async fn run_train_worker(supervisor: WorkerSupervisor, request: WorkerRequest) -> Result<Value> {
    let mut handle = supervisor
        .spawn(WorkerEnvelope::request(request))
        .await
        .context("spawning voice training worker")?;
    let mut result = None;
    loop {
        match handle.recv().await {
            Some(WorkerEvent::Message(envelope)) => match envelope.message {
                WorkerMessage::Progress(_) => {}
                WorkerMessage::Result(value) => {
                    result = Some(value.output);
                }
                WorkerMessage::Error(error) => {
                    let _ = handle.cancel_and_wait().await;
                    anyhow::bail!("voice training failed ({}): {}", error.code, error.message);
                }
                WorkerMessage::Cancel(cancel) => {
                    let _ = handle.cancel_and_wait().await;
                    anyhow::bail!(
                        "voice training was cancelled: {}",
                        cancel.reason.unwrap_or_else(|| "worker cancelled".into())
                    );
                }
                WorkerMessage::Request(_) | WorkerMessage::Log(_) => {}
            },
            Some(WorkerEvent::Exited(code)) => {
                if code != WorkerExitCode::Ok && result.is_none() {
                    anyhow::bail!("voice training worker exited with code {}", code.code());
                }
                break;
            }
            None => break,
        }
    }
    result.ok_or_else(|| anyhow::anyhow!("voice training worker returned no result"))
}

fn is_voice_lora(entry: &InstalledModel) -> bool {
    let descriptor = &entry.descriptor;
    if !matches!(descriptor.kind, ModelKind::Lora | ModelKind::Tts) {
        return false;
    }
    let voice_tag = descriptor
        .tags
        .iter()
        .any(|tag| tag.eq_ignore_ascii_case("voice") || tag.eq_ignore_ascii_case("voice-lora"));
    let voice_metadata = descriptor.metadata.contains_key("voice_id");
    voice_tag || voice_metadata
}

fn list(paths: &MeaisPaths, json_output: bool) -> Result<()> {
    let installed = ModelStore::new(paths.models())
        .list_installed()
        .context("listing installed MDL models")?;
    let voices = installed
        .into_iter()
        .filter(is_voice_lora)
        .collect::<Vec<_>>();
    let human = if voices.is_empty() {
        "No registered voice LoRAs".to_owned()
    } else {
        let mut lines = vec!["VOICE ID\tNAME\tBASE MODEL\tMODEL DIR".to_owned()];
        for entry in &voices {
            let base_model = entry
                .descriptor
                .metadata
                .get("base_model")
                .and_then(Value::as_str)
                .unwrap_or("");
            lines.push(format!(
                "{}\t{}\t{}\t{}",
                entry.descriptor.id,
                entry.descriptor.name,
                base_model,
                entry.root.display()
            ));
        }
        lines.join("\n")
    };
    let records = voices
        .iter()
        .map(|entry| {
            let metadata = &entry.descriptor.metadata;
            json!({
                "voice_id": entry.descriptor.id,
                "id": entry.descriptor.id,
                "name": entry.descriptor.name,
                "description": entry.descriptor.description,
                "notes": metadata.get("notes").and_then(Value::as_str),
                "base_model": metadata.get("base_model").and_then(Value::as_str),
                "version": entry.descriptor.version,
                "kind": entry.descriptor.kind,
                "tags": entry.descriptor.tags,
                "model_dir": entry.root,
                "manifest_path": entry.root.join(MODEL_DESCRIPTOR_FILE),
            })
        })
        .collect::<Vec<_>>();
    emit(json_output, "voices list", records, human)
}

#[cfg(test)]
mod tests {
    use super::*;
    use meais_core::mdl::types::{LicenseInfo, ModelDescriptor, MODEL_SCHEMA};

    #[test]
    fn voice_lora_filter_matches_registered_voice_descriptors() {
        let mut descriptor = ModelDescriptor {
            schema: MODEL_SCHEMA.into(),
            id: "alice-voice".into(),
            name: "Alice".into(),
            version: "1.0.0".into(),
            description: None,
            kind: ModelKind::Lora,
            license: LicenseInfo {
                spdx: "Apache-2.0".into(),
                name: None,
                url: None,
            },
            files: vec![],
            tags: vec!["voice".into(), "lora".into(), "tts".into()],
            metadata: Default::default(),
        };
        let make_entry = |descriptor: ModelDescriptor| InstalledModel {
            root: PathBuf::from("/tmp/alice-voice"),
            descriptor,
            views: vec![],
        };
        assert!(is_voice_lora(&make_entry(descriptor.clone())));
        descriptor.tags.clear();
        assert!(!is_voice_lora(&make_entry(descriptor.clone())));
        descriptor.kind = ModelKind::Llm;
        descriptor.tags = vec!["voice".into()];
        assert!(!is_voice_lora(&make_entry(descriptor)));
    }
}
