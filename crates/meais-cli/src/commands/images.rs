use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use clap::{Args, Subcommand};
use ed25519_dalek::VerifyingKey;
use meais_core::gpu_lock::GpuLock;
use meais_core::license_gate::LicenseGate;
use meais_core::worker::{
    WorkerEnvelope, WorkerEvent, WorkerExitCode, WorkerMessage, WorkerRequest, WorkerSupervisor,
};
use meais_core::MeaisPaths;
use meais_images::canvas::{
    enhance_prompt_with_sidecar, CanvasJobSpec, CanvasWorkerBridge, OutputFormat,
    PromptEnhanceRequest,
};
use meais_images::forge::lora_record::{verify_lora_file_hash, LoraRecord};
use meais_images::forge::{
    forge_validation_rows, scan_dataset, AutoDatasetBridge, BaseModelKind, DatasetMode,
    LoraMergeConfig, LoraMergeContentRating, LoraMergeInput, LoraTrainingConfig, LoraTrainingMode,
    PrepareDatasetConfig, PrepareDatasetResponse, QualityGateConfig, ValidationRow,
    ValidationStatus,
};
use meais_images::policy::{AdultContext, WorkerAgeEstimator, PLANNED_AGE_ESTIMATOR};
use meais_images::CancellationToken;
use serde_json::json;

use crate::output::emit;

#[derive(Debug, Args)]
pub struct ImagesArgs {
    #[command(subcommand)]
    command: ImagesCommand,
}

#[derive(Debug, Subcommand)]
enum ImagesCommand {
    Canvas {
        prompt: String,
        #[arg(long, default_value = "")]
        negative_prompt: String,
        #[arg(long, default_value_t = 1024)]
        width: u32,
        #[arg(long, default_value_t = 1024)]
        height: u32,
        #[arg(long)]
        seed: Option<u64>,
        #[arg(long, default_value_t = 8)]
        steps: u32,
        #[arg(long, default_value_t = 1.0)]
        cfg: f32,
        #[arg(long, default_value = "euler")]
        sampler: String,
        #[arg(long, default_value = meais_images::canvas::DEFAULT_BASE_MODEL_ID)]
        model_id: String,
        #[arg(long, requires = "lora", default_value_t = 1.0)]
        lora_scale: f32,
        #[arg(long)]
        lora: Option<PathBuf>,
        #[arg(long, requires = "base_lora", default_value_t = 1.0)]
        base_lora_scale: f32,
        #[arg(long)]
        base_lora: Option<PathBuf>,
        #[arg(long)]
        nsfw: bool,
        #[arg(long)]
        signed_provenance: bool,
        /// Execute images_worker.py; by default only validate and print the plan.
        #[arg(long)]
        execute: bool,
        /// Write the generated image here. Requires --execute and starts no GPU work in plan mode.
        #[arg(long, requires = "execute")]
        output: Option<PathBuf>,
        /// Polish the prompt with the local LLM (unloaded from VRAM before image generation).
        #[arg(long)]
        enhance_prompt: bool,
        #[arg(long, default_value = "en")]
        enhance_target_lang: String,
        #[arg(long)]
        enhance_style: Option<String>,
        #[arg(long, default_value = meais_chat_engine::DEFAULT_MODEL_ID)]
        llm_model: String,
    },
    TrainLora(TrainLoraArgs),
    PrepareDataset(PrepareDatasetArgs),
    MergeLora(MergeLoraArgs),
    EnhancePrompt {
        prompt: String,
        #[arg(long, default_value = "en")]
        target_lang: String,
        #[arg(long)]
        style: Option<String>,
        #[arg(long)]
        suggest_negative: bool,
        #[arg(long, default_value = meais_chat_engine::DEFAULT_MODEL_ID)]
        llm_model: String,
        #[arg(long)]
        offline_fallback: bool,
        #[arg(long)]
        nsfw: bool,
    },
    Forge(ForgeArgs),
}

#[derive(Debug, Args)]
struct TrainLoraArgs {
    #[arg(long)]
    dataset: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(long)]
    trigger: String,
    #[arg(long, default_value_t = 1000)]
    steps: u32,
    #[arg(long)]
    rank: Option<u32>,
    #[arg(long)]
    lr: Option<f64>,
    #[arg(long)]
    base_lora: Option<PathBuf>,
    #[arg(long, requires = "base_lora", default_value_t = 1.0)]
    base_lora_scale: f32,
    #[arg(long)]
    checkpoint_every: Option<u32>,
    #[arg(long, value_parser = parse_dataset_resolution)]
    resolution: Option<u32>,
    #[arg(long, default_value = meais_images::canvas::DEFAULT_BASE_MODEL_ID)]
    model_id: String,
    #[arg(long)]
    nsfw: bool,
    #[arg(long)]
    execute: bool,
}

impl TrainLoraArgs {
    fn request(&self) -> Result<WorkerRequest> {
        if !self.dataset.is_dir() {
            anyhow::bail!(
                "training dataset must exist and be a directory: {}",
                self.dataset.display()
            );
        }
        if self.trigger.trim().is_empty() {
            anyhow::bail!("--trigger must not be empty");
        }
        if self.steps == 0 || self.rank == Some(0) || self.checkpoint_every == Some(0) {
            anyhow::bail!("--steps, --rank, and --checkpoint-every must be greater than zero");
        }
        if self
            .lr
            .is_some_and(|value| !value.is_finite() || value <= 0.0)
        {
            anyhow::bail!("--lr must be a finite positive number");
        }
        if !self.base_lora_scale.is_finite() || self.base_lora_scale <= 0.0 {
            anyhow::bail!("--base-lora-scale must be a finite positive number");
        }
        if self.base_lora.as_ref().is_some_and(|path| !path.is_file()) {
            anyhow::bail!("--base-lora must name an existing file");
        }
        if let Some(parent) = self
            .output
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
        {
            if !parent.is_dir() {
                anyhow::bail!(
                    "training output directory must already exist: {}",
                    parent.display()
                );
            }
        }
        BaseModelKind::custom(&self.model_id).context("validating model id")?;
        let mut config = serde_json::Map::from_iter([
            ("dataset_root".into(), json!(self.dataset)),
            ("output_path".into(), json!(self.output)),
            ("trigger_word".into(), json!(self.trigger)),
            ("steps".into(), json!(self.steps)),
            ("nsfw_enabled".into(), json!(self.nsfw)),
        ]);
        if let Some(rank) = self.rank {
            config.insert("rank".into(), json!(rank));
        }
        if let Some(lr) = self.lr {
            config.insert("learning_rate".into(), json!(lr));
        }
        if self.base_lora.is_some() {
            config.insert("base_lora_path".into(), json!(self.base_lora));
            config.insert("base_lora_scale".into(), json!(self.base_lora_scale));
        }
        if let Some(checkpoint_every) = self.checkpoint_every {
            config.insert("checkpoint_every".into(), json!(checkpoint_every));
        }
        if let Some(resolution) = self.resolution {
            config.insert("resolution".into(), json!(resolution));
        }
        if self.model_id == "z-image-turbo" || self.model_id.starts_with("z-image-turbo-") {
            if let Some(adapter) = meais_images::forge::resolve_zimage_turbo_training_adapter(
                crate::MeaisPaths::resolve()?.models(),
            ) {
                config.insert("training_adapter_path".into(), json!(adapter));
            }
        }
        Ok(WorkerRequest {
            operation: "forgecraft.forge.train_lora".into(),
            model_id: Some(self.model_id.clone()),
            input: json!({"config": config}),
            parameters: Default::default(),
        })
    }
}

#[derive(Debug, Args)]
struct PrepareDatasetArgs {
    #[arg(long)]
    input: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(long)]
    trigger: String,
    #[arg(long, default_value_t = 768, value_parser = parse_dataset_resolution)]
    resolution: u32,
    #[arg(long)]
    nsfw: bool,
    /// Execute images_worker.py; by default only validate and print the preparation plan.
    #[arg(long)]
    execute: bool,
}

impl PrepareDatasetArgs {
    fn config(&self) -> Result<PrepareDatasetConfig> {
        if !self.input.is_dir() {
            anyhow::bail!(
                "input photos directory must exist and be a directory: {}",
                self.input.display()
            );
        }
        let config = PrepareDatasetConfig {
            input_dir: self.input.clone(),
            output_dir: self.output.clone(),
            trigger_token: self.trigger.trim().to_owned(),
            resolution: self.resolution,
            nsfw_enabled: self.nsfw,
            blur_threshold: None,
            dedup_threshold: None,
            min_dimension: None,
            captioner_model_path: None,
        };
        config.validate()?;
        Ok(config)
    }
}

#[cfg(test)]
impl PrepareDatasetArgs {
    fn request(&self) -> anyhow::Result<WorkerRequest> {
        self.config()?.worker_request().map_err(anyhow::Error::new)
    }
}

fn parse_dataset_resolution(value: &str) -> std::result::Result<u32, String> {
    match value {
        "512" => Ok(512),
        "768" => Ok(768),
        "1024" => Ok(1024),
        _ => Err("resolution must be 512, 768, or 1024".into()),
    }
}

#[derive(Debug, Args)]
struct MergeLoraArgs {
    /// LoRA input as PATH or PATH=WEIGHT. Repeat at least twice.
    #[arg(long, value_name = "PATH[=WEIGHT]", value_parser = parse_lora_merge_input, required = true)]
    lora: Vec<LoraMergeInput>,
    #[arg(long)]
    output: PathBuf,
    #[arg(long, default_value_t = 16)]
    rank: u32,
    #[arg(long)]
    alpha: Option<u32>,
    #[arg(long)]
    name: Option<String>,
    #[arg(long, default_value = "auto", value_parser = ["auto", "sfw", "nsfw"])]
    content_rating: String,
    /// Execute images_worker.py; by default only validate and print the merge plan.
    #[arg(long)]
    execute: bool,
}

impl MergeLoraArgs {
    fn config(&self) -> Result<LoraMergeConfig> {
        let content_rating = match self.content_rating.as_str() {
            "auto" => LoraMergeContentRating::Auto,
            "sfw" => LoraMergeContentRating::Sfw,
            "nsfw" => LoraMergeContentRating::Nsfw,
            _ => unreachable!("clap validates the merge content rating"),
        };
        Ok(LoraMergeConfig {
            loras: self.lora.clone(),
            output_path: self.output.clone(),
            rank: self.rank,
            alpha: self.alpha,
            name: self.name.clone(),
            content_rating,
        })
    }

    fn request(&self) -> Result<WorkerRequest> {
        self.config()?.worker_request().map_err(anyhow::Error::new)
    }
}

fn parse_lora_merge_input(value: &str) -> std::result::Result<LoraMergeInput, String> {
    let (path, weight) = match value.rsplit_once('=') {
        Some((path, weight)) => {
            let weight = weight
                .parse::<f64>()
                .map_err(|_| format!("invalid LoRA weight `{weight}`"))?;
            (path, weight)
        }
        None => (value, 1.0),
    };
    if path.trim().is_empty() {
        return Err("LoRA input path must not be empty".into());
    }
    if !weight.is_finite() {
        return Err("LoRA weight must be finite".into());
    }
    Ok(LoraMergeInput::new(path, weight))
}

#[derive(Debug, Args)]
struct ForgeArgs {
    #[command(subcommand)]
    command: Option<ForgeCommand>,
    #[arg(value_name = "RECORD")]
    record: Option<PathBuf>,
    #[arg(long, help = "Trusted Ed25519 public key as 64 hexadecimal characters")]
    public_key: Option<String>,
    #[arg(long, help = "LoRA weights used for a SHA-256 integrity check")]
    lora: Option<PathBuf>,
    #[arg(long, default_value = "NOASSERTION")]
    license_spdx: String,
}

#[derive(Debug, Subcommand)]
enum ForgeCommand {
    Check(ForgeCheckArgs),
}

#[derive(Debug, Args)]
struct ForgeCheckArgs {
    #[arg(long)]
    dataset: Option<PathBuf>,
    #[arg(long)]
    output: Option<PathBuf>,
    #[arg(long)]
    model_age: Option<u8>,
    #[arg(long, default_value = "new", value_parser = ["new", "continue", "correct", "make_censored", "make_uncensored"])]
    mode: String,
    #[arg(long, default_value = "simple", value_parser = ["simple", "expert"])]
    dataset_mode: String,
    #[arg(long, help = "Evaluate the restricted-adult policy even in new mode")]
    nsfw: bool,
    #[arg(long)]
    source_lora: Option<PathBuf>,
    #[arg(long)]
    base_model: Option<String>,
}

pub async fn run(args: ImagesArgs, paths: &MeaisPaths, json_output: bool) -> Result<()> {
    match args.command {
        ImagesCommand::Canvas {
            prompt,
            negative_prompt,
            width,
            height,
            seed,
            steps,
            cfg,
            sampler,
            model_id,
            lora,
            lora_scale,
            base_lora,
            base_lora_scale,
            nsfw,
            signed_provenance,
            execute,
            output,
            enhance_prompt,
            enhance_target_lang,
            enhance_style,
            llm_model,
        } => {
            let prompt = if enhance_prompt {
                let req = PromptEnhanceRequest {
                    prompt,
                    target_lang: enhance_target_lang,
                    style: enhance_style,
                    suggest_negative: false,
                    model_id: llm_model,
                    offline_fallback: false,
                    nsfw_enabled: nsfw,
                };
                enhance_prompt_with_sidecar(&req, paths)
                    .await
                    .context("enhancing Canvas prompt with local LLM before GPU generation")?
                    .enhanced_prompt
            } else {
                prompt
            };
            let mut job = CanvasJobSpec::new(prompt);
            job.negative_prompt = negative_prompt;
            job.width = width;
            job.height = height;
            if let Some(seed) = seed {
                job.seed = seed;
            }
            job.sampler.steps = steps;
            job.sampler.guidance_scale = cfg;
            job.sampler.sampler_name = sampler;
            job.base_model_id = model_id;
            job.lora_path = lora;
            if job.lora_path.is_some() {
                job.lora_scale = Some(lora_scale);
            }
            job.base_lora_path = base_lora;
            if job.base_lora_path.is_some() {
                job.base_lora_scale = Some(base_lora_scale);
            }
            job.metadata = signed_provenance;
            job.nsfw_enabled = nsfw;
            job.output_format = OutputFormat::Webp;
            if let Some(path) = &output {
                job.parameters.insert(
                    "output_path".into(),
                    serde_json::to_value(path).context("serializing Canvas output path")?,
                );
            }
            job.validate()
                .context("validating Canvas generation plan")?;
            let output_path = job.output_path("canvas-output");
            if execute {
                job.parameters
                    .entry("output_path".into())
                    .or_insert_with(|| {
                        serde_json::to_value(&output_path).expect("Canvas output paths serialize")
                    });
                let result = execute_canvas(&job, paths).await?;
                let result_path = output.unwrap_or(output_path);
                let value = json!({
                    "job": job,
                    "output_path": result_path,
                    "worker_output": result.output,
                    "artifacts": result.artifacts,
                });
                return emit(
                    json_output,
                    "images canvas",
                    value,
                    format!("Canvas image: {}", result_path.display()),
                );
            }
            let human = format!(
                "Canvas job: {}\nModel: {}\nPrompt: {}\nDimensions: {} × {}\nSteps: {} · CFG: {}\nSeed: {}\nSampler: {}\nSigned provenance: {}\nPlanned output: {}",
                job.id,
                job.base_model_id,
                job.prompt,
                job.width,
                job.height,
                job.sampler.steps,
                job.sampler.guidance_scale,
                job.seed,
                job.sampler.sampler_name,
                job.metadata,
                output_path.display()
            );
            emit(
                json_output,
                "images canvas",
                json!({"job": job, "output_path": output_path, "valid": true}),
                human,
            )
        }
        ImagesCommand::TrainLora(args) => {
            let request = args.request()?;
            let human = format!(
                "Training LoRA with {} steps\nDataset: {}\nOutput: {}\nTrigger: {}\nModel: {}\nExecute: {}",
                args.steps,
                args.dataset.display(),
                args.output.display(),
                args.trigger,
                args.model_id,
                args.execute
            );
            if args.execute {
                let output =
                    execute_train_lora(request, &args.model_id, paths, json_output).await?;
                emit(
                    json_output,
                    "images train-lora",
                    json!({"result": output}),
                    human,
                )
            } else {
                emit(
                    json_output,
                    "images train-lora",
                    json!({"request": request, "valid": true, "execute": false}),
                    human,
                )
            }
        }
        ImagesCommand::PrepareDataset(args) => {
            let config = args.config()?;
            let request = config.worker_request()?;
            let human = format!(
                "Preparing dataset at {}\nInput: {}\nOutput: {}\nTrigger: {}\nNSFW enabled: {}\nExecute: {}",
                config.resolution,
                config.input_dir.display(),
                config.output_dir.display(),
                config.trigger_token,
                config.nsfw_enabled,
                args.execute
            );
            if args.execute {
                let response = execute_prepare_dataset(config, paths).await?;
                let human_result = format_prepare_dataset_summary(&response);
                emit(
                    json_output,
                    "images prepare-dataset",
                    serde_json::to_value(&response)
                        .context("serializing prepared dataset report")?,
                    human_result,
                )
            } else {
                emit(
                    json_output,
                    "images prepare-dataset",
                    json!({"request": request, "valid": true, "execute": false}),
                    human,
                )
            }
        }
        ImagesCommand::MergeLora(args) => {
            let request = args.request()?;
            let human = format!(
                "Merging {} LoRAs\nOutput: {}\nRank: {}\nContent rating: {}\nExecute: {}",
                args.lora.len(),
                args.output.display(),
                args.rank,
                args.content_rating,
                args.execute
            );
            if args.execute {
                let output = execute_merge_lora(request, paths, json_output).await?;
                emit(
                    json_output,
                    "images merge-lora",
                    json!({"result": output}),
                    human,
                )
            } else {
                emit(
                    json_output,
                    "images merge-lora",
                    json!({"request": request, "valid": true, "execute": false}),
                    human,
                )
            }
        }
        ImagesCommand::EnhancePrompt {
            prompt,
            target_lang,
            style,
            suggest_negative,
            llm_model,
            offline_fallback,
            nsfw,
        } => {
            let req = PromptEnhanceRequest {
                prompt,
                target_lang,
                style,
                suggest_negative,
                model_id: llm_model,
                offline_fallback,
                nsfw_enabled: nsfw,
            };
            let result = enhance_prompt_with_sidecar(&req, paths)
                .await
                .context("enhancing prompt with local LLM sidecar")?;
            let mut human = format!("Prompt: {}", result.enhanced_prompt);
            if let Some(negative) = &result.negative_prompt {
                human.push_str(&format!("\nNegative prompt: {negative}"));
            }
            if let Some(warning) = &result.warning {
                human.push_str(&format!("\nWarning: {warning}"));
            }
            human.push_str(&format!("\nUsed LLM: {}", result.used_llm));
            emit(
                json_output,
                "images enhance-prompt",
                serde_json::to_value(&result).context("serializing enhanced prompt result")?,
                human,
            )
        }
        ImagesCommand::Forge(args) => match args.command {
            Some(ForgeCommand::Check(check)) => check_forge(check, paths, json_output),
            None => verify_forge(
                args.record
                    .ok_or_else(|| anyhow::anyhow!("a LoRA RECORD path or `check` is required"))?,
                args.public_key,
                args.lora,
                args.license_spdx,
                json_output,
            ),
        },
    }
}

fn check_forge(args: ForgeCheckArgs, paths: &MeaisPaths, json_output: bool) -> Result<()> {
    let mut config = LoraTrainingConfig::new(
        args.dataset.clone().unwrap_or_default(),
        args.output.clone().unwrap_or_default(),
    );
    config.mode = match args.mode.as_str() {
        "new" => LoraTrainingMode::New,
        "continue" => LoraTrainingMode::Continue,
        "correct" => LoraTrainingMode::Correct,
        "make_censored" => LoraTrainingMode::MakeCensored,
        "make_uncensored" => LoraTrainingMode::MakeUncensored,
        _ => unreachable!("clap validates the training mode"),
    };
    config.dataset_mode = if args.dataset_mode == "expert" {
        DatasetMode::Expert
    } else {
        DatasetMode::Simple
    };
    config.model_age = args.model_age;
    config.nsfw_enabled = args.nsfw;
    config.adult_context = if args.nsfw || config.mode == LoraTrainingMode::MakeUncensored {
        AdultContext::Sexual
    } else {
        AdultContext::General
    };
    if let Some(source) = args.source_lora {
        config.source_lora = source;
    }
    if let Some(model) = args.base_model {
        config.base_model = BaseModelKind::custom(model).context("validating base model")?;
    }
    meais_images::forge::apply_automatic_training_adapter(&mut config, paths.models());

    let (dataset, scan_error) = match scan_dataset(&config.dataset_root, config.dataset_mode) {
        Ok(dataset) => (Some(dataset), None),
        Err(error) => (None, Some(error.to_string())),
    };
    let likeness = QualityGateConfig::default();
    let mut checks = forge_validation_rows(&config, &likeness, dataset.as_ref(), true);
    if let Some(error) = &scan_error {
        if let Some(row) = checks.iter_mut().find(|row| row.label == "Dataset scan") {
            *row = ValidationRow::new("Dataset scan", ValidationStatus::Fail)
                .reason(error)
                .fix_hint("Choose an existing readable dataset directory.");
        }
    }
    let valid = checks
        .iter()
        .all(|row| row.status != ValidationStatus::Fail);
    let data = json!({
        "config": config,
        "dataset": dataset,
        "checks": checks,
        "valid": valid,
        "scan_error": scan_error,
    });
    emit(
        json_output,
        "images forge check",
        data,
        checklist_text(&checks, valid),
    )
}

fn checklist_text(checks: &[ValidationRow], valid: bool) -> String {
    let mut output = checks
        .iter()
        .map(|row| {
            let mut line = format!("{}\t{}", row.status.label().to_ascii_uppercase(), row.label);
            if let Some(reason) = &row.reason {
                line.push_str(&format!(": {reason}"));
            }
            if let Some(hint) = &row.fix_hint {
                line.push_str(&format!("\n    Fix: {hint}"));
            }
            line
        })
        .collect::<Vec<_>>()
        .join("\n");
    output.push_str(if valid {
        "\nValidation has no failures."
    } else {
        "\nValidation failed."
    });
    output
}

fn verify_forge(
    record: PathBuf,
    public_key: Option<String>,
    lora: Option<PathBuf>,
    license_spdx: String,
    json_output: bool,
) -> Result<()> {
    let record_value = LoraRecord::read_from(&record).context("reading LoRA record")?;
    let signature_verified = public_key
        .as_deref()
        .map(|key| {
            let key = decode_verifying_key(key)?;
            record_value
                .verify(&key)
                .context("verifying LoRA signature")
        })
        .transpose()?
        .map(|()| true);
    let hash_verified = lora
        .as_ref()
        .map(|path| verify_lora_file_hash(&record_value, path))
        .transpose()
        .context("verifying LoRA file hash")?;
    let license_allowed = LicenseGate::default().allows(&license_spdx);
    let identity_allowed =
        !record_value.real_person || record_value.real_person_permission_confirmed;
    let policy_allowed = signature_verified == Some(true)
        && hash_verified != Some(false)
        && license_allowed
        && identity_allowed;
    let human = format!(
        "Record: {}\nSchema: {}\nBase model: {}\nTrigger: {}\nSignature verified: {}\nFile hash verified: {}\nLicense gate: {}\nIdentity gate: {}\nPolicy gate: {}",
        record_value.record_id,
        record_value.schema,
        record_value.base_model_id,
        record_value.subject_trigger,
        display_check(signature_verified),
        display_check(hash_verified),
        license_allowed,
        identity_allowed,
        policy_allowed
    );
    emit(
        json_output,
        "images forge",
        json!({
            "record": record_value,
            "signature_verified": signature_verified,
            "hash_verified": hash_verified,
            "license_allowed": license_allowed,
            "identity_allowed": identity_allowed,
            "policy_allowed": policy_allowed,
            "age_estimator": PLANNED_AGE_ESTIMATOR,
        }),
        human,
    )
}

fn decode_verifying_key(value: &str) -> Result<VerifyingKey> {
    let bytes = hex::decode(value.trim()).context("decoding Ed25519 public key")?;
    let bytes: [u8; 32] = bytes
        .try_into()
        .map_err(|_| anyhow::anyhow!("Ed25519 public key must contain 32 bytes"))?;
    VerifyingKey::from_bytes(&bytes).context("parsing Ed25519 public key")
}

fn display_check(value: Option<bool>) -> &'static str {
    match value {
        Some(true) => "yes",
        Some(false) => "no",
        None => "not requested",
    }
}

async fn execute_canvas(
    job: &CanvasJobSpec,
    paths: &MeaisPaths,
) -> Result<meais_images::canvas::CanvasJobResult> {
    let output_path = job
        .parameters
        .get("output_path")
        .and_then(serde_json::Value::as_str)
        .context("Canvas execution requires an output path")?;
    let parent = std::path::Path::new(output_path)
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty());
    if let Some(parent) = parent {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating Canvas output directory {}", parent.display()))?;
    }
    let mut worker = super::python_worker_spec("images_worker.py");
    worker.env.insert(
        "MEAIS_MODELS_DIR".into(),
        paths.models().to_string_lossy().into_owned(),
    );
    let bridge = CanvasWorkerBridge::new(
        worker,
        &job.base_model_id,
        GpuLock::from_paths(paths),
        Arc::new(
            WorkerAgeEstimator::new(super::python_worker_spec("images_worker.py"))
                .with_models_dir(paths.models().to_path_buf()),
        ),
    );
    bridge
        .run_job(job, None, CancellationToken::new())
        .await
        .context("executing Canvas generation through images_worker.py")
}

async fn execute_train_lora(
    request: WorkerRequest,
    model_id: &str,
    paths: &MeaisPaths,
    json_output: bool,
) -> Result<serde_json::Value> {
    execute_lora_worker(
        request,
        Some(model_id),
        "images train-lora progress",
        paths,
        json_output,
    )
    .await
}

async fn execute_prepare_dataset(
    config: PrepareDatasetConfig,
    paths: &MeaisPaths,
) -> Result<PrepareDatasetResponse> {
    let mut spec = super::python_worker_spec("images_worker.py");
    spec.env.insert(
        "MEAIS_MODELS_DIR".into(),
        paths.models().to_string_lossy().into_owned(),
    );
    let bridge = AutoDatasetBridge::new(spec);
    let (progress_tx, mut progress_rx) =
        tokio::sync::mpsc::unbounded_channel::<meais_core::worker::WorkerProgress>();
    let printer = tokio::spawn(async move {
        while let Some(progress) = progress_rx.recv().await {
            eprintln!(
                "{:.1}% {}",
                progress.fraction * 100.0,
                progress
                    .message
                    .as_deref()
                    .or(progress.stage.as_deref())
                    .unwrap_or("")
            );
        }
    });
    let result = bridge
        .prepare_dataset(&config, Some(progress_tx), CancellationToken::new())
        .await;
    let _ = printer.await;
    result.context("executing dataset preparation through images_worker.py")
}

fn format_prepare_dataset_summary(response: &PrepareDatasetResponse) -> String {
    let rejected = &response.rejected_breakdown;
    let mut summary = format!(
        "Prepared dataset in {}\nScanned: {} · Accepted: {} · Rejected: {}\nRejected breakdown: blurry={} duplicate={} low_res={} corrupt={} outlier_face={}",
        response.output_dir.display(),
        response.total_scanned,
        response.accepted_count,
        response.rejected_count,
        rejected.blurry,
        rejected.duplicate,
        rejected.low_res,
        rejected.corrupt,
        rejected.outlier_face,
    );
    if response.nsfw_enabled {
        let clothing = &response.clothing_breakdown;
        summary.push_str(&format!(
            "\nClothing: clothed={} unclothed={} partial={} unknown={}",
            clothing.clothed, clothing.unclothed, clothing.partial, clothing.unknown
        ));
    }
    if !response.report_path.as_os_str().is_empty() {
        summary.push_str(&format!("\nReport: {}", response.report_path.display()));
    }
    summary
}

async fn execute_merge_lora(
    request: WorkerRequest,
    paths: &MeaisPaths,
    json_output: bool,
) -> Result<serde_json::Value> {
    execute_lora_worker(
        request,
        None,
        "images merge-lora progress",
        paths,
        json_output,
    )
    .await
}

async fn execute_lora_worker(
    request: WorkerRequest,
    model_id: Option<&str>,
    progress_command: &'static str,
    paths: &MeaisPaths,
    json_output: bool,
) -> Result<serde_json::Value> {
    let mut spec = super::python_worker_spec("images_worker.py");
    spec.env.insert(
        "MEAIS_MODELS_DIR".into(),
        paths.models().to_string_lossy().into_owned(),
    );
    let operation = request.operation.clone();
    let supervisor = WorkerSupervisor::new(spec).with_gpu_lock(GpuLock::from_paths(paths));
    let mut handle = supervisor.spawn(WorkerEnvelope::request(request)).await?;
    let mut output = None;
    while let Some(event) = handle.recv().await {
        match event {
            WorkerEvent::Message(envelope) => match envelope.message {
                WorkerMessage::Progress(progress) => {
                    if json_output {
                        crate::output::emit(
                            true,
                            progress_command,
                            serde_json::json!({
                                "operation": &operation,
                                "progress": progress,
                            }),
                            "",
                        )?;
                    } else {
                        println!(
                            "{:.1}% {}",
                            progress.fraction * 100.0,
                            progress
                                .message
                                .as_deref()
                                .or(progress.stage.as_deref())
                                .unwrap_or("")
                        );
                    }
                }
                WorkerMessage::Log(log) => eprintln!("LoRA worker: {}", log.message),
                WorkerMessage::Result(result) => {
                    output = Some(json!({"output": result.output, "artifacts": result.artifacts}));
                }
                WorkerMessage::Error(error) => {
                    anyhow::bail!("LoRA worker {}: {}", error.code, error.message)
                }
                WorkerMessage::Cancel(cancel) => {
                    anyhow::bail!(
                        "LoRA worker cancelled: {}",
                        cancel.reason.unwrap_or_default()
                    )
                }
                WorkerMessage::Request(_) => {
                    anyhow::bail!("LoRA worker emitted an unexpected request")
                }
            },
            WorkerEvent::Exited(code) => match code {
                WorkerExitCode::Ok => return output.context("LoRA worker exited without a result"),
                WorkerExitCode::Cancelled => anyhow::bail!("LoRA operation was cancelled"),
                code => {
                    let model = model_id.map(|id| format!(" for {id}")).unwrap_or_default();
                    anyhow::bail!("LoRA worker exited with code {}{model}", code.code())
                }
            },
        }
    }
    anyhow::bail!("LoRA worker event stream ended unexpectedly")
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn canvas_execution_requires_explicit_flag() {
        let cli = crate::Cli::try_parse_from([
            "meais",
            "images",
            "canvas",
            "A watercolor landscape",
            "--execute",
            "--output",
            "canvas.png",
        ])
        .unwrap();
        let crate::Command::Images(ImagesArgs {
            command: ImagesCommand::Canvas {
                execute, output, ..
            },
        }) = cli.command
        else {
            panic!("expected a canvas command");
        };
        assert!(execute);
        assert_eq!(output.as_deref(), Some(std::path::Path::new("canvas.png")));
    }

    #[tokio::test]
    async fn canvas_default_is_a_gpu_free_dry_run_plan() {
        let cli =
            crate::Cli::try_parse_from(["meais", "images", "canvas", "A watercolor landscape"])
                .unwrap();
        let crate::Command::Images(args) = cli.command else {
            panic!("expected a canvas command");
        };
        let paths = MeaisPaths::from_home(std::env::temp_dir().join("unused-canvas-plan"));
        run(args, &paths, true).await.unwrap();
        assert!(!std::path::Path::new("canvas-output").exists());
    }

    #[test]
    fn canvas_output_is_rejected_without_execute() {
        crate::Cli::try_parse_from([
            "meais",
            "images",
            "canvas",
            "A watercolor landscape",
            "--output",
            "canvas.png",
        ])
        .unwrap_err();
    }

    #[test]
    fn canvas_lora_flags_have_defaults_and_preserve_absent_optional_fields() {
        let cli = crate::Cli::try_parse_from([
            "meais",
            "images",
            "canvas",
            "A lighthouse",
            "--lora",
            "style.safetensors",
        ])
        .expect("Canvas LoRA flags parse");
        let crate::Command::Images(ImagesArgs {
            command:
                ImagesCommand::Canvas {
                    lora,
                    lora_scale,
                    base_lora,
                    base_lora_scale,
                    ..
                },
        }) = cli.command
        else {
            panic!("expected canvas command")
        };
        assert_eq!(lora, Some(PathBuf::from("style.safetensors")));
        assert_eq!(lora_scale, 1.0);
        assert_eq!(base_lora, None);
        assert_eq!(base_lora_scale, 1.0);
        assert!(crate::Cli::try_parse_from([
            "meais",
            "images",
            "canvas",
            "A lighthouse",
            "--lora-scale",
            "0.5",
        ])
        .is_err());
    }

    #[test]
    fn train_lora_builds_requested_protocol_payload_and_defaults() {
        let temp = tempfile::tempdir().expect("temporary dataset");
        let cli = crate::Cli::try_parse_from([
            "meais",
            "images",
            "train-lora",
            "--dataset",
            temp.path().to_str().unwrap(),
            "--output",
            "adapter.safetensors",
            "--trigger",
            "sks",
            "--base-lora",
            "base.safetensors",
        ])
        .expect("train-lora flags parse");
        let crate::Command::Images(ImagesArgs {
            command: ImagesCommand::TrainLora(args),
        }) = cli.command
        else {
            panic!("expected train-lora command")
        };
        assert_eq!(args.steps, 1000);
        assert_eq!(args.base_lora_scale, 1.0);
        assert!(!args.execute);
        let error = args
            .request()
            .expect_err("missing base LoRA must fail validation");
        assert!(error.to_string().contains("base-lora"));
        let source = temp.path().join("base.safetensors");
        std::fs::write(&source, b"adapter").expect("adapter fixture");
        let cli = crate::Cli::try_parse_from([
            "meais",
            "images",
            "train-lora",
            "--dataset",
            temp.path().to_str().unwrap(),
            "--output",
            "adapter.safetensors",
            "--trigger",
            "sks",
            "--steps",
            "1200",
            "--rank",
            "16",
            "--lr",
            "0.0002",
            "--checkpoint-every",
            "100",
            "--base-lora",
            source.to_str().unwrap(),
            "--nsfw",
        ])
        .unwrap();
        let crate::Command::Images(ImagesArgs {
            command: ImagesCommand::TrainLora(args),
        }) = cli.command
        else {
            panic!("expected train-lora command")
        };
        let request = args.request().expect("valid training plan");
        assert_eq!(request.operation, "forgecraft.forge.train_lora");
        let config = &request.input["config"];
        assert_eq!(config["trigger_word"], "sks");
        assert_eq!(config["steps"], 1200);
        assert_eq!(config["rank"], 16);
        assert_eq!(config["checkpoint_every"], 100);
        assert_eq!(config["base_lora_path"], json!(source));
        assert_eq!(config["base_lora_scale"], 1.0);
        assert!(config["nsfw_enabled"].as_bool() == Some(true));
        assert!(config.get("dataset_root").is_some());
        assert!(config.get("training_adapter_path").is_none());
        assert_eq!(args.resolution, None);
        assert!(config.get("resolution").is_none());
    }

    #[test]
    fn train_lora_resolution_flag_is_optional_and_validated() {
        let temp = tempfile::tempdir().expect("temporary dataset");
        for resolution in [512u32, 768, 1024] {
            let cli = crate::Cli::try_parse_from([
                "meais".to_owned(),
                "images".into(),
                "train-lora".into(),
                "--dataset".into(),
                temp.path().to_string_lossy().into_owned(),
                "--output".into(),
                "adapter.safetensors".into(),
                "--trigger".into(),
                "sks".into(),
                "--resolution".into(),
                resolution.to_string(),
            ])
            .expect("resolution parses");
            let crate::Command::Images(ImagesArgs {
                command: ImagesCommand::TrainLora(args),
            }) = cli.command
            else {
                panic!("expected train-lora command");
            };
            assert_eq!(args.resolution, Some(resolution));
            let request = args.request().expect("valid training request");
            assert_eq!(request.input["config"]["resolution"], resolution);
        }
        assert!(crate::Cli::try_parse_from([
            "meais".to_owned(),
            "images".into(),
            "train-lora".into(),
            "--dataset".into(),
            temp.path().to_string_lossy().into_owned(),
            "--output".into(),
            "adapter.safetensors".into(),
            "--trigger".into(),
            "sks".into(),
            "--resolution".into(),
            "640".into(),
        ])
        .is_err());
    }

    #[test]
    fn enhance_prompt_subcommand_parses_all_flags() {
        let cli = crate::Cli::try_parse_from([
            "meais",
            "images",
            "enhance-prompt",
            "Кот на подоконнике",
            "--target-lang",
            "ru",
            "--style",
            "cinematic",
            "--suggest-negative",
            "--llm-model",
            "custom-model",
            "--offline-fallback",
            "--nsfw",
        ])
        .unwrap();
        let crate::Command::Images(ImagesArgs {
            command:
                ImagesCommand::EnhancePrompt {
                    prompt,
                    target_lang,
                    style,
                    suggest_negative,
                    llm_model,
                    offline_fallback,
                    nsfw,
                },
        }) = cli.command
        else {
            panic!("expected an enhance-prompt command");
        };
        assert_eq!(prompt, "Кот на подоконнике");
        assert_eq!(target_lang, "ru");
        assert_eq!(style.as_deref(), Some("cinematic"));
        assert!(suggest_negative);
        assert_eq!(llm_model, "custom-model");
        assert!(offline_fallback);
        assert!(nsfw);

        let defaults =
            crate::Cli::try_parse_from(["meais", "images", "enhance-prompt", "a cat"]).unwrap();
        let crate::Command::Images(ImagesArgs {
            command:
                ImagesCommand::EnhancePrompt {
                    target_lang,
                    suggest_negative,
                    llm_model,
                    offline_fallback,
                    nsfw,
                    ..
                },
        }) = defaults.command
        else {
            panic!("expected an enhance-prompt command");
        };
        assert_eq!(target_lang, "en");
        assert_eq!(llm_model, meais_chat_engine::DEFAULT_MODEL_ID);
        assert!(!suggest_negative);
        assert!(!offline_fallback);
        assert!(!nsfw);
    }

    #[test]
    fn canvas_enhance_flags_parse() {
        let cli = crate::Cli::try_parse_from([
            "meais",
            "images",
            "canvas",
            "A lighthouse in fog",
            "--enhance-prompt",
            "--enhance-target-lang",
            "ru",
            "--enhance-style",
            "photorealistic",
            "--llm-model",
            "my-llm",
            "--nsfw",
        ])
        .unwrap();
        let crate::Command::Images(ImagesArgs {
            command:
                ImagesCommand::Canvas {
                    enhance_prompt,
                    enhance_target_lang,
                    enhance_style,
                    llm_model,
                    execute,
                    nsfw,
                    ..
                },
        }) = cli.command
        else {
            panic!("expected a canvas command");
        };
        assert!(enhance_prompt);
        assert_eq!(enhance_target_lang, "ru");
        assert_eq!(enhance_style.as_deref(), Some("photorealistic"));
        assert_eq!(llm_model, "my-llm");
        assert!(!execute);
        assert!(nsfw);

        let defaults =
            crate::Cli::try_parse_from(["meais", "images", "canvas", "A lighthouse in fog"])
                .unwrap();
        let crate::Command::Images(ImagesArgs {
            command:
                ImagesCommand::Canvas {
                    enhance_prompt,
                    enhance_target_lang,
                    enhance_style,
                    llm_model,
                    ..
                },
        }) = defaults.command
        else {
            panic!("expected a canvas command");
        };
        assert!(!enhance_prompt);
        assert_eq!(enhance_target_lang, "en");
        assert!(enhance_style.is_none());
        assert_eq!(llm_model, meais_chat_engine::DEFAULT_MODEL_ID);
    }

    #[test]
    fn lora_flags_parse_with_defaults_and_build_snake_case_training_request() {
        let directory = tempfile::tempdir().expect("temporary dataset");
        let cli = crate::Cli::try_parse_from([
            "meais",
            "images",
            "canvas",
            "test prompt",
            "--lora",
            "style.safetensors",
        ])
        .expect("Canvas LoRA flags");
        let crate::Command::Images(ImagesArgs {
            command:
                ImagesCommand::Canvas {
                    lora,
                    lora_scale,
                    base_lora,
                    base_lora_scale,
                    ..
                },
        }) = cli.command
        else {
            panic!("wrong command");
        };
        assert_eq!(lora, Some(PathBuf::from("style.safetensors")));
        assert_eq!(lora_scale, 1.0);
        assert!(base_lora.is_none());
        assert_eq!(base_lora_scale, 1.0);

        let cli = crate::Cli::try_parse_from([
            "meais",
            "images",
            "train-lora",
            "--dataset",
            directory.path().to_str().unwrap(),
            "--output",
            "adapter.safetensors",
            "--trigger",
            "my-style",
        ])
        .expect("training defaults");
        let crate::Command::Images(ImagesArgs {
            command: ImagesCommand::TrainLora(args),
        }) = cli.command
        else {
            panic!("wrong command");
        };
        assert_eq!(args.steps, 1000);
        assert_eq!(args.base_lora_scale, 1.0);
        assert!(!args.execute);
        assert_eq!(args.rank, None);
        let request = args.request().expect("valid training request");
        assert_eq!(request.operation, "forgecraft.forge.train_lora");
        let config = &request.input["config"];
        assert_eq!(config["steps"], 1000);
        assert_eq!(config["dataset_root"], json!(directory.path()));
        assert_eq!(config["trigger_word"], "my-style");
        assert!(config["nsfw_enabled"].as_bool() == Some(false));
        for key in ["rank", "learning_rate", "base_lora_path", "base_lora_scale"] {
            assert!(config.get(key).is_none(), "unexpected default {key}");
        }
    }

    #[test]
    fn training_request_forwards_explicit_optional_fields() {
        let directory = tempfile::tempdir().expect("temporary files");
        let base = directory.path().join("base.safetensors");
        std::fs::write(&base, b"adapter").expect("base adapter fixture");
        let request = TrainLoraArgs {
            dataset: directory.path().to_path_buf(),
            output: "adapter.safetensors".into(),
            trigger: "style".into(),
            steps: 1000,
            rank: Some(16),
            lr: Some(0.0001),
            base_lora: Some(base.clone()),
            base_lora_scale: 0.5,
            checkpoint_every: Some(100),
            resolution: Some(1024),
            execute: false,
            model_id: meais_images::canvas::DEFAULT_BASE_MODEL_ID.into(),
            nsfw: true,
        }
        .request()
        .expect("valid request");
        let config = &request.input["config"];
        assert_eq!(config["rank"], 16);
        assert_eq!(config["learning_rate"], 0.0001);
        assert_eq!(config["base_lora_path"], json!(base));
        assert_eq!(config["base_lora_scale"], 0.5);
        assert_eq!(config["checkpoint_every"], 100);
        assert_eq!(config["resolution"], 1024);
        assert!(config["nsfw_enabled"].as_bool() == Some(true));
        assert!(TrainLoraArgs {
            dataset: directory.path().to_path_buf(),
            output: "adapter.safetensors".into(),
            trigger: "style".into(),
            steps: 0,
            rank: None,
            lr: None,
            base_lora: None,
            base_lora_scale: 1.0,
            checkpoint_every: None,
            resolution: None,
            execute: false,
            model_id: meais_images::canvas::DEFAULT_BASE_MODEL_ID.into(),
            nsfw: false,
        }
        .request()
        .is_err());
    }

    #[test]
    fn prepare_dataset_defaults_and_exact_rpc_payload() {
        let input = tempfile::tempdir().expect("temporary input directory");
        let output = input.path().join("prepared");
        let cli = crate::Cli::try_parse_from([
            "meais",
            "images",
            "prepare-dataset",
            "--input",
            input.path().to_str().unwrap(),
            "--output",
            output.to_str().unwrap(),
            "--trigger",
            "sks",
        ])
        .expect("prepare-dataset defaults parse");
        let crate::Command::Images(ImagesArgs {
            command: ImagesCommand::PrepareDataset(args),
        }) = &cli.command
        else {
            panic!("expected prepare-dataset command");
        };
        assert_eq!(args.resolution, 768);
        assert!(!args.nsfw);
        assert!(!args.execute);
        let request = args.request().expect("valid preparation request");
        assert_eq!(request.operation, "forgecraft.forge.prepare_dataset");
        assert_eq!(
            request.input,
            json!({
                "config": {
                    "input_dir": input.path(),
                    "output_dir": output,
                    "trigger_token": "sks",
                    "resolution": 768,
                    "nsfw_enabled": false
                }
            })
        );
    }

    #[test]
    fn prepare_dataset_flags_validation_and_dry_run() {
        let input = tempfile::tempdir().expect("temporary input directory");
        let missing_input = input.path().join("missing");
        let output = input.path().join("prepared-out");
        assert!(crate::Cli::try_parse_from([
            "meais",
            "images",
            "prepare-dataset",
            "--input",
            input.path().to_str().unwrap(),
            "--output",
            output.to_str().unwrap(),
            "--trigger",
            "sks",
            "--resolution",
            "640",
        ])
        .is_err());

        let invalid_trigger = crate::Cli::try_parse_from([
            "meais",
            "images",
            "prepare-dataset",
            "--input",
            input.path().to_str().unwrap(),
            "--output",
            output.to_str().unwrap(),
            "--trigger",
            "   ",
        ])
        .unwrap();
        let crate::Command::Images(ImagesArgs {
            command: ImagesCommand::PrepareDataset(invalid_trigger),
        }) = invalid_trigger.command
        else {
            panic!("expected prepare-dataset command");
        };
        assert!(invalid_trigger.request().is_err());

        let missing = crate::Cli::try_parse_from([
            "meais",
            "images",
            "prepare-dataset",
            "--input",
            missing_input.to_str().unwrap(),
            "--output",
            output.to_str().unwrap(),
            "--trigger",
            "sks",
        ])
        .unwrap();
        let crate::Command::Images(ImagesArgs {
            command: ImagesCommand::PrepareDataset(missing),
        }) = missing.command
        else {
            panic!("expected prepare-dataset command");
        };
        assert!(missing.request().is_err());

        let cli = crate::Cli::try_parse_from([
            "meais",
            "images",
            "prepare-dataset",
            "--input",
            input.path().to_str().unwrap(),
            "--output",
            output.to_str().unwrap(),
            "--trigger",
            "sks",
            "--resolution",
            "1024",
            "--nsfw",
        ])
        .unwrap();
        let crate::Command::Images(ImagesArgs {
            command: ImagesCommand::PrepareDataset(parsed),
        }) = cli.command
        else {
            panic!("expected prepare-dataset command");
        };
        assert_eq!(parsed.resolution, 1024);
        assert!(parsed.nsfw);
        let request = parsed.request().expect("valid nsfw request");
        assert_eq!(request.input["config"]["resolution"], 1024);
        assert_eq!(request.input["config"]["nsfw_enabled"], true);
    }

    #[tokio::test]
    async fn prepare_dataset_default_run_is_a_gpu_free_dry_run() {
        let input = tempfile::tempdir().expect("temporary input directory");
        let output = input.path().join("prepared-dry-run");
        let cli = crate::Cli::try_parse_from([
            "meais".to_owned(),
            "images".into(),
            "prepare-dataset".into(),
            "--input".into(),
            input.path().to_string_lossy().into_owned(),
            "--output".into(),
            output.to_string_lossy().into_owned(),
            "--trigger".into(),
            "sks".into(),
        ])
        .expect("prepare-dataset flags parse");
        let crate::Command::Images(args) = cli.command else {
            panic!("expected images command");
        };
        let paths = MeaisPaths::from_home(input.path().join("unused-home"));
        run(args, &paths, true).await.expect("dry run succeeds");
        assert!(!output.exists());
    }

    #[tokio::test]
    async fn merge_lora_defaults_build_a_gpu_free_dry_run_request() {
        let directory = tempfile::tempdir().expect("temporary merge files");
        let first = directory.path().join("first.safetensors");
        let second = directory.path().join("second.safetensors");
        let output = directory.path().join("merged.safetensors");
        std::fs::write(&first, b"first").expect("first LoRA fixture");
        std::fs::write(&second, b"second").expect("second LoRA fixture");
        let cli = crate::Cli::try_parse_from([
            "meais".to_owned(),
            "images".into(),
            "merge-lora".into(),
            "--lora".into(),
            first.to_string_lossy().into_owned(),
            "--lora".into(),
            format!("{}=0.5", second.display()),
            "--output".into(),
            output.to_string_lossy().into_owned(),
        ])
        .expect("merge flags parse");
        let crate::Command::Images(args) = cli.command else {
            panic!("expected images command");
        };
        let ImagesCommand::MergeLora(merge) = &args.command else {
            panic!("expected merge-lora command");
        };
        assert_eq!(merge.rank, 16);
        assert_eq!(merge.alpha, None);
        assert_eq!(merge.content_rating, "auto");
        assert!(!merge.execute);
        assert_eq!(merge.lora[0].weight, 1.0);
        assert_eq!(merge.lora[1].weight, 0.5);
        let request = merge.request().expect("valid merge dry run");
        assert_eq!(request.operation, "forgecraft.forge.merge_lora");
        assert_eq!(
            request.input,
            json!({
                "config": {
                    "loras": [
                        {"path": first, "weight": 1.0},
                        {"path": second, "weight": 0.5}
                    ],
                    "output_path": output,
                    "rank": 16,
                    "content_rating": "auto"
                }
            })
        );
        let paths = MeaisPaths::from_home(directory.path().join("unused-merge-home"));
        run(args, &paths, true).await.expect("merge dry run");
        assert!(!output.exists());
    }

    #[test]
    fn merge_lora_forwards_optional_fields_and_splits_on_last_equals() {
        let directory = tempfile::tempdir().expect("temporary merge files");
        let first = directory.path().join("first.safetensors");
        let second = directory.path().join("second.safetensors");
        let output = directory.path().join("merged.safetensors");
        std::fs::write(&first, b"first").expect("first LoRA fixture");
        std::fs::write(&second, b"second").expect("second LoRA fixture");
        let cli = crate::Cli::try_parse_from([
            "meais".to_owned(),
            "images".into(),
            "merge-lora".into(),
            "--lora".into(),
            first.to_string_lossy().into_owned(),
            "--lora".into(),
            second.to_string_lossy().into_owned(),
            "--output".into(),
            output.to_string_lossy().into_owned(),
            "--rank".into(),
            "32".into(),
            "--alpha".into(),
            "24".into(),
            "--name".into(),
            "combined".into(),
            "--content-rating".into(),
            "nsfw".into(),
        ])
        .expect("merge optional flags parse");
        let crate::Command::Images(ImagesArgs {
            command: ImagesCommand::MergeLora(args),
        }) = cli.command
        else {
            panic!("expected merge-lora command");
        };
        let config = &args.request().expect("valid merge request").input["config"];
        assert_eq!(config["rank"], 32);
        assert_eq!(config["alpha"], 24);
        assert_eq!(config["name"], "combined");
        assert_eq!(config["content_rating"], "nsfw");

        let parsed = parse_lora_merge_input(r"C:\models\style=experimental.safetensors=0.25")
            .expect("Windows-style path and weight");
        assert_eq!(
            parsed.path,
            PathBuf::from(r"C:\models\style=experimental.safetensors")
        );
        assert_eq!(parsed.weight, 0.25);
        assert!(parse_lora_merge_input("first.safetensors=NaN").is_err());
        assert!(parse_lora_merge_input("=1.0").is_err());
    }

    #[test]
    fn merge_lora_rejects_invalid_counts_weights_ratios_and_output_directories() {
        let cli = crate::Cli::try_parse_from([
            "meais",
            "images",
            "merge-lora",
            "--lora",
            "only.safetensors",
            "--output",
            "merged.safetensors",
        ])
        .expect("one input parses, then semantic validation rejects it");
        let crate::Command::Images(ImagesArgs {
            command: ImagesCommand::MergeLora(args),
        }) = cli.command
        else {
            panic!("expected merge-lora command");
        };
        assert!(args.request().is_err());
        assert!(crate::Cli::try_parse_from([
            "meais",
            "images",
            "merge-lora",
            "--lora",
            "first.safetensors=inf",
            "--lora",
            "second.safetensors",
            "--output",
            "merged.safetensors",
        ])
        .is_err());

        let directory = tempfile::tempdir().expect("temporary merge files");
        let first = directory.path().join("first.safetensors");
        let second = directory.path().join("second.safetensors");
        std::fs::write(&first, b"first").expect("first LoRA fixture");
        std::fs::write(&second, b"second").expect("second LoRA fixture");
        let mut args = MergeLoraArgs {
            lora: vec![
                LoraMergeInput::new(&first, 1.0),
                LoraMergeInput::new(&second, 1.0),
            ],
            output: directory.path().join("merged.safetensors"),
            rank: 16,
            alpha: None,
            name: None,
            content_rating: "auto".into(),
            execute: false,
        };

        args.rank = 0;
        assert!(args.request().is_err());
        args.rank = 16;
        args.alpha = Some(0);
        assert!(args.request().is_err());
        args.alpha = None;
        args.lora[0].weight = f64::INFINITY;
        assert!(args.request().is_err());
        args.lora[0].weight = 1.0;
        args.output = directory.path().join("missing/merged.safetensors");
        assert!(args.request().is_err());
    }
}
