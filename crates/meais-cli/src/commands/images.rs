use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Args, Subcommand};
use ed25519_dalek::VerifyingKey;
use meais_core::license_gate::LicenseGate;
use meais_core::MeaisPaths;
use meais_images::canvas::{CanvasJobSpec, OutputFormat};
use meais_images::forge::lora_record::{verify_lora_file_hash, LoraRecord};
use meais_images::forge::{
    forge_validation_rows, scan_dataset, BaseModelKind, DatasetMode, LoraTrainingConfig,
    LoraTrainingMode, QualityGateConfig, ValidationRow, ValidationStatus,
};
use meais_images::policy::{AdultContext, PLANNED_AGE_ESTIMATOR};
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
        #[arg(long)]
        signed_provenance: bool,
    },
    Forge(ForgeArgs),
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

pub async fn run(args: ImagesArgs, _paths: &MeaisPaths, json_output: bool) -> Result<()> {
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
            signed_provenance,
        } => {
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
            job.metadata = signed_provenance;
            job.output_format = OutputFormat::Webp;
            job.validate()
                .context("validating Canvas generation plan")?;
            let output_path = job.output_path("canvas-output");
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
        ImagesCommand::Forge(args) => match args.command {
            Some(ForgeCommand::Check(check)) => check_forge(check, json_output),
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

fn check_forge(args: ForgeCheckArgs, json_output: bool) -> Result<()> {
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
