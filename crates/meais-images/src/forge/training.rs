use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use chrono::{DateTime, Utc};
use meais_core::gpu_lock::GpuLock;
use meais_core::mdl::types::validate_model_id;
use meais_core::worker::{
    WorkerEnvelope, WorkerEvent, WorkerExitCode, WorkerLog, WorkerLogLevel, WorkerMessage,
    WorkerProgress, WorkerRequest, WorkerSpec, WorkerSupervisor,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::mpsc;
use uuid::Uuid;

use crate::canvas::spec::{random_seed, OutputFormat, DEFAULT_BASE_MODEL_ID};
use crate::forge::dataset::{scan_dataset, DatasetManifest, DatasetMode};
use crate::policy::{evaluate_image, validate_declared_age, AdultContext, AgeEstimator};
use crate::{CancellationToken, ImagesError, Result};

pub const TRAINING_OPERATION: &str = "forgecraft.forge.train_lora";
pub const TRAINING_RESOLUTIONS: [u32; 3] = [512, 768, 1024];
pub const DEFAULT_TRAINING_RESOLUTION: u32 = 768;
pub const PREVIEW_FORMAT: OutputFormat = OutputFormat::Webp;
const SEXUAL_MIN_DATASET_IMAGES: usize = 20;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoraTrainingMode {
    #[default]
    New,
    Continue,
    Correct,
    MakeCensored,
    MakeUncensored,
}

impl LoraTrainingMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::New => "New LoRA",
            Self::Continue => "Continue training",
            Self::Correct => "Fix / correct",
            Self::MakeCensored => "Make censored",
            Self::MakeUncensored => "Make uncensored",
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            Self::New => "new",
            Self::Continue => "continued",
            Self::Correct => "corrected",
            Self::MakeCensored => "censored",
            Self::MakeUncensored => "uncensored",
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::New => "new",
            Self::Continue => "continue",
            Self::Correct => "correct",
            Self::MakeCensored => "make_censored",
            Self::MakeUncensored => "make_uncensored",
        }
    }

    pub fn requires_source(self) -> bool {
        self != Self::New
    }

    fn preset_steps(self, steps: u32) -> u32 {
        match self {
            Self::New => steps,
            Self::Continue => (steps / 4).clamp(100, 800),
            Self::Correct => (steps / 8).clamp(50, 400),
            Self::MakeCensored | Self::MakeUncensored => (steps / 5).clamp(100, 600),
        }
    }

    fn preset_learning_rate(self, learning_rate: f64) -> f64 {
        match self {
            Self::New => learning_rate,
            Self::Correct => learning_rate * 0.2,
            Self::Continue | Self::MakeCensored | Self::MakeUncensored => learning_rate * 0.25,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceLoraInfo {
    pub base_model_id: String,
    pub rank: u32,
    pub tensor_count: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "model_id", rename_all = "snake_case")]
pub enum BaseModelKind {
    #[default]
    ZImageTurboWithDeDistill,
    Custom(String),
}

impl BaseModelKind {
    pub fn custom(model_id: impl Into<String>) -> Result<Self> {
        let kind = Self::Custom(model_id.into());
        kind.validate()?;
        Ok(kind)
    }

    pub fn model_id(&self) -> &str {
        match self {
            Self::ZImageTurboWithDeDistill => DEFAULT_BASE_MODEL_ID,
            Self::Custom(model_id) => model_id,
        }
    }

    pub fn validate(&self) -> Result<()> {
        let model_id = self.model_id();
        validate_model_id(model_id)?;
        if model_id.to_ascii_lowercase().contains("moss") {
            return Err(ImagesError::UnsupportedBaseModel(model_id.into()));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct AdultTestPrompts {
    pub clothed: Vec<String>,
    pub nude: Vec<String>,
}

impl Default for AdultTestPrompts {
    fn default() -> Self {
        Self {
            clothed: vec![
                "A clothed adult portrait with neutral studio lighting".into(),
                "A full-figure clothed adult standing in a simple room".into(),
            ],
            nude: vec![
                "An adult nude portrait with neutral studio lighting".into(),
                "A full-figure adult nude standing in a simple room".into(),
            ],
        }
    }
}

impl AdultTestPrompts {
    pub fn validate(&self) -> Result<()> {
        if self.clothed.is_empty()
            || self.nude.is_empty()
            || self.clothed.iter().any(|prompt| prompt.trim().is_empty())
            || self.nude.iter().any(|prompt| prompt.trim().is_empty())
        {
            return Err(ImagesError::invalid_input(
                "training previews",
                "test prompts must not be empty",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LoraTrainingConfig {
    pub mode: LoraTrainingMode,
    pub source_lora: PathBuf,
    pub dataset_root: PathBuf,
    pub dataset_mode: DatasetMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolution: Option<u32>,
    pub model_age: Option<u8>,
    pub base_model: BaseModelKind,
    pub output_directory: PathBuf,
    pub output_path: PathBuf,
    pub face_training_enabled: bool,
    pub full_figure_enabled: bool,
    pub rank: u32,
    pub steps: u32,
    pub grad_accum: u32,
    pub learning_rate: f64,
    pub preview_start_step: u32,
    pub preview_interval: u32,
    pub preview_count: u32,
    pub portrait_strength: f32,
    pub adult_test_prompts: AdultTestPrompts,
    pub training_seed: u64,
    pub adult_context: AdultContext,
    #[serde(default)]
    pub nsfw_enabled: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub training_adapter_path: Option<PathBuf>,
    #[serde(default)]
    pub base_lora_path: Option<PathBuf>,
    #[serde(default)]
    pub base_lora_scale: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub use_base_lora: Option<bool>,
    #[serde(default)]
    pub content_rating: crate::forge::ContentRating,
    #[serde(default)]
    pub lora_name: String,
    #[serde(default)]
    pub lora_description: String,
    #[serde(default)]
    pub cleanup_intermediates: bool,
}

impl Default for LoraTrainingConfig {
    fn default() -> Self {
        Self {
            mode: LoraTrainingMode::New,
            source_lora: PathBuf::new(),
            dataset_root: PathBuf::new(),
            dataset_mode: DatasetMode::Simple,
            resolution: None,
            model_age: None,
            base_model: BaseModelKind::ZImageTurboWithDeDistill,
            output_directory: PathBuf::new(),
            output_path: PathBuf::new(),
            face_training_enabled: true,
            full_figure_enabled: true,
            rank: 64,
            steps: 1600,
            grad_accum: 1,
            learning_rate: 0.0001,
            preview_start_step: 600,
            preview_interval: 400,
            preview_count: 2,
            portrait_strength: 1.3,
            adult_test_prompts: AdultTestPrompts::default(),
            training_seed: random_seed(),
            adult_context: AdultContext::General,
            nsfw_enabled: false,
            training_adapter_path: None,
            base_lora_path: None,
            base_lora_scale: None,
            use_base_lora: None,
            content_rating: crate::forge::ContentRating::Sfw,
            lora_name: String::new(),
            lora_description: String::new(),
            cleanup_intermediates: false,
        }
    }
}

pub fn dataset_prepared_resolution(dataset_root: &Path) -> Option<u32> {
    if dataset_root.as_os_str().is_empty() {
        return None;
    }
    let bytes = fs::read(dataset_root.join("dataset_report.json")).ok()?;
    let report: Value = serde_json::from_slice(&bytes).ok()?;
    let resolution = u32::try_from(report.get("resolution")?.as_u64()?).ok()?;
    TRAINING_RESOLUTIONS
        .contains(&resolution)
        .then_some(resolution)
}

impl LoraTrainingConfig {
    pub fn new(dataset_root: impl Into<PathBuf>, output_directory: impl Into<PathBuf>) -> Self {
        Self {
            dataset_root: dataset_root.into(),
            output_directory: output_directory.into(),
            ..Self::default()
        }
    }

    pub fn seed_display(&self) -> String {
        self.training_seed.to_string()
    }

    pub fn resolved_resolution(&self) -> u32 {
        self.resolution
            .or_else(|| dataset_prepared_resolution(&self.dataset_root))
            .unwrap_or(DEFAULT_TRAINING_RESOLUTION)
    }

    pub fn resolved_content_rating(&self) -> crate::forge::ContentRating {
        use crate::forge::catalog::{lora_content_rating, ContentRating};
        let underlay_nsfw = self.base_lora_path.as_ref().is_some_and(|path| {
            !path.as_os_str().is_empty() && lora_content_rating(path) == ContentRating::Nsfw
        });
        let source_nsfw = !self.source_lora.as_os_str().is_empty()
            && lora_content_rating(&self.source_lora) == ContentRating::Nsfw;
        if self.content_rating == ContentRating::Nsfw
            || self.nsfw_enabled
            || self.adult_context.is_sexual()
            || self.mode == LoraTrainingMode::MakeUncensored
            || underlay_nsfw
            || source_nsfw
        {
            ContentRating::Nsfw
        } else {
            ContentRating::Sfw
        }
    }

    fn effective_adult_context(&self) -> AdultContext {
        if self.mode == LoraTrainingMode::MakeUncensored {
            AdultContext::Sexual
        } else {
            self.adult_context
        }
    }

    pub fn preview_format(&self) -> OutputFormat {
        PREVIEW_FORMAT
    }

    pub fn set_mode(&mut self, mode: LoraTrainingMode) {
        self.mode = mode;
        let defaults = Self::default();
        self.apply_automatic_preset(defaults.steps, defaults.learning_rate);
        if mode == LoraTrainingMode::New {
            self.source_lora.clear();
        }
    }

    pub fn apply_automatic_preset(&mut self, steps: u32, learning_rate: f64) {
        self.steps = self.mode.preset_steps(steps);
        self.learning_rate = self.mode.preset_learning_rate(learning_rate);
        self.preview_start_step = if self.mode == LoraTrainingMode::New {
            (steps * 3 / 8).max(1)
        } else {
            (self.steps / 2).max(1)
        };
        self.preview_interval = (self.steps / 4).max(1);
    }

    pub fn resolved_output_path(&self) -> PathBuf {
        if self.output_path.as_os_str().is_empty() {
            self.output_directory.join(format!(
                "meais-lora-{}-{:016x}.safetensors",
                self.mode.slug(),
                self.training_seed
            ))
        } else {
            self.output_path.clone()
        }
    }

    pub fn inspect_source_lora(&self) -> Result<SourceLoraInfo> {
        inspect_source_lora(&self.source_lora)
    }

    fn validate_source_compatibility(&self) -> Result<()> {
        let source = self.inspect_source_lora()?;
        if base_model_family(source.base_model_id.as_str())
            != base_model_family(self.base_model.model_id())
        {
            return Err(ImagesError::invalid_input(
                "source LoRA",
                format!(
                    "base model family `{}` does not match `{}`",
                    source.base_model_id,
                    self.base_model.model_id()
                ),
            ));
        }
        if source.rank != self.rank {
            return Err(ImagesError::invalid_input(
                "source LoRA",
                format!(
                    "rank {} does not match the configured rank {}",
                    source.rank, self.rank
                ),
            ));
        }
        Ok(())
    }

    pub fn validate(&self) -> Result<()> {
        if self.mode == LoraTrainingMode::MakeUncensored && self.dataset_root.as_os_str().is_empty()
        {
            return Err(ImagesError::invalid_input(
                "training dataset",
                "Make uncensored requires a dataset containing images",
            ));
        }
        if (self.mode == LoraTrainingMode::New && self.dataset_root.as_os_str().is_empty())
            || self.output_directory.as_os_str().is_empty()
        {
            return Err(ImagesError::invalid_input(
                "training configuration",
                "dataset and output directories must be populated",
            ));
        }
        if self.effective_adult_context().is_sexual()
            && !matches!(self.model_age, Some(age) if age >= 18)
        {
            return Err(ImagesError::invalid_input(
                "model age",
                "NSFW LoRA requires Model age 18 or more",
            ));
        }
        validate_declared_age(self.effective_adult_context(), self.model_age)?;
        if self.mode.requires_source() {
            self.validate_source_compatibility()?;
            if paths_refer_to_same_file(&self.source_lora, &self.resolved_output_path()) {
                return Err(ImagesError::invalid_input(
                    "training output",
                    "the output path must differ from the source LoRA",
                ));
            }
        }
        if let Some(resolution) = self.resolution {
            if !TRAINING_RESOLUTIONS.contains(&resolution) {
                return Err(ImagesError::invalid_input(
                    "training resolution",
                    "resolution must be 512, 768, or 1024",
                ));
            }
        }
        self.base_model.validate()?;
        if !self.face_training_enabled && !self.full_figure_enabled {
            return Err(ImagesError::invalid_input(
                "training configuration",
                "face or full-figure training must be enabled",
            ));
        }
        if self.rank == 0 || self.steps == 0 || self.grad_accum == 0 {
            return Err(ImagesError::invalid_input(
                "training configuration",
                "rank, steps, and gradient accumulation must be greater than zero",
            ));
        }
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 {
            return Err(ImagesError::invalid_input(
                "training configuration",
                "learning rate must be a finite positive number",
            ));
        }
        if self.preview_start_step > self.steps
            || self.preview_interval == 0
            || self.preview_count == 0
        {
            return Err(ImagesError::invalid_input(
                "training previews",
                "preview start must fit within training, and interval and count must be positive",
            ));
        }
        if !self.portrait_strength.is_finite() || self.portrait_strength <= 0.0 {
            return Err(ImagesError::invalid_input(
                "training previews",
                "portrait strength must be a finite positive number",
            ));
        }
        if self.base_lora_path.is_some() || self.base_lora_scale.is_some() {
            if !self.nsfw_enabled {
                return Err(ImagesError::invalid_input(
                    "base NSFW LoRA",
                    "enable NSFW mode to use a base LoRA underlay",
                ));
            }
            let path = self.base_lora_path.as_ref().ok_or_else(|| {
                ImagesError::invalid_input(
                    "base LoRA path",
                    "path is required when an underlay is enabled",
                )
            })?;
            if !path.is_file() {
                return Err(ImagesError::invalid_input(
                    "base LoRA path",
                    format!("{} does not exist", path.display()),
                ));
            }
            let scale = self.base_lora_scale.unwrap_or(1.0);
            if !scale.is_finite() || scale <= 0.0 {
                return Err(ImagesError::invalid_input(
                    "base LoRA scale",
                    "scale must be finite and greater than zero",
                ));
            }
        }
        self.adult_test_prompts.validate()?;
        Ok(())
    }

    pub fn worker_request(&self) -> Result<WorkerRequest> {
        self.validate()?;
        Ok(WorkerRequest {
            operation: TRAINING_OPERATION.into(),
            model_id: Some(self.base_model.model_id().into()),
            input: serde_json::to_value(self)?,
            parameters: Default::default(),
        })
    }

    pub fn save_to(&self, path: impl AsRef<Path>) -> Result<()> {
        self.validate()?;
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|error| {
                ImagesError::io(format!("creating {}", parent.display()), error)
            })?;
        }
        let bytes = serde_json::to_vec_pretty(self)?;
        fs::write(path, bytes)
            .map_err(|error| ImagesError::io(format!("writing {}", path.display()), error))
    }

    pub fn load_from(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = fs::read(path)
            .map_err(|error| ImagesError::io(format!("reading {}", path.display()), error))?;
        let config: Self = serde_json::from_slice(&bytes)?;
        config.validate()?;
        Ok(config)
    }
}

fn inspect_source_lora(path: &Path) -> Result<SourceLoraInfo> {
    if path.as_os_str().is_empty() {
        return Err(ImagesError::invalid_input(
            "source LoRA",
            "choose an existing LoRA safetensors file",
        ));
    }
    let header = crate::forge::safetensors::read_header(path)?;
    let metadata_base = header.metadata.get("meais.lora.base").cloned();
    let sidecar_path = crate::forge::lora_record::LoraRecord::sidecar_path(path);
    let sidecar_base = if sidecar_path.is_file() {
        Some(crate::forge::lora_record::LoraRecord::read_sidecar(path)?.base_model_id)
    } else {
        None
    };
    let base_model_id = metadata_base
        .clone()
        .or_else(|| sidecar_base.clone())
        .ok_or_else(|| {
            ImagesError::invalid_input(
                "source LoRA",
                "the source must identify its base model in safetensors metadata or a signed sidecar record",
            )
        })?;
    validate_model_id(&base_model_id)?;
    if let (Some(metadata_base), Some(sidecar_base)) = (metadata_base, sidecar_base) {
        if base_model_family(&metadata_base) != base_model_family(&sidecar_base) {
            return Err(ImagesError::invalid_input(
                "source LoRA",
                "the safetensors metadata and sidecar record name different base model families",
            ));
        }
    }

    let mut inferred_rank = None;
    for (name, tensor) in &header.tensors {
        let Some(rank) = lora_tensor_rank(name, &tensor.shape) else {
            continue;
        };
        if rank == 0 {
            return Err(ImagesError::invalid_input(
                "source LoRA",
                format!("tensor `{name}` has a zero rank"),
            ));
        }
        if inferred_rank.is_some_and(|expected| expected != rank) {
            return Err(ImagesError::invalid_input(
                "source LoRA",
                "the source tensors have inconsistent ranks",
            ));
        }
        inferred_rank = Some(rank);
    }
    let inferred_rank = inferred_rank.ok_or_else(|| {
        ImagesError::invalid_input("source LoRA", "no PEFT LoRA rank tensors were found")
    })?;
    if let Some(metadata_rank) = header.metadata.get("meais.lora.rank") {
        let metadata_rank = metadata_rank.parse::<u64>().map_err(|_| {
            ImagesError::invalid_input("source LoRA", "the recorded rank is invalid")
        })?;
        if metadata_rank != inferred_rank {
            return Err(ImagesError::invalid_input(
                "source LoRA",
                "the recorded rank does not match the source tensors",
            ));
        }
    }
    let rank = u32::try_from(inferred_rank).map_err(|_| {
        ImagesError::invalid_input("source LoRA", "the source rank exceeds the supported range")
    })?;
    Ok(SourceLoraInfo {
        base_model_id,
        rank,
        tensor_count: header.tensors.len(),
    })
}

fn lora_tensor_rank(name: &str, shape: &[u64]) -> Option<u64> {
    if name.ends_with(".lora_A.weight")
        || name.ends_with(".lora_down.weight")
        || name.ends_with(".lora.down.weight")
    {
        shape.first().copied()
    } else if name.ends_with(".lora_B.weight")
        || name.ends_with(".lora_up.weight")
        || name.ends_with(".lora.up.weight")
    {
        shape.last().copied()
    } else {
        None
    }
}

fn base_model_family(model_id: &str) -> String {
    let mut family = model_id.trim().to_ascii_lowercase();
    loop {
        let Some(prefix) = [
            "-bf16-16gb",
            "-bf16",
            "-fp16",
            "-fp8",
            "-int8",
            "-nf4",
            "-16gb",
        ]
        .into_iter()
        .find_map(|suffix| family.strip_suffix(suffix)) else {
            return family;
        };
        family = prefix.to_owned();
    }
}

fn paths_refer_to_same_file(source: &Path, output: &Path) -> bool {
    if source == output {
        return true;
    }
    let canonical_source = fs::canonicalize(source).unwrap_or_else(|_| source.to_path_buf());
    let canonical_output = fs::canonicalize(output).unwrap_or_else(|_| {
        let parent = output
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        match (fs::canonicalize(parent), output.file_name()) {
            (Ok(parent), Some(file_name)) => parent.join(file_name),
            _ => output.to_path_buf(),
        }
    });
    canonical_source == canonical_output
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrainingJobState {
    #[default]
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainingJob {
    pub id: Uuid,
    pub config: LoraTrainingConfig,
    pub state: TrainingJobState,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl TrainingJob {
    pub fn new(config: LoraTrainingConfig) -> Self {
        let now = Utc::now();
        Self {
            id: Uuid::new_v4(),
            config,
            state: TrainingJobState::Queued,
            created_at: now,
            updated_at: now,
            error: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainingProgress {
    pub job_id: Uuid,
    pub step: u32,
    pub total_steps: u32,
    pub fraction: f32,
    pub stage: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

impl TrainingProgress {
    fn from_worker(job_id: Uuid, total_steps: u32, progress: WorkerProgress) -> Self {
        let fraction = progress.fraction.clamp(0.0, 1.0);
        Self {
            job_id,
            step: (fraction * total_steps as f32).round() as u32,
            total_steps,
            fraction,
            stage: progress.stage.unwrap_or_else(|| "training".into()),
            message: progress.message,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainingResult {
    pub job_id: Uuid,
    pub checkpoints: Vec<PathBuf>,
    pub previews: Vec<PathBuf>,
    pub output: Value,
}

pub struct ForgeTrainingBridge {
    supervisor: WorkerSupervisor,
    model_id: String,
    age_estimator: Arc<dyn AgeEstimator>,
}

impl fmt::Debug for ForgeTrainingBridge {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ForgeTrainingBridge")
            .field("model_id", &self.model_id)
            .finish_non_exhaustive()
    }
}

impl ForgeTrainingBridge {
    pub fn new(
        mut spec: WorkerSpec,
        model_id: impl Into<String>,
        gpu_lock: GpuLock,
        age_estimator: Arc<dyn AgeEstimator>,
    ) -> Self {
        let model_id = model_id.into();
        spec.app = "meais-chat".into();
        spec.tab = "images/forge/training".into();
        spec.model_id = Some(model_id.clone());
        spec.requires_gpu = true;
        if spec.vram_mb == 0 {
            spec.vram_mb = 16_384;
        }
        if spec.kill_timeout == Duration::ZERO {
            spec.kill_timeout = Duration::from_secs(10);
        }
        Self {
            supervisor: WorkerSupervisor::new(spec).with_gpu_lock(gpu_lock),
            model_id,
            age_estimator,
        }
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub fn preflight(&self, config: &LoraTrainingConfig) -> Result<DatasetManifest> {
        config.validate()?;
        let dataset = if config.dataset_root.as_os_str().is_empty() {
            DatasetManifest::empty(config.dataset_mode)
        } else {
            scan_dataset(&config.dataset_root, config.dataset_mode)?
        };
        self.check_dataset_policy(config, &dataset)?;
        Ok(dataset)
    }

    pub async fn run_job(
        &self,
        job: &mut TrainingJob,
        progress: Option<mpsc::UnboundedSender<TrainingProgress>>,
        cancellation: CancellationToken,
    ) -> Result<TrainingResult> {
        if cancellation.is_cancelled() {
            job.state = TrainingJobState::Cancelled;
            job.updated_at = Utc::now();
            return Err(ImagesError::Cancelled);
        }
        if job.config.base_model.model_id() != self.model_id.as_str() {
            let error = ImagesError::invalid_input(
                "training job",
                "the base model must match the training worker bridge",
            );
            job.state = TrainingJobState::Failed;
            job.error = Some(error.to_string());
            job.updated_at = Utc::now();
            return Err(error);
        }
        let preflight_config = job.config.clone();
        let age_estimator = std::sync::Arc::clone(&self.age_estimator);
        let preflight = tokio::task::spawn_blocking(move || {
            preflight_with_estimator(age_estimator.as_ref(), &preflight_config)
        })
        .await
        .map_err(|error| ImagesError::Worker(format!("dataset preflight task failed: {error}")));
        let dataset = match preflight.and_then(|result| result) {
            Ok(dataset) => dataset,
            Err(error) => {
                job.state = TrainingJobState::Failed;
                job.error = Some(error.to_string());
                job.updated_at = Utc::now();
                return Err(error);
            }
        };
        job.state = TrainingJobState::Running;
        job.error = None;
        job.updated_at = Utc::now();
        let job_id = job.id;
        let config = job.config.clone();
        let result = self
            .run_worker(job_id, &config, &dataset, progress, cancellation)
            .await;
        job.updated_at = Utc::now();
        match &result {
            Ok(_) => job.state = TrainingJobState::Completed,
            Err(ImagesError::Cancelled) => job.state = TrainingJobState::Cancelled,
            Err(error) => {
                job.state = TrainingJobState::Failed;
                job.error = Some(error.to_string());
            }
        }
        result
    }

    async fn run_worker(
        &self,
        job_id: Uuid,
        config: &LoraTrainingConfig,
        dataset: &DatasetManifest,
        progress: Option<mpsc::UnboundedSender<TrainingProgress>>,
        cancellation: CancellationToken,
    ) -> Result<TrainingResult> {
        let mut request = config.worker_request()?;
        request.input = serde_json::to_value(TrainingWorkerInput { config, dataset })?;
        let envelope = WorkerEnvelope::request(request);
        let mut handle = self.supervisor.spawn(envelope).await?;
        let mut result = None;
        loop {
            let event = tokio::select! {
                _ = cancellation.cancelled() => {
                    let _ = handle.cancel_and_wait().await?;
                    return Err(ImagesError::Cancelled);
                }
                event = handle.recv() => event,
            };
            match event {
                Some(WorkerEvent::Message(envelope)) => match envelope.message {
                    WorkerMessage::Progress(worker_progress) => {
                        send_progress(
                            &progress,
                            TrainingProgress::from_worker(job_id, config.steps, worker_progress),
                        );
                    }
                    WorkerMessage::Log(log) => emit_log(log),
                    WorkerMessage::Result(worker_result) => {
                        result = Some(parse_training_result(
                            job_id,
                            worker_result.output,
                            worker_result.artifacts,
                        )?);
                    }
                    WorkerMessage::Error(error) => {
                        return Err(ImagesError::Worker(format!(
                            "{}: {}",
                            error.code, error.message
                        )));
                    }
                    WorkerMessage::Cancel(cancel) => {
                        return Err(ImagesError::Worker(
                            cancel
                                .reason
                                .unwrap_or_else(|| "the worker cancelled the request".into()),
                        ));
                    }
                    WorkerMessage::Request(_) => {
                        return Err(ImagesError::Worker(
                            "the worker emitted an unexpected request".into(),
                        ));
                    }
                },
                Some(WorkerEvent::Exited(code)) => match code {
                    WorkerExitCode::Ok => {
                        return result.ok_or_else(|| {
                            ImagesError::Worker(
                                "the worker exited without a training result".into(),
                            )
                        });
                    }
                    WorkerExitCode::Cancelled => return Err(ImagesError::Cancelled),
                    code => {
                        return Err(ImagesError::Worker(format!(
                            "the worker exited with code {}",
                            code.code()
                        )));
                    }
                },
                None => {
                    return Err(ImagesError::Worker(
                        "the worker event stream ended unexpectedly".into(),
                    ));
                }
            }
        }
    }

    fn check_dataset_policy(
        &self,
        config: &LoraTrainingConfig,
        dataset: &DatasetManifest,
    ) -> Result<()> {
        check_dataset_policy_with_estimator(self.age_estimator.as_ref(), config, dataset)
    }
}

fn preflight_with_estimator(
    age_estimator: &dyn crate::policy::AgeEstimator,
    config: &LoraTrainingConfig,
) -> Result<DatasetManifest> {
    config.validate()?;
    let dataset = if config.dataset_root.as_os_str().is_empty() {
        DatasetManifest::empty(config.dataset_mode)
    } else {
        scan_dataset(&config.dataset_root, config.dataset_mode)?
    };
    check_dataset_policy_with_estimator(age_estimator, config, &dataset)?;
    Ok(dataset)
}

fn check_dataset_policy_with_estimator(
    age_estimator: &dyn crate::policy::AgeEstimator,
    config: &LoraTrainingConfig,
    dataset: &DatasetManifest,
) -> Result<()> {
    let adult_context = config.effective_adult_context();
    if !adult_context.is_sexual() {
        return Ok(());
    }
    let dataset_provided =
        !config.dataset_root.as_os_str().is_empty() || dataset.training_images().next().is_some();
    if dataset_provided {
        let image_count = dataset.training_images().count();
        if image_count < SEXUAL_MIN_DATASET_IMAGES {
            return Err(ImagesError::DatasetSize {
                min: SEXUAL_MIN_DATASET_IMAGES,
                max: *config.dataset_mode.photo_range().end(),
                actual: image_count,
            });
        }
    }
    let mut checked = 0usize;
    let mut flagged = 0usize;
    for image_path in dataset.training_images() {
        let decision = evaluate_image(adult_context, image_path, age_estimator, config.model_age)?;
        checked += 1;
        flagged += usize::from(!decision.is_allowed());
    }
    if flagged * 20 > checked * 3 {
        return Err(ImagesError::invalid_input(
            "training dataset",
            format!(
                "age assessment flagged {flagged} of {checked} images; more than 15% were flagged"
            ),
        ));
    }
    Ok(())
}

#[derive(Serialize)]
struct TrainingWorkerInput<'a> {
    config: &'a LoraTrainingConfig,
    dataset: &'a DatasetManifest,
}

#[derive(Deserialize)]
struct TrainingWorkerOutput {
    #[serde(default)]
    checkpoints: Vec<PathBuf>,
    #[serde(default)]
    previews: Vec<PathBuf>,
}

fn parse_training_result(
    job_id: Uuid,
    output: Value,
    artifacts: Vec<PathBuf>,
) -> Result<TrainingResult> {
    let parsed: TrainingWorkerOutput = serde_json::from_value(output.clone())?;
    let checkpoints = if parsed.checkpoints.is_empty() {
        artifacts
            .iter()
            .filter(|path| {
                path.extension()
                    .and_then(|extension| extension.to_str())
                    .is_some_and(|extension| extension.eq_ignore_ascii_case("safetensors"))
            })
            .cloned()
            .collect()
    } else {
        parsed.checkpoints
    };
    if checkpoints.is_empty() {
        return Err(ImagesError::Worker(
            "the training worker returned no checkpoints".into(),
        ));
    }
    if parsed
        .previews
        .iter()
        .any(|path| OutputFormat::from_path(path).ok() != Some(OutputFormat::Webp))
    {
        return Err(ImagesError::Worker(
            "training previews must use WebP output".into(),
        ));
    }
    Ok(TrainingResult {
        job_id,
        checkpoints,
        previews: parsed.previews,
        output,
    })
}

fn send_progress(
    sender: &Option<mpsc::UnboundedSender<TrainingProgress>>,
    progress: TrainingProgress,
) {
    if let Some(sender) = sender {
        let _ = sender.send(progress);
    }
}

fn emit_log(log: WorkerLog) {
    match log.level {
        WorkerLogLevel::Trace => {
            tracing::trace!(target: "meais_images::training", "{}", log.message)
        }
        WorkerLogLevel::Debug => {
            tracing::debug!(target: "meais_images::training", "{}", log.message)
        }
        WorkerLogLevel::Info => tracing::info!(target: "meais_images::training", "{}", log.message),
        WorkerLogLevel::Warn => tracing::warn!(target: "meais_images::training", "{}", log.message),
        WorkerLogLevel::Error => {
            tracing::error!(target: "meais_images::training", "{}", log.message)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use chrono::Utc;
    use meais_core::gpu_lock::GpuLock;
    use meais_core::worker::{WorkerProgress, WorkerSpec};
    use serde_json::json;
    use uuid::Uuid;

    use super::{
        dataset_prepared_resolution, parse_training_result, BaseModelKind, ForgeTrainingBridge,
        LoraTrainingConfig, LoraTrainingMode, TrainingProgress, DEFAULT_TRAINING_RESOLUTION,
    };
    use crate::forge::dataset::{DatasetEntry, DatasetManifest, DatasetMode, DATASET_SCHEMA};
    use crate::policy::{AdultContext, AgeEstimator, ImageAgeAssessment};
    use crate::Result;

    struct FixedAgeEstimator(f32);

    impl AgeEstimator for FixedAgeEstimator {
        fn assess_image(&self, _image_path: &Path) -> Result<ImageAgeAssessment> {
            Ok(ImageAgeAssessment::person(self.0, 0.95))
        }
    }

    struct FlagYoungestEstimator(usize);

    impl AgeEstimator for FlagYoungestEstimator {
        fn assess_image(&self, image_path: &Path) -> Result<ImageAgeAssessment> {
            let index = image_path
                .file_stem()
                .and_then(|stem| stem.to_str())
                .and_then(|stem| stem.parse::<usize>().ok())
                .expect("numeric dataset image name");
            let age = if index < self.0 { 16.0 } else { 30.0 };
            Ok(ImageAgeAssessment::person(age, 0.95))
        }
    }

    fn bridge_with_estimator(estimator: impl AgeEstimator + 'static) -> ForgeTrainingBridge {
        ForgeTrainingBridge::new(
            WorkerSpec::new("training-worker"),
            "z-image-turbo-fp8",
            GpuLock::new("unused-gpu.lock"),
            Arc::new(estimator),
        )
    }

    fn bridge(age: f32) -> ForgeTrainingBridge {
        bridge_with_estimator(FixedAgeEstimator(age))
    }

    fn manifest_with_entries(count: usize) -> DatasetManifest {
        DatasetManifest {
            schema: DATASET_SCHEMA.into(),
            root: PathBuf::from("dataset"),
            mode: crate::forge::dataset::DatasetMode::Expert,
            created_at: Utc::now(),
            entries: (0..count)
                .map(|index| DatasetEntry {
                    path: PathBuf::from(format!("dataset/{index}.webp")),
                    relative_path: PathBuf::from(format!("{index}.webp")),
                    sha256: format!("{index:064x}"),
                    width: 1024,
                    height: 1024,
                    technical_issues: Vec::new(),
                })
                .collect(),
        }
    }

    fn manifest() -> DatasetManifest {
        manifest_with_entries(20)
    }

    fn source_lora(path: &Path, rank: u64, base_model_id: &str) {
        let header = serde_json::to_vec(&json!({
            "transformer.blocks.0.attn.lora_A.weight": {"dtype": "F32", "shape": [rank, 4], "data_offsets": [0, 0]},
            "transformer.blocks.0.attn.lora_B.weight": {"dtype": "F32", "shape": [4, rank], "data_offsets": [0, 0]},
            "__metadata__": {"meais.lora.base": base_model_id, "meais.lora.rank": rank.to_string()}
        }))
        .expect("source header JSON");
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&header);
        std::fs::write(path, bytes).expect("source LoRA fixture");
    }

    fn continued_config(source: &Path) -> LoraTrainingConfig {
        let mut config = LoraTrainingConfig::new("dataset", "output");
        config.mode = LoraTrainingMode::Continue;
        config.source_lora = source.to_path_buf();
        config.base_model = BaseModelKind::custom("z-image").expect("base model");
        config.rank = 16;
        config
    }

    #[test]
    fn training_defaults_match_the_owner_configuration() {
        let config = LoraTrainingConfig::new("dataset", "output");
        assert!(config.face_training_enabled);
        assert!(config.full_figure_enabled);
        assert!(!config.nsfw_enabled);
        assert_eq!(config.rank, 64);

        let legacy: LoraTrainingConfig = serde_json::from_str("{}").expect("legacy defaults");
        assert!(!legacy.nsfw_enabled);
        assert_eq!(config.steps, 1600);
        assert_eq!(config.grad_accum, 1);
        assert_eq!(config.preview_start_step, 600);
        assert_eq!(config.preview_interval, 400);
        assert_eq!(config.preview_count, 2);
        assert_eq!(config.portrait_strength, 1.3);
        assert!(!config.adult_test_prompts.clothed.is_empty());
        assert!(!config.adult_test_prompts.nude.is_empty());
        assert_eq!(config.seed_display(), config.training_seed.to_string());
        config.validate().expect("valid defaults");
    }

    #[test]
    fn use_base_lora_opt_out_serializes_only_when_set() {
        let mut config = LoraTrainingConfig::new("dataset", "output");
        config.nsfw_enabled = true;
        assert_eq!(config.use_base_lora, None);
        let legacy: LoraTrainingConfig =
            serde_json::from_str(r#"{"base_lora_path":null}"#).expect("legacy config");
        assert_eq!(legacy.use_base_lora, None);
        assert!(serde_json::to_value(&config)
            .expect("serialize config")
            .get("use_base_lora")
            .is_none());
        assert!(config
            .worker_request()
            .expect("default worker request")
            .input
            .get("use_base_lora")
            .is_none());

        config.use_base_lora = Some(false);
        let serialized = serde_json::to_value(&config).expect("serialize opt-out");
        assert_eq!(serialized["use_base_lora"], false);
        assert_eq!(
            config
                .worker_request()
                .expect("opt-out worker request")
                .input["use_base_lora"],
            false
        );
        let round_trip: LoraTrainingConfig =
            serde_json::from_value(serialized).expect("round-trip opt-out");
        assert_eq!(round_trip.use_base_lora, Some(false));
    }

    #[test]
    fn resolution_serialization_validation_and_dataset_default() {
        let directory = tempfile::tempdir().expect("temporary dataset directory");
        let mut config = LoraTrainingConfig::new(directory.path(), "output");
        assert_eq!(config.resolution, None);
        assert_eq!(config.resolved_resolution(), DEFAULT_TRAINING_RESOLUTION);
        let serialized = serde_json::to_value(&config).expect("serialize config");
        assert!(serialized.get("resolution").is_none());
        let request = config.worker_request().expect("worker request");
        assert!(request.input.get("resolution").is_none());
        let legacy: LoraTrainingConfig =
            serde_json::from_str("{}").expect("legacy defaults without resolution");
        assert_eq!(legacy.resolution, None);
        assert_eq!(legacy.resolved_resolution(), 768);

        for resolution in [512, 768, 1024] {
            config.resolution = Some(resolution);
            config.validate().expect("supported resolution validates");
            let value = serde_json::to_value(&config).expect("serialize config");
            assert_eq!(value["resolution"], resolution);
            assert_eq!(
                config.worker_request().expect("request").input["resolution"],
                resolution
            );
            let round_trip: LoraTrainingConfig =
                serde_json::from_value(value).expect("deserialize config");
            assert_eq!(round_trip.resolution, Some(resolution));
        }
        for invalid in [0, 256, 640, 2048] {
            config.resolution = Some(invalid);
            assert!(config.validate().is_err(), "resolution {invalid} must fail");
        }

        config.resolution = None;
        std::fs::write(
            directory.path().join("dataset_report.json"),
            r#"{"resolution": 1024}"#,
        )
        .expect("write dataset report");
        assert_eq!(dataset_prepared_resolution(directory.path()), Some(1024));
        assert_eq!(config.resolved_resolution(), 1024);

        std::fs::write(
            directory.path().join("dataset_report.json"),
            r#"{"resolution": 640}"#,
        )
        .expect("write unsupported report resolution");
        assert_eq!(dataset_prepared_resolution(directory.path()), None);
        assert_eq!(config.resolved_resolution(), 768);
    }

    #[test]
    fn unsupported_base_model_is_rejected() {
        assert!(BaseModelKind::custom("moss-diffusion").is_err());
        assert!(BaseModelKind::custom("custom-diffusion").is_ok());
    }

    #[test]
    fn continuation_presets_use_lower_rates_and_valid_previews() {
        let mut config = LoraTrainingConfig::new("dataset", "output");
        let fresh_rate = config.learning_rate;
        for mode in [
            LoraTrainingMode::Continue,
            LoraTrainingMode::Correct,
            LoraTrainingMode::MakeCensored,
            LoraTrainingMode::MakeUncensored,
        ] {
            config.set_mode(mode);
            assert!(config.learning_rate < fresh_rate);
            assert!(config.steps > 0);
            assert!(config.preview_start_step <= config.steps);
        }
    }

    #[test]
    fn uncensored_mode_requires_a_dataset() {
        let config = LoraTrainingConfig {
            mode: LoraTrainingMode::MakeUncensored,
            output_directory: PathBuf::from("output"),
            ..LoraTrainingConfig::default()
        };
        let error = config.validate().expect_err("dataset is mandatory");
        assert!(error.to_string().contains("requires a dataset"));
    }

    #[test]
    fn new_mode_still_requires_a_dataset() {
        let config = LoraTrainingConfig {
            output_directory: PathBuf::from("output"),
            ..LoraTrainingConfig::default()
        };
        let error = config.validate().expect_err("dataset is mandatory");
        assert!(error.to_string().contains("dataset"));
    }

    #[test]
    fn other_continuation_modes_do_not_require_a_dataset() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let source = directory.path().join("source.safetensors");
        source_lora(&source, 16, "z-image");
        for mode in [
            LoraTrainingMode::Continue,
            LoraTrainingMode::Correct,
            LoraTrainingMode::MakeCensored,
        ] {
            let mut config = continued_config(&source);
            config.mode = mode;
            config.dataset_root.clear();
            config.validate().expect("continuation without a dataset");
            let dataset = bridge(30.0)
                .preflight(&config)
                .expect("preflight without a dataset");
            assert!(dataset.entries.is_empty());
        }
    }

    #[test]
    fn sexual_continuation_without_a_dataset_is_accepted() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let source = directory.path().join("source.safetensors");
        source_lora(&source, 16, "z-image");
        let mut config = continued_config(&source);
        config.adult_context = AdultContext::Sexual;
        config.model_age = Some(18);
        config.dataset_root.clear();
        config
            .validate()
            .expect("sexual continuation without a dataset");
        let dataset = bridge(30.0)
            .preflight(&config)
            .expect("sexual preflight without a dataset");
        assert!(dataset.entries.is_empty());
    }

    #[test]
    fn continuation_rejects_incompatible_rank_and_base_model() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let source = directory.path().join("source.safetensors");
        source_lora(&source, 16, "z-image");
        let mut config = continued_config(&source);
        config.rank = 32;
        let error = config.validate().expect_err("rank mismatch");
        assert!(error.to_string().contains("rank 16"));

        config.rank = 16;
        config.base_model = BaseModelKind::custom("other-diffusion").expect("base model");
        let error = config.validate().expect_err("base mismatch");
        assert!(error.to_string().contains("base model family"));
    }

    #[test]
    fn continuation_output_must_differ_from_source() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let source = directory.path().join("source.safetensors");
        source_lora(&source, 16, "z-image");
        let mut config = continued_config(&source);
        config.output_directory = directory.path().to_path_buf();
        config.output_path = source.clone();
        let error = config.validate().expect_err("source overwrite rejected");
        assert!(error.to_string().contains("must differ"));
    }

    #[test]
    fn compatible_source_is_accepted_and_inspectable() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let source = directory.path().join("source.safetensors");
        source_lora(&source, 16, "z-image-fp8");
        let config = continued_config(&source);
        let info = config.inspect_source_lora().expect("source inspection");
        assert_eq!(info.rank, 16);
        assert_eq!(info.tensor_count, 2);
        config.validate().expect("compatible continuation");
        assert_ne!(config.resolved_output_path(), source);
    }

    #[test]
    fn seed_and_model_age_are_persisted_with_the_configuration() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("training.json");
        let mut config = LoraTrainingConfig::new("dataset", "output");
        config.model_age = Some(20);
        config.save_to(&path).expect("save configuration");
        let loaded = LoraTrainingConfig::load_from(&path).expect("load configuration");
        assert_eq!(loaded.training_seed, config.training_seed);
        assert_eq!(loaded.model_age, Some(20));

        let mut old_config = serde_json::to_value(&config).expect("serialize configuration");
        old_config
            .as_object_mut()
            .expect("configuration object")
            .remove("model_age");
        let old_config: LoraTrainingConfig =
            serde_json::from_value(old_config).expect("old configuration without model age");
        assert_eq!(old_config.model_age, None);
    }

    #[test]
    fn nsfw_training_requires_a_declared_adult_model_age() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let source = directory.path().join("source.safetensors");
        source_lora(&source, 16, "z-image");
        for (mode, adult_context) in [
            (LoraTrainingMode::New, AdultContext::Sexual),
            (LoraTrainingMode::MakeUncensored, AdultContext::General),
        ] {
            for model_age in [None, Some(17)] {
                let mut config = LoraTrainingConfig::new("dataset", "output");
                config.mode = mode;
                config.adult_context = adult_context;
                config.model_age = model_age;
                let error = config
                    .validate()
                    .expect_err("NSFW training requires an adult age");
                assert!(error
                    .to_string()
                    .contains("NSFW LoRA requires Model age 18 or more"));
            }

            let mut config = continued_config(&source);
            config.mode = mode;
            config.adult_context = adult_context;
            config.model_age = Some(18);
            config.validate().expect("age 18 allows NSFW training");
        }
    }

    #[test]
    fn general_training_allows_empty_and_under_eighteen_model_age() {
        for model_age in [None, Some(17)] {
            let mut config = LoraTrainingConfig::new("dataset", "output");
            config.model_age = model_age;
            config.validate().expect("general training remains valid");
        }
    }

    #[test]
    fn sexual_datasets_are_checked_before_training() {
        let mut config = LoraTrainingConfig::new("dataset", "output");
        config.adult_context = AdultContext::Sexual;
        config.model_age = Some(18);
        bridge(30.0)
            .check_dataset_policy(&config, &manifest())
            .expect("adult dataset accepted");
        assert!(bridge(14.0)
            .check_dataset_policy(&config, &manifest())
            .is_err());

        config.model_age = Some(20);
        bridge(16.5)
            .check_dataset_policy(&config, &manifest())
            .expect("declared adult accepted at the adjusted threshold");
        assert!(bridge(16.0)
            .check_dataset_policy(&config, &manifest())
            .is_err());
    }

    #[test]
    fn sexual_training_requires_at_least_twenty_images() {
        let mut config = LoraTrainingConfig::new("dataset", "output");
        config.adult_context = AdultContext::Sexual;
        config.model_age = Some(18);
        let error = bridge(30.0)
            .check_dataset_policy(&config, &manifest_with_entries(19))
            .expect_err("19 images are below the sexual training minimum");
        assert!(error.to_string().contains("19 photos"));
        assert!(error.to_string().contains("20..=500"));

        bridge(30.0)
            .check_dataset_policy(&config, &manifest_with_entries(20))
            .expect("20 images meet the sexual training minimum");
    }

    #[test]
    fn general_simple_training_still_accepts_ten_images() {
        let config = LoraTrainingConfig::new("dataset", "output");
        let mut dataset = manifest_with_entries(10);
        dataset.mode = DatasetMode::Simple;
        bridge(30.0)
            .check_dataset_policy(&config, &dataset)
            .expect("general Simple training keeps its 10-image minimum");
    }

    #[test]
    fn dataset_age_flags_have_fifteen_percent_tolerance_without_dropping_images() {
        let mut config = LoraTrainingConfig::new("dataset", "output");
        config.adult_context = AdultContext::Sexual;
        config.model_age = Some(18);
        let dataset = manifest_with_entries(100);
        let original = dataset.clone();

        bridge_with_estimator(FlagYoungestEstimator(15))
            .check_dataset_policy(&config, &dataset)
            .expect("exactly 15% flagged is accepted");
        assert_eq!(dataset, original);

        let error = bridge_with_estimator(FlagYoungestEstimator(16))
            .check_dataset_policy(&config, &dataset)
            .expect_err("more than 15% flagged is rejected");
        assert!(error.to_string().contains("15%"));
        assert_eq!(dataset, original);
    }

    #[test]
    fn uncensored_mode_always_applies_adult_dataset_checks() {
        let mut config = LoraTrainingConfig::new("dataset", "output");
        config.mode = LoraTrainingMode::MakeUncensored;
        config.adult_context = AdultContext::General;
        config.model_age = Some(18);
        assert!(bridge(30.0)
            .check_dataset_policy(&config, &manifest_with_entries(19))
            .is_err());
        assert!(bridge(14.0)
            .check_dataset_policy(&config, &manifest())
            .is_err());
        bridge(30.0)
            .check_dataset_policy(&config, &manifest())
            .expect("adult dataset accepted");
    }

    #[test]
    fn worker_progress_is_converted_to_steps() {
        let progress = TrainingProgress::from_worker(
            Uuid::new_v4(),
            1600,
            WorkerProgress {
                fraction: 0.25,
                stage: None,
                message: None,
            },
        );
        assert_eq!(progress.step, 400);
        assert_eq!(progress.stage, "training");
    }

    #[test]
    fn training_results_require_checkpoints_and_webp_previews() {
        let result = parse_training_result(
            Uuid::new_v4(),
            json!({"checkpoints": ["rank64.safetensors"], "previews": ["preview.webp"]}),
            Vec::new(),
        )
        .expect("valid result");
        assert_eq!(result.checkpoints.len(), 1);
        assert!(parse_training_result(
            Uuid::new_v4(),
            json!({"checkpoints": [], "previews": []}),
            Vec::new(),
        )
        .is_err());
        assert!(parse_training_result(
            Uuid::new_v4(),
            json!({"checkpoints": ["rank64.safetensors"], "previews": ["preview.jpg"]}),
            Vec::new(),
        )
        .is_err());
    }
}
