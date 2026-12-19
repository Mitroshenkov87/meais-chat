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
use crate::policy::{ensure_image_allowed, AdultContext, AgeEstimator};
use crate::{CancellationToken, ImagesError, Result};

pub const TRAINING_OPERATION: &str = "forgecraft.forge.train_lora";
pub const PREVIEW_FORMAT: OutputFormat = OutputFormat::Webp;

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
    pub dataset_root: PathBuf,
    pub dataset_mode: DatasetMode,
    pub base_model: BaseModelKind,
    pub output_directory: PathBuf,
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
}

impl Default for LoraTrainingConfig {
    fn default() -> Self {
        Self {
            dataset_root: PathBuf::new(),
            dataset_mode: DatasetMode::Simple,
            base_model: BaseModelKind::ZImageTurboWithDeDistill,
            output_directory: PathBuf::new(),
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
        }
    }
}

impl LoraTrainingConfig {
    pub fn new(
        dataset_root: impl Into<PathBuf>,
        output_directory: impl Into<PathBuf>,
    ) -> Self {
        Self {
            dataset_root: dataset_root.into(),
            output_directory: output_directory.into(),
            ..Self::default()
        }
    }

    pub fn seed_display(&self) -> String {
        self.training_seed.to_string()
    }

    pub fn preview_format(&self) -> OutputFormat {
        PREVIEW_FORMAT
    }

    pub fn validate(&self) -> Result<()> {
        if self.dataset_root.as_os_str().is_empty() || self.output_directory.as_os_str().is_empty() {
            return Err(ImagesError::invalid_input(
                "training configuration",
                "dataset and output directories must be populated",
            ));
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
            fs::create_dir_all(parent)
                .map_err(|error| ImagesError::io(format!("creating {}", parent.display()), error))?;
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
        let dataset = scan_dataset(&config.dataset_root, config.dataset_mode)?;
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
        let dataset = match self.preflight(&job.config) {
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
                            ImagesError::Worker("the worker exited without a training result".into())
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
        if !config.adult_context.is_sexual() {
            return Ok(());
        }
        for image_path in dataset.training_images() {
            ensure_image_allowed(
                config.adult_context,
                image_path,
                self.age_estimator.as_ref(),
            )?;
        }
        Ok(())
    }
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
        WorkerLogLevel::Trace => tracing::trace!(target: "meais_images::training", "{}", log.message),
        WorkerLogLevel::Debug => tracing::debug!(target: "meais_images::training", "{}", log.message),
        WorkerLogLevel::Info => tracing::info!(target: "meais_images::training", "{}", log.message),
        WorkerLogLevel::Warn => tracing::warn!(target: "meais_images::training", "{}", log.message),
        WorkerLogLevel::Error => tracing::error!(target: "meais_images::training", "{}", log.message),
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
        parse_training_result, BaseModelKind, ForgeTrainingBridge, LoraTrainingConfig,
        TrainingProgress,
    };
    use crate::forge::dataset::{DatasetEntry, DatasetManifest, DATASET_SCHEMA};
    use crate::policy::{AdultContext, AgeEstimator, ImageAgeAssessment};
    use crate::Result;

    struct FixedAgeEstimator(f32);

    impl AgeEstimator for FixedAgeEstimator {
        fn assess_image(&self, _image_path: &Path) -> Result<ImageAgeAssessment> {
            Ok(ImageAgeAssessment::person(self.0, 0.95))
        }
    }

    fn bridge(age: f32) -> ForgeTrainingBridge {
        ForgeTrainingBridge::new(
            WorkerSpec::new("training-worker"),
            "z-image-turbo-fp8",
            GpuLock::new("unused-gpu.lock"),
            Arc::new(FixedAgeEstimator(age)),
        )
    }

    fn manifest() -> DatasetManifest {
        DatasetManifest {
            schema: DATASET_SCHEMA.into(),
            root: PathBuf::from("dataset"),
            mode: crate::forge::dataset::DatasetMode::Expert,
            created_at: Utc::now(),
            entries: (0..5)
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

    #[test]
    fn training_defaults_match_the_owner_configuration() {
        let config = LoraTrainingConfig::new("dataset", "output");
        assert!(config.face_training_enabled);
        assert!(config.full_figure_enabled);
        assert_eq!(config.rank, 64);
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
    fn unsupported_base_model_is_rejected() {
        assert!(BaseModelKind::custom("moss-diffusion").is_err());
        assert!(BaseModelKind::custom("custom-diffusion").is_ok());
    }

    #[test]
    fn seed_is_persisted_with_the_configuration() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("training.json");
        let config = LoraTrainingConfig::new("dataset", "output");
        config.save_to(&path).expect("save configuration");
        let loaded = LoraTrainingConfig::load_from(&path).expect("load configuration");
        assert_eq!(loaded.training_seed, config.training_seed);
    }

    #[test]
    fn sexual_datasets_are_checked_before_training() {
        let mut config = LoraTrainingConfig::new("dataset", "output");
        config.adult_context = AdultContext::Sexual;
        bridge(30.0)
            .check_dataset_policy(&config, &manifest())
            .expect("adult dataset accepted");
        assert!(bridge(16.0)
            .check_dataset_policy(&config, &manifest())
            .is_err());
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
