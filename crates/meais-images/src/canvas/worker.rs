use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use meais_core::gpu_lock::GpuLock;
use meais_core::worker::{
    WorkerEnvelope, WorkerEvent, WorkerExitCode, WorkerLog, WorkerLogLevel, WorkerMessage,
    WorkerProgress, WorkerRequest, WorkerSpec, WorkerSupervisor,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::mpsc;
use uuid::Uuid;

use crate::canvas::spec::CanvasJobSpec;
use crate::policy::{ensure_image_allowed, AdultContext, AgeEstimator};
use crate::{CancellationToken, ImagesError, Result};

pub const CANVAS_OPERATION: &str = "forgecraft.canvas.generate";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanvasProgressEvent {
    pub job_id: Uuid,
    pub request_id: Uuid,
    pub fraction: f32,
    pub stage: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

impl CanvasProgressEvent {
    fn from_worker(job_id: Uuid, request_id: Uuid, progress: WorkerProgress) -> Self {
        Self {
            job_id,
            request_id,
            fraction: progress.fraction.clamp(0.0, 1.0),
            stage: progress.stage.unwrap_or_else(|| "generating".into()),
            message: progress.message,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanvasJobResult {
    pub job_id: Uuid,
    pub request_id: Uuid,
    pub output: Value,
    pub artifacts: Vec<PathBuf>,
}

pub struct CanvasWorkerBridge {
    supervisor: WorkerSupervisor,
    model_id: String,
    age_estimator: Arc<dyn AgeEstimator>,
}

impl fmt::Debug for CanvasWorkerBridge {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CanvasWorkerBridge")
            .field("model_id", &self.model_id)
            .finish_non_exhaustive()
    }
}

impl CanvasWorkerBridge {
    pub fn new(
        mut spec: WorkerSpec,
        model_id: impl Into<String>,
        gpu_lock: GpuLock,
        age_estimator: Arc<dyn AgeEstimator>,
    ) -> Self {
        let model_id = model_id.into();
        spec.app = "meais-chat".into();
        spec.tab = "images/canvas".into();
        spec.model_id = Some(model_id.clone());
        spec.requires_gpu = true;
        if spec.vram_mb == 0 {
            spec.vram_mb = 12_288;
        }
        if spec.kill_timeout == Duration::ZERO {
            spec.kill_timeout = Duration::from_secs(5);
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

    pub fn worker_request(&self, job: &CanvasJobSpec) -> Result<WorkerRequest> {
        job.validate()?;
        let mut input = serde_json::to_value(job)?;
        let mut parameters = job.parameters.clone();
        let explicit_output_path = parameters
            .get("output_path")
            .and_then(Value::as_str)
            .is_some_and(|value| !value.trim().is_empty());
        if !explicit_output_path {
            let configured = ["output_directory", "output_dir"]
                .into_iter()
                .find_map(|key| parameters.get(key).and_then(Value::as_str))
                .filter(|value| !value.trim().is_empty())
                .map(PathBuf::from)
                .unwrap_or_else(default_output_directory);
            let resolved = absolute_path(configured).to_string_lossy().into_owned();
            parameters.insert("output_directory".into(), Value::String(resolved.clone()));
            if let Some(object) = input.as_object_mut() {
                object.insert("output_directory".into(), Value::String(resolved));
            }
        }
        Ok(WorkerRequest {
            operation: CANVAS_OPERATION.into(),
            model_id: Some(self.model_id.clone()),
            input,
            parameters,
        })
    }

    pub async fn run_job(
        &self,
        job: &CanvasJobSpec,
        progress: Option<mpsc::UnboundedSender<CanvasProgressEvent>>,
        cancellation: CancellationToken,
    ) -> Result<CanvasJobResult> {
        if cancellation.is_cancelled() {
            return Err(ImagesError::Cancelled);
        }
        self.check_job_inputs(job)?;
        let request = self.worker_request(job)?;
        let envelope = WorkerEnvelope::request(request);
        let request_id = envelope.request_id;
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
                            CanvasProgressEvent::from_worker(job.id, request_id, worker_progress),
                        );
                    }
                    WorkerMessage::Log(log) => emit_log(log),
                    WorkerMessage::Result(worker_result) => {
                        result = Some((worker_result.output, worker_result.artifacts));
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
                        let (output, artifacts) = result.ok_or_else(|| {
                            ImagesError::Worker("the worker exited without a result".into())
                        })?;
                        if artifacts.is_empty() {
                            return Err(ImagesError::Worker(
                                "the Canvas worker returned no image artifacts".into(),
                            ));
                        }
                        self.check_images(job.adult_context, &artifacts)?;
                        return Ok(CanvasJobResult {
                            job_id: job.id,
                            request_id,
                            output,
                            artifacts,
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

    fn check_job_inputs(&self, job: &CanvasJobSpec) -> Result<()> {
        job.validate()?;
        if !job.adult_context.is_sexual() {
            return Ok(());
        }
        for path in [job.source_image.as_deref(), job.mask_image.as_deref()]
            .into_iter()
            .flatten()
        {
            ensure_image_allowed(job.adult_context, path, self.age_estimator.as_ref(), None)?;
        }
        Ok(())
    }

    fn check_images(&self, context: AdultContext, paths: &[PathBuf]) -> Result<()> {
        if !context.is_sexual() {
            return Ok(());
        }
        for path in paths {
            ensure_image_allowed(context, path, self.age_estimator.as_ref(), None)?;
        }
        Ok(())
    }
}

fn default_output_directory() -> PathBuf {
    meais_core::MeaisPaths::resolve()
        .map(|paths| paths.home().join("outputs").join("images"))
        .map(absolute_path)
        .unwrap_or_else(|_| absolute_path(PathBuf::from("outputs").join("images")))
}

fn absolute_path(path: PathBuf) -> PathBuf {
    if path.is_absolute() {
        path
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(&path))
            .unwrap_or(path)
    }
}

fn send_progress(
    sender: &Option<mpsc::UnboundedSender<CanvasProgressEvent>>,
    progress: CanvasProgressEvent,
) {
    if let Some(sender) = sender {
        let _ = sender.send(progress);
    }
}

fn emit_log(log: WorkerLog) {
    match log.level {
        WorkerLogLevel::Trace => tracing::trace!(target: "meais_images::canvas", "{}", log.message),
        WorkerLogLevel::Debug => tracing::debug!(target: "meais_images::canvas", "{}", log.message),
        WorkerLogLevel::Info => tracing::info!(target: "meais_images::canvas", "{}", log.message),
        WorkerLogLevel::Warn => tracing::warn!(target: "meais_images::canvas", "{}", log.message),
        WorkerLogLevel::Error => tracing::error!(target: "meais_images::canvas", "{}", log.message),
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use meais_core::gpu_lock::GpuLock;
    use meais_core::worker::{WorkerProgress, WorkerSpec};
    use uuid::Uuid;

    use super::{CanvasProgressEvent, CanvasWorkerBridge, CANVAS_OPERATION};
    use crate::canvas::spec::{CanvasJobSpec, ImageSize};
    use crate::policy::{AdultContext, AgeEstimator, ImageAgeAssessment};
    use crate::Result;

    struct FixedAgeEstimator(f32);

    impl AgeEstimator for FixedAgeEstimator {
        fn assess_image(&self, _image_path: &Path) -> Result<ImageAgeAssessment> {
            Ok(ImageAgeAssessment::person(self.0, 0.95))
        }
    }

    fn bridge(age: f32) -> CanvasWorkerBridge {
        CanvasWorkerBridge::new(
            WorkerSpec::new("canvas-worker"),
            "z-image-turbo-fp8",
            GpuLock::new("unused-gpu.lock"),
            Arc::new(FixedAgeEstimator(age)),
        )
    }

    #[test]
    fn worker_request_uses_the_json_lines_contract() {
        let job = CanvasJobSpec::new("a portrait");
        let request = bridge(30.0).worker_request(&job).expect("worker request");
        assert_eq!(request.operation, CANVAS_OPERATION);
        assert_eq!(request.model_id.as_deref(), Some("z-image-turbo-fp8"));
        assert_eq!(request.input["seed"].as_u64(), Some(job.seed));
        assert_eq!(request.input["nsfw_enabled"].as_bool(), Some(false));

        let mut nsfw_job = CanvasJobSpec::new("an unrestricted portrait");
        nsfw_job.nsfw_enabled = true;
        let request = bridge(30.0)
            .worker_request(&nsfw_job)
            .expect("NSFW worker request");
        assert_eq!(request.input["nsfw_enabled"].as_bool(), Some(true));
    }

    #[test]
    fn unified_vram_tiers_produce_optimized_worker_precision_and_offload() {
        use meais_core::automode::{
            classify_hardware, generation_preset, HardwareTier, BF16_RAM_MIN_MB, TURBO_16GB_MODEL,
            TURBO_BF16_MODEL, VRAM_16_GIB_MB, VRAM_24_MIN_MB,
        };
        use meais_core::setup::{recommend_for_vram, VramTier};

        for (vram_mb, ram_mb, budget_gib, expected_tier) in [
            (12 * 1024, 32 * 1024, 12.0, VramTier::Below16),
            (VRAM_16_GIB_MB, 64 * 1024, 16.0, VramTier::From16To23),
            (VRAM_24_MIN_MB - 1, 64 * 1024, 22.0, VramTier::From16To23),
            (
                VRAM_24_MIN_MB,
                BF16_RAM_MIN_MB - 1,
                22.5,
                VramTier::AtLeast24,
            ),
            (24 * 1024, BF16_RAM_MIN_MB, 24.0, VramTier::AtLeast24),
        ] {
            let recommendation = recommend_for_vram(vram_mb, ram_mb);
            assert_eq!(recommendation.tier, expected_tier);
            let hw_tier = classify_hardware(vram_mb, ram_mb);
            let automatic = generation_preset(hw_tier, budget_gib, ram_mb as f64 / 1024.0, &[]);
            assert_eq!(recommendation.image_model_id, automatic.model_id);
            assert_eq!(recommendation.image_precision, automatic.precision);
            assert!(!matches!(
                recommendation.image_precision.as_str(),
                "fp32" | "float32"
            ));

            let mut job = CanvasJobSpec::new("a portrait");
            job.base_model_id = recommendation.image_model_id.clone();
            job.parameters.insert(
                "precision".into(),
                serde_json::Value::String(recommendation.image_precision.clone()),
            );
            job.parameters.insert(
                "cpu_offload".into(),
                serde_json::Value::Bool(recommendation.cpu_offload),
            );
            let request = bridge(30.0).worker_request(&job).expect("worker request");
            assert_eq!(
                request.parameters["precision"].as_str(),
                Some(recommendation.image_precision.as_str())
            );
            assert_eq!(
                request.parameters["cpu_offload"].as_bool(),
                Some(recommendation.cpu_offload)
            );
        }

        let sixteen = recommend_for_vram(VRAM_16_GIB_MB, 64 * 1024);
        assert_eq!(sixteen.image_model_id, TURBO_16GB_MODEL);
        assert_eq!(sixteen.image_precision, "fp8");
        assert!(!sixteen.cpu_offload);
        assert_eq!(
            classify_hardware(VRAM_16_GIB_MB, 64 * 1024),
            HardwareTier::Vram16
        );
        let twenty_four_bf16 = recommend_for_vram(24 * 1024, BF16_RAM_MIN_MB);
        assert_eq!(twenty_four_bf16.image_model_id, TURBO_BF16_MODEL);
        assert_eq!(twenty_four_bf16.image_precision, "bf16");
        let twenty_four_fp8 = recommend_for_vram(24 * 1024, BF16_RAM_MIN_MB - 1);
        assert_eq!(twenty_four_fp8.image_model_id, TURBO_16GB_MODEL);
        assert_eq!(twenty_four_fp8.image_precision, "fp8");
    }

    #[test]
    fn canvas_worker_request_uses_absolute_output_directories() {
        let mut job = CanvasJobSpec::new("a portrait");
        let default_request = bridge(30.0).worker_request(&job).expect("worker request");
        let default_dir = default_request.parameters["output_directory"]
            .as_str()
            .expect("default output directory");
        assert!(PathBuf::from(default_dir).is_absolute());
        assert_eq!(
            default_request.input["output_directory"].as_str(),
            Some(default_dir)
        );
        assert_eq!(
            default_request.input["output_format"].as_str(),
            Some("webp")
        );

        job.parameters.insert(
            "output_directory".into(),
            serde_json::Value::String("relative/canvas-out".into()),
        );
        let request = bridge(30.0).worker_request(&job).expect("worker request");
        let directory = request.parameters["output_directory"]
            .as_str()
            .expect("explicit output directory");
        assert!(PathBuf::from(directory).is_absolute());
        assert!(directory.ends_with("relative/canvas-out"));
    }

    #[test]
    fn restyle_and_outpaint_parameters_reach_the_worker_json() {
        let restyle = CanvasJobSpec::for_restyle("pencil drawing", "source.webp", 65);
        let request = bridge(30.0)
            .worker_request(&restyle)
            .expect("restyle request");
        assert_eq!(request.input["mode"].as_str(), Some("restyle"));
        assert_eq!(request.input["restyle_strength_percent"].as_u64(), Some(65));

        let outpaint = CanvasJobSpec::for_outpaint(
            "extend the scene",
            "source.webp",
            ImageSize::new(1536, 1024),
        );
        let request = bridge(30.0)
            .worker_request(&outpaint)
            .expect("outpaint request");
        assert_eq!(request.input["mode"].as_str(), Some("outpaint"));
        assert_eq!(
            request.input["outpaint_target_size"]["width"].as_u64(),
            Some(1536)
        );
        assert_eq!(
            request.input["outpaint_target_size"]["height"].as_u64(),
            Some(1024)
        );
    }

    #[test]
    fn adult_source_images_are_checked_before_dispatch() {
        let mut job = CanvasJobSpec::new("edit a portrait");
        job.mode = crate::canvas::spec::GenerationMode::Img2Img;
        job.source_image = Some(PathBuf::from("source.webp"));
        job.adult_context = AdultContext::Sexual;
        bridge(30.0)
            .check_job_inputs(&job)
            .expect("adult source accepted");
        bridge(17.0)
            .check_job_inputs(&job)
            .expect("seventeen-year-old estimate accepted");
        assert!(bridge(14.0).check_job_inputs(&job).is_err());
    }

    #[test]
    fn progress_preserves_job_and_request_ids() {
        let job_id = Uuid::new_v4();
        let request_id = Uuid::new_v4();
        let event = CanvasProgressEvent::from_worker(
            job_id,
            request_id,
            WorkerProgress {
                fraction: 0.5,
                stage: None,
                message: Some("halfway".into()),
            },
        );
        assert_eq!(event.job_id, job_id);
        assert_eq!(event.request_id, request_id);
        assert_eq!(event.stage, "generating");
        assert_eq!(event.fraction, 0.5);
    }
}
