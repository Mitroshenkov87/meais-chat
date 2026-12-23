use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use meais_chat_engine::CancellationToken;
use meais_core::gpu_lock::GpuLock;
use meais_core::mdl::{ModelKind, ModelStore};
use meais_core::worker::{
    WorkerEnvelope, WorkerEvent, WorkerExitCode, WorkerLog, WorkerLogLevel, WorkerMessage,
    WorkerRequest, WorkerSpec, WorkerSupervisor,
};
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use uuid::Uuid;

use crate::clarity::encode::VideoCodec;
use crate::{Result, ViewerError};

pub const ENLARGE_OPERATION: &str = "viewcraft.enlarge";
pub const CLARITY_OPERATION: &str = "viewcraft.clarity";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerModelRef {
    pub model_id: String,
    pub root: PathBuf,
    pub kind: ModelKind,
}

impl WorkerModelRef {
    pub fn resolve(store: &ModelStore, model_id: &str) -> Result<Self> {
        meais_core::mdl::types::validate_model_id(model_id)?;
        let descriptor = store.read_model(model_id)?;
        if !matches!(descriptor.kind, ModelKind::Upscaler | ModelKind::Video) {
            return Err(ViewerError::invalid_input(
                "worker model",
                "an MDL upscaler or video model is required",
            ));
        }
        Ok(Self {
            model_id: descriptor.id,
            root: store.resolve_model_path(model_id)?,
            kind: descriptor.kind,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EnlargeScale {
    #[serde(rename = "4x")]
    X4,
    #[serde(rename = "8x")]
    X8,
}

impl EnlargeScale {
    pub fn factor(self) -> u32 {
        match self {
            Self::X4 => 4,
            Self::X8 => 8,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EnlargeOutputFormat {
    Avif,
    Png,
    Jpeg,
    #[default]
    Webp,
}

impl EnlargeOutputFormat {
    pub fn extension(self) -> &'static str {
        match self {
            Self::Avif => "avif",
            Self::Png => "png",
            Self::Jpeg => "jpg",
            Self::Webp => "webp",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnlargeRequest {
    pub model_id: String,
    pub input_path: PathBuf,
    pub output_path: PathBuf,
    pub scale: EnlargeScale,
    pub tile_size: u32,
    pub face_enhance: bool,
    pub output_format: EnlargeOutputFormat,
}

impl EnlargeRequest {
    pub fn validate(&self) -> Result<()> {
        validate_model_id(&self.model_id)?;
        validate_path("Enlarge input", &self.input_path)?;
        validate_path("Enlarge output", &self.output_path)?;
        if self.input_path == self.output_path {
            return Err(ViewerError::invalid_input(
                "Enlarge output",
                "input and output paths must differ",
            ));
        }
        if !(64..=4096).contains(&self.tile_size) || !self.tile_size.is_power_of_two() {
            return Err(ViewerError::invalid_input(
                "Enlarge tile size",
                "tile size must be a power of two between 64 and 4096",
            ));
        }
        if self
            .output_path
            .extension()
            .and_then(|extension| extension.to_str())
            .is_none_or(|extension| !extension.eq_ignore_ascii_case(self.output_format.extension()))
        {
            return Err(ViewerError::invalid_input(
                "Enlarge output",
                "the output extension must match the selected format",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClarityMediaKind {
    Image,
    Video,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DynamicRange {
    #[default]
    Sdr,
    Hdr10,
    Hlg,
    DolbyVision,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ClarityLimits {
    pub sdr_only: bool,
    pub allow_frame_interpolation: bool,
    pub allow_generative_detail: bool,
    pub max_sharpen_strength: f32,
}

impl ClarityLimits {
    pub const STRICT: Self = Self {
        sdr_only: true,
        allow_frame_interpolation: false,
        allow_generative_detail: false,
        max_sharpen_strength: 0.5,
    };
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClarityRequest {
    pub model_id: String,
    pub input_path: PathBuf,
    pub output_path: PathBuf,
    pub media_kind: ClarityMediaKind,
    pub dynamic_range: DynamicRange,
    #[serde(default)]
    pub video_codec: VideoCodec,
    pub denoise_strength: f32,
    pub deblock_strength: f32,
    pub sharpen_strength: f32,
    pub preserve_grain: bool,
    pub frame_interpolation: bool,
    pub generative_detail: bool,
}

impl ClarityRequest {
    pub fn new(
        model_id: impl Into<String>,
        input_path: impl Into<PathBuf>,
        output_path: impl Into<PathBuf>,
        media_kind: ClarityMediaKind,
    ) -> Self {
        Self {
            model_id: model_id.into(),
            input_path: input_path.into(),
            output_path: output_path.into(),
            media_kind,
            dynamic_range: DynamicRange::Sdr,
            video_codec: VideoCodec::Av1,
            denoise_strength: 0.35,
            deblock_strength: 0.25,
            sharpen_strength: 0.2,
            preserve_grain: true,
            frame_interpolation: false,
            generative_detail: false,
        }
    }

    pub fn validate(&self) -> Result<()> {
        validate_model_id(&self.model_id)?;
        validate_path("Clarity input", &self.input_path)?;
        validate_path("Clarity output", &self.output_path)?;
        if self.input_path == self.output_path {
            return Err(ViewerError::invalid_input(
                "Clarity output",
                "input and output paths must differ",
            ));
        }
        if self.dynamic_range != DynamicRange::Sdr {
            return Err(ViewerError::invalid_input(
                "Clarity dynamic range",
                "Clarity accepts SDR sources only; tone-map HDR to SDR before restoration",
            ));
        }
        if self.frame_interpolation {
            return Err(ViewerError::invalid_input(
                "Clarity frame interpolation",
                "frame interpolation is outside the Clarity restoration contract",
            ));
        }
        if self.generative_detail {
            return Err(ViewerError::invalid_input(
                "Clarity generative detail",
                "generative detail and hallucinated texture are disabled",
            ));
        }
        for (name, value) in [
            ("denoise", self.denoise_strength),
            ("deblock", self.deblock_strength),
            ("sharpen", self.sharpen_strength),
        ] {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(ViewerError::invalid_input(
                    "Clarity strength",
                    format!("{name} must be finite and between zero and one"),
                ));
            }
        }
        if self.sharpen_strength > ClarityLimits::STRICT.max_sharpen_strength {
            return Err(ViewerError::invalid_input(
                "Clarity sharpening",
                "sharpening is capped to prevent an artificial hallucination look",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ViewerWorkerProgress {
    pub operation: String,
    pub request_id: Uuid,
    pub fraction: f32,
    pub stage: Option<String>,
    pub message: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ViewerWorkerResult {
    pub output_path: PathBuf,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub duration_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub artifacts: Vec<PathBuf>,
}

#[derive(Debug, Clone)]
struct ViewerWorkerBridge {
    spec: WorkerSpec,
    gpu_lock: GpuLock,
}

impl ViewerWorkerBridge {
    fn new(mut spec: WorkerSpec, gpu_lock: GpuLock, tab: &str) -> Self {
        spec.app = "meais-chat".into();
        spec.tab = tab.into();
        spec.requires_gpu = true;
        if spec.vram_mb == 0 {
            spec.vram_mb = 8_192;
        }
        if spec.kill_timeout == Duration::ZERO {
            spec.kill_timeout = Duration::from_secs(5);
        }
        Self { spec, gpu_lock }
    }

    async fn execute<Request>(
        &self,
        operation: &str,
        model_id: &str,
        request: &Request,
        expected_output: &Path,
        progress: Option<mpsc::UnboundedSender<ViewerWorkerProgress>>,
        cancellation: CancellationToken,
    ) -> Result<ViewerWorkerResult>
    where
        Request: Serialize,
    {
        if cancellation.is_cancelled() {
            return Err(ViewerError::Cancelled);
        }
        let envelope = WorkerEnvelope::request(WorkerRequest {
            operation: operation.into(),
            model_id: Some(model_id.into()),
            input: serde_json::to_value(request)?,
            parameters: BTreeMap::new(),
        });
        let request_id = envelope.request_id;
        let mut spec = self.spec.clone();
        spec.model_id = Some(model_id.into());
        spec.requires_gpu = true;
        let supervisor = WorkerSupervisor::new(spec).with_gpu_lock(self.gpu_lock.clone());
        let mut handle = supervisor.spawn(envelope).await?;
        let mut result = None;
        let mut artifacts = Vec::new();
        loop {
            let event = tokio::select! {
                _ = cancellation.cancelled() => {
                    let _ = handle.cancel_and_wait().await;
                    return Err(ViewerError::Cancelled);
                }
                event = handle.recv() => event,
            };
            match event {
                Some(WorkerEvent::Message(envelope)) => match envelope.message {
                    WorkerMessage::Progress(worker_progress) => {
                        if let Some(sender) = &progress {
                            let _ = sender.send(ViewerWorkerProgress {
                                operation: operation.into(),
                                request_id,
                                fraction: worker_progress.fraction,
                                stage: worker_progress.stage,
                                message: worker_progress.message,
                            });
                        }
                    }
                    WorkerMessage::Log(log) => emit_log(log),
                    WorkerMessage::Result(worker_result) => {
                        if result.is_some() {
                            return Err(ViewerError::Worker(
                                "the worker returned more than one result".into(),
                            ));
                        }
                        result = Some(serde_json::from_value::<ViewerWorkerResult>(
                            worker_result.output,
                        )?);
                        artifacts = worker_result.artifacts;
                    }
                    WorkerMessage::Error(error) => {
                        let _ = handle.cancel_and_wait().await;
                        return Err(ViewerError::Worker(format!(
                            "{}: {}",
                            error.code, error.message
                        )));
                    }
                    WorkerMessage::Request(_) | WorkerMessage::Cancel(_) => {
                        return Err(ViewerError::Worker(
                            "the worker sent an invalid response envelope".into(),
                        ));
                    }
                },
                Some(WorkerEvent::Exited(exit_code)) => match exit_code {
                    WorkerExitCode::Ok => {
                        let mut result = result.ok_or_else(|| {
                            ViewerError::Worker("the worker exited without a result".into())
                        })?;
                        if result.output_path != expected_output {
                            return Err(ViewerError::Worker(
                                "the worker returned an unexpected output path".into(),
                            ));
                        }
                        result.artifacts = artifacts;
                        if !result.artifacts.is_empty()
                            && !result.artifacts.iter().any(|path| path == expected_output)
                        {
                            return Err(ViewerError::Worker(
                                "the worker artifacts do not contain the requested output".into(),
                            ));
                        }
                        return Ok(result);
                    }
                    WorkerExitCode::Cancelled => return Err(ViewerError::Cancelled),
                    code => {
                        return Err(ViewerError::Worker(format!(
                            "the worker exited with code {}",
                            code.code()
                        )))
                    }
                },
                None => {
                    return Err(ViewerError::Worker(
                        "the worker event stream ended unexpectedly".into(),
                    ))
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct EnlargeWorkerBridge {
    inner: ViewerWorkerBridge,
}

impl EnlargeWorkerBridge {
    pub fn new(spec: WorkerSpec, gpu_lock: GpuLock) -> Self {
        Self {
            inner: ViewerWorkerBridge::new(spec, gpu_lock, "viewer/enlarge"),
        }
    }

    pub fn worker_request(&self, request: &EnlargeRequest) -> Result<WorkerRequest> {
        request.validate()?;
        Ok(WorkerRequest {
            operation: ENLARGE_OPERATION.into(),
            model_id: Some(request.model_id.clone()),
            input: serde_json::to_value(request)?,
            parameters: BTreeMap::new(),
        })
    }

    pub async fn enlarge(
        &self,
        request: EnlargeRequest,
        progress: Option<mpsc::UnboundedSender<ViewerWorkerProgress>>,
        cancellation: CancellationToken,
    ) -> Result<ViewerWorkerResult> {
        request.validate()?;
        self.inner
            .execute(
                ENLARGE_OPERATION,
                &request.model_id,
                &request,
                &request.output_path,
                progress,
                cancellation,
            )
            .await
    }
}

#[derive(Debug, Clone)]
pub struct ClarityWorkerBridge {
    inner: ViewerWorkerBridge,
}

impl ClarityWorkerBridge {
    pub fn new(spec: WorkerSpec, gpu_lock: GpuLock) -> Self {
        Self {
            inner: ViewerWorkerBridge::new(spec, gpu_lock, "viewer/clarity"),
        }
    }

    pub fn worker_request(&self, request: &ClarityRequest) -> Result<WorkerRequest> {
        request.validate()?;
        let mut parameters = BTreeMap::new();
        parameters.insert("sdr_only".into(), true.into());
        parameters.insert("frame_interpolation".into(), false.into());
        parameters.insert("generative_detail".into(), false.into());
        Ok(WorkerRequest {
            operation: CLARITY_OPERATION.into(),
            model_id: Some(request.model_id.clone()),
            input: serde_json::to_value(request)?,
            parameters,
        })
    }

    pub async fn restore(
        &self,
        request: ClarityRequest,
        progress: Option<mpsc::UnboundedSender<ViewerWorkerProgress>>,
        cancellation: CancellationToken,
    ) -> Result<ViewerWorkerResult> {
        request.validate()?;
        self.inner
            .execute(
                CLARITY_OPERATION,
                &request.model_id,
                &request,
                &request.output_path,
                progress,
                cancellation,
            )
            .await
    }
}

fn emit_log(log: WorkerLog) {
    match log.level {
        WorkerLogLevel::Trace => {
            tracing::trace!(target: "meais_viewer::workers", "{}", log.message)
        }
        WorkerLogLevel::Debug => {
            tracing::debug!(target: "meais_viewer::workers", "{}", log.message)
        }
        WorkerLogLevel::Info => tracing::info!(target: "meais_viewer::workers", "{}", log.message),
        WorkerLogLevel::Warn => tracing::warn!(target: "meais_viewer::workers", "{}", log.message),
        WorkerLogLevel::Error => {
            tracing::error!(target: "meais_viewer::workers", "{}", log.message)
        }
    }
}

fn validate_model_id(model_id: &str) -> Result<()> {
    meais_core::mdl::types::validate_model_id(model_id).map_err(|_| {
        ViewerError::invalid_input(
            "worker model identifier",
            format!("`{model_id}` is not a valid MDL identifier"),
        )
    })
}

fn validate_path(kind: &str, path: &Path) -> Result<()> {
    if path.as_os_str().is_empty() {
        Err(ViewerError::invalid_input(
            kind,
            "the path must not be empty",
        ))
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use meais_chat_engine::CancellationToken;
    use meais_core::gpu_lock::GpuLock;
    use meais_core::worker::{WorkerSpec, WORKER_PROTOCOL};

    use super::{
        ClarityMediaKind, ClarityRequest, ClarityWorkerBridge, DynamicRange, EnlargeOutputFormat,
        EnlargeRequest, EnlargeScale, EnlargeWorkerBridge, CLARITY_OPERATION, ENLARGE_OPERATION,
    };

    fn enlarge_request() -> EnlargeRequest {
        EnlargeRequest {
            model_id: "viewcraft-upscaler".into(),
            input_path: "input.png".into(),
            output_path: "output.webp".into(),
            scale: EnlargeScale::X4,
            tile_size: 256,
            face_enhance: false,
            output_format: EnlargeOutputFormat::Webp,
        }
    }

    #[test]
    fn enlarge_uses_mdl_ids_and_json_lines_protocol_fields() {
        let bridge =
            EnlargeWorkerBridge::new(WorkerSpec::new("python"), GpuLock::new("unused-gpu.lock"));
        let request = bridge
            .worker_request(&enlarge_request())
            .expect("Enlarge request");
        assert_eq!(request.operation, ENLARGE_OPERATION);
        assert_eq!(request.input["scale"], "4x");
        assert_eq!(request.input["tile_size"], 256);
        let envelope = meais_core::worker::WorkerEnvelope::request(request);
        assert_eq!(envelope.protocol, WORKER_PROTOCOL);
    }

    #[test]
    fn enlarge_validates_tiles_and_output_format() {
        let mut request = enlarge_request();
        request.tile_size = 100;
        assert!(request.validate().is_err());
        request.tile_size = 256;
        request.output_path = "output.png".into();
        assert!(request.validate().is_err());
        request.output_path = "output.webp".into();
        request.scale = EnlargeScale::X8;
        assert_eq!(request.scale.factor(), 8);
        assert!(request.validate().is_ok());
        request.output_format = EnlargeOutputFormat::Jpeg;
        request.output_path = "output.jpg".into();
        assert!(request.validate().is_ok());
        request.output_format = EnlargeOutputFormat::Avif;
        request.output_path = "output.avif".into();
        assert!(request.validate().is_ok());
        request.output_format = EnlargeOutputFormat::Png;
        request.output_path = "output.png".into();
        assert!(request.validate().is_ok());
    }

    #[test]
    fn clarity_enforces_sdr_and_non_generative_limits() {
        let mut request = ClarityRequest::new(
            "viewcraft-clarity",
            "input.mkv",
            "output.mkv",
            ClarityMediaKind::Video,
        );
        assert!(request.validate().is_ok());
        request.dynamic_range = DynamicRange::Hdr10;
        assert!(request.validate().is_err());
        request.dynamic_range = DynamicRange::Sdr;
        request.frame_interpolation = true;
        assert!(request.validate().is_err());
        request.frame_interpolation = false;
        request.generative_detail = true;
        assert!(request.validate().is_err());
        request.generative_detail = false;
        request.sharpen_strength = 0.9;
        assert!(request.validate().is_err());
    }

    #[test]
    fn clarity_parameters_pin_restoration_boundaries() {
        let bridge =
            ClarityWorkerBridge::new(WorkerSpec::new("python"), GpuLock::new("unused-gpu.lock"));
        let request = bridge
            .worker_request(&ClarityRequest::new(
                "viewcraft-clarity",
                "input.png",
                "output.png",
                ClarityMediaKind::Image,
            ))
            .expect("Clarity request");
        assert_eq!(request.operation, CLARITY_OPERATION);
        assert_eq!(request.parameters["sdr_only"], true);
        assert_eq!(request.parameters["frame_interpolation"], false);
        assert_eq!(request.parameters["generative_detail"], false);
    }

    #[tokio::test]
    async fn cancelled_requests_do_not_spawn_or_acquire_the_gpu() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let bridge = EnlargeWorkerBridge::new(
            WorkerSpec::new("worker-that-must-not-start"),
            GpuLock::new(directory.path().join("gpu.lock")),
        );
        let cancellation = CancellationToken::new();
        cancellation.cancel();
        let result = bridge.enlarge(enlarge_request(), None, cancellation).await;
        assert!(matches!(result, Err(crate::ViewerError::Cancelled)));
        assert!(!directory.path().join("gpu.lock").exists());
    }
}
