use std::path::{Path, PathBuf};
use std::time::Duration;

use meais_core::worker::{
    WorkerEnvelope, WorkerEvent, WorkerExitCode, WorkerLog, WorkerLogLevel, WorkerMessage,
    WorkerProgress, WorkerRequest, WorkerSpec, WorkerSupervisor,
};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{json, Value};
use tokio::sync::mpsc;

use super::caption::write_caption;
use crate::{CancellationToken, ImagesError, Result};

pub const PREPARE_DATASET_OPERATION: &str = "forgecraft.forge.prepare_dataset";
pub const DEFAULT_PREPARE_RESOLUTION: u32 = 768;
pub const PREPARE_DATASET_RESOLUTIONS: [u32; 3] = [512, 768, 1024];

fn default_resolution() -> u32 {
    DEFAULT_PREPARE_RESOLUTION
}

fn string_or_default<'de, D>(deserializer: D) -> std::result::Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(Option::<String>::deserialize(deserializer)?.unwrap_or_default())
}

fn path_or_default<'de, D>(deserializer: D) -> std::result::Result<PathBuf, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(Option::<PathBuf>::deserialize(deserializer)?.unwrap_or_default())
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrepareDatasetConfig {
    pub input_dir: PathBuf,
    pub output_dir: PathBuf,
    pub trigger_token: String,
    #[serde(default = "default_resolution")]
    pub resolution: u32,
    #[serde(default)]
    pub nsfw_enabled: bool,
    /// Subject-region Laplacian threshold (default 80.0 in the worker).
    /// `Some(0.0)` disables blur rejection completely.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blur_threshold: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dedup_threshold: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_dimension: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub captioner_model_path: Option<String>,
}

impl PrepareDatasetConfig {
    pub fn new(
        input_dir: impl Into<PathBuf>,
        output_dir: impl Into<PathBuf>,
        trigger_token: impl Into<String>,
    ) -> Self {
        Self {
            input_dir: input_dir.into(),
            output_dir: output_dir.into(),
            trigger_token: trigger_token.into(),
            resolution: DEFAULT_PREPARE_RESOLUTION,
            nsfw_enabled: false,
            blur_threshold: None,
            dedup_threshold: None,
            min_dimension: None,
            captioner_model_path: None,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.input_dir.as_os_str().is_empty() {
            return Err(ImagesError::invalid_input(
                "dataset preparation",
                "input_dir must not be empty",
            ));
        }
        if self.output_dir.as_os_str().is_empty() {
            return Err(ImagesError::invalid_input(
                "dataset preparation",
                "output_dir must not be empty",
            ));
        }
        if self.trigger_token.trim().is_empty() {
            return Err(ImagesError::invalid_input(
                "dataset preparation",
                "trigger_token must not be empty",
            ));
        }
        if !PREPARE_DATASET_RESOLUTIONS.contains(&self.resolution) {
            return Err(ImagesError::invalid_input(
                "dataset preparation",
                "resolution must be 512, 768, or 1024",
            ));
        }
        if let Some(threshold) = self.blur_threshold {
            if !threshold.is_finite() || threshold < 0.0 {
                return Err(ImagesError::invalid_input(
                    "dataset preparation",
                    "blur_threshold must be a finite non-negative number",
                ));
            }
        }
        if self.min_dimension == Some(0) {
            return Err(ImagesError::invalid_input(
                "dataset preparation",
                "min_dimension must be greater than zero",
            ));
        }
        if self
            .captioner_model_path
            .as_deref()
            .is_some_and(|path| path.trim().is_empty())
        {
            return Err(ImagesError::invalid_input(
                "dataset preparation",
                "captioner_model_path must not be blank when provided",
            ));
        }
        Ok(())
    }

    pub fn worker_request(&self) -> Result<WorkerRequest> {
        self.validate()?;
        Ok(WorkerRequest {
            operation: PREPARE_DATASET_OPERATION.into(),
            model_id: None,
            input: json!({"config": self}),
            parameters: Default::default(),
        })
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RejectedBreakdown {
    pub blurry: usize,
    pub duplicate: usize,
    pub low_res: usize,
    pub corrupt: usize,
    pub outlier_face: usize,
}

impl RejectedBreakdown {
    pub fn total(&self) -> usize {
        self.blurry + self.duplicate + self.low_res + self.corrupt + self.outlier_face
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ClothingBreakdown {
    pub clothed: usize,
    pub unclothed: usize,
    pub partial: usize,
    pub unknown: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrepareDatasetItem {
    pub source_path: PathBuf,
    #[serde(default, deserialize_with = "path_or_default")]
    pub output_path: PathBuf,
    #[serde(default, deserialize_with = "path_or_default")]
    pub caption_path: PathBuf,
    #[serde(default, deserialize_with = "string_or_default")]
    pub caption: String,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub reason: Option<String>,
    /// Subject-aware sharpness score (top subject-region patch Laplacian variance),
    /// not whole-frame variance.
    #[serde(default)]
    pub blur_score: Option<f32>,
    #[serde(default)]
    pub clothing_state: Option<String>,
}

impl PrepareDatasetItem {
    pub fn is_accepted(&self) -> bool {
        self.status.eq_ignore_ascii_case("accepted")
    }

    pub fn effective_caption_path(&self) -> PathBuf {
        if self.caption_path.as_os_str().is_empty() {
            self.output_path.with_extension("txt")
        } else {
            self.caption_path.clone()
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrepareDatasetResponse {
    pub output_dir: PathBuf,
    #[serde(default, deserialize_with = "path_or_default")]
    pub report_path: PathBuf,
    #[serde(default)]
    pub total_scanned: usize,
    #[serde(default)]
    pub accepted_count: usize,
    #[serde(default)]
    pub rejected_count: usize,
    #[serde(default)]
    pub rejected_breakdown: RejectedBreakdown,
    #[serde(default)]
    pub clothing_breakdown: ClothingBreakdown,
    #[serde(default = "default_resolution")]
    pub resolution: u32,
    #[serde(default)]
    pub trigger_token: String,
    #[serde(default)]
    pub nsfw_enabled: bool,
    #[serde(default)]
    pub items: Vec<PrepareDatasetItem>,
}

pub fn parse_prepare_dataset_output(output: Value) -> Result<PrepareDatasetResponse> {
    if let Ok(response) = serde_json::from_value::<PrepareDatasetResponse>(output.clone()) {
        return Ok(response);
    }
    if let Some(data) = output.get("data").filter(|data| data.is_object()) {
        return Ok(serde_json::from_value(data.clone())?);
    }
    Ok(serde_json::from_value(output)?)
}

pub fn save_dataset_caption(caption_path: impl AsRef<Path>, caption: &str) -> Result<()> {
    write_caption(caption_path, caption)
}

#[derive(Debug, Clone)]
pub struct AutoDatasetBridge {
    supervisor: WorkerSupervisor,
}

impl AutoDatasetBridge {
    pub fn new(mut spec: WorkerSpec) -> Self {
        spec.app = "meais-chat".into();
        spec.tab = "images/forge/auto-dataset".into();
        spec.requires_gpu = false;
        if spec.kill_timeout == Duration::ZERO {
            spec.kill_timeout = Duration::from_secs(5);
        }
        Self {
            supervisor: WorkerSupervisor::new(spec),
        }
    }

    pub async fn prepare_dataset(
        &self,
        config: &PrepareDatasetConfig,
        progress: Option<mpsc::UnboundedSender<WorkerProgress>>,
        cancellation: CancellationToken,
    ) -> Result<PrepareDatasetResponse> {
        if cancellation.is_cancelled() {
            return Err(ImagesError::Cancelled);
        }
        let envelope = WorkerEnvelope::request(config.worker_request()?);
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
                        if let Some(sender) = &progress {
                            let _ = sender.send(worker_progress);
                        }
                    }
                    WorkerMessage::Log(log) => emit_log(log),
                    WorkerMessage::Result(worker_result) => {
                        result = Some(worker_result.output);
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
                        let output = result.ok_or_else(|| {
                            ImagesError::Worker(
                                "the dataset preparation worker exited without a result".into(),
                            )
                        })?;
                        return parse_prepare_dataset_output(output);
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
                    return match handle.wait().await {
                        Err(error) => Err(error.into()),
                        Ok(code) => Err(ImagesError::Worker(format!(
                            "the worker event stream ended unexpectedly (worker exited with code {})",
                            code.code()
                        ))),
                    };
                }
            }
        }
    }
}

fn emit_log(log: WorkerLog) {
    match log.level {
        WorkerLogLevel::Trace => {
            tracing::trace!(target: "meais_images::auto_dataset", "{}", log.message)
        }
        WorkerLogLevel::Debug => {
            tracing::debug!(target: "meais_images::auto_dataset", "{}", log.message)
        }
        WorkerLogLevel::Info => {
            tracing::info!(target: "meais_images::auto_dataset", "{}", log.message)
        }
        WorkerLogLevel::Warn => {
            tracing::warn!(target: "meais_images::auto_dataset", "{}", log.message)
        }
        WorkerLogLevel::Error => {
            tracing::error!(target: "meais_images::auto_dataset", "{}", log.message)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_config() -> PrepareDatasetConfig {
        PrepareDatasetConfig::new("/photos/raw", "/photos/prepared", "sks person")
    }

    fn sample_response_json() -> Value {
        json!({
            "output_dir": "/photos/prepared",
            "report_path": "/photos/prepared/report.json",
            "total_scanned": 10,
            "accepted_count": 6,
            "rejected_count": 4,
            "rejected_breakdown": {
                "blurry": 1,
                "duplicate": 1,
                "low_res": 1,
                "corrupt": 1,
                "outlier_face": 0
            },
            "clothing_breakdown": {
                "clothed": 4,
                "unclothed": 1,
                "partial": 1,
                "unknown": 0
            },
            "resolution": 768,
            "trigger_token": "sks person",
            "nsfw_enabled": true,
            "items": [
                {
                    "source_path": "/photos/raw/1.jpg",
                    "output_path": "/photos/prepared/1.webp",
                    "caption_path": "/photos/prepared/1.txt",
                    "caption": "sks person portrait",
                    "status": "accepted",
                    "reason": null,
                    "blur_score": 180.5,
                    "clothing_state": "clothed"
                },
                {
                    "source_path": "/photos/raw/2.jpg",
                    "output_path": "",
                    "caption_path": null,
                    "caption": null,
                    "status": "rejected",
                    "reason": "blurry",
                    "blur_score": null,
                    "clothing_state": "unknown"
                }
            ]
        })
    }

    #[test]
    fn config_defaults_and_request_payload_match_python_rpc() {
        let config = sample_config();
        assert_eq!(config.resolution, 768);
        assert!(!config.nsfw_enabled);
        config.validate().expect("valid config");
        let request = config.worker_request().expect("worker request");
        assert_eq!(request.operation, "forgecraft.forge.prepare_dataset");
        assert_eq!(
            request.input,
            json!({
                "config": {
                    "input_dir": "/photos/raw",
                    "output_dir": "/photos/prepared",
                    "trigger_token": "sks person",
                    "resolution": 768,
                    "nsfw_enabled": false
                }
            })
        );

        let from_wire: PrepareDatasetConfig = serde_json::from_value(json!({
            "input_dir": "/photos/raw",
            "output_dir": "/photos/prepared",
            "trigger_token": "sks person"
        }))
        .expect("defaults deserialize");
        assert_eq!(from_wire, config);
    }

    #[test]
    fn config_serializes_optional_fields_and_roundtrips() {
        let mut config = sample_config();
        config.resolution = 1024;
        config.nsfw_enabled = true;
        config.blur_threshold = Some(80.5);
        config.dedup_threshold = Some(6);
        config.min_dimension = Some(512);
        config.captioner_model_path = Some("/models/captioner".into());
        let encoded = serde_json::to_value(&config).expect("serialize");
        let decoded: PrepareDatasetConfig =
            serde_json::from_value(encoded.clone()).expect("deserialize");
        assert_eq!(decoded, config);
        assert_eq!(
            config.worker_request().expect("request").input["config"],
            encoded
        );
        assert_eq!(
            config.captioner_model_path.as_deref(),
            Some("/models/captioner")
        );
    }

    #[test]
    fn config_validation_rejects_invalid_values() {
        let mut bad = sample_config();
        bad.input_dir = PathBuf::new();
        assert!(bad.validate().is_err());
        bad.input_dir = PathBuf::from("/in");
        bad.output_dir = PathBuf::new();
        assert!(bad.validate().is_err());
        bad.output_dir = PathBuf::from("/out");
        bad.trigger_token = "  ".into();
        assert!(bad.validate().is_err());
        bad.trigger_token = "tok".into();
        bad.resolution = 640;
        assert!(bad.validate().is_err());
        bad.resolution = 512;
        assert!(bad.validate().is_ok());
        bad.resolution = 768;
        bad.blur_threshold = Some(f32::NAN);
        assert!(bad.validate().is_err());
        bad.blur_threshold = Some(-1.0);
        assert!(bad.validate().is_err());
        bad.blur_threshold = None;
        bad.min_dimension = Some(0);
        assert!(bad.validate().is_err());
        bad.min_dimension = None;
        bad.captioner_model_path = Some("".into());
        assert!(bad.validate().is_err());
    }

    #[test]
    fn response_parses_exact_shape_and_roundtrips() {
        let response = parse_prepare_dataset_output(sample_response_json()).expect("parse direct");
        assert_eq!(response.output_dir, PathBuf::from("/photos/prepared"));
        assert_eq!(
            response.report_path,
            PathBuf::from("/photos/prepared/report.json")
        );
        assert_eq!(response.total_scanned, 10);
        assert_eq!(response.accepted_count, 6);
        assert_eq!(response.rejected_count, 4);
        assert_eq!(
            response.rejected_breakdown,
            RejectedBreakdown {
                blurry: 1,
                duplicate: 1,
                low_res: 1,
                corrupt: 1,
                outlier_face: 0,
            }
        );
        assert_eq!(response.rejected_breakdown.total(), 4);
        assert_eq!(response.clothing_breakdown.unclothed, 1);
        assert_eq!(response.clothing_breakdown.partial, 1);
        assert!(response.nsfw_enabled);
        assert_eq!(response.items.len(), 2);
        assert!(response.items[0].is_accepted());
        assert_eq!(
            response.items[0].effective_caption_path(),
            PathBuf::from("/photos/prepared/1.txt")
        );
        assert!(!response.items[1].is_accepted());
        assert_eq!(response.items[1].caption, "");
        assert_eq!(response.items[1].reason.as_deref(), Some("blurry"));

        let roundtrip: PrepareDatasetResponse =
            serde_json::from_value(serde_json::to_value(&response).expect("serialize response"))
                .expect("roundtrip response");
        assert_eq!(roundtrip, response);

        let wrapped = json!({"data": sample_response_json()});
        let parsed_wrapped = parse_prepare_dataset_output(wrapped).expect("parse data wrapper");
        assert_eq!(parsed_wrapped, response);
        assert!(parse_prepare_dataset_output(json!({"unexpected": true})).is_err());
    }

    #[test]
    fn save_caption_persists_edited_text_to_txt() {
        let directory = tempfile::tempdir().expect("temp directory");
        let caption_path = directory.path().join("nested").join("photo.txt");
        save_dataset_caption(&caption_path, "  edited sks person caption  ")
            .expect("save edited caption");
        assert_eq!(
            std::fs::read_to_string(&caption_path).expect("read sidecar"),
            "edited sks person caption\n"
        );
        assert!(save_dataset_caption(&caption_path, "   ").is_err());
        assert_eq!(
            std::fs::read_to_string(&caption_path).expect("read unchanged sidecar"),
            "edited sks person caption\n"
        );
        let item = PrepareDatasetItem {
            source_path: PathBuf::from("a.png"),
            output_path: PathBuf::from("/out/a.webp"),
            caption_path: PathBuf::new(),
            caption: "c".into(),
            status: "accepted".into(),
            reason: None,
            blur_score: None,
            clothing_state: None,
        };
        assert_eq!(item.effective_caption_path(), PathBuf::from("/out/a.txt"));
    }

    #[tokio::test]
    async fn cancelled_bridge_returns_before_spawning_worker() {
        let bridge = AutoDatasetBridge::new(WorkerSpec::new("unused-images-worker"));
        let cancellation = CancellationToken::new();
        cancellation.cancel();
        let result = bridge
            .prepare_dataset(&sample_config(), None, cancellation)
            .await;
        assert!(matches!(result, Err(ImagesError::Cancelled)));
    }

    #[tokio::test]
    async fn launch_failure_surfaces_the_supervisor_error() {
        let missing_worker = "meais-test-missing-auto-dataset-worker";
        let bridge = AutoDatasetBridge::new(WorkerSpec::new(missing_worker));
        let error = bridge
            .prepare_dataset(&sample_config(), None, CancellationToken::new())
            .await
            .expect_err("a missing worker executable must fail");
        let message = error.to_string();
        assert!(
            message.contains("spawning") && message.contains(missing_worker),
            "unexpected error: {message}"
        );
        assert!(!message.contains("event stream ended unexpectedly"));
    }
}
