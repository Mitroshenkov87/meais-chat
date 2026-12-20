use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use meais_core::gpu_lock::GpuLock;
use meais_core::worker::{
    WorkerEnvelope, WorkerEvent, WorkerExitCode, WorkerLog, WorkerLogLevel, WorkerMessage,
    WorkerProgress, WorkerRequest, WorkerSpec, WorkerSupervisor,
};
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use uuid::Uuid;

use crate::forge::dataset::DatasetManifest;
use crate::{CancellationToken, ImagesError, Result};

pub const CAPTION_OPERATION: &str = "forgecraft.caption.generate";

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CaptionStatus {
    #[default]
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaptionTask {
    pub id: Uuid,
    pub image_path: PathBuf,
    pub sidecar_path: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instruction: Option<String>,
    pub status: CaptionStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub caption: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl CaptionTask {
    pub fn new(image_path: impl Into<PathBuf>) -> Self {
        let image_path = image_path.into();
        let sidecar_path = caption_sidecar_path(&image_path);
        Self {
            id: Uuid::new_v4(),
            image_path,
            sidecar_path,
            instruction: None,
            status: CaptionStatus::Queued,
            caption: None,
            error: None,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.image_path.as_os_str().is_empty() || self.sidecar_path.as_os_str().is_empty() {
            return Err(ImagesError::invalid_input(
                "caption task",
                "image and sidecar paths must be populated",
            ));
        }
        Ok(())
    }

    pub fn worker_request(&self, model_id: &str) -> Result<WorkerRequest> {
        self.validate()?;
        Ok(WorkerRequest {
            operation: CAPTION_OPERATION.into(),
            model_id: Some(model_id.into()),
            input: serde_json::to_value(self)?,
            parameters: Default::default(),
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaptionQueue {
    pub id: Uuid,
    pub tasks: Vec<CaptionTask>,
}

impl Default for CaptionQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl CaptionQueue {
    pub fn new() -> Self {
        Self {
            id: Uuid::new_v4(),
            tasks: Vec::new(),
        }
    }

    pub fn from_dataset(dataset: &DatasetManifest) -> Self {
        let mut queue = Self::new();
        queue.tasks = dataset.training_images().map(CaptionTask::new).collect();
        queue
    }

    pub fn enqueue(&mut self, mut task: CaptionTask) -> Result<()> {
        task.validate()?;
        task.status = CaptionStatus::Queued;
        task.error = None;
        self.tasks.push(task);
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.tasks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tasks.is_empty()
    }

    pub fn cancel_pending(&mut self) {
        for task in &mut self.tasks {
            if matches!(task.status, CaptionStatus::Queued | CaptionStatus::Running) {
                task.status = CaptionStatus::Cancelled;
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaptionProgress {
    pub queue_id: Uuid,
    pub task_id: Uuid,
    pub completed_tasks: usize,
    pub total_tasks: usize,
    pub fraction: f32,
    pub stage: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CaptionBatchResult {
    pub completed: Vec<Uuid>,
    pub failed: Vec<Uuid>,
    pub cancelled: bool,
}

#[derive(Debug, Clone)]
pub struct CaptionWorkerBridge {
    supervisor: WorkerSupervisor,
    model_id: String,
}

impl CaptionWorkerBridge {
    pub fn new(mut spec: WorkerSpec, model_id: impl Into<String>, gpu_lock: GpuLock) -> Self {
        let model_id = model_id.into();
        spec.app = "meais-chat".into();
        spec.tab = "images/forge/captions".into();
        spec.model_id = Some(model_id.clone());
        spec.requires_gpu = true;
        if spec.vram_mb == 0 {
            spec.vram_mb = 8_192;
        }
        if spec.kill_timeout == Duration::ZERO {
            spec.kill_timeout = Duration::from_secs(5);
        }
        Self {
            supervisor: WorkerSupervisor::new(spec).with_gpu_lock(gpu_lock),
            model_id,
        }
    }

    pub async fn dispatch(
        &self,
        queue: &mut CaptionQueue,
        progress: Option<mpsc::UnboundedSender<CaptionProgress>>,
        cancellation: CancellationToken,
    ) -> Result<CaptionBatchResult> {
        let total = queue.len();
        let mut batch = CaptionBatchResult::default();
        for index in 0..total {
            if cancellation.is_cancelled() {
                queue.cancel_pending();
                batch.cancelled = true;
                break;
            }
            queue.tasks[index].status = CaptionStatus::Running;
            queue.tasks[index].error = None;
            let task = queue.tasks[index].clone();
            send_progress(
                &progress,
                CaptionProgress {
                    queue_id: queue.id,
                    task_id: task.id,
                    completed_tasks: index,
                    total_tasks: total,
                    fraction: index as f32 / total.max(1) as f32,
                    stage: "starting".into(),
                    message: None,
                },
            );
            match self
                .run_task(
                    &task,
                    queue.id,
                    index,
                    total,
                    progress.clone(),
                    cancellation.clone(),
                )
                .await
            {
                Ok(caption) => match write_caption(&task.sidecar_path, &caption) {
                    Ok(()) => {
                        queue.tasks[index].caption = Some(caption);
                        queue.tasks[index].status = CaptionStatus::Completed;
                        batch.completed.push(task.id);
                    }
                    Err(error) => {
                        queue.tasks[index].status = CaptionStatus::Failed;
                        queue.tasks[index].error = Some(error.to_string());
                        batch.failed.push(task.id);
                    }
                },
                Err(ImagesError::Cancelled) => {
                    queue.cancel_pending();
                    batch.cancelled = true;
                    break;
                }
                Err(error) => {
                    queue.tasks[index].status = CaptionStatus::Failed;
                    queue.tasks[index].error = Some(error.to_string());
                    batch.failed.push(task.id);
                }
            }
        }
        Ok(batch)
    }

    async fn run_task(
        &self,
        task: &CaptionTask,
        queue_id: Uuid,
        batch_index: usize,
        batch_total: usize,
        progress: Option<mpsc::UnboundedSender<CaptionProgress>>,
        cancellation: CancellationToken,
    ) -> Result<String> {
        if cancellation.is_cancelled() {
            return Err(ImagesError::Cancelled);
        }
        let envelope = WorkerEnvelope::request(task.worker_request(&self.model_id)?);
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
                            caption_progress(
                                queue_id,
                                task.id,
                                batch_index,
                                batch_total,
                                worker_progress,
                            ),
                        );
                    }
                    WorkerMessage::Log(log) => emit_log(log),
                    WorkerMessage::Result(worker_result) => {
                        result = Some(parse_caption(worker_result.output)?);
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
                            ImagesError::Worker("the worker exited without a caption".into())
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
}

#[derive(Debug, Deserialize)]
struct CaptionWorkerOutput {
    caption: String,
}

fn parse_caption(value: serde_json::Value) -> Result<String> {
    let caption = match value {
        serde_json::Value::String(caption) => caption,
        value => serde_json::from_value::<CaptionWorkerOutput>(value)?.caption,
    };
    let caption = caption.trim().to_owned();
    if caption.is_empty() {
        return Err(ImagesError::Worker(
            "the caption worker returned an empty caption".into(),
        ));
    }
    Ok(caption)
}

pub fn caption_sidecar_path(image_path: impl AsRef<Path>) -> PathBuf {
    image_path.as_ref().with_extension("txt")
}

pub fn read_caption(sidecar_path: impl AsRef<Path>) -> Result<String> {
    let sidecar_path = sidecar_path.as_ref();
    let caption = fs::read_to_string(sidecar_path)
        .map_err(|error| ImagesError::io(format!("reading {}", sidecar_path.display()), error))?
        .trim()
        .to_owned();
    if caption.is_empty() {
        return Err(ImagesError::invalid_input(
            "caption sidecar",
            "the caption must not be empty",
        ));
    }
    Ok(caption)
}

pub fn write_caption(sidecar_path: impl AsRef<Path>, caption: &str) -> Result<()> {
    let sidecar_path = sidecar_path.as_ref();
    let caption = caption.trim();
    if caption.is_empty() {
        return Err(ImagesError::invalid_input(
            "caption sidecar",
            "the caption must not be empty",
        ));
    }
    if let Some(parent) = sidecar_path.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| ImagesError::io(format!("creating {}", parent.display()), error))?;
    }
    fs::write(sidecar_path, format!("{caption}\n"))
        .map_err(|error| ImagesError::io(format!("writing {}", sidecar_path.display()), error))
}

fn caption_progress(
    queue_id: Uuid,
    task_id: Uuid,
    batch_index: usize,
    batch_total: usize,
    progress: WorkerProgress,
) -> CaptionProgress {
    CaptionProgress {
        queue_id,
        task_id,
        completed_tasks: batch_index,
        total_tasks: batch_total,
        fraction: (batch_index as f32 + progress.fraction.clamp(0.0, 1.0))
            / batch_total.max(1) as f32,
        stage: progress.stage.unwrap_or_else(|| "captioning".into()),
        message: progress.message,
    }
}

fn send_progress(
    sender: &Option<mpsc::UnboundedSender<CaptionProgress>>,
    progress: CaptionProgress,
) {
    if let Some(sender) = sender {
        let _ = sender.send(progress);
    }
}

fn emit_log(log: WorkerLog) {
    match log.level {
        WorkerLogLevel::Trace => {
            tracing::trace!(target: "meais_images::captions", "{}", log.message)
        }
        WorkerLogLevel::Debug => {
            tracing::debug!(target: "meais_images::captions", "{}", log.message)
        }
        WorkerLogLevel::Info => tracing::info!(target: "meais_images::captions", "{}", log.message),
        WorkerLogLevel::Warn => tracing::warn!(target: "meais_images::captions", "{}", log.message),
        WorkerLogLevel::Error => {
            tracing::error!(target: "meais_images::captions", "{}", log.message)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use meais_core::gpu_lock::GpuLock;
    use meais_core::worker::WorkerSpec;
    use serde_json::json;

    use super::{
        caption_progress, caption_sidecar_path, parse_caption, read_caption, write_caption,
        CaptionQueue, CaptionStatus, CaptionTask, CaptionWorkerBridge,
    };
    use crate::CancellationToken;
    use meais_core::worker::WorkerProgress;
    use uuid::Uuid;

    #[test]
    fn sidecars_round_trip_complete_captions() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("photo.txt");
        write_caption(&path, "An adult nude figure in dramatic light").expect("write caption");
        assert_eq!(
            read_caption(&path).expect("read caption"),
            "An adult nude figure in dramatic light"
        );
        assert_eq!(
            caption_sidecar_path("photo.webp"),
            PathBuf::from("photo.txt")
        );
        assert!(write_caption(&path, " ").is_err());
    }

    #[test]
    fn accepts_structured_and_plain_worker_captions() {
        assert_eq!(
            parse_caption(json!({"caption": "A detailed caption"})).expect("structured caption"),
            "A detailed caption"
        );
        assert_eq!(
            parse_caption(json!("A plain caption")).expect("plain caption"),
            "A plain caption"
        );
        assert!(parse_caption(json!({"caption": ""})).is_err());
    }

    #[test]
    fn batch_progress_is_normalized() {
        let progress = caption_progress(
            Uuid::new_v4(),
            Uuid::new_v4(),
            1,
            4,
            WorkerProgress {
                fraction: 0.5,
                stage: None,
                message: None,
            },
        );
        assert_eq!(progress.fraction, 0.375);
        assert_eq!(progress.stage, "captioning");
    }

    #[tokio::test]
    async fn cancellation_stops_a_batch_before_worker_dispatch() {
        let bridge = CaptionWorkerBridge::new(
            WorkerSpec::new("caption-worker"),
            "caption-model",
            GpuLock::new("unused-gpu.lock"),
        );
        let mut queue = CaptionQueue::new();
        queue
            .enqueue(CaptionTask::new("photo.webp"))
            .expect("enqueue");
        let cancellation = CancellationToken::new();
        cancellation.cancel();
        let result = bridge
            .dispatch(&mut queue, None, cancellation)
            .await
            .expect("cancelled batch");
        assert!(result.cancelled);
        assert_eq!(queue.tasks[0].status, CaptionStatus::Cancelled);
    }
}
