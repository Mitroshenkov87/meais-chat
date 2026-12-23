use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::time::Duration;

use meais_chat_engine::client::CancellationToken;
use meais_core::gpu_lock::GpuLock;
use meais_core::worker::{
    WorkerEnvelope, WorkerEvent, WorkerExitCode, WorkerMessage, WorkerRequest, WorkerSpec,
    WorkerSupervisor,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::mpsc;
use uuid::Uuid;

use crate::audiobook::model::{AudioSegmentRef, Chapter, NarrationStatus, Paragraph};
use crate::{BooksError, Result};

pub const TTS_OPERATION: &str = "qwen3_tts.synthesize";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TtsSynthesisRequest {
    pub id: Uuid,
    pub chapter_id: Uuid,
    pub paragraph_id: Uuid,
    pub text: String,
    pub voice_id: Uuid,
    #[serde(default)]
    pub reference_audio: Vec<PathBuf>,
    pub language: String,
    pub speed: f32,
    pub sample_rate: u32,
    pub output_path: PathBuf,
    #[serde(default)]
    pub parameters: BTreeMap<String, Value>,
}

impl TtsSynthesisRequest {
    pub fn for_paragraph(
        chapter_id: Uuid,
        paragraph: &Paragraph,
        voice_id: Uuid,
        language: impl Into<String>,
        output_path: impl Into<PathBuf>,
    ) -> Self {
        Self {
            id: Uuid::new_v4(),
            chapter_id,
            paragraph_id: paragraph.id,
            text: paragraph.text.clone(),
            voice_id,
            reference_audio: Vec::new(),
            language: language.into(),
            speed: 1.0,
            sample_rate: 24_000,
            output_path: output_path.into(),
            parameters: BTreeMap::new(),
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.text.trim().is_empty() {
            return Err(BooksError::invalid_input(
                "TTS request",
                "synthesis text must not be empty",
            ));
        }
        if !self.speed.is_finite() || !(0.25..=4.0).contains(&self.speed) {
            return Err(BooksError::invalid_input(
                "TTS request",
                "speed must be between 0.25 and 4.0",
            ));
        }
        if self.sample_rate == 0 || self.output_path.as_os_str().is_empty() {
            return Err(BooksError::invalid_input(
                "TTS request",
                "sample rate and output path must be populated",
            ));
        }
        Ok(())
    }

    pub fn worker_request(&self, model_id: &str) -> Result<WorkerRequest> {
        self.validate()?;
        Ok(WorkerRequest {
            operation: TTS_OPERATION.into(),
            model_id: Some(model_id.into()),
            input: serde_json::to_value(self)?,
            parameters: self.parameters.clone(),
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TtsSynthesisResult {
    pub request_id: Uuid,
    pub audio: AudioSegmentRef,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker_duration_ms: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NarrationProgress {
    pub queue_id: Uuid,
    pub request_id: Option<Uuid>,
    pub chapter_id: Option<Uuid>,
    pub paragraph_id: Option<Uuid>,
    pub completed_requests: usize,
    pub total_requests: usize,
    pub fraction: f32,
    pub stage: String,
    pub message: Option<String>,
}

#[derive(Debug, Clone)]
pub struct NarrationJob {
    pub request: TtsSynthesisRequest,
    pub status: NarrationStatus,
    pub result: Option<TtsSynthesisResult>,
}

#[derive(Debug, Clone)]
pub struct NarrationQueue {
    pub id: Uuid,
    jobs: VecDeque<NarrationJob>,
}

impl Default for NarrationQueue {
    fn default() -> Self {
        Self {
            id: Uuid::new_v4(),
            jobs: VecDeque::new(),
        }
    }
}

impl NarrationQueue {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn enqueue(&mut self, request: TtsSynthesisRequest) -> Result<()> {
        request.validate()?;
        self.jobs.push_back(NarrationJob {
            request,
            status: NarrationStatus::Queued,
            result: None,
        });
        Ok(())
    }

    pub fn enqueue_chapter(
        &mut self,
        chapter: &Chapter,
        voice_id: Uuid,
        language: &str,
        output_directory: impl Into<PathBuf>,
    ) -> Result<usize> {
        let output_directory = output_directory.into();
        let mut count = 0;
        for paragraph in &chapter.paragraphs {
            if paragraph.text.trim().is_empty() {
                continue;
            }
            let filename = format!("{}-{:04}-{}", chapter.id, paragraph.index + 1, paragraph.id);
            let legacy = output_directory.join(format!("{filename}.wav"));
            let output_path = if legacy.is_file() {
                legacy
            } else {
                output_directory.join(format!("{filename}.flac"))
            };
            self.enqueue(TtsSynthesisRequest::for_paragraph(
                chapter.id,
                paragraph,
                voice_id,
                language,
                output_path,
            ))?;
            count += 1;
        }
        Ok(count)
    }

    pub fn jobs(&self) -> impl Iterator<Item = &NarrationJob> {
        self.jobs.iter()
    }

    pub fn jobs_mut(&mut self) -> impl Iterator<Item = &mut NarrationJob> {
        self.jobs.iter_mut()
    }

    pub fn is_empty(&self) -> bool {
        self.jobs.is_empty()
    }

    pub fn len(&self) -> usize {
        self.jobs.len()
    }

    pub fn cancel_pending(&mut self) {
        for job in &mut self.jobs {
            if matches!(
                job.status,
                NarrationStatus::Pending | NarrationStatus::Queued | NarrationStatus::Running
            ) {
                job.status = NarrationStatus::Cancelled;
            }
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct NarrationBatchResult {
    pub completed: Vec<TtsSynthesisResult>,
    pub cancelled: bool,
}

#[derive(Debug, Clone)]
pub struct Qwen3TtsAdapter {
    supervisor: WorkerSupervisor,
    model_id: String,
}

impl Qwen3TtsAdapter {
    pub fn new(
        mut spec: WorkerSpec,
        model_id: impl Into<String>,
        gpu_lock: GpuLock,
        gpu_priority: i32,
    ) -> Self {
        let model_id = model_id.into();
        spec.app = "meais-chat".into();
        spec.tab = "books".into();
        spec.model_id = Some(model_id.clone());
        spec.requires_gpu = true;
        spec.gpu_priority = gpu_priority;
        if spec.vram_mb == 0 {
            spec.vram_mb = 4_096;
        }
        if spec.kill_timeout == Duration::ZERO {
            spec.kill_timeout = Duration::from_secs(5);
        }
        Self {
            supervisor: WorkerSupervisor::new(spec).with_gpu_lock(gpu_lock),
            model_id,
        }
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub async fn synthesize(
        &self,
        request: &TtsSynthesisRequest,
        cancellation: CancellationToken,
    ) -> Result<TtsSynthesisResult> {
        self.run_request(request, None, cancellation, 0, 1, Uuid::nil())
            .await
    }

    pub async fn narrate_queue(
        &self,
        queue: &mut NarrationQueue,
        progress: Option<mpsc::UnboundedSender<NarrationProgress>>,
        cancellation: CancellationToken,
    ) -> Result<NarrationBatchResult> {
        let total = queue.len();
        let mut batch = NarrationBatchResult::default();
        if total == 0 {
            return Ok(batch);
        }

        for index in 0..total {
            if cancellation.is_cancelled() {
                queue.cancel_pending();
                batch.cancelled = true;
                break;
            }
            let queue_id = queue.id;
            let request = queue.jobs[index].request.clone();
            queue.jobs[index].status = NarrationStatus::Running;
            send_progress(
                &progress,
                NarrationProgress {
                    queue_id,
                    request_id: Some(request.id),
                    chapter_id: Some(request.chapter_id),
                    paragraph_id: Some(request.paragraph_id),
                    completed_requests: index,
                    total_requests: total,
                    fraction: index as f32 / total as f32,
                    stage: "starting".into(),
                    message: None,
                },
            );
            match self
                .run_request(
                    &request,
                    progress.clone(),
                    cancellation.clone(),
                    index,
                    total,
                    queue_id,
                )
                .await
            {
                Ok(result) => {
                    queue.jobs[index].status = NarrationStatus::Completed;
                    queue.jobs[index].result = Some(result.clone());
                    batch.completed.push(result);
                    send_progress(
                        &progress,
                        NarrationProgress {
                            queue_id,
                            request_id: Some(request.id),
                            chapter_id: Some(request.chapter_id),
                            paragraph_id: Some(request.paragraph_id),
                            completed_requests: index + 1,
                            total_requests: total,
                            fraction: (index + 1) as f32 / total as f32,
                            stage: "completed".into(),
                            message: None,
                        },
                    );
                }
                Err(BooksError::Cancelled) => {
                    queue.cancel_pending();
                    batch.cancelled = true;
                    break;
                }
                Err(error) => {
                    queue.jobs[index].status = NarrationStatus::Failed;
                    return Err(error);
                }
            }
        }
        Ok(batch)
    }

    async fn run_request(
        &self,
        request: &TtsSynthesisRequest,
        progress: Option<mpsc::UnboundedSender<NarrationProgress>>,
        cancellation: CancellationToken,
        batch_index: usize,
        batch_total: usize,
        queue_id: Uuid,
    ) -> Result<TtsSynthesisResult> {
        let worker_request = request.worker_request(&self.model_id)?;
        let envelope = WorkerEnvelope::request(worker_request);
        let mut handle = self.supervisor.spawn(envelope).await?;
        let mut result = None;

        loop {
            let event = tokio::select! {
                _ = cancellation.cancelled() => {
                    let _ = handle.cancel_and_wait().await?;
                    return Err(BooksError::Cancelled);
                }
                event = handle.recv() => event,
            };
            match event {
                Some(WorkerEvent::Message(envelope)) => match envelope.message {
                    WorkerMessage::Progress(worker_progress) => {
                        let local_fraction = worker_progress.fraction.clamp(0.0, 1.0);
                        send_progress(
                            &progress,
                            NarrationProgress {
                                queue_id,
                                request_id: Some(request.id),
                                chapter_id: Some(request.chapter_id),
                                paragraph_id: Some(request.paragraph_id),
                                completed_requests: batch_index,
                                total_requests: batch_total,
                                fraction: (batch_index as f32 + local_fraction)
                                    / batch_total as f32,
                                stage: worker_progress
                                    .stage
                                    .unwrap_or_else(|| "synthesizing".into()),
                                message: worker_progress.message,
                            },
                        );
                    }
                    WorkerMessage::Log(log) => match log.level {
                        meais_core::worker::WorkerLogLevel::Trace => {
                            tracing::trace!(target: "meais_books::tts", "{}", log.message)
                        }
                        meais_core::worker::WorkerLogLevel::Debug => {
                            tracing::debug!(target: "meais_books::tts", "{}", log.message)
                        }
                        meais_core::worker::WorkerLogLevel::Info => {
                            tracing::info!(target: "meais_books::tts", "{}", log.message)
                        }
                        meais_core::worker::WorkerLogLevel::Warn => {
                            tracing::warn!(target: "meais_books::tts", "{}", log.message)
                        }
                        meais_core::worker::WorkerLogLevel::Error => {
                            tracing::error!(target: "meais_books::tts", "{}", log.message)
                        }
                    },
                    WorkerMessage::Result(worker_result) => {
                        let mut parsed: TtsSynthesisResult =
                            serde_json::from_value(worker_result.output)?;
                        if parsed.request_id != request.id {
                            return Err(BooksError::Worker(format!(
                                "result request ID {} does not match {}",
                                parsed.request_id, request.id
                            )));
                        }
                        parsed.audio.chapter_id = Some(request.chapter_id);
                        parsed.audio.paragraph_id = Some(request.paragraph_id);
                        parsed.audio.voice_id = Some(request.voice_id);
                        result = Some(parsed);
                    }
                    WorkerMessage::Error(error) => {
                        return Err(BooksError::Worker(format!(
                            "{}: {}",
                            error.code, error.message
                        )))
                    }
                    WorkerMessage::Cancel(cancel) => {
                        return Err(BooksError::Worker(
                            cancel
                                .reason
                                .unwrap_or_else(|| "the worker cancelled the request".into()),
                        ))
                    }
                    WorkerMessage::Request(_) => {
                        return Err(BooksError::Worker(
                            "the worker emitted an unexpected request".into(),
                        ))
                    }
                },
                Some(WorkerEvent::Exited(code)) => match code {
                    WorkerExitCode::Ok => {
                        return result.ok_or_else(|| {
                            BooksError::Worker("the worker exited without a result".into())
                        })
                    }
                    WorkerExitCode::Cancelled => return Err(BooksError::Cancelled),
                    code => {
                        return Err(BooksError::Worker(format!(
                            "the worker exited with code {}",
                            code.code()
                        )))
                    }
                },
                None => {
                    return Err(BooksError::Worker(
                        "the worker event stream ended unexpectedly".into(),
                    ))
                }
            }
        }
    }
}

fn send_progress(
    sender: &Option<mpsc::UnboundedSender<NarrationProgress>>,
    progress: NarrationProgress,
) {
    if let Some(sender) = sender {
        let _ = sender.send(progress);
    }
}
