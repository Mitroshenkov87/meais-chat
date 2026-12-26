use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use meais_chat_engine::client::CancellationToken;
use meais_core::gpu_lock::GpuLock;
use meais_core::worker::{
    PersistentWorkerPool, WorkerEnvelope, WorkerEvent, WorkerExitCode, WorkerMessage,
    WorkerRequest, WorkerSpec, WorkerSupervisor,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::mpsc;
use uuid::Uuid;

use crate::audiobook::model::{AudioSegmentRef, Chapter, NarrationStatus, Paragraph};
use crate::audiobook::voice_training::DEFAULT_ACCENTOR_MODEL;
use crate::{BooksError, Result};

pub const TTS_OPERATION: &str = "qwen3_tts.synthesize";
pub const ACCENTUATE_OPERATION: &str = "books.accentuate";

pub fn accentuation_request(text: &str) -> WorkerRequest {
    WorkerRequest {
        operation: ACCENTUATE_OPERATION.into(),
        model_id: Some(DEFAULT_ACCENTOR_MODEL.into()),
        input: serde_json::json!({"text": text, "model_id": DEFAULT_ACCENTOR_MODEL}),
        parameters: Default::default(),
    }
}

pub fn accentuated_text(output: &Value) -> Result<String> {
    output
        .get("accentuated_text")
        .or_else(|| output.get("text"))
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| BooksError::Worker("RUAccent worker returned no accentuated text".into()))
}

pub async fn accentuate_russian(
    pool: &PersistentWorkerPool,
    spec: &WorkerSpec,
    text: String,
) -> Result<String> {
    let mut spec = spec.clone();
    spec.model_id = Some(DEFAULT_ACCENTOR_MODEL.into());
    let response = pool.execute(spec, accentuation_request(&text)).await?;
    accentuated_text(&response.result.output)
}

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
    spec: WorkerSpec,
    model_id: String,
    persistent_pool: Option<Arc<PersistentWorkerPool>>,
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
            supervisor: WorkerSupervisor::new(spec.clone()).with_gpu_lock(gpu_lock),
            spec,
            model_id,
            persistent_pool: None,
        }
    }

    pub fn with_persistent_pool(mut self, pool: Arc<PersistentWorkerPool>) -> Self {
        self.persistent_pool = Some(pool);
        self
    }

    pub fn persistent_pool(&self) -> Option<&Arc<PersistentWorkerPool>> {
        self.persistent_pool.as_ref()
    }

    pub async fn release_pool(&self) {
        if let Some(pool) = &self.persistent_pool {
            pool.release_all().await;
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
        if let Some(pool) = &self.persistent_pool {
            let mut spec = self.spec.clone();
            spec.env
                .insert("MEAIS_WORKER_KEEP_ALIVE".into(), "1".into());
            let task_pool = Arc::clone(pool);
            let request_id = request.id;
            let chapter_id = request.chapter_id;
            let paragraph_id = request.paragraph_id;
            let voice_id = request.voice_id;
            let mut task = tokio::spawn(async move {
                let response = task_pool.execute(spec, worker_request).await?;
                let mut parsed: TtsSynthesisResult =
                    serde_json::from_value(response.result.output)?;
                if parsed.request_id != request_id {
                    return Err(BooksError::Worker(format!(
                        "result request ID {} does not match {}",
                        parsed.request_id, request_id
                    )));
                }
                parsed.audio.chapter_id = Some(chapter_id);
                parsed.audio.paragraph_id = Some(paragraph_id);
                parsed.audio.voice_id = Some(voice_id);
                Ok::<_, BooksError>(parsed)
            });
            let result = tokio::select! {
                result = &mut task => result
                    .map_err(|error| BooksError::Worker(error.to_string()))
                    .and_then(|result| result),
                _ = cancellation.cancelled() => {
                    task.abort();
                    let _ = task.await;
                    pool.release_all().await;
                    return Err(BooksError::Cancelled);
                }
            };
            match result {
                Ok(result) => return Ok(result),
                Err(error) => {
                    pool.release_all().await;
                    return Err(error);
                }
            }
        }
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

#[cfg(test)]
mod tests {
    use std::fs;
    #[cfg(target_os = "linux")]
    use std::path::Path;
    use std::time::Duration;

    use super::*;

    const WORKER_HELPERS: &str = r#"
import datetime, json, os, sys

def emit(req_id, payload):
    envelope = {
        "protocol": "meais-worker/1",
        "request_id": req_id,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"),
        "type": "result",
        "payload": {"output": payload, "artifacts": []},
    }
    sys.stdout.write(json.dumps(envelope) + "\n")
    sys.stdout.flush()
"#;

    fn script_spec(script: &str) -> WorkerSpec {
        let mut spec = WorkerSpec::new("python3");
        spec.args = vec!["-c".into(), script.into()];
        spec
    }

    fn synthesis_request(id: Uuid, text: &str) -> TtsSynthesisRequest {
        TtsSynthesisRequest {
            id,
            chapter_id: Uuid::new_v4(),
            paragraph_id: Uuid::new_v4(),
            text: text.into(),
            voice_id: Uuid::new_v4(),
            reference_audio: Vec::new(),
            language: "en".into(),
            speed: 1.0,
            sample_rate: 24_000,
            output_path: format!("{id}.flac").into(),
            parameters: BTreeMap::new(),
        }
    }

    fn process_alive(pid: u32) -> bool {
        #[cfg(target_os = "linux")]
        {
            Path::new("/proc").join(pid.to_string()).exists()
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = pid;
            false
        }
    }

    #[tokio::test]
    async fn persistent_adapter_reuses_pid_and_release_all_terminates_worker() {
        let directory = std::env::temp_dir().join(format!("meais-tts-pool-{}", Uuid::new_v4()));
        fs::create_dir_all(&directory).expect("test directory");
        let script = format!(
            "{WORKER_HELPERS}\n{}",
            r#"
for raw in sys.stdin:
    envelope = json.loads(raw)
    data = envelope["payload"]["input"]
    emit(envelope["request_id"], {
        "request_id": data["id"],
        "audio": {
            "id": data["id"],
            "path": data["output_path"],
            "duration_ms": 1000,
            "sample_rate": data["sample_rate"],
            "channels": 1,
        },
        "pid": os.getpid(),
    })
"#
        );
        let pool = Arc::new(
            PersistentWorkerPool::new().with_gpu_lock(GpuLock::new(directory.join("gpu.lock"))),
        );
        let adapter = Qwen3TtsAdapter::new(
            script_spec(&script),
            "test-tts",
            GpuLock::new(directory.join("unused.lock")),
            0,
        )
        .with_persistent_pool(pool.clone());
        let request = synthesis_request(Uuid::new_v4(), "first line");
        let first = adapter
            .synthesize(&request, CancellationToken::new())
            .await
            .expect("first synthesis");
        let pid = pool.warm_pid().await.expect("warm worker");
        assert_eq!(first.audio.chapter_id, Some(request.chapter_id));
        adapter
            .synthesize(
                &synthesis_request(Uuid::new_v4(), "second line"),
                CancellationToken::new(),
            )
            .await
            .expect("second synthesis");
        assert_eq!(pool.warm_pid().await, Some(pid));

        pool.release_all().await;
        assert_eq!(pool.warm_pid().await, None);
        assert!(!process_alive(pid), "released worker was reaped");
        fs::remove_dir_all(directory).expect("remove test directory");
    }

    #[tokio::test]
    async fn persistent_adapter_cancellation_releases_worker() {
        let directory = std::env::temp_dir().join(format!("meais-tts-cancel-{}", Uuid::new_v4()));
        fs::create_dir_all(&directory).expect("test directory");
        let pid_path = directory.join("worker.pid");
        let script = format!(
            "{WORKER_HELPERS}\nimport pathlib\npathlib.Path({:?}).write_text(str(os.getpid()))\n{}",
            pid_path.to_string_lossy(),
            r#"
import time
for raw in sys.stdin:
    time.sleep(60)
"#
        );
        let pool = Arc::new(
            PersistentWorkerPool::new().with_gpu_lock(GpuLock::new(directory.join("gpu.lock"))),
        );
        let adapter = Qwen3TtsAdapter::new(
            script_spec(&script),
            "test-tts",
            GpuLock::new(directory.join("unused.lock")),
            0,
        )
        .with_persistent_pool(pool.clone());
        let cancellation = CancellationToken::new();
        let task_cancellation = cancellation.clone();
        let task = tokio::spawn(async move {
            adapter
                .synthesize(
                    &synthesis_request(Uuid::new_v4(), "slow line"),
                    task_cancellation,
                )
                .await
        });
        let pid = tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                if let Ok(pid) = fs::read_to_string(&pid_path) {
                    if let Ok(pid) = pid.trim().parse() {
                        break pid;
                    }
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("worker spawned");
        cancellation.cancel();
        let result = tokio::time::timeout(Duration::from_secs(10), task)
            .await
            .expect("cancellation completed")
            .expect("task joined");
        assert!(matches!(result, Err(BooksError::Cancelled)));
        assert_eq!(pool.warm_pid().await, None);
        assert!(!process_alive(pid), "cancelled worker was reaped");
        fs::remove_dir_all(directory).expect("remove test directory");
    }

    #[test]
    fn accentuation_uses_shared_operation_model_and_response_parser() {
        let request = accentuation_request("молоко");
        assert_eq!(request.operation, ACCENTUATE_OPERATION);
        assert_eq!(request.model_id.as_deref(), Some(DEFAULT_ACCENTOR_MODEL));
        assert_eq!(request.input["model_id"], DEFAULT_ACCENTOR_MODEL);
        assert_eq!(
            accentuated_text(&serde_json::json!({"accentuated_text": "молоко\u{301}"}))
                .expect("accentuated response"),
            "молоко\u{301}"
        );
        assert!(accentuated_text(&serde_json::json!({})).is_err());
    }
}
