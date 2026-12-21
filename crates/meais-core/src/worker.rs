use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::{mpsc, Notify};
use tokio::task::JoinHandle;
use uuid::Uuid;

use crate::gpu_lock::{GpuLock, GpuLockMetadata};
use crate::python_runtime::{python_not_found_message, resolve_python_worker, ResolvedPython};
use crate::{MeaisError, Result};

pub const WORKER_PROTOCOL: &str = "meais-worker/1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkerEnvelope {
    pub protocol: String,
    pub request_id: Uuid,
    pub timestamp: DateTime<Utc>,
    #[serde(flatten)]
    pub message: WorkerMessage,
}

impl WorkerEnvelope {
    pub fn new(request_id: Uuid, message: WorkerMessage) -> Self {
        Self {
            protocol: WORKER_PROTOCOL.into(),
            request_id,
            timestamp: Utc::now(),
            message,
        }
    }

    pub fn request(request: WorkerRequest) -> Self {
        Self::new(Uuid::new_v4(), WorkerMessage::Request(request))
    }

    pub fn cancel(request_id: Uuid, reason: Option<String>) -> Self {
        Self::new(request_id, WorkerMessage::Cancel(WorkerCancel { reason }))
    }

    pub fn from_json_line(line: &str) -> Result<Self> {
        if line.contains('\n') || line.contains('\r') {
            return Err(MeaisError::WorkerProtocol(
                "an envelope must occupy exactly one JSON line".into(),
            ));
        }
        let envelope: Self = serde_json::from_str(line)?;
        envelope.validate()?;
        Ok(envelope)
    }

    pub fn to_json_line(&self) -> Result<String> {
        self.validate()?;
        serde_json::to_string(self).map_err(MeaisError::from)
    }

    pub fn validate(&self) -> Result<()> {
        if self.protocol != WORKER_PROTOCOL {
            return Err(MeaisError::WorkerProtocol(format!(
                "unsupported protocol `{}`",
                self.protocol
            )));
        }
        if let WorkerMessage::Progress(progress) = &self.message {
            if !progress.fraction.is_finite() || !(0.0..=1.0).contains(&progress.fraction) {
                return Err(MeaisError::WorkerProtocol(
                    "progress fraction must be between zero and one".into(),
                ));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "payload", rename_all = "snake_case")]
pub enum WorkerMessage {
    Request(WorkerRequest),
    Progress(WorkerProgress),
    Log(WorkerLog),
    Result(WorkerResult),
    Error(WorkerError),
    Cancel(WorkerCancel),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkerRequest {
    pub operation: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    pub input: Value,
    #[serde(default)]
    pub parameters: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkerProgress {
    pub fraction: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerLogLevel {
    Trace,
    Debug,
    Info,
    Warn,
    Error,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerLog {
    pub level: WorkerLogLevel,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkerResult {
    pub output: Value,
    #[serde(default)]
    pub artifacts: Vec<PathBuf>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkerError {
    pub code: String,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub details: Option<Value>,
    pub retryable: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerCancel {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkerExitCode {
    Ok,
    InvalidRequest,
    ModelMissing,
    GpuUnavailable,
    Cancelled,
    DomainError(i32),
}

impl WorkerExitCode {
    pub fn code(self) -> i32 {
        match self {
            Self::Ok => 0,
            Self::InvalidRequest => 2,
            Self::ModelMissing => 3,
            Self::GpuUnavailable => 4,
            Self::Cancelled => 5,
            Self::DomainError(code) => code,
        }
    }

    pub fn from_code(code: i32) -> Self {
        match code {
            0 => Self::Ok,
            2 => Self::InvalidRequest,
            3 => Self::ModelMissing,
            4 => Self::GpuUnavailable,
            5 => Self::Cancelled,
            code => Self::DomainError(code),
        }
    }

    pub fn is_success(self) -> bool {
        self == Self::Ok
    }
}

#[derive(Debug, Clone)]
pub struct WorkerSpec {
    pub program: PathBuf,
    pub args: Vec<String>,
    pub env: BTreeMap<String, String>,
    pub current_dir: Option<PathBuf>,
    pub app: String,
    pub tab: String,
    pub model_id: Option<String>,
    pub requires_gpu: bool,
    pub vram_mb: u64,
    pub gpu_priority: i32,
    pub gpu_lock_timeout: Duration,
    pub kill_timeout: Duration,
}

impl WorkerSpec {
    pub fn new(program: impl Into<PathBuf>) -> Self {
        Self {
            program: program.into(),
            args: Vec::new(),
            env: BTreeMap::new(),
            current_dir: None,
            app: "meais-chat".into(),
            tab: "worker".into(),
            model_id: None,
            requires_gpu: false,
            vram_mb: 0,
            gpu_priority: 0,
            gpu_lock_timeout: Duration::from_secs(30),
            kill_timeout: Duration::from_secs(5),
        }
    }
}

#[derive(Debug)]
pub enum WorkerEvent {
    Message(WorkerEnvelope),
    Exited(WorkerExitCode),
}

#[derive(Debug)]
pub struct WorkerHandle {
    pub request_id: Uuid,
    events: mpsc::Receiver<WorkerEvent>,
    cancel: Arc<Notify>,
    join: JoinHandle<Result<WorkerExitCode>>,
}

impl WorkerHandle {
    pub async fn recv(&mut self) -> Option<WorkerEvent> {
        self.events.recv().await
    }

    pub fn request_cancel(&self) {
        self.cancel.notify_one();
    }

    pub async fn cancel_and_wait(self) -> Result<WorkerExitCode> {
        self.request_cancel();
        self.wait().await
    }

    pub async fn wait(self) -> Result<WorkerExitCode> {
        self.join.await.map_err(MeaisError::from)?
    }
}

#[derive(Debug, Clone)]
pub struct WorkerSupervisor {
    spec: WorkerSpec,
    gpu_lock: Option<GpuLock>,
}

impl WorkerSupervisor {
    pub fn new(spec: WorkerSpec) -> Self {
        Self {
            spec,
            gpu_lock: None,
        }
    }

    pub fn with_gpu_lock(mut self, gpu_lock: GpuLock) -> Self {
        self.gpu_lock = Some(gpu_lock);
        self
    }

    pub async fn spawn(&self, request: WorkerEnvelope) -> Result<WorkerHandle> {
        if !matches!(&request.message, WorkerMessage::Request(_)) {
            return Err(MeaisError::InvalidWorkerRequest(
                "the initial worker envelope must contain a request".into(),
            ));
        }
        request.validate()?;
        let request_id = request.request_id;
        let python_worker = is_bare_python_program(&self.spec.program);
        let spec = resolve_worker_python(self.spec.clone()).await?;
        let (events, receiver) = mpsc::channel(128);
        let cancel = Arc::new(Notify::new());
        let task_cancel = Arc::clone(&cancel);
        let gpu_lock = self.gpu_lock.clone();
        let join = tokio::spawn(async move {
            run_worker(spec, python_worker, gpu_lock, request, events, task_cancel).await
        });
        Ok(WorkerHandle {
            request_id,
            events: receiver,
            cancel,
            join,
        })
    }
}

fn is_bare_python_program(program: &Path) -> bool {
    program.components().count() == 1
        && matches!(
            program.to_str(),
            Some("python3" | "python" | "python3.exe" | "python.exe")
        )
}

async fn resolve_worker_python(spec: WorkerSpec) -> Result<WorkerSpec> {
    if !is_bare_python_program(&spec.program) {
        return Ok(spec);
    }
    let resolved = tokio::task::spawn_blocking(cached_python_worker)
        .await
        .map_err(MeaisError::from)?
        .map_err(MeaisError::WorkerProtocol)?;
    Ok(apply_python_resolution(spec, resolved))
}

fn apply_python_resolution(mut spec: WorkerSpec, resolved: ResolvedPython) -> WorkerSpec {
    spec.program = resolved.program;
    spec.args = resolved
        .prefix_args
        .into_iter()
        .chain(std::mem::take(&mut spec.args))
        .collect();
    spec
}

fn cached_python_worker() -> std::result::Result<ResolvedPython, String> {
    static RESOLUTION: OnceLock<ResolvedPython> = OnceLock::new();
    cached_python_worker_with(&RESOLUTION, resolve_python_worker)
}

fn cached_python_worker_with<F>(
    cache: &OnceLock<ResolvedPython>,
    resolve: F,
) -> std::result::Result<ResolvedPython, String>
where
    F: FnOnce() -> std::result::Result<ResolvedPython, String>,
{
    if let Some(resolved) = cache.get() {
        return Ok(resolved.clone());
    }
    let resolved = resolve()?;
    Ok(cache.get_or_init(|| resolved).clone())
}

async fn run_worker(
    spec: WorkerSpec,
    python_worker: bool,
    gpu_lock: Option<GpuLock>,
    request: WorkerEnvelope,
    events: mpsc::Sender<WorkerEvent>,
    cancel: Arc<Notify>,
) -> Result<WorkerExitCode> {
    let _gpu_guard = if spec.requires_gpu {
        let lock = gpu_lock.ok_or(MeaisError::MissingGpuLock)?;
        let model_id = spec.model_id.clone().ok_or_else(|| {
            MeaisError::InvalidWorkerRequest("a GPU worker requires a model identifier".into())
        })?;
        let metadata = GpuLockMetadata::new(
            spec.app.clone(),
            spec.tab.clone(),
            model_id,
            spec.vram_mb,
            spec.gpu_priority,
        );
        Some(lock.acquire(metadata, spec.gpu_lock_timeout).await?)
    } else {
        None
    };

    let mut command = Command::new(&spec.program);
    command
        .args(&spec.args)
        .envs(&spec.env)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .kill_on_drop(true);
    if let Some(directory) = &spec.current_dir {
        command.current_dir(directory);
    }
    let mut child = command
        .spawn()
        .map_err(|error| MeaisError::io(format!("spawning {}", spec.program.display()), error))?;
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| MeaisError::WorkerProtocol("worker standard input was not piped".into()))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| MeaisError::WorkerProtocol("worker standard output was not piped".into()))?;
    let mut lines = BufReader::new(stdout).lines();
    write_envelope(&mut stdin, &request).await?;

    let exit_code = loop {
        tokio::select! {
            _ = cancel.notified() => {
                write_envelope(
                    &mut stdin,
                    &WorkerEnvelope::cancel(request.request_id, Some("cancelled by supervisor".into())),
                ).await?;
                let graceful = tokio::time::timeout(
                    spec.kill_timeout,
                    wait_for_exit(&mut child, &mut lines, &events, request.request_id),
                ).await;
                break match graceful {
                    Ok(result) => {
                        result?;
                        WorkerExitCode::Cancelled
                    }
                    Err(_) => {
                        child.kill().await.map_err(|error| {
                            MeaisError::io("killing an unresponsive worker", error)
                        })?;
                        let _ = child.wait().await;
                        WorkerExitCode::Cancelled
                    }
                };
            }
            status = child.wait() => {
                break exit_code_from_status(status?);
            }
            line = lines.next_line() => {
                if !forward_line(line, &events, request.request_id).await? {
                    let status = child.wait().await?;
                    break exit_code_from_status(status);
                }
            }
        }
    };
    if cfg!(windows) && python_worker && exit_code.code() == 9009 {
        let error = WorkerEnvelope {
            protocol: WORKER_PROTOCOL.into(),
            request_id: request.request_id,
            timestamp: Utc::now(),
            message: WorkerMessage::Error(WorkerError {
                code: "python_store_stub".into(),
                message: python_not_found_message(&[]),
                details: None,
                retryable: false,
            }),
        };
        let _ = events.send(WorkerEvent::Message(error)).await;
    }
    let _ = events.send(WorkerEvent::Exited(exit_code)).await;
    Ok(exit_code)
}

async fn wait_for_exit(
    child: &mut Child,
    lines: &mut Lines<BufReader<ChildStdout>>,
    events: &mpsc::Sender<WorkerEvent>,
    request_id: Uuid,
) -> Result<WorkerExitCode> {
    loop {
        tokio::select! {
            status = child.wait() => return Ok(exit_code_from_status(status?)),
            line = lines.next_line() => {
                if !forward_line(line, events, request_id).await? {
                    let status = child.wait().await?;
                    return Ok(exit_code_from_status(status));
                }
            }
        }
    }
}

async fn forward_line(
    line: std::io::Result<Option<String>>,
    events: &mpsc::Sender<WorkerEvent>,
    expected_request_id: Uuid,
) -> Result<bool> {
    let Some(line) = line? else {
        return Ok(false);
    };
    if line.trim().is_empty() {
        return Ok(true);
    }
    let envelope = WorkerEnvelope::from_json_line(&line)?;
    if !expected_request_id.is_nil() && envelope.request_id != expected_request_id {
        return Err(MeaisError::WorkerProtocol(format!(
            "worker response request ID {} does not match {expected_request_id}",
            envelope.request_id
        )));
    }
    events
        .send(WorkerEvent::Message(envelope))
        .await
        .map_err(|_| MeaisError::WorkerProtocol("the worker event receiver was dropped".into()))?;
    Ok(true)
}

async fn write_envelope(stdin: &mut ChildStdin, envelope: &WorkerEnvelope) -> Result<()> {
    let line = envelope.to_json_line()?;
    stdin
        .write_all(line.as_bytes())
        .await
        .map_err(|error| MeaisError::io("writing a worker request", error))?;
    stdin
        .write_all(b"\n")
        .await
        .map_err(|error| MeaisError::io("terminating a worker request", error))?;
    stdin
        .flush()
        .await
        .map_err(|error| MeaisError::io("flushing a worker request", error))
}

fn exit_code_from_status(status: std::process::ExitStatus) -> WorkerExitCode {
    WorkerExitCode::from_code(status.code().unwrap_or(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_python_resolution_is_retried_and_success_is_cached() {
        let cache = OnceLock::new();
        let error = cached_python_worker_with(&cache, || Err("not installed".into()))
            .expect_err("the initial resolution should fail");
        assert_eq!(error, "not installed");
        assert!(cache.get().is_none());

        let installed = ResolvedPython {
            program: PathBuf::from(r"C:\Windows\py.exe"),
            prefix_args: vec!["-3".into()],
            version: "Python 3.15.3".into(),
        };
        let resolved = cached_python_worker_with(&cache, || Ok(installed.clone()))
            .expect("the retry should find the installed Python");
        assert_eq!(resolved, installed);

        let cached =
            cached_python_worker_with(&cache, || panic!("a successful resolution must be cached"))
                .expect("the cached Python should be returned");
        assert_eq!(cached, installed);
    }

    #[test]
    fn resolved_python_prefix_args_precede_worker_args() {
        let mut spec = WorkerSpec::new("python3");
        spec.args = vec!["worker.py".into(), "--flag".into()];
        let spec = apply_python_resolution(
            spec,
            ResolvedPython {
                program: PathBuf::from(r"C:\Windows\py.exe"),
                prefix_args: vec!["-3".into()],
                version: "Python 3.15.3".into(),
            },
        );
        assert_eq!(spec.program, PathBuf::from(r"C:\Windows\py.exe"));
        assert_eq!(spec.args, ["-3", "worker.py", "--flag"]);
    }
}
