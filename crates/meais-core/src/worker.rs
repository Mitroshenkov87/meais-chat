use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::{mpsc, Mutex, Notify};
use tokio::task::JoinHandle;
use uuid::Uuid;

use crate::gpu_lock::{GpuLock, GpuLockMetadata};
use crate::python_runtime::{
    normalize_python_worker_name, python_not_found_message, resolve_python_for_worker,
    ResolvedPython,
};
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
    pub python_role: Option<String>,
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
            python_role: None,
            model_id: None,
            requires_gpu: false,
            vram_mb: 0,
            gpu_priority: 0,
            gpu_lock_timeout: Duration::from_secs(30),
            kill_timeout: Duration::from_secs(5),
        }
    }

    pub fn with_python_role(mut self, role: impl Into<String>) -> Self {
        self.python_role = Some(role.into());
        self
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
    let role = worker_python_role(&spec);
    let resolved = tokio::task::spawn_blocking(move || resolve_python_for_worker(&role))
        .await
        .map_err(MeaisError::from)?
        .map_err(MeaisError::WorkerProtocol)?;
    Ok(apply_python_resolution(spec, resolved))
}

fn worker_python_role(spec: &WorkerSpec) -> String {
    if let Some(role) = &spec.python_role {
        if !role.trim().is_empty() {
            return normalize_python_worker_name(role);
        }
    }
    for arg in &spec.args {
        let path = Path::new(arg);
        let Some(stem) = path.file_stem().and_then(|stem| stem.to_str()) else {
            continue;
        };
        if let Some(role) = stem.strip_suffix("_worker") {
            if !role.is_empty() {
                return normalize_python_worker_name(role);
            }
        }
    }
    let tab_role = spec.tab.split('/').next().unwrap_or("").trim();
    if !tab_role.is_empty() && tab_role != "worker" {
        return normalize_python_worker_name(tab_role);
    }
    "default".into()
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

fn python_worker_command(spec: &WorkerSpec) -> Command {
    let mut command = Command::new(&spec.program);
    command
        .args(&spec.args)
        .envs(&spec.env)
        .env("PYTHONUTF8", "1")
        .env("PYTHONIOENCODING", "utf-8");
    command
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

    let mut command = python_worker_command(&spec);
    command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .kill_on_drop(true);
    if let Some(directory) = &spec.current_dir {
        command.current_dir(directory);
    }
    let keep_alive = spec
        .env
        .get("MEAIS_WORKER_KEEP_ALIVE")
        .is_some_and(|value| value == "1");
    let mut child = command
        .spawn()
        .map_err(|error| MeaisError::io(format!("spawning {}", spec.program.display()), error))?;
    let stdin = child
        .stdin
        .take()
        .ok_or_else(|| MeaisError::WorkerProtocol("worker standard input was not piped".into()))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| MeaisError::WorkerProtocol("worker standard output was not piped".into()))?;
    let mut lines = BufReader::new(stdout).lines();
    let mut stdin = Some(stdin);
    if let Some(pipe) = stdin.as_mut() {
        write_envelope(pipe, &request).await?;
        if !keep_alive {
            drop(stdin.take());
        }
    }

    let exit_code = loop {
        tokio::select! {
            biased;
            line = lines.next_line() => {
                if !forward_line(line, &events, request.request_id).await? {
                    let status = child.wait().await?;
                    break exit_code_from_status(status);
                }
            }
            _ = cancel.notified() => {
                if let Some(mut pipe) = stdin.take() {
                    let _ = write_envelope(
                        &mut pipe,
                        &WorkerEnvelope::cancel(
                            request.request_id,
                            Some("cancelled by supervisor".into()),
                        ),
                    ).await;
                    drop(pipe);
                }
                if keep_alive {
                    let graceful = tokio::time::timeout(
                        spec.kill_timeout,
                        wait_for_exit(&mut child, &mut lines, &events, request.request_id),
                    ).await;
                    break match graceful {
                        Ok(result) => result?,
                        Err(_) => {
                            kill_and_reap(&mut child).await?;
                            WorkerExitCode::Cancelled
                        }
                    };
                } else {
                    kill_and_reap(&mut child).await?;
                    let _ = tokio::time::timeout(
                        spec.kill_timeout,
                        drain_stdout(&mut lines, &events, request.request_id),
                    ).await;
                    break WorkerExitCode::Cancelled;
                }
            }
            status = child.wait() => {
                let status = status?;
                let _ = tokio::time::timeout(
                    spec.kill_timeout,
                    drain_stdout(&mut lines, &events, request.request_id),
                ).await;
                break exit_code_from_status(status);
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

const DEFAULT_PERSISTENT_IDLE_TIMEOUT: Duration = Duration::from_secs(60);
const STDERR_RING_LINES: usize = 100;

#[derive(Debug, Clone, PartialEq)]
pub struct PersistentWorkerResponse {
    pub pid: u32,
    pub result: WorkerResult,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct WorkerPoolKey {
    program: PathBuf,
    args: Vec<String>,
    current_dir: Option<PathBuf>,
}

#[derive(Debug)]
struct WarmWorker {
    key: WorkerPoolKey,
    child: Child,
    pid: u32,
    stdin: Option<ChildStdin>,
    lines: Lines<BufReader<ChildStdout>>,
    stderr_lines: Arc<StdMutex<VecDeque<String>>>,
    stderr_task: JoinHandle<()>,
}

impl WarmWorker {
    async fn spawn(spec: &WorkerSpec, idle_timeout: Duration) -> Result<Self> {
        let mut command = python_worker_command(spec);
        command
            .env("MEAIS_WORKER_KEEP_ALIVE", "1")
            .env(
                "MEAIS_WORKER_IDLE_TIMEOUT_SECS",
                format!("{}", idle_timeout.as_secs_f64()),
            )
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        if let Some(directory) = &spec.current_dir {
            command.current_dir(directory);
        }
        let mut child = command.spawn().map_err(|error| {
            MeaisError::io(format!("spawning {}", spec.program.display()), error)
        })?;
        let pid = child.id().unwrap_or(0);
        let stdin = child.stdin.take().ok_or_else(|| {
            MeaisError::WorkerProtocol("worker standard input was not piped".into())
        })?;
        let stdout = child.stdout.take().ok_or_else(|| {
            MeaisError::WorkerProtocol("worker standard output was not piped".into())
        })?;
        let stderr = child.stderr.take().ok_or_else(|| {
            MeaisError::WorkerProtocol("worker standard error was not piped".into())
        })?;
        let stderr_lines = Arc::new(StdMutex::new(VecDeque::new()));
        let stderr_buffer = Arc::clone(&stderr_lines);
        let stderr_task = tokio::spawn(async move {
            let mut lines = BufReader::new(stderr).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                if let Ok(mut buffer) = stderr_buffer.lock() {
                    if buffer.len() >= STDERR_RING_LINES {
                        buffer.pop_front();
                    }
                    buffer.push_back(line);
                }
            }
        });
        Ok(Self {
            key: WorkerPoolKey {
                program: spec.program.clone(),
                args: spec.args.clone(),
                current_dir: spec.current_dir.clone(),
            },
            child,
            pid,
            stdin: Some(stdin),
            lines: BufReader::new(stdout).lines(),
            stderr_lines,
            stderr_task,
        })
    }

    fn stderr_tail(&self) -> String {
        let Ok(buffer) = self.stderr_lines.lock() else {
            return String::new();
        };
        let tail: Vec<&str> = buffer
            .iter()
            .rev()
            .take(5)
            .map(String::as_str)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        if tail.is_empty() {
            String::new()
        } else {
            format!(" (stderr: {})", tail.join(" | "))
        }
    }

    async fn round_trip(&mut self, request: &WorkerEnvelope) -> Result<WorkerResult> {
        let stdin = self.stdin.as_mut().ok_or_else(|| {
            MeaisError::WorkerProtocol("persistent worker stdin is closed".into())
        })?;
        write_envelope(stdin, request).await?;
        loop {
            tokio::select! {
                biased;
                line = self.lines.next_line() => {
                    let line = line.map_err(MeaisError::from)?.ok_or_else(|| {
                        MeaisError::WorkerProtocol(format!(
                            "persistent worker closed stdout{}",
                            self.stderr_tail()
                        ))
                    })?;
                    if line.trim().is_empty() {
                        continue;
                    }
                    let Ok(envelope) = WorkerEnvelope::from_json_line(&line) else {
                        continue;
                    };
                    if envelope.request_id != request.request_id {
                        return Err(MeaisError::WorkerProtocol(format!(
                            "persistent worker response request ID {} does not match {}",
                            envelope.request_id, request.request_id
                        )));
                    }
                    match envelope.message {
                        WorkerMessage::Result(result) => return Ok(result),
                        WorkerMessage::Error(error) => {
                            return Err(MeaisError::WorkerTask(format!(
                                "worker error {}: {}{}",
                                error.code,
                                error.message,
                                self.stderr_tail()
                            )));
                        }
                        _ => continue,
                    }
                }
                status = self.child.wait() => {
                    let status = status.map_err(MeaisError::from)?;
                    return Err(MeaisError::WorkerTask(format!(
                        "persistent worker exited with code {:?}{}",
                        status.code(),
                        self.stderr_tail()
                    )));
                }
            }
        }
    }

    async fn shutdown(mut self, kill_timeout: Duration) {
        drop(self.stdin.take());
        let exited = matches!(
            tokio::time::timeout(kill_timeout, self.child.wait()).await,
            Ok(Ok(_))
        );
        if !exited {
            let _ = kill_and_reap(&mut self.child).await;
        }
        self.stderr_task.abort();
    }
}

#[derive(Debug)]
pub struct PersistentWorkerPool {
    inner: Mutex<Option<WarmWorker>>,
    gpu_lock: Option<GpuLock>,
    idle_timeout: Duration,
}

impl Default for PersistentWorkerPool {
    fn default() -> Self {
        Self::new()
    }
}

impl PersistentWorkerPool {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(None),
            gpu_lock: None,
            idle_timeout: DEFAULT_PERSISTENT_IDLE_TIMEOUT,
        }
    }

    pub fn with_idle_timeout(mut self, idle_timeout: Duration) -> Self {
        self.idle_timeout = idle_timeout;
        self
    }

    pub fn with_gpu_lock(mut self, gpu_lock: GpuLock) -> Self {
        self.gpu_lock = Some(gpu_lock);
        self
    }

    pub async fn execute(
        &self,
        spec: WorkerSpec,
        request: WorkerRequest,
    ) -> Result<PersistentWorkerResponse> {
        let envelope = WorkerEnvelope::request(request);
        envelope.validate()?;
        let spec = resolve_worker_python(spec).await?;
        let _gpu_guard = if spec.requires_gpu {
            let lock = self.gpu_lock.as_ref().ok_or(MeaisError::MissingGpuLock)?;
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

        let mut guard = self.inner.lock().await;
        let evict = match guard.as_mut() {
            Some(worker) => worker.key != Self::pool_key(&spec) || worker.is_finished(),
            None => false,
        };
        if evict {
            Self::evict_guard(&mut guard, spec.kill_timeout).await;
        }
        if guard.is_none() {
            *guard = Some(WarmWorker::spawn(&spec, self.idle_timeout).await?);
        }
        let worker = guard.as_mut().expect("warm worker spawned");
        match worker.round_trip(&envelope).await {
            Ok(result) => Ok(PersistentWorkerResponse {
                pid: worker.pid,
                result,
            }),
            Err(error) => {
                Self::evict_guard(&mut guard, spec.kill_timeout).await;
                Err(error)
            }
        }
    }

    pub async fn release_all(&self) {
        let mut guard = self.inner.lock().await;
        Self::evict_guard(&mut guard, Duration::from_secs(5)).await;
    }

    pub async fn unload_idle(&self) {
        self.release_all().await;
    }

    pub async fn warm_pid(&self) -> Option<u32> {
        self.inner.lock().await.as_ref().map(|worker| worker.pid)
    }

    fn pool_key(spec: &WorkerSpec) -> WorkerPoolKey {
        WorkerPoolKey {
            program: spec.program.clone(),
            args: spec.args.clone(),
            current_dir: spec.current_dir.clone(),
        }
    }

    async fn evict_guard(slot: &mut Option<WarmWorker>, kill_timeout: Duration) {
        if let Some(worker) = slot.take() {
            worker.shutdown(kill_timeout).await;
        }
    }
}

impl WarmWorker {
    fn is_finished(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(Some(_)))
    }
}

async fn kill_and_reap(child: &mut Child) -> Result<()> {
    if let Err(error) = child.kill().await {
        if error.kind() != std::io::ErrorKind::InvalidInput {
            return Err(MeaisError::io("killing an unresponsive worker", error));
        }
    }
    let _ = child.wait().await;
    Ok(())
}

async fn drain_stdout(
    lines: &mut Lines<BufReader<ChildStdout>>,
    events: &mpsc::Sender<WorkerEvent>,
    request_id: Uuid,
) -> Result<()> {
    loop {
        match lines.next_line().await {
            Ok(Some(line)) => {
                forward_line(Ok(Some(line)), events, request_id).await?;
            }
            Ok(None) => return Ok(()),
            Err(error) => return Err(MeaisError::from(error)),
        }
    }
}

async fn wait_for_exit(
    child: &mut Child,
    lines: &mut Lines<BufReader<ChildStdout>>,
    events: &mpsc::Sender<WorkerEvent>,
    request_id: Uuid,
) -> Result<WorkerExitCode> {
    loop {
        tokio::select! {
            biased;
            line = lines.next_line() => {
                if !forward_line(line, events, request_id).await? {
                    let status = child.wait().await?;
                    return Ok(exit_code_from_status(status));
                }
            }
            status = child.wait() => {
                let status = status?;
                drain_stdout(lines, events, request_id).await?;
                return Ok(exit_code_from_status(status));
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
    let envelope = match WorkerEnvelope::from_json_line(&line) {
        Ok(envelope) => envelope,
        Err(_) => {
            let preview: String = line.trim().chars().take(512).collect();
            let warning = WorkerEnvelope::new(
                expected_request_id,
                WorkerMessage::Log(WorkerLog {
                    level: WorkerLogLevel::Warn,
                    message: format!("non-protocol line on worker stdout: {preview}"),
                    target: Some("worker.stdout".into()),
                }),
            );
            let _ = events.send(WorkerEvent::Message(warning)).await;
            return Ok(true);
        }
    };
    if !expected_request_id.is_nil() && envelope.request_id != expected_request_id {
        return Err(MeaisError::WorkerProtocol(format!(
            "worker response request ID {} does not match {expected_request_id}",
            envelope.request_id
        )));
    }
    let _ = events.send(WorkerEvent::Message(envelope)).await;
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
    fn worker_python_role_uses_explicit_role_then_script_then_tab() {
        let explicit = WorkerSpec::new("python3").with_python_role("TTS");
        assert_eq!(worker_python_role(&explicit), "tts");

        let mut script_spec = WorkerSpec::new("python3");
        script_spec.tab = "books".into();
        script_spec.args = vec!["/opt/meais/workers/images_worker.py".into()];
        assert_eq!(worker_python_role(&script_spec), "images");

        let mut tab_spec = WorkerSpec::new("python3");
        tab_spec.tab = "dubbing/translate".into();
        assert_eq!(worker_python_role(&tab_spec), "dubbing");

        assert_eq!(worker_python_role(&WorkerSpec::new("python3")), "default");
    }

    #[test]
    fn python_worker_commands_force_utf8_env() {
        let mut spec = WorkerSpec::new("python3");
        spec.args = vec!["worker.py".into()];
        spec.env.insert("PYTHONIOENCODING".into(), "cp1252".into());
        spec.env.insert("MEAIS_WORKER_ROLE".into(), "images".into());

        let command = python_worker_command(&spec);
        let envs = command
            .as_std()
            .get_envs()
            .filter_map(|(key, value)| {
                Some((
                    key.to_string_lossy().into_owned(),
                    value?.to_string_lossy().into_owned(),
                ))
            })
            .collect::<BTreeMap<_, _>>();
        assert_eq!(envs.get("PYTHONUTF8").map(String::as_str), Some("1"));
        assert_eq!(
            envs.get("PYTHONIOENCODING").map(String::as_str),
            Some("utf-8")
        );
        assert_eq!(
            envs.get("MEAIS_WORKER_ROLE").map(String::as_str),
            Some("images")
        );
        assert_eq!(command.as_std().get_args().count(), 1);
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

    fn python_script_spec(script: &str) -> WorkerSpec {
        let mut spec = WorkerSpec::new("python3");
        spec.args = vec!["-c".into(), script.into()];
        spec
    }

    async fn collect_until_exit(
        handle: &mut WorkerHandle,
        timeout: Duration,
    ) -> (Vec<WorkerEnvelope>, WorkerExitCode) {
        tokio::time::timeout(timeout, async {
            let mut messages = Vec::new();
            while let Some(event) = handle.recv().await {
                match event {
                    WorkerEvent::Message(envelope) => messages.push(envelope),
                    WorkerEvent::Exited(code) => return (messages, code),
                }
            }
            panic!("worker event stream ended without an Exited event");
        })
        .await
        .expect("worker exited before the test timeout")
    }

    fn find_result(messages: &[WorkerEnvelope]) -> Option<&WorkerResult> {
        messages
            .iter()
            .find_map(|envelope| match &envelope.message {
                WorkerMessage::Result(result) => Some(result),
                _ => None,
            })
    }

    const PY_HELPERS: &str = r#"
import datetime, json, os, sys, time

def emit(req_id, kind, payload):
    envelope = {
        "protocol": "meais-worker/1",
        "request_id": req_id,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"),
        "type": kind,
        "payload": payload,
    }
    sys.stdout.write(json.dumps(envelope) + "\n")
    sys.stdout.flush()
"#;

    #[tokio::test]
    async fn worker_stdin_receives_eof_right_after_request() {
        let script = format!(
            "{PY_HELPERS}\n{}",
            r#"
raw = sys.stdin.read()
lines = [line for line in raw.splitlines() if line.strip()]
request_id = json.loads(lines[0])["request_id"]
emit(request_id, "result", {"output": {"lines_read": len(lines), "bytes": len(raw)}, "artifacts": []})
"#
        );
        let supervisor = WorkerSupervisor::new(python_script_spec(&script));
        let mut handle = supervisor
            .spawn(WorkerEnvelope::request(WorkerRequest {
                operation: "test.eof".into(),
                model_id: None,
                input: serde_json::json!({}),
                parameters: Default::default(),
            }))
            .await
            .expect("spawn worker");

        let (messages, code) = collect_until_exit(&mut handle, Duration::from_secs(20)).await;
        assert_eq!(code, WorkerExitCode::Ok);
        let result = find_result(&messages).expect("result envelope after stdin EOF");
        assert_eq!(result.output["lines_read"], 1);
        assert!(result.output["bytes"].as_u64().unwrap_or(0) > 0);
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(5), handle.wait())
                .await
                .expect("join completed")
                .expect("worker task succeeded"),
            WorkerExitCode::Ok
        );
    }

    #[tokio::test]
    async fn worker_drains_final_result_after_fast_child_exit() {
        let script = format!(
            "{PY_HELPERS}\n{}",
            r#"
req_id = json.loads(sys.stdin.readline())["request_id"]
emit(req_id, "progress", {"fraction": 0.5, "stage": "halfway"})
emit(req_id, "result", {"output": {"ok": True}, "artifacts": ["/tmp/out.png"]})
os._exit(0)
"#
        );
        for _ in 0..8 {
            let supervisor = WorkerSupervisor::new(python_script_spec(&script));
            let mut handle = supervisor
                .spawn(WorkerEnvelope::request(WorkerRequest {
                    operation: "test.fast_exit".into(),
                    model_id: None,
                    input: serde_json::json!({}),
                    parameters: Default::default(),
                }))
                .await
                .expect("spawn worker");
            let (messages, code) = collect_until_exit(&mut handle, Duration::from_secs(20)).await;
            assert_eq!(code, WorkerExitCode::Ok);
            assert!(
                find_result(&messages).is_some(),
                "final Result envelope must be drained before Exited: {messages:?}"
            );
        }
    }

    #[tokio::test]
    async fn worker_stray_non_json_stdout_lines_are_logged_not_fatal() {
        let script = format!(
            "{PY_HELPERS}\n{}",
            r#"
req_id = json.loads(sys.stdin.readline())["request_id"]
sys.stdout.write("torch wheel banner: not a JSON envelope\n{not json either\n")
sys.stdout.flush()
emit(req_id, "progress", {"fraction": 1.0, "stage": "completed"})
emit(req_id, "result", {"output": {"ok": True}, "artifacts": []})
"#
        );
        let supervisor = WorkerSupervisor::new(python_script_spec(&script));
        let mut handle = supervisor
            .spawn(WorkerEnvelope::request(WorkerRequest {
                operation: "test.stray_lines".into(),
                model_id: None,
                input: serde_json::json!({}),
                parameters: Default::default(),
            }))
            .await
            .expect("spawn worker");

        let (messages, code) = collect_until_exit(&mut handle, Duration::from_secs(20)).await;
        assert_eq!(code, WorkerExitCode::Ok);
        assert!(find_result(&messages).is_some());
        let warnings: Vec<&WorkerLog> = messages
            .iter()
            .filter_map(|envelope| match &envelope.message {
                WorkerMessage::Log(log) if log.level == WorkerLogLevel::Warn => Some(log),
                _ => None,
            })
            .collect();
        assert_eq!(warnings.len(), 2);
        assert!(warnings[0].message.contains("torch wheel banner"));
    }

    #[tokio::test]
    async fn worker_cancel_in_one_shot_mode_kills_without_stdin() {
        let script = format!(
            "{PY_HELPERS}\n{}",
            r#"
req_id = json.loads(sys.stdin.readline())["request_id"]
emit(req_id, "progress", {"fraction": 0.1, "stage": "running"})
time.sleep(60)
"#
        );
        let supervisor = WorkerSupervisor::new(python_script_spec(&script));
        let mut handle = supervisor
            .spawn(WorkerEnvelope::request(WorkerRequest {
                operation: "test.cancel".into(),
                model_id: None,
                input: serde_json::json!({}),
                parameters: Default::default(),
            }))
            .await
            .expect("spawn worker");

        tokio::time::timeout(Duration::from_secs(10), async {
            while let Some(event) = handle.recv().await {
                if matches!(event, WorkerEvent::Message(_)) {
                    break;
                }
            }
            let code = handle
                .cancel_and_wait()
                .await
                .expect("cancel_and_wait succeeds");
            assert_eq!(code, WorkerExitCode::Cancelled);
        })
        .await
        .expect("cancelled worker was terminated promptly");
    }

    fn process_alive(pid: u32) -> bool {
        let Ok(mut system) = sysinfo::System::new() else {
            return false;
        };
        let target = sysinfo::Pid::from_u32(pid);
        system.refresh_processes(sysinfo::ProcessesToUpdate::Some(&[target]), true);
        system.process(target).is_some()
    }

    fn pool_request(marker: &str) -> WorkerRequest {
        WorkerRequest {
            operation: "test.warm".into(),
            model_id: None,
            input: serde_json::json!({"marker": marker}),
            parameters: Default::default(),
        }
    }

    fn keep_alive_script(label: &str) -> String {
        format!(
            r#"
import datetime, json, os, sys
sys.stderr.write("warm stderr banner {label}\n")
sys.stderr.flush()
count = 0
label = {label:?}
for raw in sys.stdin:
    if not raw.strip():
        continue
    env = json.loads(raw)
    rid = env["request_id"]
    op = env["payload"]["operation"]
    if op == "_unload":
        out = {{"unloaded": True}}
    else:
        count += 1
        out = {{"count": count, "pid": os.getpid(), "label": label, "marker": env["payload"]["input"].get("marker")}}
    resp = {{
        "protocol": "meais-worker/1",
        "request_id": rid,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"),
        "type": "result",
        "payload": {{"output": out, "artifacts": []}},
    }}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#
        )
    }

    #[tokio::test]
    async fn persistent_pool_reuses_warm_process_and_release_all_evicts() {
        let pool = PersistentWorkerPool::new().with_idle_timeout(Duration::from_secs(30));
        let spec = python_script_spec(&keep_alive_script("alpha"));

        let first = tokio::time::timeout(
            Duration::from_secs(20),
            pool.execute(spec.clone(), pool_request("one")),
        )
        .await
        .expect("first request timed out")
        .expect("first request succeeds");
        assert_eq!(first.result.output["count"], 1);
        assert_eq!(first.result.output["label"], "alpha");
        assert_eq!(pool.warm_pid().await, Some(first.pid));

        let second = tokio::time::timeout(
            Duration::from_secs(20),
            pool.execute(spec.clone(), pool_request("two")),
        )
        .await
        .expect("second request timed out")
        .expect("second request succeeds");
        assert_eq!(second.pid, first.pid);
        assert_eq!(second.result.output["count"], 2);
        assert_eq!(second.result.output["marker"], "two");

        pool.release_all().await;
        assert_eq!(pool.warm_pid().await, None);
        assert!(!process_alive(first.pid), "released worker must be reaped");

        pool.unload_idle().await;
        let third = pool
            .execute(spec, pool_request("three"))
            .await
            .expect("third request spawns fresh worker");
        assert_ne!(third.pid, first.pid);
        assert_eq!(third.result.output["count"], 1);
        pool.release_all().await;
    }

    #[tokio::test]
    async fn persistent_pool_workload_switch_evicts_previous_worker() {
        let pool = PersistentWorkerPool::new();
        let spec_a = python_script_spec(&keep_alive_script("alpha"));
        let spec_b = python_script_spec(&keep_alive_script("beta"));

        let a = pool
            .execute(spec_a, pool_request("a"))
            .await
            .expect("worker a request");
        assert!(process_alive(a.pid));

        let b = tokio::time::timeout(
            Duration::from_secs(20),
            pool.execute(spec_b, pool_request("b")),
        )
        .await
        .expect("switch timed out")
        .expect("worker b request");
        assert_ne!(b.pid, a.pid);
        assert_eq!(b.result.output["label"], "beta");
        assert!(
            !process_alive(a.pid),
            "previous workload worker must exit before the new one serves requests"
        );
        pool.release_all().await;
        assert!(!process_alive(b.pid));
    }

    #[tokio::test]
    async fn persistent_pool_real_wire_worker_and_one_shot_compatibility() {
        let workers_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../workers")
            .canonicalize()
            .expect("workers dir exists");
        let script = format!(
            "import os, sys\nsys.path.insert(0, {entry})\nfrom _meais_wire import run_worker\ndef dispatch(rid, op, data, params):\n    return {{'pid': os.getpid(), 'value': data.get('value')}}\nrun_worker(dispatch, 'pool_test')\n",
            entry = serde_json::to_string(&workers_dir.to_string_lossy()).unwrap()
        );
        let mut spec = WorkerSpec::new("python3");
        spec.args = vec!["-c".into(), script.clone()];
        let pool = PersistentWorkerPool::new().with_idle_timeout(Duration::from_secs(30));
        let req = |value: i64| WorkerRequest {
            operation: "echo".into(),
            model_id: None,
            input: serde_json::json!({"value": value}),
            parameters: Default::default(),
        };
        let first = pool
            .execute(spec.clone(), req(1))
            .await
            .expect("first keep-alive request");
        let second = pool
            .execute(spec.clone(), req(2))
            .await
            .expect("second keep-alive request");
        assert_eq!(first.pid, second.pid);
        assert_eq!(second.result.output["value"], 2);
        pool.release_all().await;
        assert!(!process_alive(first.pid));

        let mut one_shot_spec = spec;
        one_shot_spec
            .env
            .insert("MEAIS_WORKER_KEEP_ALIVE".into(), "0".into());
        let supervisor = WorkerSupervisor::new(one_shot_spec);
        let mut handle = supervisor
            .spawn(WorkerEnvelope::request(req(7)))
            .await
            .expect("spawn one-shot worker");
        let (messages, code) = collect_until_exit(&mut handle, Duration::from_secs(20)).await;
        assert_eq!(code, WorkerExitCode::Ok);
        assert_eq!(
            find_result(&messages).expect("one-shot result").output["value"],
            7
        );
        assert_eq!(
            handle.wait().await.expect("one-shot join"),
            WorkerExitCode::Ok
        );
    }
}
