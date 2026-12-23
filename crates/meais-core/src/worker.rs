use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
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
}
