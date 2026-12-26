use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::Duration;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sysinfo::{Pid, ProcessesToUpdate, System};
use uuid::Uuid;

use crate::{MeaisError, MeaisPaths, Result};

pub const GPU_LOCK_SCHEMA: &str = "meais-gpu-lock/1";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuLockMetadata {
    pub pid: u32,
    pub app: String,
    pub tab: String,
    pub model_id: String,
    pub vram_mb: u64,
    pub priority: i32,
    pub acquired_at: DateTime<Utc>,
    pub heartbeat_at: DateTime<Utc>,
}

impl GpuLockMetadata {
    pub fn new(
        app: impl Into<String>,
        tab: impl Into<String>,
        model_id: impl Into<String>,
        vram_mb: u64,
        priority: i32,
    ) -> Self {
        let now = Utc::now();
        Self {
            pid: std::process::id(),
            app: app.into(),
            tab: tab.into(),
            model_id: model_id.into(),
            vram_mb,
            priority,
            acquired_at: now,
            heartbeat_at: now,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.pid == 0
            || self.app.trim().is_empty()
            || self.tab.trim().is_empty()
            || self.model_id.trim().is_empty()
        {
            return Err(MeaisError::InvalidGpuLock(
                "metadata".into(),
                "pid, app, tab, and model_id must be populated".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct GpuLockFile {
    schema: String,
    #[serde(flatten)]
    metadata: GpuLockMetadata,
    #[serde(default)]
    waiting: Vec<GpuLockMetadata>,
}

#[derive(Debug, Clone)]
pub struct GpuLockQueueState {
    pub holder: GpuLockMetadata,
    pub waiting: Vec<GpuLockMetadata>,
}

impl GpuLockQueueState {
    pub fn new(holder: GpuLockMetadata, waiting: Vec<GpuLockMetadata>) -> Self {
        let mut state = Self { holder, waiting };
        state.sort_waiting();
        state
    }

    pub fn enqueue(&mut self, request: GpuLockMetadata) {
        self.waiting.push(request);
        self.sort_waiting();
    }

    pub fn remove_pid(&mut self, pid: u32) {
        self.waiting.retain(|request| request.pid != pid);
    }

    pub fn next(&self) -> Option<&GpuLockMetadata> {
        self.waiting.first()
    }

    fn sort_waiting(&mut self) {
        self.waiting.sort_by(|left, right| {
            right
                .priority
                .cmp(&left.priority)
                .then_with(|| left.acquired_at.cmp(&right.acquired_at))
                .then_with(|| left.pid.cmp(&right.pid))
        });
    }
}

#[derive(Debug, Clone)]
pub struct GpuLock {
    path: PathBuf,
    poll_interval: Duration,
}

impl GpuLock {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            poll_interval: Duration::from_millis(100),
        }
    }

    pub fn from_paths(paths: &MeaisPaths) -> Self {
        Self::new(paths.gpu_lock_file())
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn with_poll_interval(mut self, poll_interval: Duration) -> Self {
        self.poll_interval = poll_interval;
        self
    }

    pub async fn acquire(
        &self,
        mut metadata: GpuLockMetadata,
        timeout: Duration,
    ) -> Result<GpuLockGuard> {
        metadata.validate()?;
        metadata.acquired_at = Utc::now();
        metadata.heartbeat_at = metadata.acquired_at;
        let started = tokio::time::Instant::now();
        loop {
            {
                let _fs_guard = lock_filesystem();
                if let Some(parent) = self.path.parent() {
                    fs::create_dir_all(parent).map_err(|error| {
                        MeaisError::io(format!("creating {}", parent.display()), error)
                    })?;
                }
                let lock_file = GpuLockFile {
                    schema: GPU_LOCK_SCHEMA.into(),
                    metadata: metadata.clone(),
                    waiting: Vec::new(),
                };
                let bytes = serde_json::to_vec_pretty(&lock_file)?;
                match write_new_file_atomically(&self.path, &bytes) {
                    Ok(()) => {
                        return Ok(GpuLockGuard {
                            path: self.path.clone(),
                            metadata,
                            released: false,
                        });
                    }
                    Err(error)
                        if error.kind() == std::io::ErrorKind::AlreadyExists
                            || (cfg!(windows)
                                && error.kind() == std::io::ErrorKind::PermissionDenied) =>
                    {
                        self.recover_stale()?;
                    }
                    Err(error) => {
                        return Err(MeaisError::io(
                            format!("opening {}", self.path.display()),
                            error,
                        ))
                    }
                }
            }
            if started.elapsed() >= timeout {
                return Err(MeaisError::GpuLockTimeout(timeout));
            }
            let remaining = timeout.saturating_sub(started.elapsed());
            tokio::time::sleep(self.poll_interval.min(remaining)).await;
        }
    }

    pub fn state(&self) -> Result<Option<GpuLockQueueState>> {
        match fs::read(&self.path) {
            Ok(bytes) => {
                let lock_file: GpuLockFile = serde_json::from_slice(&bytes)?;
                if lock_file.schema != GPU_LOCK_SCHEMA {
                    return Err(MeaisError::InvalidGpuLock(
                        self.path.display().to_string(),
                        format!("unsupported schema `{}`", lock_file.schema),
                    ));
                }
                Ok(Some(GpuLockQueueState::new(
                    lock_file.metadata,
                    lock_file.waiting,
                )))
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(MeaisError::io(
                format!("reading {}", self.path.display()),
                error,
            )),
        }
    }

    fn recover_stale(&self) -> Result<bool> {
        let bytes = match fs::read(&self.path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(error) => {
                return Err(MeaisError::io(
                    format!("reading {}", self.path.display()),
                    error,
                ))
            }
        };
        let lock_file: GpuLockFile = match serde_json::from_slice(&bytes) {
            Ok(lock_file) => lock_file,
            Err(_) => {
                self.remove_if_unchanged(&bytes)?;
                return Ok(true);
            }
        };
        if process_is_alive(lock_file.metadata.pid) {
            return Ok(false);
        }
        self.remove_if_unchanged(&bytes)?;
        Ok(true)
    }

    fn remove_if_unchanged(&self, expected: &[u8]) -> Result<()> {
        let quarantine = sidecar_temp_path(&self.path, "removing");
        match retry_transient_fs(|| fs::rename(&self.path, &quarantine)) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(error) => {
                return Err(MeaisError::io(
                    format!("quarantining {}", self.path.display()),
                    error,
                ))
            }
        }
        let unchanged = fs::read(&quarantine)
            .map(|current| current == expected)
            .unwrap_or(false);
        if unchanged {
            return retry_transient_fs(|| fs::remove_file(&quarantine)).map_err(|error| {
                MeaisError::io(format!("removing {}", quarantine.display()), error)
            });
        }
        let restored = retry_transient_fs(|| fs::hard_link(&quarantine, &self.path));
        let _ = retry_transient_fs(|| fs::remove_file(&quarantine));
        if let Err(error) = restored {
            if error.kind() != std::io::ErrorKind::AlreadyExists {
                return Err(MeaisError::io(
                    format!("restoring {}", self.path.display()),
                    error,
                ));
            }
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct GpuLockGuard {
    path: PathBuf,
    metadata: GpuLockMetadata,
    released: bool,
}

impl GpuLockGuard {
    pub async fn acquire(
        path: impl Into<PathBuf>,
        metadata: GpuLockMetadata,
        timeout: Duration,
    ) -> Result<Self> {
        GpuLock::new(path).acquire(metadata, timeout).await
    }

    pub fn metadata(&self) -> &GpuLockMetadata {
        &self.metadata
    }

    pub fn heartbeat(&mut self) -> Result<()> {
        if self.released {
            return Ok(());
        }
        let _fs_guard = lock_filesystem();
        self.metadata.heartbeat_at = Utc::now();
        let current = fs::read(&self.path)
            .map_err(|error| MeaisError::io(format!("reading {}", self.path.display()), error))?;
        let mut lock_file: GpuLockFile = serde_json::from_slice(&current)?;
        if !same_holder(&lock_file.metadata, &self.metadata) {
            return Err(MeaisError::InvalidGpuLock(
                self.path.display().to_string(),
                "the lock is owned by another process".into(),
            ));
        }
        lock_file.metadata.heartbeat_at = self.metadata.heartbeat_at;
        let bytes = serde_json::to_vec_pretty(&lock_file)?;
        write_file_atomically_replace(&self.path, &bytes)
            .map_err(|error| MeaisError::io(format!("writing {}", self.path.display()), error))?;
        self.metadata.heartbeat_at = lock_file.metadata.heartbeat_at;
        Ok(())
    }

    pub fn release(&mut self) -> Result<()> {
        if self.released {
            return Ok(());
        }
        {
            let _fs_guard = lock_filesystem();
            self.release_locked()?;
        }
        self.released = true;
        Ok(())
    }

    fn release_locked(&mut self) -> Result<()> {
        match fs::read(&self.path) {
            Ok(bytes) => {
                if let Ok(lock_file) = serde_json::from_slice::<GpuLockFile>(&bytes) {
                    if same_holder(&lock_file.metadata, &self.metadata) {
                        GpuLock::new(&self.path).remove_if_unchanged(&bytes)?;
                    }
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                return Err(MeaisError::io(
                    format!("reading {}", self.path.display()),
                    error,
                ))
            }
        }
        Ok(())
    }
}

impl Drop for GpuLockGuard {
    fn drop(&mut self) {
        let _ = self.release();
    }
}

fn same_holder(left: &GpuLockMetadata, right: &GpuLockMetadata) -> bool {
    left.pid == right.pid && left.acquired_at == right.acquired_at
}

fn write_new_file_atomically(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let temp = sidecar_temp_path(path, "lock");
    let result = write_temp_and_link(&temp, path, bytes);
    let _ = retry_transient_fs(|| fs::remove_file(&temp));
    result
}

fn write_temp_and_link(temp: &Path, target: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut file: File = OpenOptions::new().create_new(true).write(true).open(temp)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    drop(file);
    retry_transient_fs(|| fs::hard_link(temp, target))
}

fn write_file_atomically_replace(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let temp = sidecar_temp_path(path, "heartbeat");
    let result = (|| {
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&temp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        retry_transient_fs(|| fs::rename(&temp, path))
    })();
    if result.is_err() {
        let _ = retry_transient_fs(|| fs::remove_file(&temp));
    }
    result
}

fn lock_filesystem() -> MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|error| error.into_inner())
}

#[cfg(windows)]
fn retry_transient_fs<T>(mut op: impl FnMut() -> std::io::Result<T>) -> std::io::Result<T> {
    let mut result = op();
    for _ in 0..10 {
        if !result.as_ref().is_err_and(is_transient_windows_fs_error) {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
        result = op();
    }
    result
}

#[cfg(not(windows))]
fn retry_transient_fs<T>(mut op: impl FnMut() -> std::io::Result<T>) -> std::io::Result<T> {
    op()
}

#[cfg(windows)]
fn is_transient_windows_fs_error(error: &std::io::Error) -> bool {
    const ERROR_ACCESS_DENIED: i32 = 5;
    const ERROR_SHARING_VIOLATION: i32 = 32;
    const ERROR_DELETE_PENDING: i32 = 303;
    matches!(
        error.raw_os_error(),
        Some(ERROR_ACCESS_DENIED | ERROR_SHARING_VIOLATION | ERROR_DELETE_PENDING)
    )
}

fn sidecar_temp_path(path: &Path, kind: &str) -> PathBuf {
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "gpu-lock".into());
    path.with_file_name(format!(
        ".{name}.{kind}.{}.{}.tmp",
        std::process::id(),
        Uuid::new_v4().simple()
    ))
}

fn process_is_alive(pid: u32) -> bool {
    if pid == std::process::id() {
        return true;
    }
    let pid = Pid::from_u32(pid);
    let Ok(mut system) = System::new() else {
        return false;
    };
    system.refresh_processes(ProcessesToUpdate::Some(&[pid]), true);
    system.process(pid).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    fn metadata_for(app: &str) -> GpuLockMetadata {
        GpuLockMetadata::new(app, "test", "test-model", 1024, 50)
    }

    #[tokio::test]
    async fn concurrent_contenders_never_see_or_delete_a_partial_lock() {
        let dir = tempfile::tempdir().expect("temp dir");
        let lock_path = dir.path().join("gpu.lock");
        let holders = Arc::new(AtomicUsize::new(0));
        let max_holders = Arc::new(AtomicUsize::new(0));

        let mut tasks = Vec::new();
        for index in 0..12 {
            let lock_path = lock_path.clone();
            let holders = holders.clone();
            let max_holders = max_holders.clone();
            tasks.push(tokio::spawn(async move {
                let lock = GpuLock::new(&lock_path).with_poll_interval(Duration::from_millis(5));
                for _ in 0..5 {
                    let mut guard = lock
                        .acquire(
                            metadata_for(&format!("worker-{index}")),
                            Duration::from_secs(20),
                        )
                        .await
                        .expect("acquire lock");
                    let now = holders.fetch_add(1, Ordering::SeqCst) + 1;
                    max_holders.fetch_max(now, Ordering::SeqCst);
                    guard.heartbeat().expect("heartbeat");
                    assert!(lock.state().expect("state is parseable").is_some());
                    tokio::time::sleep(Duration::from_millis(2)).await;
                    holders.fetch_sub(1, Ordering::SeqCst);
                    guard.release().expect("release lock");
                }
            }));
        }
        for task in tasks {
            task.await.expect("contender task");
        }

        assert_eq!(max_holders.load(Ordering::SeqCst), 1);
        assert!(GpuLock::new(&lock_path)
            .state()
            .expect("final state")
            .is_none());
        let leftovers = fs::read_dir(dir.path())
            .expect("read dir")
            .filter(|entry| {
                entry
                    .as_ref()
                    .ok()
                    .and_then(|entry| entry.file_name().to_str().map(str::to_owned))
                    .is_some_and(|name| name.ends_with(".tmp"))
            })
            .count();
        assert_eq!(leftovers, 0, "no temporary lock files should remain");
    }

    #[tokio::test]
    async fn dead_holder_lock_is_recovered_while_live_holder_is_not_stolen() {
        let dir = tempfile::tempdir().expect("temp dir");
        let lock_path = dir.path().join("gpu.lock");
        let lock = GpuLock::new(&lock_path).with_poll_interval(Duration::from_millis(10));

        let mut live_guard = lock
            .acquire(metadata_for("live"), Duration::from_secs(1))
            .await
            .expect("first acquire");
        let err = lock
            .acquire(metadata_for("contender"), Duration::from_millis(80))
            .await
            .expect_err("live lock must not be stolen");
        assert!(matches!(err, MeaisError::GpuLockTimeout(_)));
        live_guard.release().expect("release live lock");

        let mut dead_meta = metadata_for("dead");
        let mut child = spawn_exited_child();
        dead_meta.pid = child.id();
        let status = child.wait().expect("wait child");
        assert!(status.success());
        let lock_file = GpuLockFile {
            schema: GPU_LOCK_SCHEMA.into(),
            metadata: dead_meta,
            waiting: Vec::new(),
        };
        write_new_file_atomically(&lock_path, &serde_json::to_vec_pretty(&lock_file).unwrap())
            .expect("seed dead pid lock");

        let mut recovered = lock
            .acquire(metadata_for("next"), Duration::from_secs(2))
            .await
            .expect("dead pid lock should be recovered");
        recovered.release().expect("release recovered lock");
    }

    #[test]
    fn legacy_partial_file_is_cleaned_up_and_atomic_writes_survive_concurrent_reads() {
        let dir = tempfile::tempdir().expect("temp dir");
        let lock_path = dir.path().join("gpu.lock");
        fs::write(&lock_path, b"{\"schema\":\"meais-gpu").expect("seed partial");

        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let mut guard = rt
            .block_on(
                GpuLock::new(&lock_path)
                    .acquire(metadata_for("reader-writer"), Duration::from_secs(2)),
            )
            .expect("acquire over partial stale file");

        let stop = Arc::new(AtomicUsize::new(0));
        let reader_path = lock_path.clone();
        let reader_stop = stop.clone();
        let reader = std::thread::spawn(move || {
            let lock = GpuLock::new(&reader_path);
            while reader_stop.load(Ordering::Relaxed) == 0 {
                let state = lock
                    .state()
                    .expect("lock file must never be partially readable");
                assert!(state.is_some());
            }
        });
        for _ in 0..50 {
            guard.heartbeat().expect("heartbeat");
            std::thread::sleep(Duration::from_millis(1));
        }
        stop.store(1, Ordering::Relaxed);
        reader.join().expect("reader thread");
        guard.release().expect("release");
    }

    fn spawn_exited_child() -> std::process::Child {
        #[cfg(windows)]
        let command = {
            let mut command = std::process::Command::new("cmd");
            command.args(["/C", "exit", "0"]);
            command
        };
        #[cfg(not(windows))]
        let command = {
            let mut command = std::process::Command::new("sh");
            command.args(["-c", "exit 0"]);
            command
        };
        let mut command = command;
        command
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        command.spawn().expect("spawn helper child")
    }
}
