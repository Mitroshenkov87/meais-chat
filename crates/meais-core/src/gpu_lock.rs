use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sysinfo::{Pid, System};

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
            if let Some(parent) = self.path.parent() {
                fs::create_dir_all(parent).map_err(|error| {
                    MeaisError::io(format!("creating {}", parent.display()), error)
                })?;
            }
            match OpenOptions::new().create_new(true).write(true).open(&self.path) {
                Ok(mut file) => {
                    let lock_file = GpuLockFile {
                        schema: GPU_LOCK_SCHEMA.into(),
                        metadata: metadata.clone(),
                        waiting: Vec::new(),
                    };
                    let bytes = serde_json::to_vec_pretty(&lock_file)?;
                    file.write_all(&bytes).map_err(|error| {
                        MeaisError::io(format!("writing {}", self.path.display()), error)
                    })?;
                    file.sync_all().map_err(|error| {
                        MeaisError::io(format!("syncing {}", self.path.display()), error)
                    })?;
                    return Ok(GpuLockGuard {
                        path: self.path.clone(),
                        metadata,
                        released: false,
                    });
                }
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                    self.recover_stale()?;
                }
                Err(error) => {
                    return Err(MeaisError::io(
                        format!("opening {}", self.path.display()),
                        error,
                    ))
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
        match fs::read(&self.path) {
            Ok(current) if current == expected => {
                fs::remove_file(&self.path).map_err(|error| {
                    MeaisError::io(format!("removing {}", self.path.display()), error)
                })?;
            }
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                return Err(MeaisError::io(
                    format!("checking {}", self.path.display()),
                    error,
                ))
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
        self.metadata.heartbeat_at = Utc::now();
        let current = fs::read(&self.path).map_err(|error| {
            MeaisError::io(format!("reading {}", self.path.display()), error)
        })?;
        let mut lock_file: GpuLockFile = serde_json::from_slice(&current)?;
        if !same_holder(&lock_file.metadata, &self.metadata) {
            return Err(MeaisError::InvalidGpuLock(
                self.path.display().to_string(),
                "the lock is owned by another process".into(),
            ));
        }
        lock_file.metadata.heartbeat_at = self.metadata.heartbeat_at;
        let bytes = serde_json::to_vec_pretty(&lock_file)?;
        let mut file = OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(&self.path)
            .map_err(|error| {
                MeaisError::io(format!("opening {}", self.path.display()), error)
            })?;
        file.write_all(&bytes).map_err(|error| {
            MeaisError::io(format!("writing {}", self.path.display()), error)
        })?;
        file.sync_all().map_err(|error| {
            MeaisError::io(format!("syncing {}", self.path.display()), error)
        })
    }

    pub fn release(&mut self) -> Result<()> {
        if self.released {
            return Ok(());
        }
        match fs::read(&self.path) {
            Ok(bytes) => {
                let lock_file: GpuLockFile = serde_json::from_slice(&bytes)?;
                if same_holder(&lock_file.metadata, &self.metadata) {
                    fs::remove_file(&self.path).map_err(|error| {
                        MeaisError::io(format!("removing {}", self.path.display()), error)
                    })?;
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
        self.released = true;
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

fn process_is_alive(pid: u32) -> bool {
    if pid == std::process::id() {
        return true;
    }
    let system = System::new_all();
    system.process(Pid::from_u32(pid)).is_some()
}
