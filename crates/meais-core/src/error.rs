use std::time::Duration;

use thiserror::Error;

pub type Result<T> = std::result::Result<T, MeaisError>;

#[derive(Debug, Error)]
pub enum MeaisError {
    #[error("I/O error while {context}: {source}")]
    Io {
        context: String,
        #[source]
        source: std::io::Error,
    },
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("HTTP request failed: {0}")]
    Http(#[from] reqwest::Error),
    #[error("invalid model descriptor: {0}")]
    InvalidDescriptor(String),
    #[error("invalid signed model index: {0}")]
    InvalidIndex(String),
    #[error("model signature verification failed: {0}")]
    Signature(String),
    #[error("model `{0}` is not installed")]
    ModelNotFound(String),
    #[error("invalid model identifier `{0}`")]
    InvalidModelId(String),
    #[error("SHA-256 mismatch for {path}: expected {expected}, got {actual}")]
    HashMismatch {
        path: String,
        expected: String,
        actual: String,
    },
    #[error("download job `{0}` was not found")]
    DownloadNotFound(String),
    #[error("download job `{0}` was cancelled")]
    DownloadCancelled(String),
    #[error("download failed: {0}")]
    Download(String),
    #[error("unsafe model download URL: {0}")]
    UnsafeUrl(String),
    #[error("invalid model selection: {0}")]
    InvalidModelSelection(String),
    #[error("download server returned HTTP {status} for {url}")]
    DownloadStatus { url: String, status: u16 },
    #[error("GPU lock acquisition timed out after {0:?}")]
    GpuLockTimeout(Duration),
    #[error("GPU lock at {0} is invalid: {1}")]
    InvalidGpuLock(String, String),
    #[error("insufficient VRAM: requested {requested_mb} MiB, available {available_mb} MiB")]
    InsufficientVram {
        requested_mb: u64,
        available_mb: u64,
    },
    #[error("worker request is invalid: {0}")]
    InvalidWorkerRequest(String),
    #[error("worker protocol error: {0}")]
    WorkerProtocol(String),
    #[error("worker task failed: {0}")]
    WorkerTask(String),
    #[error("worker requires a GPU lock configuration")]
    MissingGpuLock,
    #[error("path resolution failed: {0}")]
    PathResolution(String),
    #[error("provenance error: {0}")]
    Provenance(String),
}

impl MeaisError {
    pub fn io(context: impl Into<String>, source: std::io::Error) -> Self {
        Self::Io {
            context: context.into(),
            source,
        }
    }
}

impl From<std::io::Error> for MeaisError {
    fn from(error: std::io::Error) -> Self {
        Self::io("performing I/O", error)
    }
}

impl From<walkdir::Error> for MeaisError {
    fn from(error: walkdir::Error) -> Self {
        match error.into_io_error() {
            Some(source) => Self::io("walking the model store", source),
            None => Self::io(
                "walking the model store",
                std::io::Error::new(std::io::ErrorKind::Other, "directory traversal failed"),
            ),
        }
    }
}

impl From<tokio::task::JoinError> for MeaisError {
    fn from(error: tokio::task::JoinError) -> Self {
        Self::WorkerTask(error.to_string())
    }
}
