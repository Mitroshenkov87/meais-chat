use crate::vram_plan::MemoryShortfall;
use meais_core::MeaisError;
use thiserror::Error;

pub type Result<T> = std::result::Result<T, ChatEngineError>;

#[derive(Debug, Error)]
pub enum ChatEngineError {
    #[error(transparent)]
    Core(#[from] MeaisError),
    #[error("local server HTTP request failed: {0}")]
    Http(#[from] reqwest::Error),
    #[error("I/O error while {context}: {source}")]
    Io {
        context: String,
        #[source]
        source: std::io::Error,
    },
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("sidecar lifecycle error: {0}")]
    SidecarLifecycle(String),
    #[error("context budget error: {0}")]
    ContextBudget(String),
    #[error("chat store error: {0}")]
    Store(String),
    #[error("cross-tab dispatch error: {0}")]
    Dispatch(String),
    #[error("local server returned HTTP {status}: {body}")]
    HttpStatus { status: u16, body: String },
    #[error(transparent)]
    InsufficientMemory(#[from] MemoryShortfall),
    #[error("chat request was cancelled")]
    Cancelled,
}

impl ChatEngineError {
    pub fn io(context: impl Into<String>, source: std::io::Error) -> Self {
        Self::Io {
            context: context.into(),
            source,
        }
    }
}

impl From<std::io::Error> for ChatEngineError {
    fn from(error: std::io::Error) -> Self {
        Self::io("performing I/O", error)
    }
}
