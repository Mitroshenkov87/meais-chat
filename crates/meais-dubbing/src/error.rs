use thiserror::Error;

pub type Result<T> = std::result::Result<T, DubbingError>;

#[derive(Debug, Error)]
pub enum DubbingError {
    #[error(transparent)]
    Core(#[from] meais_core::MeaisError),
    #[error(transparent)]
    Chat(#[from] meais_chat_engine::ChatEngineError),
    #[error("I/O error while {context}: {source}")]
    Io {
        context: String,
        #[source]
        source: std::io::Error,
    },
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid {kind}: {message}")]
    InvalidInput { kind: String, message: String },
    #[error("could not parse {kind}: {message}")]
    Parse { kind: String, message: String },
    #[error("invalid pipeline state: {0}")]
    InvalidState(String),
    #[error("FLAC decode error: {0}")]
    FlacDecode(String),
    #[error("media processing failed: {0}")]
    Media(String),
    #[error("translation failed: {0}")]
    Translation(String),
    #[error("dubbing worker error: {0}")]
    Worker(String),
    #[error("{program} exited with status {status}: {stderr}")]
    ExternalCommand {
        program: String,
        status: String,
        stderr: String,
    },
    #[error("the dubbing operation was cancelled")]
    Cancelled,
}

impl DubbingError {
    pub fn io(context: impl Into<String>, source: std::io::Error) -> Self {
        Self::Io {
            context: context.into(),
            source,
        }
    }

    pub fn invalid_input(kind: impl Into<String>, message: impl Into<String>) -> Self {
        Self::InvalidInput {
            kind: kind.into(),
            message: message.into(),
        }
    }

    pub fn parse(kind: impl Into<String>, message: impl Into<String>) -> Self {
        Self::Parse {
            kind: kind.into(),
            message: message.into(),
        }
    }
}

impl From<std::io::Error> for DubbingError {
    fn from(error: std::io::Error) -> Self {
        Self::io("performing I/O", error)
    }
}

impl From<tokio::task::JoinError> for DubbingError {
    fn from(error: tokio::task::JoinError) -> Self {
        Self::Media(format!("a media task failed: {error}"))
    }
}

#[cfg(test)]
mod tests {
    use super::DubbingError;

    #[test]
    fn cancellation_has_a_stable_message() {
        assert_eq!(
            DubbingError::Cancelled.to_string(),
            "the dubbing operation was cancelled"
        );
    }

    #[test]
    fn invalid_input_retains_its_context() {
        let error = DubbingError::invalid_input("mix config", "invalid gain");
        assert_eq!(error.to_string(), "invalid mix config: invalid gain");
    }
}
