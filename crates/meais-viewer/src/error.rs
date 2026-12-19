use thiserror::Error;

pub type Result<T> = std::result::Result<T, ViewerError>;

#[derive(Debug, Error)]
pub enum ViewerError {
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
    #[error("image decoding or encoding error: {0}")]
    Image(#[from] image::ImageError),
    #[error("invalid {kind}: {message}")]
    InvalidInput { kind: String, message: String },
    #[error("unsupported media format: {0}")]
    UnsupportedFormat(String),
    #[error("metadata error: {0}")]
    Metadata(String),
    #[error("batch conversion error: {0}")]
    Batch(String),
    #[error("viewer worker error: {0}")]
    Worker(String),
    #[error("cross-tab handoff error: {0}")]
    Handoff(String),
    #[error("the viewer operation was cancelled")]
    Cancelled,
}

impl ViewerError {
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
}

impl From<std::io::Error> for ViewerError {
    fn from(error: std::io::Error) -> Self {
        Self::io("performing I/O", error)
    }
}

impl From<walkdir::Error> for ViewerError {
    fn from(error: walkdir::Error) -> Self {
        let context = error
            .path()
            .map(|path| format!("walking {}", path.display()))
            .unwrap_or_else(|| "walking a media folder".into());
        match error.into_io_error() {
            Some(source) => Self::io(context, source),
            None => Self::io(
                context,
                std::io::Error::new(std::io::ErrorKind::Other, "directory traversal failed"),
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ViewerError;

    #[test]
    fn errors_preserve_context() {
        let error = ViewerError::invalid_input("zoom", "scale must be finite");
        assert_eq!(error.to_string(), "invalid zoom: scale must be finite");
    }

    #[test]
    fn io_errors_have_a_stable_display_shape() {
        let error = ViewerError::io(
            "opening image",
            std::io::Error::new(std::io::ErrorKind::NotFound, "missing"),
        );
        assert!(error.to_string().contains("opening image"));
    }
}
