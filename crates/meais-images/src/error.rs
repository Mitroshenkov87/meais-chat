use thiserror::Error;

pub type Result<T> = std::result::Result<T, ImagesError>;

#[derive(Debug, Error)]
pub enum ImagesError {
    #[error("I/O error while {context}: {source}")]
    Io {
        context: String,
        #[source]
        source: std::io::Error,
    },
    #[error(transparent)]
    Core(#[from] meais_core::MeaisError),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("image decoding or encoding error: {0}")]
    Image(#[from] image::ImageError),
    #[error("invalid {kind}: {message}")]
    InvalidInput { kind: String, message: String },
    #[error("worker error: {0}")]
    Worker(String),
    #[error("the operation was cancelled")]
    Cancelled,
    #[error("the image age estimator is unavailable")]
    AgeEstimatorUnavailable,
    #[error("invalid image age assessment: {0}")]
    InvalidAgeAssessment(String),
    #[error("the image-stage age assessment blocked this 18+ operation (perceived age {perceived_age_years:.1})")]
    ContentBlocked { perceived_age_years: f32 },
    #[error("dataset contains {actual} photos; expected {min}..={max}")]
    DatasetSize { min: usize, max: usize, actual: usize },
    #[error("unsupported training base model: {0}")]
    UnsupportedBaseModel(String),
    #[error("invalid LoRA record: {0}")]
    LoraRecord(String),
    #[error("LoRA record signature verification failed: {0}")]
    Signature(String),
    #[error("invalid quality gate: {0}")]
    QualityGate(String),
}

impl ImagesError {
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

impl From<std::io::Error> for ImagesError {
    fn from(error: std::io::Error) -> Self {
        Self::io("performing I/O", error)
    }
}

impl From<walkdir::Error> for ImagesError {
    fn from(error: walkdir::Error) -> Self {
        let context = error
            .path()
            .map(|path| format!("walking {}", path.display()))
            .unwrap_or_else(|| "walking a dataset".into());
        match error.into_io_error() {
            Some(source) => Self::io(context, source),
            None => Self::io(
                context,
                std::io::Error::new(std::io::ErrorKind::Other, "directory traversal failed"),
            ),
        }
    }
}
