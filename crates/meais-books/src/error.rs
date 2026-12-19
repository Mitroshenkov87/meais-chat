use thiserror::Error;

pub type Result<T> = std::result::Result<T, BooksError>;

#[derive(Debug, Error)]
pub enum BooksError {
    #[error("I/O error while {context}: {source}")]
    Io {
        context: String,
        #[source]
        source: std::io::Error,
    },
    #[error(transparent)]
    Core(#[from] meais_core::MeaisError),
    #[error(transparent)]
    Chat(#[from] meais_chat_engine::ChatEngineError),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("XML parsing error: {0}")]
    Xml(#[from] quick_xml::Error),
    #[error("ZIP container error: {0}")]
    Zip(#[from] zip::result::ZipError),
    #[error("unsupported book format: {0}")]
    UnsupportedFormat(String),
    #[error("invalid {kind}: {message}")]
    InvalidInput { kind: String, message: String },
    #[error("could not parse {kind}: {message}")]
    Parse { kind: String, message: String },
    #[error("{kind} `{id}` was not found")]
    NotFound { kind: String, id: String },
    #[error("TTS worker error: {0}")]
    Worker(String),
    #[error("the operation was cancelled")]
    Cancelled,
    #[error("invalid state: {0}")]
    InvalidState(String),
}

impl BooksError {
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

    pub fn not_found(kind: impl Into<String>, id: impl Into<String>) -> Self {
        Self::NotFound {
            kind: kind.into(),
            id: id.into(),
        }
    }
}

impl From<std::io::Error> for BooksError {
    fn from(error: std::io::Error) -> Self {
        Self::io("performing I/O", error)
    }
}
