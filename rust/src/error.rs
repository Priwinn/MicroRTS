use std::{error, fmt, io};

/// Error returned when loading or validating core game data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineError {
    message: String,
}

impl EngineError {
    pub(crate) fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for EngineError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl error::Error for EngineError {}

impl From<io::Error> for EngineError {
    fn from(error: io::Error) -> Self {
        Self::new(error.to_string())
    }
}

impl From<roxmltree::Error> for EngineError {
    fn from(error: roxmltree::Error) -> Self {
        Self::new(error.to_string())
    }
}

/// Result type used by the MicroRTS core.
pub type Result<T> = std::result::Result<T, EngineError>;
