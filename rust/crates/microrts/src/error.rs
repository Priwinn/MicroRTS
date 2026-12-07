use std::fmt;

/// Error type used throughout the crate. The Java implementation throws checked
/// exceptions in a few places and unchecked exceptions in others; Rust surfaces
/// all of them through this type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    Xml(String),
    Json(String),
    Io(String),
    Invalid(String),
    Unsupported(String),
}

impl Error {
    pub fn invalid(msg: impl Into<String>) -> Self {
        Error::Invalid(msg.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Xml(m) => write!(f, "XML error: {m}"),
            Error::Json(m) => write!(f, "JSON error: {m}"),
            Error::Io(m) => write!(f, "I/O error: {m}"),
            Error::Invalid(m) => write!(f, "invalid value: {m}"),
            Error::Unsupported(m) => write!(f, "unsupported: {m}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<roxmltree::Error> for Error {
    fn from(e: roxmltree::Error) -> Self {
        Error::Xml(e.to_string())
    }
}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::Json(e.to_string())
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, Error>;
