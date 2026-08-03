//! Error type for the crate.

use thiserror::Error;

/// Anything that can go wrong training, (de)serializing, or loading a tokenizer.
#[derive(Debug, Error)]
pub enum Error {
    /// The pre-tokenization pattern did not compile.
    #[error("invalid pre-tokenization pattern: {0}")]
    Pattern(String),

    /// The tokenizer file was syntactically valid JSON but semantically wrong
    /// (e.g. an out-of-range id, or non-hex vocab bytes).
    #[error("invalid tokenizer file: {0}")]
    Format(String),

    /// Reading or writing a tokenizer file failed.
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON (de)serialization failed.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Convenience alias for results carrying a [`enum@Error`].
pub type Result<T> = std::result::Result<T, Error>;
