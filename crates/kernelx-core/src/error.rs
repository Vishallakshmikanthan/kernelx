//! Structured typed error hierarchy for KERNELX.

use thiserror::Error;

/// Convenience result alias for KERNELX operations.
pub type Result<T> = std::result::Result<T, KernelxError>;

/// Structured, matchable error type across all KERNELX crates.
#[derive(Debug, Error)]
pub enum KernelxError {
    #[error("invalid shape: {reason}")]
    InvalidShape { reason: String },

    #[error("invalid stride configuration: {reason}")]
    InvalidStride { reason: String },

    #[error("unsupported dtype {dtype} for operator {op}: {reason}")]
    UnsupportedDType {
        op: String,
        dtype: String,
        reason: String,
    },

    #[error("invalid workload specification: {reason}")]
    InvalidWorkload { reason: String },

    #[error("checked arithmetic overflow during {operation}")]
    ArithmeticOverflow { operation: &'static str },

    #[error(
        "resource limit exceeded for {resource}: requested {requested}, maximum allowed {limit}"
    )]
    LimitExceeded {
        resource: &'static str,
        requested: u64,
        limit: u64,
    },

    #[error("invalid launch dimensions: {reason}")]
    InvalidLaunchDims { reason: String },

    #[error("invalid SHA-256 digest '{value}': {reason}")]
    InvalidDigest { value: String, reason: &'static str },

    #[error("SHA-256 digest mismatch for {artifact}: expected {expected}, actual {actual}")]
    DigestMismatch {
        artifact: String,
        expected: String,
        actual: String,
    },

    #[error("unsupported schema version for {record}: expected {expected}, found {actual}")]
    SchemaVersionMismatch {
        record: String,
        expected: u32,
        actual: u32,
    },

    #[error("capability blocked ({capability}): {reason}")]
    Blocked { capability: String, reason: String },

    #[error("I/O error at {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },

    #[error("JSON serialization/deserialization error in {context}: {source}")]
    Json {
        context: String,
        #[source]
        source: serde_json::Error,
    },
}
