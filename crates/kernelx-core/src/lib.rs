//! Core types, typed errors, checked limits, and cryptographic digests for KERNELX.
//!
//! By architectural rule (ADR-0002), `kernelx-core` must NEVER depend on CUDA, SQLite,
//! async runtimes, or OS subprocess execution.

pub mod digest;
pub mod error;
pub mod limits;
pub mod types;

pub use digest::Sha256Digest;
pub use error::{KernelxError, Result};
pub use limits::{LaunchDims, ResourceLimits};
pub use types::{CandidateId, CheckStatus, DType, ExecutionMode, RunId, Shape};
