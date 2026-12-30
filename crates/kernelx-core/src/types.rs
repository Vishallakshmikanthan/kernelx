//! Fundamental domain identifiers, data types, tensor shapes, and status enums.

use serde::{Deserialize, Serialize};
use std::fmt;

use crate::error::{KernelxError, Result};

/// Status of an environment, verification, or capability gate check.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum CheckStatus {
    Available,
    Warn,
    Unavailable,
    Blocked,
}

impl fmt::Display for CheckStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Available => f.write_str("AVAILABLE"),
            Self::Warn => f.write_str("WARN"),
            Self::Unavailable => f.write_str("UNAVAILABLE"),
            Self::Blocked => f.write_str("BLOCKED"),
        }
    }
}

/// Execution mode tag preventing CPU/mock data from masquerading as real GPU evidence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionMode {
    CpuProbeOnly,
    CpuSimulation,
    RealGpu,
}

impl fmt::Display for ExecutionMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CpuProbeOnly => f.write_str("cpu_probe_only"),
            Self::CpuSimulation => f.write_str("cpu_simulation"),
            Self::RealGpu => f.write_str("real_gpu"),
        }
    }
}

/// Supported scalar element data types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DType {
    Fp16,
    Bf16,
    Fp32,
    Fp64,
    Int8,
    Int32,
}

impl DType {
    /// Returns the exact size of one scalar element in bytes.
    #[must_use]
    pub const fn byte_width(self) -> u64 {
        match self {
            Self::Int8 => 1,
            Self::Fp16 | Self::Bf16 => 2,
            Self::Fp32 | Self::Int32 => 4,
            Self::Fp64 => 8,
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fp16 => f.write_str("fp16"),
            Self::Bf16 => f.write_str("bf16"),
            Self::Fp32 => f.write_str("fp32"),
            Self::Fp64 => f.write_str("fp64"),
            Self::Int8 => f.write_str("int8"),
            Self::Int32 => f.write_str("int32"),
        }
    }
}

/// Validated non-empty tensor shape whose dimensions are strictly positive (`> 0`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Shape {
    dims: Vec<u64>,
}

impl Shape {
    /// Constructs a validated non-empty tensor shape with strictly positive dimensions.
    pub fn new(dims: Vec<u64>) -> Result<Self> {
        if dims.is_empty() {
            return Err(KernelxError::InvalidShape {
                reason: "tensor shape must contain at least one dimension".to_string(),
            });
        }
        if let Some((axis, _)) = dims.iter().enumerate().find(|(_, &d)| d == 0) {
            return Err(KernelxError::InvalidShape {
                reason: format!("dimension at axis {axis} is zero; dimensions must be > 0"),
            });
        }
        Ok(Self { dims })
    }

    /// Returns the validated dimensions slice.
    #[must_use]
    pub fn dims(&self) -> &[u64] {
        &self.dims
    }

    /// Returns the total element count using checked multiplication.
    pub fn element_count(&self) -> Result<u64> {
        self.dims.iter().try_fold(1_u64, |acc, &d| {
            acc.checked_mul(d).ok_or(KernelxError::ArithmeticOverflow {
                operation: "shape_element_count",
            })
        })
    }

    /// Returns the exact contiguous byte size for the given [`DType`] using checked arithmetic.
    pub fn byte_size(&self, dtype: DType) -> Result<u64> {
        let elements = self.element_count()?;
        elements
            .checked_mul(dtype.byte_width())
            .ok_or(KernelxError::ArithmeticOverflow {
                operation: "tensor_byte_size",
            })
    }
}

/// Strongly typed identifier for an experiment run.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RunId(pub String);

/// Strongly typed identifier for a candidate kernel configuration.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CandidateId(pub String);
