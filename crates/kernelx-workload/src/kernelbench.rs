//! Trusted schema-only KernelBench-compatible workload specification adapter (Phase P11).
//!
//! Strictly declarative JSON metadata only — NEVER accepts or executes Python source code.

use crate::{InputDomain, MemoryLayout, NonFinitePolicy, OperatorKind, WorkloadSpec};
use kernelx_core::{DType, KernelxError, Result, SCHEMA_VERSION_V1};
use serde::{Deserialize, Serialize};

/// Declarative KernelBench-style benchmark task descriptor (forbids unknown / executable fields).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KernelBenchTaskSpec {
    pub schema_version: u32,
    pub level: u8,
    pub task_id: u32,
    pub problem_name: String,
    pub operator: OperatorKind,
    pub shape: Vec<u64>,
    pub dtype: DType,
    pub epsilon: Option<f64>,
    pub notes: String,
}

impl KernelBenchTaskSpec {
    /// Parses a KernelBench-compatible JSON spec fail-closed (rejects injected code fields).
    pub fn parse_json(raw: &str) -> Result<Self> {
        let parsed: Self = serde_json::from_str(raw).map_err(|source| KernelxError::Json {
            context: "parse kernelbench task spec".to_string(),
            source,
        })?;
        if parsed.schema_version != SCHEMA_VERSION_V1 {
            return Err(KernelxError::SchemaVersionMismatch {
                record: "kernelbench_task_spec".to_string(),
                expected: SCHEMA_VERSION_V1,
                actual: parsed.schema_version,
            });
        }
        if !(1..=3).contains(&parsed.level) {
            return Err(KernelxError::InvalidWorkload {
                reason: format!("kernelbench level {} must be 1, 2, or 3", parsed.level),
            });
        }
        Ok(parsed)
    }

    /// Converts this declarative task spec into a standard KERNELX [`WorkloadSpec`].
    #[must_use]
    pub fn to_workload_spec(&self) -> WorkloadSpec {
        WorkloadSpec {
            schema_version: SCHEMA_VERSION_V1,
            id: format!("kb_l{}_{}_{}", self.level, self.task_id, self.problem_name),
            op: self.operator,
            semantic_version: "1.0.0".to_string(),
            shape: self.shape.clone(),
            dtype: self.dtype,
            accumulation: DType::Fp32,
            layout: MemoryLayout::ContiguousRowMajor,
            strides: None,
            epsilon: self.epsilon,
            domain: InputDomain {
                min_value: -10.0,
                max_value: 10.0,
                non_finite: NonFinitePolicy::Reject,
                require_non_empty: true,
            },
            reference_id: format!("ref_{}_f64", self.operator.as_str()),
            test_suite_id: format!("suite_kb_l{}_{}", self.level, self.task_id),
        }
    }
}
