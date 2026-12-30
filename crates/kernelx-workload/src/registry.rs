//! Workload registry, deterministic fixture generator, and dtype/operator tolerance policies.

use crate::reference::{
    ref_fused_elementwise_f32, ref_rmsnorm_rowwise_f32, ref_softmax_rowwise_f32, ref_swiglu_f32,
    ref_vector_add_f32,
};
use crate::{
    InputDomain, MemoryLayout, NonFinitePolicy, OperatorKind, ValidatedWorkload, WorkloadSpec,
};
use kernelx_core::schema::SCHEMA_VERSION_V1;
use kernelx_core::{DType, KernelxError, Result, Sha256Digest};
use serde::{Deserialize, Serialize};

/// Explicit masking policy for operators that may support padding or causal masks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaskPolicy {
    None,
    PaddingMaskRejectAllMasked,
    CausalLowerTriangular,
}

/// Operator-, dtype-, and accumulation-specific numerical tolerance contract.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TolerancePolicy {
    pub op: OperatorKind,
    pub dtype: DType,
    pub accumulation: DType,
    pub atol: f64,
    pub rtol: f64,
    pub non_finite: NonFinitePolicy,
    pub mask_policy: MaskPolicy,
    pub rationale: String,
}

impl TolerancePolicy {
    /// Returns the documented tolerance policy for `(op, dtype, accumulation)`.
    ///
    /// Tolerance is never a universal constant: output quantization (`fp16` / `bf16`)
    /// and reduction/transcendental depth (`exp`, `rsqrt`) legitimately dominate rounding bounds.
    pub fn for_workload(op: OperatorKind, dtype: DType, accumulation: DType) -> Result<Self> {
        if !matches!(dtype, DType::Fp16 | DType::Bf16 | DType::Fp32 | DType::Fp64) {
            return Err(KernelxError::UnsupportedDType {
                op: op.as_str().to_string(),
                dtype: dtype.to_string(),
                reason: "floating-point dtype required for tolerance policy".to_string(),
            });
        }
        if !matches!(accumulation, DType::Fp32 | DType::Fp64)
            || accumulation.byte_width() < dtype.byte_width()
        {
            return Err(KernelxError::UnsupportedDType {
                op: op.as_str().to_string(),
                dtype: accumulation.to_string(),
                reason: "accumulation must be fp32 or fp64 and >= dtype width".to_string(),
            });
        }

        let (atol, rtol, rationale) = match (op, dtype) {
            (OperatorKind::VectorAdd, DType::Fp64) => (
                1e-12,
                1e-12,
                "fp64 single addition has machine epsilon ~2.2e-16".to_string(),
            ),
            (OperatorKind::VectorAdd, DType::Fp32) => (
                1e-6,
                1e-6,
                "fp32 single addition has machine epsilon ~1.19e-7 with no reduction reordering"
                    .to_string(),
            ),
            (
                OperatorKind::FusedElementwise
                | OperatorKind::Softmax
                | OperatorKind::RmsNorm
                | OperatorKind::SwiGlu,
                DType::Fp64,
            ) => (
                1e-10,
                1e-10,
                "fp64 transcendental/reduction op allows a few ULPs for parallel tree reduction"
                    .to_string(),
            ),
            (
                OperatorKind::FusedElementwise
                | OperatorKind::Softmax
                | OperatorKind::RmsNorm
                | OperatorKind::SwiGlu,
                DType::Fp32,
            ) => (
                1e-5,
                1e-5,
                "fp32 reduction + exp/rsqrt allows parallel warp-reduction reordering (~10-50 ULPs)"
                    .to_string(),
            ),
            (_, DType::Fp16) => (
                1e-3,
                1e-3,
                "fp16 has 10 mantissa bits (eps ~9.77e-4); output quantization dominates fp32 accum"
                    .to_string(),
            ),
            (_, DType::Bf16) => (
                1e-2,
                1e-2,
                "bf16 has 7 mantissa bits (eps ~7.81e-3); 1e-5 would falsely reject valid kernels"
                    .to_string(),
            ),
            (_, DType::Int8 | DType::Int32) => unreachable!("checked floating-point dtype above"),
        };

        Ok(Self {
            op,
            dtype,
            accumulation,
            atol,
            rtol,
            non_finite: NonFinitePolicy::Reject,
            mask_policy: MaskPolicy::None,
            rationale,
        })
    }
}

/// Portable, deterministic SplitMix64 pseudo-random number generator (identical on all OSes).
#[derive(Debug, Clone)]
pub struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    #[must_use]
    pub const fn seeded(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Generates a deterministic finite `f32` uniformly in `[min, max]`.
    pub fn next_f32_in_range(&mut self, min: f32, max: f32) -> f32 {
        // Use top 24 bits for exact uniform fraction in [0, 1].
        let bits24 = (self.next_u64() >> 40) as u32;
        #[allow(clippy::cast_precision_loss)]
        let unit = (bits24 as f64) / ((1_u64 << 24) as f64);
        #[allow(clippy::cast_possible_truncation)]
        {
            (f64::from(min) + unit * (f64::from(max) - f64::from(min))) as f32
        }
    }
}

/// Reproducible generated fixture with inputs, `f64`-accumulated reference output, and SHA-256 digest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeneratedFixture {
    pub schema_version: u32,
    pub workload_id: String,
    pub op: OperatorKind,
    pub shape: Vec<u64>,
    pub seed: u64,
    pub tolerance: TolerancePolicy,
    pub primary_input: Vec<f32>,
    pub secondary_input: Option<Vec<f32>>,
    pub tertiary_input: Option<Vec<f32>>,
    pub expected_output: Vec<f32>,
    pub canonical_sha256: Sha256Digest,
}

/// Canonical registry of built-in KERNELX workloads covering the Minimum Experiment Suite.
#[derive(Debug, Clone)]
pub struct WorkloadRegistry {
    specs: Vec<WorkloadSpec>,
}

impl WorkloadRegistry {
    /// Returns the built-in standard KERNELX workload suite.
    #[must_use]
    pub fn standard() -> Self {
        let default_domain = InputDomain {
            min_value: -4.0,
            max_value: 4.0,
            non_finite: NonFinitePolicy::Reject,
            require_non_empty: true,
        };
        let specs = vec![
            WorkloadSpec {
                schema_version: SCHEMA_VERSION_V1,
                id: "vector_add_1023_fp32".to_string(),
                op: OperatorKind::VectorAdd,
                semantic_version: "1.0.0".to_string(),
                shape: vec![1023],
                dtype: DType::Fp32,
                accumulation: DType::Fp32,
                layout: MemoryLayout::ContiguousRowMajor,
                strides: None,
                epsilon: None,
                domain: default_domain.clone(),
                reference_id: "cpu_f64_vector_add_v1".to_string(),
                test_suite_id: "vector_add_v1".to_string(),
            },
            WorkloadSpec {
                schema_version: SCHEMA_VERSION_V1,
                id: "vector_add_1048576_fp32".to_string(),
                op: OperatorKind::VectorAdd,
                semantic_version: "1.0.0".to_string(),
                shape: vec![1_048_576],
                dtype: DType::Fp32,
                accumulation: DType::Fp32,
                layout: MemoryLayout::ContiguousRowMajor,
                strides: None,
                epsilon: None,
                domain: default_domain.clone(),
                reference_id: "cpu_f64_vector_add_v1".to_string(),
                test_suite_id: "vector_add_v1".to_string(),
            },
            WorkloadSpec {
                schema_version: SCHEMA_VERSION_V1,
                id: "fused_elementwise_65536_fp32".to_string(),
                op: OperatorKind::FusedElementwise,
                semantic_version: "1.0.0".to_string(),
                shape: vec![65_536],
                dtype: DType::Fp32,
                accumulation: DType::Fp32,
                layout: MemoryLayout::ContiguousRowMajor,
                strides: None,
                epsilon: None,
                domain: default_domain.clone(),
                reference_id: "cpu_f64_fused_elementwise_v1".to_string(),
                test_suite_id: "fused_elementwise_v1".to_string(),
            },
            WorkloadSpec {
                schema_version: SCHEMA_VERSION_V1,
                id: "softmax_32x127_fp32".to_string(),
                op: OperatorKind::Softmax,
                semantic_version: "1.0.0".to_string(),
                shape: vec![32, 127],
                dtype: DType::Fp32,
                accumulation: DType::Fp32,
                layout: MemoryLayout::ContiguousRowMajor,
                strides: None,
                epsilon: None,
                domain: default_domain.clone(),
                reference_id: "cpu_f64_softmax_v1".to_string(),
                test_suite_id: "softmax_v1".to_string(),
            },
            WorkloadSpec {
                schema_version: SCHEMA_VERSION_V1,
                id: "softmax_128x4096_fp32".to_string(),
                op: OperatorKind::Softmax,
                semantic_version: "1.0.0".to_string(),
                shape: vec![128, 4096],
                dtype: DType::Fp32,
                accumulation: DType::Fp32,
                layout: MemoryLayout::ContiguousRowMajor,
                strides: None,
                epsilon: None,
                domain: default_domain.clone(),
                reference_id: "cpu_f64_softmax_v1".to_string(),
                test_suite_id: "softmax_v1".to_string(),
            },
            WorkloadSpec {
                schema_version: SCHEMA_VERSION_V1,
                id: "rmsnorm_32x127_fp32".to_string(),
                op: OperatorKind::RmsNorm,
                semantic_version: "1.0.0".to_string(),
                shape: vec![32, 127],
                dtype: DType::Fp32,
                accumulation: DType::Fp32,
                layout: MemoryLayout::ContiguousRowMajor,
                strides: None,
                epsilon: Some(1e-5),
                domain: default_domain.clone(),
                reference_id: "cpu_f64_rmsnorm_v1".to_string(),
                test_suite_id: "rmsnorm_v1".to_string(),
            },
            WorkloadSpec {
                schema_version: SCHEMA_VERSION_V1,
                id: "rmsnorm_128x4096_fp32".to_string(),
                op: OperatorKind::RmsNorm,
                semantic_version: "1.0.0".to_string(),
                shape: vec![128, 4096],
                dtype: DType::Fp32,
                accumulation: DType::Fp32,
                layout: MemoryLayout::ContiguousRowMajor,
                strides: None,
                epsilon: Some(1e-5),
                domain: default_domain.clone(),
                reference_id: "cpu_f64_rmsnorm_v1".to_string(),
                test_suite_id: "rmsnorm_v1".to_string(),
            },
            WorkloadSpec {
                schema_version: SCHEMA_VERSION_V1,
                id: "swiglu_128x1024_fp32".to_string(),
                op: OperatorKind::SwiGlu,
                semantic_version: "1.0.0".to_string(),
                shape: vec![128, 1024],
                dtype: DType::Fp32,
                accumulation: DType::Fp32,
                layout: MemoryLayout::ContiguousRowMajor,
                strides: None,
                epsilon: None,
                domain: default_domain,
                reference_id: "cpu_f64_swiglu_v1".to_string(),
                test_suite_id: "swiglu_v1".to_string(),
            },
        ];
        Self { specs }
    }

    #[must_use]
    pub fn list(&self) -> &[WorkloadSpec] {
        &self.specs
    }

    #[must_use]
    pub fn get(&self, id: &str) -> Option<&WorkloadSpec> {
        self.specs.iter().find(|s| s.id == id)
    }
}

fn fill_vec(rng: &mut DeterministicRng, len: usize, min: f32, max: f32) -> Vec<f32> {
    (0..len).map(|_| rng.next_f32_in_range(min, max)).collect()
}

/// Generates a deterministic fixture and its `f64`-accumulated reference output for a validated workload.
pub fn generate_deterministic_fixture(
    validated: &ValidatedWorkload,
    seed: u64,
) -> Result<GeneratedFixture> {
    let spec = &validated.spec;
    let tolerance = TolerancePolicy::for_workload(spec.op, spec.dtype, spec.accumulation)?;
    let total_elems_u64 = validated.primary_tensor.element_count()?;
    let total_elems =
        usize::try_from(total_elems_u64).map_err(|_| KernelxError::ArithmeticOverflow {
            operation: "fixture_element_count_usize",
        })?;

    #[allow(clippy::cast_possible_truncation)]
    let min_v = spec.domain.min_value as f32;
    #[allow(clippy::cast_possible_truncation)]
    let max_v = spec.domain.max_value as f32;
    let mut rng = DeterministicRng::seeded(seed);

    let primary_input = fill_vec(&mut rng, total_elems, min_v, max_v);
    let (secondary_input, tertiary_input, expected_output) = match spec.op {
        OperatorKind::VectorAdd => {
            let b = fill_vec(&mut rng, total_elems, min_v, max_v);
            let out = ref_vector_add_f32(&primary_input, &b, spec.domain.non_finite)?;
            (Some(b), None, out)
        }
        OperatorKind::FusedElementwise => {
            let b = fill_vec(&mut rng, total_elems, min_v, max_v);
            let c = fill_vec(&mut rng, total_elems, min_v, max_v);
            let out = ref_fused_elementwise_f32(&primary_input, &b, &c, spec.domain.non_finite)?;
            (Some(b), Some(c), out)
        }
        OperatorKind::Softmax => {
            let dims = validated.primary_tensor.shape().dims();
            let rows = usize::try_from(dims[0]).map_err(|_| KernelxError::ArithmeticOverflow {
                operation: "softmax_rows_usize",
            })?;
            let cols = usize::try_from(dims[1]).map_err(|_| KernelxError::ArithmeticOverflow {
                operation: "softmax_cols_usize",
            })?;
            let out = ref_softmax_rowwise_f32(&primary_input, rows, cols, spec.domain.non_finite)?;
            (None, None, out)
        }
        OperatorKind::RmsNorm => {
            let dims = validated.primary_tensor.shape().dims();
            let rows = usize::try_from(dims[0]).map_err(|_| KernelxError::ArithmeticOverflow {
                operation: "rmsnorm_rows_usize",
            })?;
            let cols = usize::try_from(dims[1]).map_err(|_| KernelxError::ArithmeticOverflow {
                operation: "rmsnorm_cols_usize",
            })?;
            let weight = fill_vec(&mut rng, cols, 0.5, 1.5);
            let eps = spec.epsilon.unwrap_or(1e-5);
            let out = ref_rmsnorm_rowwise_f32(
                &primary_input,
                &weight,
                rows,
                cols,
                eps,
                spec.domain.non_finite,
            )?;
            (Some(weight), None, out)
        }
        OperatorKind::SwiGlu => {
            let up = fill_vec(&mut rng, total_elems, min_v, max_v);
            let out = ref_swiglu_f32(&primary_input, &up, spec.domain.non_finite)?;
            (Some(up), None, out)
        }
    };

    // Hash canonical byte representation of seed + shape + inputs + expected output.
    let mut hash_buf = Vec::new();
    hash_buf.extend_from_slice(spec.id.as_bytes());
    hash_buf.extend_from_slice(&seed.to_le_bytes());
    for &d in &spec.shape {
        hash_buf.extend_from_slice(&d.to_le_bytes());
    }
    for &v in &primary_input {
        hash_buf.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    if let Some(sec) = &secondary_input {
        for &v in sec {
            hash_buf.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }
    if let Some(ter) = &tertiary_input {
        for &v in ter {
            hash_buf.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }
    for &v in &expected_output {
        hash_buf.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    let canonical_sha256 = Sha256Digest::of_bytes(&hash_buf);

    Ok(GeneratedFixture {
        schema_version: SCHEMA_VERSION_V1,
        workload_id: spec.id.clone(),
        op: spec.op,
        shape: spec.shape.clone(),
        seed,
        tolerance,
        primary_input,
        secondary_input,
        tertiary_input,
        expected_output,
        canonical_sha256,
    })
}
