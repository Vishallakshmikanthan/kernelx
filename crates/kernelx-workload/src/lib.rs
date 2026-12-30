//! Versioned workload contracts, validated tensor metadata, and strict JSON/YAML parsers.
//!
//! By ADR-0002, `kernelx-workload` depends only on `kernelx-core` and pure serialization
//! crates—never on CUDA, SQL, or subprocess execution.

use kernelx_core::schema::verify_schema_version;
use kernelx_core::{DType, KernelxError, ResourceLimits, Result, Shape};
use serde::{Deserialize, Serialize};

pub mod kernelbench;
pub mod reference;
pub mod registry;

/// Memory layout contract for a workload tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryLayout {
    ContiguousRowMajor,
    Strided,
}

/// Supported mathematical operators in the KERNELX workload registry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OperatorKind {
    VectorAdd,
    FusedElementwise,
    Softmax,
    RmsNorm,
    SwiGlu,
}

impl OperatorKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::VectorAdd => "vector_add",
            Self::FusedElementwise => "fused_elementwise",
            Self::Softmax => "softmax",
            Self::RmsNorm => "rms_norm",
            Self::SwiGlu => "swiglu",
        }
    }
}

/// Explicit contract for `NaN` and `±Inf` values inside workload inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NonFinitePolicy {
    Reject,
    PropagateIeee754,
}

/// Declared valid input domain for randomized generation and input validation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InputDomain {
    pub min_value: f64,
    pub max_value: f64,
    pub non_finite: NonFinitePolicy,
    pub require_non_empty: bool,
}

impl InputDomain {
    /// Verifies that `min_value` and `max_value` are finite and `min_value <= max_value`.
    pub fn validate(&self) -> Result<()> {
        if !self.min_value.is_finite() || !self.max_value.is_finite() {
            return Err(KernelxError::InvalidWorkload {
                reason: "domain min_value and max_value must be finite".to_string(),
            });
        }
        if self.min_value > self.max_value {
            return Err(KernelxError::InvalidWorkload {
                reason: format!(
                    "domain min_value ({}) exceeds max_value ({})",
                    self.min_value, self.max_value
                ),
            });
        }
        Ok(())
    }

    /// Checks whether a scalar `value` obeys this domain and its [`NonFinitePolicy`].
    pub fn check_value(&self, value: f64) -> Result<()> {
        if !value.is_finite() {
            return match self.non_finite {
                NonFinitePolicy::Reject => Err(KernelxError::InvalidWorkload {
                    reason: format!("non-finite input value {value} rejected by domain policy"),
                }),
                NonFinitePolicy::PropagateIeee754 => Ok(()),
            };
        }
        if value < self.min_value || value > self.max_value {
            return Err(KernelxError::InvalidWorkload {
                reason: format!(
                    "input value {value} outside declared domain [{}, {}]",
                    self.min_value, self.max_value
                ),
            });
        }
        Ok(())
    }
}

/// Validated tensor metadata: shape, scalar dtype, element strides, and layout.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorMeta {
    name: String,
    shape: Shape,
    dtype: DType,
    strides: Vec<u64>,
    layout: MemoryLayout,
}

impl TensorMeta {
    /// Builds contiguous row-major tensor metadata with checked canonical strides.
    pub fn contiguous(name: impl Into<String>, shape: Shape, dtype: DType) -> Result<Self> {
        let name = validate_non_empty_name("tensor name", name.into())?;
        // Ensure logical element count and byte size do not overflow.
        let _ = shape.byte_size(dtype)?;

        let dims = shape.dims();
        let mut strides = vec![1_u64; dims.len()];
        for axis in (0..dims.len().saturating_sub(1)).rev() {
            strides[axis] = strides[axis + 1].checked_mul(dims[axis + 1]).ok_or(
                KernelxError::ArithmeticOverflow {
                    operation: "contiguous_row_major_stride",
                },
            )?;
        }

        let meta = Self {
            name,
            shape,
            dtype,
            strides,
            layout: MemoryLayout::ContiguousRowMajor,
        };
        let _ = meta.span_bytes()?;
        Ok(meta)
    }

    /// Builds strided tensor metadata, rejecting rank mismatch, zero strides, overlapping
    /// non-injective strides, and overflowing storage spans.
    pub fn strided(
        name: impl Into<String>,
        shape: Shape,
        dtype: DType,
        strides: Vec<u64>,
    ) -> Result<Self> {
        let name = validate_non_empty_name("tensor name", name.into())?;
        let dims = shape.dims();
        if strides.len() != dims.len() {
            return Err(KernelxError::InvalidStride {
                reason: format!(
                    "stride rank ({}) does not match shape rank ({})",
                    strides.len(),
                    dims.len()
                ),
            });
        }

        if let Some((axis, _)) = strides.iter().enumerate().find(|(_, &s)| s == 0) {
            return Err(KernelxError::InvalidStride {
                reason: format!("stride at axis {axis} is zero; aliasing strides are disallowed"),
            });
        }

        // Verify no memory overlap along any axis by checking axes sorted by ascending stride.
        // For injective (non-overlapping) indexing, each axis stride must exceed the maximum
        // linear offset reachable by all smaller-stride axes combined.
        let mut order: Vec<usize> = (0..dims.len()).collect();
        order.sort_by_key(|&axis| strides[axis]);
        let mut max_lower_offset = 0_u64;
        for axis in order {
            let stride = strides[axis];
            let extent = dims[axis];
            if extent > 1 && stride <= max_lower_offset {
                return Err(KernelxError::InvalidStride {
                    reason: format!(
                        "axis {axis} stride ({stride}) overlaps lower axes (max lower offset {max_lower_offset})"
                    ),
                });
            }
            let axis_span =
                (extent - 1)
                    .checked_mul(stride)
                    .ok_or(KernelxError::ArithmeticOverflow {
                        operation: "stride_overlap_span",
                    })?;
            max_lower_offset = max_lower_offset.checked_add(axis_span).ok_or(
                KernelxError::ArithmeticOverflow {
                    operation: "stride_cumulative_offset",
                },
            )?;
        }

        let meta = Self {
            name,
            shape,
            dtype,
            strides,
            layout: MemoryLayout::Strided,
        };
        let _ = meta.span_bytes()?;
        Ok(meta)
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    #[must_use]
    pub const fn dtype(&self) -> DType {
        self.dtype
    }

    #[must_use]
    pub fn strides(&self) -> &[u64] {
        &self.strides
    }

    #[must_use]
    pub const fn layout(&self) -> MemoryLayout {
        self.layout
    }

    /// Logical number of elements in the tensor.
    pub fn element_count(&self) -> Result<u64> {
        self.shape.element_count()
    }

    /// Logical dense byte size (`element_count * dtype.byte_width()`).
    pub fn byte_size(&self) -> Result<u64> {
        self.shape.byte_size(self.dtype)
    }

    /// Minimum linear element capacity required to hold all addressed elements
    /// (`1 + sum((dim[i] - 1) * stride[i])`).
    pub fn span_elements(&self) -> Result<u64> {
        let mut max_offset = 0_u64;
        for (&dim, &stride) in self.shape.dims().iter().zip(self.strides.iter()) {
            let term = (dim - 1)
                .checked_mul(stride)
                .ok_or(KernelxError::ArithmeticOverflow {
                    operation: "tensor_span_term",
                })?;
            max_offset = max_offset
                .checked_add(term)
                .ok_or(KernelxError::ArithmeticOverflow {
                    operation: "tensor_span_sum",
                })?;
        }
        max_offset
            .checked_add(1)
            .ok_or(KernelxError::ArithmeticOverflow {
                operation: "tensor_span_elements",
            })
    }

    /// Minimum backing storage size in bytes required to hold this tensor safely.
    pub fn span_bytes(&self) -> Result<u64> {
        let elems = self.span_elements()?;
        elems
            .checked_mul(self.dtype.byte_width())
            .ok_or(KernelxError::ArithmeticOverflow {
                operation: "tensor_span_bytes",
            })
    }

    /// Computes the checked linear element offset for multidimensional `indices`.
    pub fn offset_of(&self, indices: &[u64]) -> Result<u64> {
        let dims = self.shape.dims();
        if indices.len() != dims.len() {
            return Err(KernelxError::InvalidShape {
                reason: format!(
                    "index rank ({}) does not match tensor rank ({})",
                    indices.len(),
                    dims.len()
                ),
            });
        }
        let mut offset = 0_u64;
        for (axis, ((&idx, &dim), &stride)) in indices
            .iter()
            .zip(dims.iter())
            .zip(self.strides.iter())
            .enumerate()
        {
            if idx >= dim {
                return Err(KernelxError::InvalidShape {
                    reason: format!("index {idx} out of bounds for axis {axis} of length {dim}"),
                });
            }
            let term = idx
                .checked_mul(stride)
                .ok_or(KernelxError::ArithmeticOverflow {
                    operation: "tensor_offset_mul",
                })?;
            offset = offset
                .checked_add(term)
                .ok_or(KernelxError::ArithmeticOverflow {
                    operation: "tensor_offset_add",
                })?;
        }
        Ok(offset)
    }
}

/// Declarative workload specification parsed from YAML or JSON (no executable code).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkloadSpec {
    pub schema_version: u32,
    pub id: String,
    pub op: OperatorKind,
    pub semantic_version: String,
    pub shape: Vec<u64>,
    pub dtype: DType,
    pub accumulation: DType,
    pub layout: MemoryLayout,
    pub strides: Option<Vec<u64>>,
    pub epsilon: Option<f64>,
    pub domain: InputDomain,
    pub reference_id: String,
    pub test_suite_id: String,
}

/// Fully validated workload ready for CPU reference execution or GPU planning.
#[derive(Debug, Clone, PartialEq)]
pub struct ValidatedWorkload {
    pub spec: WorkloadSpec,
    pub primary_tensor: TensorMeta,
    pub required_allocation_bytes: u64,
}

impl WorkloadSpec {
    /// Validates every mathematical, layout, precision, and resource-limit invariant fail-closed.
    pub fn validate(&self, limits: &ResourceLimits) -> Result<ValidatedWorkload> {
        verify_schema_version("workload_spec", self.schema_version)?;
        let _ = validate_non_empty_name("workload id", self.id.clone())?;
        let _ = validate_non_empty_name("reference_id", self.reference_id.clone())?;
        let _ = validate_non_empty_name("test_suite_id", self.test_suite_id.clone())?;
        validate_semver(&self.semantic_version)?;
        self.domain.validate()?;

        let shape = Shape::new(self.shape.clone())?;
        validate_operator_rules(self, &shape)?;

        let primary_tensor = match (self.layout, &self.strides) {
            (MemoryLayout::ContiguousRowMajor, None) => {
                TensorMeta::contiguous("input", shape, self.dtype)?
            }
            (MemoryLayout::ContiguousRowMajor, Some(explicit)) => {
                let contig = TensorMeta::contiguous("input", shape, self.dtype)?;
                if contig.strides() != explicit.as_slice() {
                    return Err(KernelxError::InvalidStride {
                        reason: format!(
                            "layout is contiguous_row_major, but explicit strides {explicit:?} != canonical {:?}",
                            contig.strides()
                        ),
                    });
                }
                contig
            }
            (MemoryLayout::Strided, Some(strides)) => {
                TensorMeta::strided("input", shape, self.dtype, strides.clone())?
            }
            (MemoryLayout::Strided, None) => {
                return Err(KernelxError::InvalidStride {
                    reason: "strided layout requires explicit strides".to_string(),
                });
            }
        };

        let required_allocation_bytes = primary_tensor.span_bytes()?;
        if required_allocation_bytes > limits.max_device_memory_bytes {
            return Err(KernelxError::LimitExceeded {
                resource: "device_memory_bytes",
                requested: required_allocation_bytes,
                limit: limits.max_device_memory_bytes,
            });
        }

        Ok(ValidatedWorkload {
            spec: self.clone(),
            primary_tensor,
            required_allocation_bytes,
        })
    }
}

fn validate_non_empty_name(field: &str, value: String) -> Result<String> {
    if value.trim().is_empty() {
        return Err(KernelxError::InvalidWorkload {
            reason: format!("{field} must not be empty"),
        });
    }
    Ok(value)
}

fn validate_semver(version: &str) -> Result<()> {
    let parts: Vec<&str> = version.split('.').collect();
    if parts.len() != 3
        || !parts
            .iter()
            .all(|p| !p.is_empty() && p.parse::<u32>().is_ok())
    {
        return Err(KernelxError::InvalidWorkload {
            reason: format!("semantic_version '{version}' must follow MAJOR.MINOR.PATCH"),
        });
    }
    Ok(())
}

fn is_floating_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::Fp16 | DType::Bf16 | DType::Fp32 | DType::Fp64)
}

fn validate_operator_rules(spec: &WorkloadSpec, shape: &Shape) -> Result<()> {
    // All Phase P01 operators are floating-point workloads.
    if !is_floating_dtype(spec.dtype) {
        return Err(KernelxError::UnsupportedDType {
            op: spec.op.as_str().to_string(),
            dtype: spec.dtype.to_string(),
            reason: "floating-point dtype (fp16, bf16, fp32, fp64) required".to_string(),
        });
    }

    // Accumulation must be at least fp32 (fp32 or fp64) and >= input dtype width.
    if !matches!(spec.accumulation, DType::Fp32 | DType::Fp64)
        || spec.accumulation.byte_width() < spec.dtype.byte_width()
    {
        return Err(KernelxError::UnsupportedDType {
            op: spec.op.as_str().to_string(),
            dtype: spec.accumulation.to_string(),
            reason: format!(
                "accumulation must be fp32 or fp64 and at least as wide as input dtype {}",
                spec.dtype
            ),
        });
    }

    match spec.op {
        OperatorKind::Softmax | OperatorKind::RmsNorm | OperatorKind::SwiGlu => {
            if shape.dims().len() != 2 {
                return Err(KernelxError::InvalidShape {
                    reason: format!(
                        "{} requires 2D shape [rows, cols], got rank {}",
                        spec.op.as_str(),
                        shape.dims().len()
                    ),
                });
            }
        }
        OperatorKind::VectorAdd | OperatorKind::FusedElementwise => {}
    }

    if spec.op == OperatorKind::RmsNorm {
        match spec.epsilon {
            Some(eps) if eps.is_finite() && eps > 0.0 => {}
            Some(eps) => {
                return Err(KernelxError::InvalidWorkload {
                    reason: format!("rms_norm epsilon must be finite and > 0, got {eps}"),
                });
            }
            None => {
                return Err(KernelxError::InvalidWorkload {
                    reason: "rms_norm workload requires an explicit positive epsilon".to_string(),
                });
            }
        }
    } else if let Some(eps) = spec.epsilon {
        if !eps.is_finite() || eps < 0.0 {
            return Err(KernelxError::InvalidWorkload {
                reason: format!("epsilon must be finite and non-negative, got {eps}"),
            });
        }
    }

    Ok(())
}

/// Parses a [`WorkloadSpec`] from strict JSON (unknown fields rejected).
pub fn parse_workload_json(text: &str) -> Result<WorkloadSpec> {
    serde_json::from_str(text).map_err(|source| KernelxError::Json {
        context: "workload_spec_json".to_string(),
        source,
    })
}

/// Parses a [`WorkloadSpec`] from strict bounded YAML (no executable tags, tabs, or unknown fields).
///
/// Supports comments (`#`), flat and nested 2-space-indented mappings, inline lists `[a, b]`,
/// booleans, numbers, `null`, and quoted/unquoted strings, then validates through `WorkloadSpec`'s
/// `#[serde(deny_unknown_fields)]` deserializer.
pub fn parse_workload_yaml(text: &str) -> Result<WorkloadSpec> {
    let json_value = parse_strict_yaml_subset(text)?;
    serde_json::from_value(json_value).map_err(|source| KernelxError::Json {
        context: "workload_spec_yaml".to_string(),
        source,
    })
}

fn strip_yaml_comment(line: &str) -> &str {
    let mut in_single = false;
    let mut in_double = false;
    for (idx, ch) in line.char_indices() {
        match ch {
            '\'' if !in_double => in_single = !in_single,
            '"' if !in_single => in_double = !in_double,
            '#' if !in_single && !in_double => return &line[..idx],
            _ => {}
        }
    }
    line
}

fn parse_yaml_scalar(raw: &str) -> Result<serde_json::Value> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "null" || trimmed == "~" {
        return Ok(serde_json::Value::Null);
    }
    if (trimmed.starts_with('"') && trimmed.ends_with('"') && trimmed.len() >= 2)
        || (trimmed.starts_with('\'') && trimmed.ends_with('\'') && trimmed.len() >= 2)
    {
        return Ok(serde_json::Value::String(
            trimmed[1..trimmed.len() - 1].to_string(),
        ));
    }
    if trimmed.starts_with('[') {
        if !trimmed.ends_with(']') {
            return Err(KernelxError::InvalidWorkload {
                reason: format!("unterminated inline YAML list: {trimmed}"),
            });
        }
        let inner = trimmed[1..trimmed.len() - 1].trim();
        if inner.is_empty() {
            return Ok(serde_json::Value::Array(Vec::new()));
        }
        let mut items = Vec::new();
        for part in inner.split(',') {
            items.push(parse_yaml_scalar(part)?);
        }
        return Ok(serde_json::Value::Array(items));
    }
    if trimmed == "true" {
        return Ok(serde_json::Value::Bool(true));
    }
    if trimmed == "false" {
        return Ok(serde_json::Value::Bool(false));
    }
    if let Ok(u) = trimmed.parse::<u64>() {
        return Ok(serde_json::Value::Number(u.into()));
    }
    if let Ok(i) = trimmed.parse::<i64>() {
        return Ok(serde_json::Value::Number(i.into()));
    }
    if let Ok(f) = trimmed.parse::<f64>() {
        let Some(num) = serde_json::Number::from_f64(f) else {
            return Err(KernelxError::InvalidWorkload {
                reason: format!("non-finite numeric literal in YAML: {trimmed}"),
            });
        };
        return Ok(serde_json::Value::Number(num));
    }
    Ok(serde_json::Value::String(trimmed.to_string()))
}

fn parse_strict_yaml_subset(text: &str) -> Result<serde_json::Value> {
    let mut root = serde_json::Map::new();
    let mut current_nested: Option<(String, usize, serde_json::Map<String, serde_json::Value>)> =
        None;

    for (line_no, raw_line) in text.lines().enumerate() {
        let line_num = line_no + 1;
        if raw_line.contains('\t') {
            return Err(KernelxError::InvalidWorkload {
                reason: format!("YAML line {line_num}: tab indentation is not allowed"),
            });
        }
        let no_comment = strip_yaml_comment(raw_line).trim_end();
        if no_comment.trim().is_empty() {
            continue;
        }

        let indent = no_comment.bytes().take_while(|&b| b == b' ').count();
        let content = &no_comment[indent..];
        let Some((raw_key, raw_val)) = content.split_once(':') else {
            return Err(KernelxError::InvalidWorkload {
                reason: format!("YAML line {line_num}: expected 'key: value' mapping entry"),
            });
        };
        let key = raw_key.trim();
        if key.is_empty() {
            return Err(KernelxError::InvalidWorkload {
                reason: format!("YAML line {line_num}: empty YAML key"),
            });
        }
        let val_str = raw_val.trim();

        if indent == 0 {
            if let Some((parent_key, _, nested_map)) = current_nested.take() {
                if root.contains_key(&parent_key) {
                    return Err(KernelxError::InvalidWorkload {
                        reason: format!("duplicate top-level YAML key '{parent_key}'"),
                    });
                }
                root.insert(parent_key, serde_json::Value::Object(nested_map));
            }
            if val_str.is_empty() {
                current_nested = Some((key.to_string(), 0, serde_json::Map::new()));
            } else {
                if root.contains_key(key) {
                    return Err(KernelxError::InvalidWorkload {
                        reason: format!("duplicate YAML key '{key}' at line {line_num}"),
                    });
                }
                root.insert(key.to_string(), parse_yaml_scalar(val_str)?);
            }
        } else {
            let Some((ref parent_key, ref mut expected_indent, ref mut nested_map)) =
                current_nested
            else {
                return Err(KernelxError::InvalidWorkload {
                    reason: format!(
                        "YAML line {line_num}: unexpected indentation without parent mapping"
                    ),
                });
            };
            if *expected_indent == 0 {
                *expected_indent = indent;
            } else if indent != *expected_indent {
                return Err(KernelxError::InvalidWorkload {
                    reason: format!(
                        "YAML line {line_num}: inconsistent indentation under '{parent_key}'"
                    ),
                });
            }
            if val_str.is_empty() {
                return Err(KernelxError::InvalidWorkload {
                    reason: format!(
                        "YAML line {line_num}: nested depth > 2 not supported in workload schema"
                    ),
                });
            }
            if nested_map.contains_key(key) {
                return Err(KernelxError::InvalidWorkload {
                    reason: format!("duplicate nested YAML key '{key}' at line {line_num}"),
                });
            }
            nested_map.insert(key.to_string(), parse_yaml_scalar(val_str)?);
        }
    }

    if let Some((parent_key, _, nested_map)) = current_nested.take() {
        if root.contains_key(&parent_key) {
            return Err(KernelxError::InvalidWorkload {
                reason: format!("duplicate top-level YAML key '{parent_key}'"),
            });
        }
        root.insert(parent_key, serde_json::Value::Object(nested_map));
    }

    Ok(serde_json::Value::Object(root))
}
