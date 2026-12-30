//! Independent pure-Rust CPU reference mathematics using `f64` accumulation.
//!
//! Every operator accumulates intermediate products and reductions in `f64` before casting
//! outputs back to `f32`, providing a stable ground-truth reference for GPU verification.

use crate::NonFinitePolicy;
use kernelx_core::{KernelxError, Result};

fn check_non_empty(name: &str, len: usize) -> Result<()> {
    if len == 0 {
        return Err(KernelxError::InvalidShape {
            reason: format!("{name} must be non-empty"),
        });
    }
    Ok(())
}

fn check_slice_finite(name: &str, values: &[f32], policy: NonFinitePolicy) -> Result<()> {
    if policy == NonFinitePolicy::Reject {
        if let Some((idx, &val)) = values.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(KernelxError::InvalidWorkload {
                reason: format!("{name}[{idx}] = {val} is non-finite under Reject policy"),
            });
        }
    }
    Ok(())
}

#[inline]
fn silu_f64(z: f64) -> f64 {
    // Numerically stable sigmoid: avoid exp(+large) overflow when z < 0.
    if z >= 0.0 {
        z / (1.0 + (-z).exp())
    } else {
        let ez = z.exp();
        z * (ez / (1.0 + ez))
    }
}

/// Reference vector addition: `c[i] = a[i] + b[i]` accumulated in `f64`, cast to `f32`.
pub fn ref_vector_add_f32(a: &[f32], b: &[f32], non_finite: NonFinitePolicy) -> Result<Vec<f32>> {
    check_non_empty("vector_add input a", a.len())?;
    if a.len() != b.len() {
        return Err(KernelxError::InvalidShape {
            reason: format!("vector_add length mismatch: a={} vs b={}", a.len(), b.len()),
        });
    }
    check_slice_finite("a", a, non_finite)?;
    check_slice_finite("b", b, non_finite)?;

    let mut out = Vec::with_capacity(a.len());
    for (&x, &y) in a.iter().zip(b.iter()) {
        #[allow(clippy::cast_possible_truncation)]
        out.push((f64::from(x) + f64::from(y)) as f32);
    }
    Ok(out)
}

/// Reference fused elementwise chain: `y[i] = silu(a[i] * b[i] + c[i])`.
pub fn ref_fused_elementwise_f32(
    a: &[f32],
    b: &[f32],
    c: &[f32],
    non_finite: NonFinitePolicy,
) -> Result<Vec<f32>> {
    check_non_empty("fused_elementwise input a", a.len())?;
    if a.len() != b.len() || a.len() != c.len() {
        return Err(KernelxError::InvalidShape {
            reason: format!(
                "fused_elementwise length mismatch: a={}, b={}, c={}",
                a.len(),
                b.len(),
                c.len()
            ),
        });
    }
    check_slice_finite("a", a, non_finite)?;
    check_slice_finite("b", b, non_finite)?;
    check_slice_finite("c", c, non_finite)?;

    let mut out = Vec::with_capacity(a.len());
    for ((&x, &y), &z) in a.iter().zip(b.iter()).zip(c.iter()) {
        let linear = f64::from(x).mul_add(f64::from(y), f64::from(z));
        #[allow(clippy::cast_possible_truncation)]
        out.push(silu_f64(linear) as f32);
    }
    Ok(out)
}

/// Numerically stable row-wise softmax over contiguous `[rows, cols]` input using `f64` reduction.
pub fn ref_softmax_rowwise_f32(
    input: &[f32],
    rows: usize,
    cols: usize,
    non_finite: NonFinitePolicy,
) -> Result<Vec<f32>> {
    if rows == 0 || cols == 0 {
        return Err(KernelxError::InvalidShape {
            reason: format!("softmax rows ({rows}) and cols ({cols}) must both be > 0"),
        });
    }
    let expected_len = rows
        .checked_mul(cols)
        .ok_or(KernelxError::ArithmeticOverflow {
            operation: "softmax_total_elements",
        })?;
    if input.len() != expected_len {
        return Err(KernelxError::InvalidShape {
            reason: format!(
                "softmax input length {} does not match rows*cols ({rows}*{cols}={expected_len})",
                input.len()
            ),
        });
    }
    check_slice_finite("input", input, non_finite)?;

    let mut out = Vec::with_capacity(expected_len);
    for row in input.chunks_exact(cols) {
        let row_max = row
            .iter()
            .fold(f64::NEG_INFINITY, |acc, &v| acc.max(f64::from(v)));
        let mut exps = Vec::with_capacity(cols);
        let mut sum_exp = 0.0_f64;
        for &v in row {
            let e = (f64::from(v) - row_max).exp();
            exps.push(e);
            sum_exp += e;
        }
        for e in exps {
            #[allow(clippy::cast_possible_truncation)]
            out.push((e / sum_exp) as f32);
        }
    }
    Ok(out)
}

/// Reference row-wise RMSNorm: `y[r, j] = x[r, j] * w[j] / sqrt(mean(x[r, :]^2) + epsilon)`.
pub fn ref_rmsnorm_rowwise_f32(
    input: &[f32],
    weight: &[f32],
    rows: usize,
    cols: usize,
    epsilon: f64,
    non_finite: NonFinitePolicy,
) -> Result<Vec<f32>> {
    if rows == 0 || cols == 0 {
        return Err(KernelxError::InvalidShape {
            reason: format!("rms_norm rows ({rows}) and cols ({cols}) must both be > 0"),
        });
    }
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(KernelxError::InvalidWorkload {
            reason: format!("rms_norm epsilon must be finite and > 0, got {epsilon}"),
        });
    }
    let expected_len = rows
        .checked_mul(cols)
        .ok_or(KernelxError::ArithmeticOverflow {
            operation: "rmsnorm_total_elements",
        })?;
    if input.len() != expected_len {
        return Err(KernelxError::InvalidShape {
            reason: format!(
                "rms_norm input length {} does not match rows*cols ({expected_len})",
                input.len()
            ),
        });
    }
    if weight.len() != cols {
        return Err(KernelxError::InvalidShape {
            reason: format!(
                "rms_norm weight length {} does not match cols ({cols})",
                weight.len()
            ),
        });
    }
    check_slice_finite("input", input, non_finite)?;
    check_slice_finite("weight", weight, non_finite)?;

    let mut out = Vec::with_capacity(expected_len);
    #[allow(clippy::cast_precision_loss)]
    let cols_f64 = cols as f64;
    for row in input.chunks_exact(cols) {
        let sum_sq: f64 = row
            .iter()
            .map(|&x| {
                let xf = f64::from(x);
                xf * xf
            })
            .sum();
        let inv_rms = 1.0_f64 / (sum_sq / cols_f64 + epsilon).sqrt();
        for (&x, &w) in row.iter().zip(weight.iter()) {
            #[allow(clippy::cast_possible_truncation)]
            out.push((f64::from(x) * f64::from(w) * inv_rms) as f32);
        }
    }
    Ok(out)
}

/// Reference SwiGLU: `y[i] = silu(gate[i]) * up[i]` where `silu(z) = z / (1 + exp(-z))`.
pub fn ref_swiglu_f32(gate: &[f32], up: &[f32], non_finite: NonFinitePolicy) -> Result<Vec<f32>> {
    check_non_empty("swiglu gate", gate.len())?;
    if gate.len() != up.len() {
        return Err(KernelxError::InvalidShape {
            reason: format!(
                "swiglu length mismatch: gate={} vs up={}",
                gate.len(),
                up.len()
            ),
        });
    }
    check_slice_finite("gate", gate, non_finite)?;
    check_slice_finite("up", up, non_finite)?;

    let mut out = Vec::with_capacity(gate.len());
    for (&g, &u) in gate.iter().zip(up.iter()) {
        #[allow(clippy::cast_possible_truncation)]
        out.push((silu_f64(f64::from(g)) * f64::from(u)) as f32);
    }
    Ok(out)
}

/// Reference fused residual addition + row-wise `RMSNorm` (`f64` accumulation):
/// returns `(sum_out, norm_out)` where `sum_out = x + residual` and
/// `norm_out = rmsnorm(sum_out, weight, epsilon)`.
pub fn ref_fused_residual_rmsnorm_f32(
    x: &[f32],
    residual: &[f32],
    weight: &[f32],
    rows: usize,
    cols: usize,
    epsilon: f64,
    non_finite: NonFinitePolicy,
) -> Result<(Vec<f32>, Vec<f32>)> {
    if x.len() != residual.len() {
        return Err(KernelxError::InvalidShape {
            reason: format!(
                "fused residual+rmsnorm length mismatch: x={} vs residual={}",
                x.len(),
                residual.len()
            ),
        });
    }
    let sum_out = ref_vector_add_f32(x, residual, non_finite)?;
    let norm_out = ref_rmsnorm_rowwise_f32(&sum_out, weight, rows, cols, epsilon, non_finite)?;
    Ok((sum_out, norm_out))
}

/// Reference group-quantized symmetric INT8 dequantization (`f64` intermediate multiply).
pub fn ref_dequant_group_int8_f32(q: &[i8], scales: &[f32], group_size: usize) -> Result<Vec<f32>> {
    if q.is_empty() || group_size == 0 {
        return Err(KernelxError::InvalidShape {
            reason: "dequant INT8 requires non-empty input and group_size > 0".to_string(),
        });
    }
    let expected_groups = q.len().div_ceil(group_size);
    if scales.len() != expected_groups {
        return Err(KernelxError::InvalidShape {
            reason: format!(
                "scales length {} != expected groups {expected_groups}",
                scales.len()
            ),
        });
    }
    check_slice_finite("scales", scales, NonFinitePolicy::Reject)?;
    let mut out = Vec::with_capacity(q.len());
    for (i, &qv) in q.iter().enumerate() {
        #[allow(clippy::cast_possible_truncation)]
        out.push((f64::from(qv) * f64::from(scales[i / group_size])) as f32);
    }
    Ok(out)
}

/// Reference packed 4-bit offset-encoded (`[-8, 7]`) group dequantization.
pub fn ref_dequant_packed_int4_f32(
    packed: &[u8],
    scales: &[f32],
    n: usize,
    group_size: usize,
) -> Result<Vec<f32>> {
    if n == 0 || group_size == 0 {
        return Err(KernelxError::InvalidShape {
            reason: "dequant INT4 requires n > 0 and group_size > 0".to_string(),
        });
    }
    let expected_bytes = n.div_ceil(2);
    if packed.len() != expected_bytes {
        return Err(KernelxError::InvalidShape {
            reason: format!(
                "packed len {} != ceil({n}/2)={expected_bytes}",
                packed.len()
            ),
        });
    }
    let expected_groups = n.div_ceil(group_size);
    if scales.len() != expected_groups {
        return Err(KernelxError::InvalidShape {
            reason: format!(
                "scales length {} != expected groups {expected_groups}",
                scales.len()
            ),
        });
    }
    check_slice_finite("scales", scales, NonFinitePolicy::Reject)?;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let byte = packed[i / 2];
        let nibble = if i % 2 == 0 { byte & 0x0F } else { byte >> 4 };
        let q = i32::from(nibble) - 8;
        #[allow(clippy::cast_possible_truncation)]
        out.push((f64::from(q) * f64::from(scales[i / group_size])) as f32);
    }
    Ok(out)
}

/// Exact `f64`-accumulated scaled dot-product attention reference (`[seq_len, head_dim]`).
///
/// Supports optional causal masking (`j <= i`) and guarantees finite `0.0` on empty/all-masked rows.
pub fn ref_scaled_dot_product_attention_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    head_dim: usize,
    causal: bool,
) -> Result<Vec<f32>> {
    if seq_len == 0 || head_dim == 0 {
        return Err(KernelxError::InvalidShape {
            reason: "attention requires seq_len > 0 and head_dim > 0".to_string(),
        });
    }
    let expected = seq_len
        .checked_mul(head_dim)
        .ok_or(KernelxError::ArithmeticOverflow {
            operation: "attention_len",
        })?;
    if q.len() != expected || k.len() != expected || v.len() != expected {
        return Err(KernelxError::InvalidShape {
            reason: format!(
                "attention Q/K/V lengths ({}, {}, {}) must equal {seq_len}*{head_dim}",
                q.len(),
                k.len(),
                v.len()
            ),
        });
    }
    check_slice_finite("q", q, NonFinitePolicy::Reject)?;
    check_slice_finite("k", k, NonFinitePolicy::Reject)?;
    check_slice_finite("v", v, NonFinitePolicy::Reject)?;

    #[allow(clippy::cast_precision_loss)]
    let scale = 1.0_f64 / (head_dim as f64).sqrt();
    let mut out = vec![0.0_f32; expected];

    for i in 0..seq_len {
        let max_k = if causal { i + 1 } else { seq_len };
        let q_row = &q[i * head_dim..(i + 1) * head_dim];
        let mut scores = Vec::with_capacity(max_k);
        let mut row_max = f64::NEG_INFINITY;
        for j in 0..max_k {
            let k_row = &k[j * head_dim..(j + 1) * head_dim];
            let dot: f64 = q_row
                .iter()
                .zip(k_row.iter())
                .map(|(&qv, &kv)| f64::from(qv) * f64::from(kv))
                .sum();
            let s = dot * scale;
            if s > row_max {
                row_max = s;
            }
            scores.push(s);
        }
        let mut exps = Vec::with_capacity(max_k);
        let mut sum_exp = 0.0_f64;
        for s in scores {
            let e = (s - row_max).exp();
            sum_exp += e;
            exps.push(e);
        }
        let out_row = &mut out[i * head_dim..(i + 1) * head_dim];
        for (d, slot) in out_row.iter_mut().enumerate() {
            let mut acc = 0.0_f64;
            for (j, &e) in exps.iter().enumerate() {
                acc += (e / sum_exp) * f64::from(v[j * head_dim + d]);
            }
            #[allow(clippy::cast_possible_truncation)]
            {
                *slot = acc as f32;
            }
        }
    }
    Ok(out)
}

/// Educational comparison: naive sequential `f32` sum vs accurate `f64` sum.
#[must_use]
pub fn sum_f32_vs_f64(values: &[f32]) -> (f32, f64) {
    let naive_f32 = values.iter().fold(0.0_f32, |acc, &v| acc + v);
    let accurate_f64 = values.iter().fold(0.0_f64, |acc, &v| acc + f64::from(v));
    (naive_f32, accurate_f64)
}
