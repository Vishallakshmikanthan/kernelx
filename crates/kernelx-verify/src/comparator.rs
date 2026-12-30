//! Per-element numerical comparator, non-finite policy, sentinel guard, and op invariants (P04-T01).

use kernelx_core::Sha256Digest;
use kernelx_workload::NonFinitePolicy;
use serde::{Deserialize, Serialize};

/// Recognizable finite sentinel pre-written to output buffers before kernel execution so
/// partial/unwritten outputs fail loudly even when the expected mathematical output is `0.0`.
pub const OUTPUT_SENTINEL: f32 = -9.876_543e19_f32;

/// Denominator floor used when reporting relative error near zero (`|c - r| / max(|r|, FLOOR)`).
pub const REL_ERR_DENOM_FLOOR: f64 = 1e-12;

/// Explicit failure classification produced by the correctness arena.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerificationFailureKind {
    LengthMismatch,
    NonFiniteOutput,
    SentinelUntouched,
    ToleranceExceeded,
    InputMutated,
    SoftmaxInvariantViolation,
}

/// Complete numerical and invariant verification summary for one test case.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComparisonReport {
    pub passed: bool,
    pub failure_kind: Option<VerificationFailureKind>,
    pub failure_detail: Option<String>,
    pub elements_checked: usize,
    pub max_abs_error: f64,
    pub max_rel_error: f64,
    pub first_failure_index: Option<usize>,
    pub non_finite_count: usize,
    pub sentinel_untouched_count: usize,
    pub atol: f64,
    pub rtol: f64,
}

/// Hashes an `f32` slice's exact IEEE-754 little-endian bit patterns for input immutability checks.
#[must_use]
pub fn hash_f32_slice(values: &[f32]) -> Sha256Digest {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &v in values {
        bytes.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    Sha256Digest::of_bytes(&bytes)
}

/// Checks whether candidate output `cand` matches reference `ref_out` element-by-element.
///
/// Rejects length mismatches, non-finite outputs (under `Reject`), untouched `OUTPUT_SENTINEL`
/// slots, and any element violating `|c - r| <= atol + rtol * |r|`.
#[must_use]
pub fn compare_elementwise(
    cand: &[f32],
    ref_out: &[f32],
    atol: f64,
    rtol: f64,
    non_finite: NonFinitePolicy,
) -> ComparisonReport {
    if cand.len() != ref_out.len() {
        return ComparisonReport {
            passed: false,
            failure_kind: Some(VerificationFailureKind::LengthMismatch),
            failure_detail: Some(format!(
                "candidate length {} != reference length {}",
                cand.len(),
                ref_out.len()
            )),
            elements_checked: 0,
            max_abs_error: f64::INFINITY,
            max_rel_error: f64::INFINITY,
            first_failure_index: None,
            non_finite_count: 0,
            sentinel_untouched_count: 0,
            atol,
            rtol,
        };
    }

    let mut max_abs_error = 0.0_f64;
    let mut max_rel_error = 0.0_f64;
    let mut first_failure_index = None;
    let mut failure_kind = None;
    let mut failure_detail = None;
    let mut non_finite_count = 0_usize;
    let mut sentinel_untouched_count = 0_usize;

    for (idx, (&c, &r)) in cand.iter().zip(ref_out.iter()).enumerate() {
        if c.to_bits() == OUTPUT_SENTINEL.to_bits() && r.to_bits() != OUTPUT_SENTINEL.to_bits() {
            sentinel_untouched_count += 1;
            if first_failure_index.is_none() {
                first_failure_index = Some(idx);
                failure_kind = Some(VerificationFailureKind::SentinelUntouched);
                failure_detail = Some(format!(
                    "output[{idx}] still holds OUTPUT_SENTINEL (partial write / missing thread coverage)"
                ));
            }
            continue;
        }

        if !c.is_finite() || !r.is_finite() {
            if non_finite == NonFinitePolicy::Reject
                || (c.is_nan() != r.is_nan())
                || (c.is_infinite()
                    && (!r.is_infinite() || c.is_sign_positive() != r.is_sign_positive()))
            {
                non_finite_count += 1;
                if first_failure_index.is_none() {
                    first_failure_index = Some(idx);
                    failure_kind = Some(VerificationFailureKind::NonFiniteOutput);
                    failure_detail = Some(format!(
                        "non-finite mismatch at index {idx}: candidate={c}, reference={r}"
                    ));
                }
            }
            continue;
        }

        let cf = f64::from(c);
        let rf = f64::from(r);
        let abs_err = (cf - rf).abs();
        let rel_err = abs_err / rf.abs().max(REL_ERR_DENOM_FLOOR);
        if abs_err > max_abs_error {
            max_abs_error = abs_err;
        }
        if rel_err > max_rel_error {
            max_rel_error = rel_err;
        }

        let bound = atol + rtol * rf.abs();
        if abs_err > bound && first_failure_index.is_none() {
            first_failure_index = Some(idx);
            failure_kind = Some(VerificationFailureKind::ToleranceExceeded);
            failure_detail = Some(format!(
                "index {idx}: candidate={c}, reference={r}, abs_err={abs_err:.3e} > bound={bound:.3e}"
            ));
        }
    }

    let passed = failure_kind.is_none();
    ComparisonReport {
        passed,
        failure_kind,
        failure_detail,
        elements_checked: cand.len(),
        max_abs_error,
        max_rel_error,
        first_failure_index,
        non_finite_count,
        sentinel_untouched_count,
        atol,
        rtol,
    }
}

/// Checks softmax probability invariants: every entry finite & `>= 0.0`, every row sums to `1.0`.
#[must_use]
pub fn check_softmax_invariants(
    output: &[f32],
    rows: usize,
    cols: usize,
    row_sum_tol: f64,
) -> Option<(VerificationFailureKind, String)> {
    if rows == 0 || cols == 0 || output.len() != rows.saturating_mul(cols) {
        return Some((
            VerificationFailureKind::LengthMismatch,
            format!("softmax output length {} != {rows}*{cols}", output.len()),
        ));
    }
    for (r, row) in output.chunks_exact(cols).enumerate() {
        let mut sum = 0.0_f64;
        for (j, &v) in row.iter().enumerate() {
            if !v.is_finite() || v < 0.0 {
                return Some((
                    VerificationFailureKind::SoftmaxInvariantViolation,
                    format!("softmax[{r},{j}] = {v} violates finite non-negative invariant"),
                ));
            }
            sum += f64::from(v);
        }
        if (sum - 1.0).abs() > row_sum_tol {
            return Some((
                VerificationFailureKind::SoftmaxInvariantViolation,
                format!(
                    "softmax row {r} sums to {sum:.6}, outside |sum - 1.0| <= {row_sum_tol:.1e}"
                ),
            ));
        }
    }
    None
}

/// Verifies input buffers were not mutated during candidate execution.
#[must_use]
pub fn check_input_immutability(
    before: &Sha256Digest,
    after_slice: &[f32],
    input_name: &str,
) -> Option<(VerificationFailureKind, String)> {
    let after = hash_f32_slice(after_slice);
    if *before != after {
        return Some((
            VerificationFailureKind::InputMutated,
            format!(
                "input buffer '{input_name}' was mutated during kernel execution (before={}, after={})",
                before.as_str(),
                after.as_str()
            ),
        ));
    }
    None
}
