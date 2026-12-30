//! Independent multi-case verification arena combining sentinel guards, input immutability,
//! randomized/adversarial cases, and live GPU execution (P04-T01..T04).

use crate::adversarial::{generate_adversarial_vec, AdversarialPattern};
use crate::comparator::{
    check_input_immutability, check_softmax_invariants, compare_elementwise, hash_f32_slice,
    ComparisonReport, VerificationFailureKind, OUTPUT_SENTINEL,
};
use kernelx_core::{KernelxError, LaunchDims, Result};
use kernelx_cuda::{CudaBuffer, CudaContext, CudaEvent, CudaModule, CudaStream};
use kernelx_workload::reference::{
    ref_fused_residual_rmsnorm_f32, ref_rmsnorm_rowwise_f32, ref_softmax_rowwise_f32,
    ref_vector_add_f32,
};
use kernelx_workload::NonFinitePolicy;
use serde::{Deserialize, Serialize};
use std::rc::Rc;

/// Aggregated verdict over an entire verification suite (must be 100% pass to allow P05 timing).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArenaVerdict {
    pub passed: bool,
    pub cases_run: usize,
    pub cases_passed: usize,
    pub worst_abs_error: f64,
    pub worst_rel_error: f64,
    pub first_failure: Option<String>,
    pub case_reports: Vec<ComparisonReport>,
}

/// Evaluates a CPU or GPU closure on a vector-add suite with sentinel guards and immutability checks.
pub fn verify_vector_add_suite<F>(
    seeds: &[u64],
    atol: f64,
    rtol: f64,
    mut run_fn: F,
) -> Result<ArenaVerdict>
where
    F: FnMut(&mut [f32], &mut [f32], &mut [f32]) -> Result<()>,
{
    let cases = [
        (4_usize, AdversarialPattern::AllZeros),
        (17, AdversarialPattern::NearZeroTinyScale),
        (1023, AdversarialPattern::UniformDefault),
        (4096, AdversarialPattern::AlternatingSignLarge),
    ];

    let mut reports = Vec::new();
    let mut worst_abs = 0.0_f64;
    let mut worst_rel = 0.0_f64;
    let mut first_failure = None;
    let mut cases_passed = 0_usize;

    for (idx, &(n, pattern)) in cases.iter().enumerate() {
        let seed = seeds.get(idx).copied().unwrap_or(100 + idx as u64);
        let mut a = generate_adversarial_vec(n, pattern, seed);
        let mut b = generate_adversarial_vec(n, pattern, seed.wrapping_add(1));
        let hash_a = hash_f32_slice(&a);
        let hash_b = hash_f32_slice(&b);
        let expected = ref_vector_add_f32(&a, &b, NonFinitePolicy::Reject)?;
        let mut out = vec![OUTPUT_SENTINEL; n];

        run_fn(&mut a, &mut b, &mut out)?;

        let mut rep = compare_elementwise(&out, &expected, atol, rtol, NonFinitePolicy::Reject);
        if rep.passed {
            if let Some((kind, detail)) = check_input_immutability(&hash_a, &a, "a")
                .or_else(|| check_input_immutability(&hash_b, &b, "b"))
            {
                rep.passed = false;
                rep.failure_kind = Some(kind);
                rep.failure_detail = Some(detail);
            }
        }
        if rep.max_abs_error > worst_abs {
            worst_abs = rep.max_abs_error;
        }
        if rep.max_rel_error > worst_rel {
            worst_rel = rep.max_rel_error;
        }
        if rep.passed {
            cases_passed += 1;
        } else if first_failure.is_none() {
            first_failure = rep.failure_detail.clone();
        }
        reports.push(rep);
    }

    let cases_run = reports.len();
    Ok(ArenaVerdict {
        passed: cases_passed == cases_run,
        cases_run,
        cases_passed,
        worst_abs_error: worst_abs,
        worst_rel_error: worst_rel,
        first_failure,
        case_reports: reports,
    })
}

/// Verifies a compiled GPU `rmsnorm_rowwise_f32` module across odd, all-zero, and large shapes
/// using pre-filled `OUTPUT_SENTINEL` device buffers and input immutability checks.
pub fn verify_gpu_rmsnorm_module(
    ctx: &Rc<CudaContext>,
    module: &CudaModule,
    block_threads: u32,
    rows_per_block: u32,
    atol: f64,
    rtol: f64,
    held_out_seed: u64,
) -> Result<ArenaVerdict> {
    let cases = [
        (1_u32, 4_u32, AdversarialPattern::AllZeros),
        (32, 127, AdversarialPattern::UniformDefault),
        (16, 1024, AdversarialPattern::AlternatingSignLarge),
        (32, 4096, AdversarialPattern::NearZeroTinyScale),
    ];

    let mut reports = Vec::new();
    let mut worst_abs = 0.0_f64;
    let mut worst_rel = 0.0_f64;
    let mut first_failure = None;
    let mut cases_passed = 0_usize;

    for (ci, &(rows, cols, pattern)) in cases.iter().enumerate() {
        let n = (rows as usize) * (cols as usize);
        let seed = held_out_seed.wrapping_add((ci as u64) * 31);
        let x = generate_adversarial_vec(n, pattern, seed);
        let w =
            generate_adversarial_vec(cols as usize, AdversarialPattern::UniformDefault, seed + 7);
        let hash_x = hash_f32_slice(&x);
        let hash_w = hash_f32_slice(&w);
        let expected = ref_rmsnorm_rowwise_f32(
            &x,
            &w,
            rows as usize,
            cols as usize,
            1e-5,
            NonFinitePolicy::Reject,
        )?;

        let (got, x_after, w_after) = launch_gpu_rmsnorm_with_sentinel(
            ctx,
            module,
            &x,
            &w,
            rows,
            cols,
            block_threads,
            rows_per_block,
        )?;

        let mut rep = compare_elementwise(&got, &expected, atol, rtol, NonFinitePolicy::Reject);
        if rep.passed {
            if let Some((kind, detail)) = check_input_immutability(&hash_x, &x_after, "x")
                .or_else(|| check_input_immutability(&hash_w, &w_after, "w"))
            {
                rep.passed = false;
                rep.failure_kind = Some(kind);
                rep.failure_detail = Some(detail);
            }
        }
        if rep.max_abs_error > worst_abs {
            worst_abs = rep.max_abs_error;
        }
        if rep.max_rel_error > worst_rel {
            worst_rel = rep.max_rel_error;
        }
        if rep.passed {
            cases_passed += 1;
        } else if first_failure.is_none() {
            first_failure = rep.failure_detail.clone();
        }
        reports.push(rep);
    }

    let cases_run = reports.len();
    Ok(ArenaVerdict {
        passed: cases_passed == cases_run,
        cases_run,
        cases_passed,
        worst_abs_error: worst_abs,
        worst_rel_error: worst_rel,
        first_failure,
        case_reports: reports,
    })
}

/// Verifies a compiled GPU `softmax_rowwise_f32` module across extreme logits, odd widths, and
/// large rows with sentinel guards, row-sum probability checks, and input immutability checks.
pub fn verify_gpu_softmax_module(
    ctx: &Rc<CudaContext>,
    module: &CudaModule,
    block_threads: u32,
    rows_per_block: u32,
    atol: f64,
    rtol: f64,
    held_out_seed: u64,
) -> Result<ArenaVerdict> {
    let cases = [
        (2_u32, 4_u32, AdversarialPattern::ExtremeLogitsShift),
        (32, 127, AdversarialPattern::UniformDefault),
        (4, 8193, AdversarialPattern::AlternatingSignLarge),
    ];

    let mut reports = Vec::new();
    let mut worst_abs = 0.0_f64;
    let mut worst_rel = 0.0_f64;
    let mut first_failure = None;
    let mut cases_passed = 0_usize;

    for (ci, &(rows, cols, pattern)) in cases.iter().enumerate() {
        let n = (rows as usize) * (cols as usize);
        let seed = held_out_seed.wrapping_add((ci as u64) * 53);
        let x = generate_adversarial_vec(n, pattern, seed);
        let hash_x = hash_f32_slice(&x);
        let expected =
            ref_softmax_rowwise_f32(&x, rows as usize, cols as usize, NonFinitePolicy::Reject)?;

        let (got, x_after) = launch_gpu_softmax_with_sentinel(
            ctx,
            module,
            &x,
            rows,
            cols,
            block_threads,
            rows_per_block,
        )?;

        let mut rep = compare_elementwise(&got, &expected, atol, rtol, NonFinitePolicy::Reject);
        if rep.passed {
            if let Some((kind, detail)) = check_input_immutability(&hash_x, &x_after, "x")
                .or_else(|| check_softmax_invariants(&got, rows as usize, cols as usize, 1e-4))
            {
                rep.passed = false;
                rep.failure_kind = Some(kind);
                rep.failure_detail = Some(detail);
            }
        }
        if rep.max_abs_error > worst_abs {
            worst_abs = rep.max_abs_error;
        }
        if rep.max_rel_error > worst_rel {
            worst_rel = rep.max_rel_error;
        }
        if rep.passed {
            cases_passed += 1;
        } else if first_failure.is_none() {
            first_failure = rep.failure_detail.clone();
        }
        reports.push(rep);
    }

    let cases_run = reports.len();
    Ok(ArenaVerdict {
        passed: cases_passed == cases_run,
        cases_run,
        cases_passed,
        worst_abs_error: worst_abs,
        worst_rel_error: worst_rel,
        first_failure,
        case_reports: reports,
    })
}

/// Sentinel-pre-filled launcher for GPU `rmsnorm_rowwise_f32` returning `(output, x_after, w_after)`.
#[allow(clippy::too_many_arguments)]
fn launch_gpu_rmsnorm_with_sentinel(
    ctx: &Rc<CudaContext>,
    module: &CudaModule,
    x: &[f32],
    w: &[f32],
    rows: u32,
    cols: u32,
    block_threads: u32,
    rows_per_block: u32,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    if rows_per_block == 0 {
        return Err(KernelxError::InvalidLaunchDims {
            reason: "rows_per_block must be > 0".to_string(),
        });
    }
    let sentinel = vec![OUTPUT_SENTINEL; x.len()];
    let stream = CudaStream::new(Rc::clone(ctx))?;
    let stop_evt = CudaEvent::new(Rc::clone(ctx))?;

    let mut d_x = CudaBuffer::<f32>::alloc(Rc::clone(ctx), x.len())?;
    let mut d_w = CudaBuffer::<f32>::alloc(Rc::clone(ctx), w.len())?;
    let mut d_y = CudaBuffer::<f32>::alloc(Rc::clone(ctx), x.len())?;
    d_x.copy_from_host_on_stream(x, &stream)?;
    d_w.copy_from_host_on_stream(w, &stream)?;
    d_y.copy_from_host_on_stream(&sentinel, &stream)?;

    let dims = LaunchDims {
        grid: [rows.div_ceil(rows_per_block), 1, 1],
        block: [block_threads, 1, 1],
        shared_mem_bytes: 0,
    };
    kernelx_cuda::launch_rmsnorm_raw(module, &stream, &dims, &d_x, &d_w, &d_y, rows, cols, 1e-5)?;
    stop_evt.record(&stream)?;
    stop_evt.synchronize()?;

    let got = d_y.copy_to_host()?;
    let x_after = d_x.copy_to_host()?;
    let w_after = d_w.copy_to_host()?;
    d_x.release_after_event(&stop_evt)?;
    d_w.release_after_event(&stop_evt)?;
    d_y.release_after_event(&stop_evt)?;
    Ok((got, x_after, w_after))
}

/// Sentinel-pre-filled launcher for GPU `softmax_rowwise_f32` returning `(output, x_after)`.
fn launch_gpu_softmax_with_sentinel(
    ctx: &Rc<CudaContext>,
    module: &CudaModule,
    x: &[f32],
    rows: u32,
    cols: u32,
    block_threads: u32,
    rows_per_block: u32,
) -> Result<(Vec<f32>, Vec<f32>)> {
    if rows_per_block == 0 {
        return Err(KernelxError::InvalidLaunchDims {
            reason: "rows_per_block must be > 0".to_string(),
        });
    }
    let sentinel = vec![OUTPUT_SENTINEL; x.len()];
    let stream = CudaStream::new(Rc::clone(ctx))?;
    let stop_evt = CudaEvent::new(Rc::clone(ctx))?;

    let mut d_x = CudaBuffer::<f32>::alloc(Rc::clone(ctx), x.len())?;
    let mut d_y = CudaBuffer::<f32>::alloc(Rc::clone(ctx), x.len())?;
    d_x.copy_from_host_on_stream(x, &stream)?;
    d_y.copy_from_host_on_stream(&sentinel, &stream)?;

    let dims = LaunchDims {
        grid: [rows.div_ceil(rows_per_block), 1, 1],
        block: [block_threads, 1, 1],
        shared_mem_bytes: 0,
    };
    kernelx_cuda::launch_softmax_raw(module, &stream, &dims, &d_x, &d_y, rows, cols)?;
    stop_evt.record(&stream)?;
    stop_evt.synchronize()?;

    let got = d_y.copy_to_host()?;
    let x_after = d_x.copy_to_host()?;
    d_x.release_after_event(&stop_evt)?;
    d_y.release_after_event(&stop_evt)?;
    Ok((got, x_after))
}

/// Verifies a compiled GPU `fused_residual_rmsnorm_f32` module across zero, odd, and wide shapes
/// with sentinel guards on BOTH `sum_out` and `norm_out` and immutability checks on `x`, `residual`, `w`.
pub fn verify_gpu_fused_residual_rmsnorm_module(
    ctx: &Rc<CudaContext>,
    module: &CudaModule,
    block_threads: u32,
    rows_per_block: u32,
    atol: f64,
    rtol: f64,
    held_out_seed: u64,
) -> Result<ArenaVerdict> {
    let cases = [
        (1_u32, 4_u32, AdversarialPattern::AllZeros),
        (32, 127, AdversarialPattern::UniformDefault),
        (16, 1024, AdversarialPattern::AlternatingSignLarge),
        (32, 4096, AdversarialPattern::NearZeroTinyScale),
    ];

    let mut reports = Vec::new();
    let mut worst_abs = 0.0_f64;
    let mut worst_rel = 0.0_f64;
    let mut first_failure = None;
    let mut cases_passed = 0_usize;

    for (ci, &(rows, cols, pattern)) in cases.iter().enumerate() {
        let n = (rows as usize) * (cols as usize);
        let seed = held_out_seed.wrapping_add((ci as u64) * 37);
        let x = generate_adversarial_vec(n, pattern, seed);
        let res = generate_adversarial_vec(n, pattern, seed + 13);
        let w =
            generate_adversarial_vec(cols as usize, AdversarialPattern::UniformDefault, seed + 29);
        let hash_x = hash_f32_slice(&x);
        let hash_r = hash_f32_slice(&res);
        let hash_w = hash_f32_slice(&w);
        let (exp_sum, exp_norm) = ref_fused_residual_rmsnorm_f32(
            &x,
            &res,
            &w,
            rows as usize,
            cols as usize,
            1e-5,
            NonFinitePolicy::Reject,
        )?;

        if rows_per_block == 0 {
            return Err(KernelxError::InvalidLaunchDims {
                reason: "rows_per_block must be > 0".to_string(),
            });
        }
        let sentinel = vec![OUTPUT_SENTINEL; n];
        let stream = CudaStream::new(Rc::clone(ctx))?;
        let stop_evt = CudaEvent::new(Rc::clone(ctx))?;
        let mut d_x = CudaBuffer::<f32>::alloc(Rc::clone(ctx), n)?;
        let mut d_r = CudaBuffer::<f32>::alloc(Rc::clone(ctx), n)?;
        let mut d_w = CudaBuffer::<f32>::alloc(Rc::clone(ctx), cols as usize)?;
        let mut d_sum = CudaBuffer::<f32>::alloc(Rc::clone(ctx), n)?;
        let mut d_norm = CudaBuffer::<f32>::alloc(Rc::clone(ctx), n)?;
        d_x.copy_from_host_on_stream(&x, &stream)?;
        d_r.copy_from_host_on_stream(&res, &stream)?;
        d_w.copy_from_host_on_stream(&w, &stream)?;
        d_sum.copy_from_host_on_stream(&sentinel, &stream)?;
        d_norm.copy_from_host_on_stream(&sentinel, &stream)?;

        let dims = LaunchDims {
            grid: [rows.div_ceil(rows_per_block), 1, 1],
            block: [block_threads, 1, 1],
            shared_mem_bytes: 0,
        };
        kernelx_cuda::launch_fused_residual_rmsnorm_raw(
            module, &stream, &dims, &d_x, &d_r, &d_w, &d_sum, &d_norm, rows, cols, 1e-5,
        )?;
        stop_evt.record(&stream)?;
        stop_evt.synchronize()?;

        let got_sum = d_sum.copy_to_host()?;
        let got_norm = d_norm.copy_to_host()?;
        let x_after = d_x.copy_to_host()?;
        let r_after = d_r.copy_to_host()?;
        let w_after = d_w.copy_to_host()?;
        d_x.release_after_event(&stop_evt)?;
        d_r.release_after_event(&stop_evt)?;
        d_w.release_after_event(&stop_evt)?;
        d_sum.release_after_event(&stop_evt)?;
        d_norm.release_after_event(&stop_evt)?;

        let rep_sum = compare_elementwise(&got_sum, &exp_sum, atol, rtol, NonFinitePolicy::Reject);
        let mut rep =
            compare_elementwise(&got_norm, &exp_norm, atol, rtol, NonFinitePolicy::Reject);
        if !rep_sum.passed {
            rep = rep_sum;
        }
        if rep.passed {
            if let Some((kind, detail)) = check_input_immutability(&hash_x, &x_after, "x")
                .or_else(|| check_input_immutability(&hash_r, &r_after, "residual"))
                .or_else(|| check_input_immutability(&hash_w, &w_after, "w"))
            {
                rep.passed = false;
                rep.failure_kind = Some(kind);
                rep.failure_detail = Some(detail);
            }
        }
        if rep.max_abs_error > worst_abs {
            worst_abs = rep.max_abs_error;
        }
        if rep.max_rel_error > worst_rel {
            worst_rel = rep.max_rel_error;
        }
        if rep.passed {
            cases_passed += 1;
        } else if first_failure.is_none() {
            first_failure = rep.failure_detail.clone();
        }
        reports.push(rep);
    }

    let cases_run = reports.len();
    Ok(ArenaVerdict {
        passed: cases_passed == cases_run,
        cases_run,
        cases_passed,
        worst_abs_error: worst_abs,
        worst_rel_error: worst_rel,
        first_failure,
        case_reports: reports,
    })
}

/// Returns `true` if a failure kind is considered an explicit disqualifying defect.
#[must_use]
pub const fn is_disqualifying(kind: &VerificationFailureKind) -> bool {
    matches!(
        kind,
        VerificationFailureKind::LengthMismatch
            | VerificationFailureKind::NonFiniteOutput
            | VerificationFailureKind::SentinelUntouched
            | VerificationFailureKind::ToleranceExceeded
            | VerificationFailureKind::InputMutated
            | VerificationFailureKind::SoftmaxInvariantViolation
    )
}
