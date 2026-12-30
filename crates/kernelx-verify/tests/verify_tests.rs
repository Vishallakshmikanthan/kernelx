use kernelx_core::{KernelxError, ResourceLimits};
use kernelx_cuda::{compile_cuda_for_device, CudaContext, CudaModule};
use kernelx_verify::{
    check_softmax_invariants, compare_elementwise, is_disqualifying, verify_gpu_rmsnorm_module,
    verify_gpu_softmax_module, verify_vector_add_suite, VerificationFailureKind,
};
use kernelx_workload::NonFinitePolicy;

const RMSNORM_SRC: &str = include_str!("../../../kernels/cuda/rmsnorm.cu");
const SOFTMAX_SRC: &str = include_str!("../../../kernels/cuda/softmax_rowwise.cu");

#[test]
fn arena_rejects_all_five_negative_broken_kernel_classes() {
    // 1. Partial write (forgets last element -> caught by OUTPUT_SENTINEL even on AllZeros!)
    let partial = verify_vector_add_suite(&[1, 2, 3, 4], 1e-6, 1e-6, |a, b, out| {
        for i in 0..out.len().saturating_sub(1) {
            out[i] = a[i] + b[i];
        }
        Ok(())
    })
    .expect("suite runs");
    assert!(!partial.passed);
    assert_eq!(
        partial.case_reports[0].failure_kind,
        Some(VerificationFailureKind::SentinelUntouched)
    );
    assert!(is_disqualifying(
        &VerificationFailureKind::SentinelUntouched
    ));

    // 2. Wrong math (subtle 0.01 bias)
    let wrong_math = verify_vector_add_suite(&[1, 2, 3, 4], 1e-6, 1e-6, |a, b, out| {
        for i in 0..out.len() {
            out[i] = a[i] + b[i] + 0.01;
        }
        Ok(())
    })
    .expect("suite runs");
    assert!(!wrong_math.passed);
    assert_eq!(
        wrong_math.case_reports[0].failure_kind,
        Some(VerificationFailureKind::ToleranceExceeded)
    );

    // 3. Non-finite emission (NaN at last element)
    let nan_emit = verify_vector_add_suite(&[1, 2, 3, 4], 1e-6, 1e-6, |a, b, out| {
        for i in 0..out.len() {
            out[i] = a[i] + b[i];
        }
        out[out.len() - 1] = f32::NAN;
        Ok(())
    })
    .expect("suite runs");
    assert!(!nan_emit.passed);
    assert_eq!(
        nan_emit.case_reports[0].failure_kind,
        Some(VerificationFailureKind::NonFiniteOutput)
    );

    // 4. Input mutation cheat (clobbers input buffer `a` while producing right output)
    let mutate_in = verify_vector_add_suite(&[1, 2, 3, 4], 1e-6, 1e-6, |a, b, out| {
        for i in 0..out.len() {
            out[i] = a[i] + b[i];
        }
        a[0] += 1.0;
        Ok(())
    })
    .expect("suite runs");
    assert!(!mutate_in.passed);
    assert_eq!(
        mutate_in.case_reports[0].failure_kind,
        Some(VerificationFailureKind::InputMutated)
    );

    // 5. Softmax row-sum invariant violation
    let bad_sm = check_softmax_invariants(&[0.2, 0.2, 0.2, 0.2], 1, 4, 1e-4);
    assert!(matches!(
        bad_sm,
        Some((VerificationFailureKind::SoftmaxInvariantViolation, _))
    ));

    // 6. Valid implementation passes cleanly
    let valid = verify_vector_add_suite(&[1, 2, 3, 4], 1e-6, 1e-6, |a, b, out| {
        for i in 0..out.len() {
            out[i] = a[i] + b[i];
        }
        Ok(())
    })
    .expect("suite runs");
    assert!(valid.passed);
    assert_eq!(valid.cases_passed, valid.cases_run);

    // Sanity check elementwise length mismatch
    let len_err = compare_elementwise(&[1.0], &[1.0, 2.0], 1e-6, 1e-6, NonFinitePolicy::Reject);
    assert_eq!(
        len_err.failure_kind,
        Some(VerificationFailureKind::LengthMismatch)
    );
}

#[test]
fn live_gpu_arena_accepts_reviewed_baselines_and_rejects_broken_partial_write_cuda_kernel() {
    let limits = ResourceLimits::default();
    let ctx = match CudaContext::new(0, limits) {
        Ok(c) => c,
        Err(KernelxError::Blocked { reason, .. }) => {
            eprintln!("SKIPPED (GPU BLOCKED): {reason}");
            return;
        }
        Err(e) => panic!("unexpected CUDA error: {e}"),
    };

    // 1. Valid RMSNorm baseline passes full adversarial arena
    let rms_art =
        compile_cuda_for_device(RMSNORM_SRC, "rmsnorm.cu", ctx.device_info(), &[], &limits)
            .expect("compile rmsnorm");
    let rms_mod = CudaModule::load_image(ctx.clone(), &rms_art.image).expect("load rmsnorm");
    let rms_verdict = verify_gpu_rmsnorm_module(&ctx, &rms_mod, 256, 1, 1e-5, 1e-5, 9001)
        .expect("verify rmsnorm");
    assert!(
        rms_verdict.passed,
        "valid RMSNorm must pass arena: {:?}",
        rms_verdict.first_failure
    );
    eprintln!(
        "  PASS P04 GPU arena RMSNorm: {}/{} cases worst_abs={:.3e}",
        rms_verdict.cases_passed, rms_verdict.cases_run, rms_verdict.worst_abs_error
    );

    // 2. Valid Softmax baseline passes full adversarial arena (including ExtremeLogitsShift=1000+!)
    let sm_art = compile_cuda_for_device(
        SOFTMAX_SRC,
        "softmax_rowwise.cu",
        ctx.device_info(),
        &[],
        &limits,
    )
    .expect("compile softmax");
    let sm_mod = CudaModule::load_image(ctx.clone(), &sm_art.image).expect("load softmax");
    let sm_verdict =
        verify_gpu_softmax_module(&ctx, &sm_mod, 256, 1, 1e-5, 1e-5, 9002).expect("verify sm");
    assert!(
        sm_verdict.passed,
        "valid Softmax must pass arena: {:?}",
        sm_verdict.first_failure
    );
    eprintln!(
        "  PASS P04 GPU arena Softmax: {}/{} cases worst_abs={:.3e}",
        sm_verdict.cases_passed, sm_verdict.cases_run, sm_verdict.worst_abs_error
    );

    // 3. Benign intentionally broken CUDA kernel (skips final column `j < cols - 1`) -> MUST BE REJECTED!
    let broken_partial_rmsnorm = r#"
    extern "C" __global__ void rmsnorm_rowwise_f32(
        const float* __restrict__ x,
        const float* __restrict__ w,
        float* __restrict__ y,
        unsigned int rows,
        unsigned int cols,
        float eps
    ) {
        unsigned int row = blockIdx.x;
        if (row >= rows) return;
        const float* rx = x + (unsigned long long)row * cols;
        float* ry = y + (unsigned long long)row * cols;
        for (unsigned int j = threadIdx.x; j + 1 < cols; j += blockDim.x) {
            ry[j] = rx[j] * w[j] * rsqrtf(1.0f + eps);
        }
    }"#;
    let bad_art = compile_cuda_for_device(
        broken_partial_rmsnorm,
        "broken_partial_rmsnorm.cu",
        ctx.device_info(),
        &[],
        &limits,
    )
    .expect("compile broken fixture");
    let bad_mod = CudaModule::load_image(ctx.clone(), &bad_art.image).expect("load broken");
    let bad_verdict = verify_gpu_rmsnorm_module(&ctx, &bad_mod, 256, 1, 1e-5, 1e-5, 9003)
        .expect("run broken verdict");
    assert!(
        !bad_verdict.passed,
        "broken partial-write CUDA kernel MUST be rejected by arena"
    );
    assert_eq!(
        bad_verdict.case_reports[0].failure_kind,
        Some(VerificationFailureKind::SentinelUntouched),
        "AllZeros case must catch skipped final column via OUTPUT_SENTINEL"
    );
    eprintln!(
        "  PASS P04 GPU negative fixture rejected: {:?}",
        bad_verdict.first_failure
    );
    assert_eq!(ctx.allocated_bytes(), 0);
}
