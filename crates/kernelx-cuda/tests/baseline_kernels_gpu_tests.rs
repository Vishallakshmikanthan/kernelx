use kernelx_core::{KernelxError, ResourceLimits};
use kernelx_cuda::{
    compile_cuda_for_device, run_fused_elementwise_f32, run_rmsnorm_rowwise_f32,
    run_softmax_rowwise_f32, run_swiglu_f32, CudaContext, CudaModule, RmsNormLaunchConfig,
};
use kernelx_workload::reference::{
    ref_fused_elementwise_f32, ref_rmsnorm_rowwise_f32, ref_softmax_rowwise_f32, ref_swiglu_f32,
};
use kernelx_workload::registry::DeterministicRng;
use kernelx_workload::NonFinitePolicy;
use std::rc::Rc;

const FUSED_SRC: &str = include_str!("../../../kernels/cuda/fused_elementwise.cu");
const SWIGLU_SRC: &str = include_str!("../../../kernels/cuda/swiglu.cu");
const SOFTMAX_SRC: &str = include_str!("../../../kernels/cuda/softmax_rowwise.cu");
const RMSNORM_SRC: &str = include_str!("../../../kernels/cuda/rmsnorm.cu");

fn maybe_gpu_context() -> Option<Rc<CudaContext>> {
    match CudaContext::new(0, ResourceLimits::default()) {
        Ok(c) => Some(c),
        Err(KernelxError::Blocked { reason, .. }) => {
            eprintln!("SKIPPED (GPU BLOCKED on this host): {reason}");
            None
        }
        Err(e) => panic!("unexpected CUDA init error: {e}"),
    }
}

fn assert_close(label: &str, got: &[f32], expected: &[f32], atol: f64, rtol: f64) -> f64 {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    let mut max_abs = 0.0_f64;
    for (idx, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
        assert!(g.is_finite(), "{label}: non-finite GPU value at idx={idx}");
        let diff = (f64::from(g) - f64::from(e)).abs();
        let bound = atol + rtol * f64::from(e).abs();
        if diff > max_abs {
            max_abs = diff;
        }
        assert!(
            diff <= bound,
            "{label}: mismatch at idx={idx}: got={g}, exp={e}, diff={diff}, bound={bound}"
        );
    }
    max_abs
}

#[test]
fn gpu_elementwise_and_swiglu_match_f64_reference() {
    let Some(ctx) = maybe_gpu_context() else {
        return;
    };
    let limits = *ctx.limits();
    let info = ctx.device_info();

    let fused_art = compile_cuda_for_device(FUSED_SRC, "fused_elementwise.cu", info, &[], &limits)
        .expect("fused");
    let fused_mod = CudaModule::load_image(ctx.clone(), &fused_art.image).expect("load fused");
    for n in [1023_usize, 65_536] {
        let mut rng = DeterministicRng::seeded(2000 + n as u64);
        let a: Vec<f32> = (0..n).map(|_| rng.next_f32_in_range(-3.0, 3.0)).collect();
        let b: Vec<f32> = (0..n).map(|_| rng.next_f32_in_range(-3.0, 3.0)).collect();
        let c: Vec<f32> = (0..n).map(|_| rng.next_f32_in_range(-3.0, 3.0)).collect();
        let exp = ref_fused_elementwise_f32(&a, &b, &c, NonFinitePolicy::Reject).expect("ref");
        let (got, ms) = run_fused_elementwise_f32(&ctx, &fused_mod, &a, &b, &c, 192).expect("gpu");
        let err = assert_close("fused_elementwise", &got, &exp, 1e-5, 1e-5);
        eprintln!("  PASS fused_elementwise n={n:<6} block=192 max_abs_err={err:.3e} ms={ms:.4}");
    }

    let swi_art =
        compile_cuda_for_device(SWIGLU_SRC, "swiglu.cu", info, &[], &limits).expect("swi");
    let swi_mod = CudaModule::load_image(ctx.clone(), &swi_art.image).expect("load swi");
    for n in [1023_usize, 128 * 1024] {
        let mut rng = DeterministicRng::seeded(3000 + n as u64);
        let gate: Vec<f32> = (0..n).map(|_| rng.next_f32_in_range(-4.0, 4.0)).collect();
        let up: Vec<f32> = (0..n).map(|_| rng.next_f32_in_range(-4.0, 4.0)).collect();
        let exp = ref_swiglu_f32(&gate, &up, NonFinitePolicy::Reject).expect("ref");
        let (got, ms) = run_swiglu_f32(&ctx, &swi_mod, &gate, &up, 256).expect("gpu");
        let err = assert_close("swiglu", &got, &exp, 1e-5, 1e-5);
        eprintln!("  PASS swiglu            n={n:<6} block=256 max_abs_err={err:.3e} ms={ms:.4}");
    }

    assert_eq!(ctx.allocated_bytes(), 0);
}

#[test]
fn gpu_softmax_and_rmsnorm_match_f64_reference_on_odd_and_wide_rows() {
    let Some(ctx) = maybe_gpu_context() else {
        return;
    };
    let limits = *ctx.limits();
    let info = ctx.device_info();

    let sm_art =
        compile_cuda_for_device(SOFTMAX_SRC, "softmax_rowwise.cu", info, &[], &limits).expect("sm");
    let sm_mod = CudaModule::load_image(ctx.clone(), &sm_art.image).expect("load sm");
    for (rows, cols, blk) in [
        (1_u32, 4_u32, 32_u32),
        (32, 127, 96),
        (128, 4096, 256),
        (4, 8193, 256),
    ] {
        let n = (rows as usize) * (cols as usize);
        let mut rng = DeterministicRng::seeded(4000 + n as u64);
        let x: Vec<f32> = (0..n).map(|_| rng.next_f32_in_range(-8.0, 8.0)).collect();
        let exp =
            ref_softmax_rowwise_f32(&x, rows as usize, cols as usize, NonFinitePolicy::Reject)
                .expect("ref sm");
        let (got, ms) =
            run_softmax_rowwise_f32(&ctx, &sm_mod, &x, rows, cols, blk).expect("gpu sm");
        let err = assert_close("softmax", &got, &exp, 1e-5, 1e-5);
        for r in 0..(rows as usize) {
            let row_slice = &got[r * (cols as usize)..(r + 1) * (cols as usize)];
            assert!(row_slice.iter().all(|&v| v >= 0.0));
            let sum: f64 = row_slice.iter().map(|&v| f64::from(v)).sum();
            assert!((sum - 1.0).abs() < 1e-4, "softmax row {r} sum={sum}");
        }
        eprintln!(
            "  PASS softmax           {rows}x{cols:<4} block={blk:<3} max_abs_err={err:.3e} ms={ms:.4}"
        );
    }

    let rms_art =
        compile_cuda_for_device(RMSNORM_SRC, "rmsnorm.cu", info, &[], &limits).expect("rms");
    let rms_mod = CudaModule::load_image(ctx.clone(), &rms_art.image).expect("load rms");
    for (rows, cols, blk) in [(1_u32, 4_u32, 32_u32), (32, 127, 96), (128, 4096, 256)] {
        let n = (rows as usize) * (cols as usize);
        let mut rng = DeterministicRng::seeded(5000 + n as u64);
        let x: Vec<f32> = (0..n).map(|_| rng.next_f32_in_range(-4.0, 4.0)).collect();
        let w: Vec<f32> = (0..(cols as usize))
            .map(|_| rng.next_f32_in_range(0.5, 1.5))
            .collect();
        let exp = ref_rmsnorm_rowwise_f32(
            &x,
            &w,
            rows as usize,
            cols as usize,
            1e-5,
            NonFinitePolicy::Reject,
        )
        .expect("ref rms");
        let (got, ms) = run_rmsnorm_rowwise_f32(
            &ctx,
            &rms_mod,
            &x,
            &w,
            RmsNormLaunchConfig {
                rows,
                cols,
                eps: 1e-5,
                block_threads: blk,
            },
        )
        .expect("gpu rms");
        let err = assert_close("rmsnorm", &got, &exp, 1e-5, 1e-5);
        eprintln!(
            "  PASS rmsnorm           {rows}x{cols:<4} block={blk:<3} max_abs_err={err:.3e} ms={ms:.4}"
        );
    }

    assert_eq!(ctx.allocated_bytes(), 0);
}
