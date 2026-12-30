use kernelx_core::{KernelxError, ResourceLimits};
use kernelx_cuda::{CublasHandle, CudaContext, GemmDims};
use kernelx_workload::registry::DeterministicRng;

fn cpu_gemm_f64(a: &[f32], b: &[f32], dims: GemmDims) -> Vec<f32> {
    let mut c = vec![0.0_f32; dims.m * dims.n];
    for i in 0..dims.m {
        for j in 0..dims.n {
            let mut acc = 0.0_f64;
            for p in 0..dims.k {
                acc += f64::from(a[i * dims.k + p]) * f64::from(b[p * dims.n + j]);
            }
            #[allow(clippy::cast_possible_truncation)]
            {
                c[i * dims.n + j] = acc as f32;
            }
        }
    }
    c
}

#[test]
fn cublas_sgemm_matches_cpu_f64_gemm_on_worked_odd_and_square_shapes() {
    let ctx = match CudaContext::new(0, ResourceLimits::default()) {
        Ok(c) => c,
        Err(KernelxError::Blocked { reason, .. }) => {
            eprintln!("SKIPPED (GPU BLOCKED): {reason}");
            return;
        }
        Err(e) => panic!("unexpected CUDA error: {e}"),
    };
    let handle = match CublasHandle::new(ctx.clone()) {
        Ok(h) => h,
        Err(KernelxError::Blocked { reason, .. }) => {
            eprintln!("SKIPPED (cuBLAS BLOCKED): {reason}");
            return;
        }
        Err(e) => panic!("unexpected cuBLAS error: {e}"),
    };

    // 1. Exact worked example (2x3) * (3x2) = [[58, 64], [139, 154]]
    let a0 = vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b0 = vec![7.0_f32, 8.0, 9.0, 10.0, 11.0, 12.0];
    let (c0, ms0) = handle
        .sgemm_row_major(&a0, &b0, GemmDims { m: 2, n: 2, k: 3 })
        .expect("worked cublas sgemm");
    assert_eq!(c0, vec![58.0, 64.0, 139.0, 154.0]);
    eprintln!("  PASS cublas sgemm 2x2x3 exact=[58,64,139,154] ms={ms0:.4}");

    // 2. Odd (127, 129, 65) and balanced (256, 256, 256)
    for dims in [
        GemmDims {
            m: 127,
            n: 129,
            k: 65,
        },
        GemmDims {
            m: 256,
            n: 256,
            k: 256,
        },
    ] {
        let mut rng = DeterministicRng::seeded(6000 + (dims.m * dims.n) as u64);
        let a: Vec<f32> = (0..(dims.m * dims.k))
            .map(|_| rng.next_f32_in_range(-1.0, 1.0))
            .collect();
        let b: Vec<f32> = (0..(dims.k * dims.n))
            .map(|_| rng.next_f32_in_range(-1.0, 1.0))
            .collect();
        let exp = cpu_gemm_f64(&a, &b, dims);
        let (got, ms) = handle.sgemm_row_major(&a, &b, dims).expect("cublas sgemm");
        let mut max_err = 0.0_f64;
        for (idx, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
            let diff = (f64::from(g) - f64::from(e)).abs();
            if diff > max_err {
                max_err = diff;
            }
            assert!(
                diff <= 1e-3 + 1e-4 * f64::from(e).abs(),
                "cublas mismatch at idx={idx}: got={g} exp={e} diff={diff}"
            );
        }
        #[allow(clippy::cast_precision_loss)]
        let gflops =
            (2.0 * (dims.m as f64) * (dims.n as f64) * (dims.k as f64)) / (f64::from(ms) * 1e6);
        eprintln!(
            "  PASS cublas sgemm {}x{}x{} max_abs_err={max_err:.3e} ms={ms:.4} (~{gflops:.1} GFLOP/s single launch)",
            dims.m, dims.n, dims.k
        );
    }
    assert_eq!(ctx.allocated_bytes(), 0);
}
