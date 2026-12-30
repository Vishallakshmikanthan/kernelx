use kernelx_bench::{
    benchmark_cuda_kernel, benchmark_interleaved_ab, compare_ab, effective_bandwidth_gbs,
    summarize_samples_us, BenchmarkConfig, ComparisonOutcome,
};
use kernelx_compiler::{
    render_reviewed_template, CandidateParams, CompileCache, CompileService, ReductionStrategy,
    TemplateOp,
};
use kernelx_core::{KernelxError, LaunchDims, ResourceLimits};
use kernelx_cuda::{
    launch_rmsnorm_raw, launch_softmax_raw, launch_vector_add_raw, CudaBuffer, CudaContext,
    CudaModule,
};
use kernelx_verify::verify_gpu_rmsnorm_module;
use kernelx_workload::registry::DeterministicRng;
use std::path::PathBuf;

#[test]
fn statistical_summary_and_ab_noise_floor_classification() {
    let base_samples: Vec<f64> = (0..100).map(|i| 100.0 + f64::from(i % 5)).collect();
    let faster_samples: Vec<f64> = (0..100).map(|i| 75.0 + f64::from(i % 5)).collect();
    let noisy_same: Vec<f64> = (0..100).map(|i| 99.6 + f64::from(i % 5)).collect();

    let base = summarize_samples_us(&base_samples).expect("base stats");
    let fast = summarize_samples_us(&faster_samples).expect("fast stats");
    let same = summarize_samples_us(&noisy_same).expect("same stats");

    assert_eq!(base.sample_count, 100);
    assert!(base.p95_us.is_some());
    assert!(base.p99_us.is_some());
    assert!((base.median_us - 102.0).abs() < 1e-6);

    let ab_fast = compare_ab(&base, &fast);
    assert_eq!(ab_fast.outcome, ComparisonOutcome::CandidateFaster);
    assert!(ab_fast.speedup > 1.3);

    let ab_noise = compare_ab(&base, &same);
    assert_eq!(ab_noise.outcome, ComparisonOutcome::InconclusiveNoise);

    // 12 MB in 50 us = 240 GB/s
    let bw = effective_bandwidth_gbs(12_000_000, 50.0);
    assert!((bw - 240.0).abs() < 1e-6);
}

#[test]
fn live_rtx5070_cuda_event_benchmarks_and_interleaved_ab_rmsnorm() {
    let limits = ResourceLimits::default();
    let ctx = match CudaContext::new(0, limits) {
        Ok(c) => c,
        Err(KernelxError::Blocked { reason, .. }) => {
            eprintln!("SKIPPED (GPU BLOCKED): {reason}");
            return;
        }
        Err(e) => panic!("unexpected CUDA error: {e}"),
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let service = CompileService::new(CompileCache::open(tmp.path()).expect("cache"), limits);
    let cfg = BenchmarkConfig {
        warmup_iterations: 20,
        measured_iterations: 100,
        launches_per_sample: 5,
    };

    // 1. Vector add 1M elements (bandwidth reference probe)
    let va_params = CandidateParams {
        op: TemplateOp::VectorAdd,
        block_threads: 256,
        vector_width: 4,
        reduction: ReductionStrategy::WarpShuffle,
        unroll_factor: 1,
        rows_per_block: 1,
        use_fast_math: false,
    };
    let va_rendered = render_reviewed_template(&va_params).expect("render va");
    let va_bin = service
        .compile_for_device(ctx.device_info(), &va_rendered, &[])
        .expect("compile va");
    let va_mod = CudaModule::load_image(ctx.clone(), &va_bin.binary_bytes).expect("load va");
    let n_va = 1_048_576_usize;
    let mut rng = DeterministicRng::seeded(5001);
    let h_a: Vec<f32> = (0..n_va)
        .map(|_| rng.next_f32_in_range(-2.0, 2.0))
        .collect();
    let h_b: Vec<f32> = (0..n_va)
        .map(|_| rng.next_f32_in_range(-2.0, 2.0))
        .collect();
    let d_a = CudaBuffer::from_slice(ctx.clone(), &h_a).expect("d_a");
    let d_b = CudaBuffer::from_slice(ctx.clone(), &h_b).expect("d_b");
    let d_c = CudaBuffer::<f32>::alloc(ctx.clone(), n_va).expect("d_c");
    let va_dims = LaunchDims {
        grid: [(n_va as u32).div_ceil(256 * 4), 1, 1],
        block: [256, 1, 1],
        shared_mem_bytes: 0,
    };
    let va_res = benchmark_cuda_kernel(
        &ctx,
        "vector_add_1M_float4",
        cfg,
        (n_va as u64) * 12,
        n_va as u64,
        |stream| launch_vector_add_raw(&va_mod, stream, &va_dims, &d_a, &d_b, &d_c, n_va as u64),
    )
    .expect("bench va");
    drop((d_a, d_b, d_c));

    // 2. RMSNorm 128x4096 interleaved A/B: scalar baseline vs float4 vectorized candidate
    let rows = 128_u32;
    let cols = 4096_u32;
    let n_rms = (rows as usize) * (cols as usize);
    let h_x: Vec<f32> = (0..n_rms)
        .map(|_| rng.next_f32_in_range(-3.0, 3.0))
        .collect();
    let h_w: Vec<f32> = (0..cols as usize)
        .map(|_| rng.next_f32_in_range(0.5, 1.5))
        .collect();

    let rms_base_p = CandidateParams {
        op: TemplateOp::RmsNorm,
        block_threads: 256,
        vector_width: 1,
        reduction: ReductionStrategy::WarpShuffle,
        unroll_factor: 1,
        rows_per_block: 1,
        use_fast_math: false,
    };
    let rms_vec4_p = CandidateParams {
        op: TemplateOp::RmsNorm,
        block_threads: 256,
        vector_width: 4,
        reduction: ReductionStrategy::WarpShuffle,
        unroll_factor: 4,
        rows_per_block: 1,
        use_fast_math: false,
    };
    let base_bin = service
        .compile_for_device(
            ctx.device_info(),
            &render_reviewed_template(&rms_base_p).expect("render base"),
            &[],
        )
        .expect("compile base");
    let vec4_bin = service
        .compile_for_device(
            ctx.device_info(),
            &render_reviewed_template(&rms_vec4_p).expect("render vec4"),
            &[],
        )
        .expect("compile vec4");
    let base_mod = CudaModule::load_image(ctx.clone(), &base_bin.binary_bytes).expect("load base");
    let vec4_mod = CudaModule::load_image(ctx.clone(), &vec4_bin.binary_bytes).expect("load vec4");

    // Mandatory P04 gate BEFORE timing!
    assert!(
        verify_gpu_rmsnorm_module(&ctx, &base_mod, 256, 1, 1e-5, 1e-5, 5050)
            .expect("v1")
            .passed
    );
    assert!(
        verify_gpu_rmsnorm_module(&ctx, &vec4_mod, 256, 1, 1e-5, 1e-5, 5051)
            .expect("v2")
            .passed
    );

    let d_x = CudaBuffer::from_slice(ctx.clone(), &h_x).expect("d_x");
    let d_w = CudaBuffer::from_slice(ctx.clone(), &h_w).expect("d_w");
    let d_y = CudaBuffer::<f32>::alloc(ctx.clone(), n_rms).expect("d_y");
    let rms_dims = LaunchDims {
        grid: [rows, 1, 1],
        block: [256, 1, 1],
        shared_mem_bytes: 0,
    };
    let (rms_base_stats, rms_vec4_stats, rms_ab) = benchmark_interleaved_ab(
        &ctx,
        cfg,
        |s| launch_rmsnorm_raw(&base_mod, s, &rms_dims, &d_x, &d_w, &d_y, rows, cols, 1e-5),
        |s| launch_rmsnorm_raw(&vec4_mod, s, &rms_dims, &d_x, &d_w, &d_y, rows, cols, 1e-5),
    )
    .expect("interleaved A/B rmsnorm");

    // 3. Softmax 128x4096 baseline measurement
    let sm_p = CandidateParams {
        op: TemplateOp::Softmax,
        block_threads: 256,
        vector_width: 1,
        reduction: ReductionStrategy::WarpShuffle,
        unroll_factor: 2,
        rows_per_block: 1,
        use_fast_math: false,
    };
    let sm_bin = service
        .compile_for_device(
            ctx.device_info(),
            &render_reviewed_template(&sm_p).expect("render sm"),
            &[],
        )
        .expect("compile sm");
    let sm_mod = CudaModule::load_image(ctx.clone(), &sm_bin.binary_bytes).expect("load sm");
    let sm_res = benchmark_cuda_kernel(
        &ctx,
        "softmax_128x4096_warp",
        cfg,
        (n_rms as u64) * 8,
        (n_rms as u64) * 5,
        |s| launch_softmax_raw(&sm_mod, s, &rms_dims, &d_x, &d_y, rows, cols),
    )
    .expect("bench sm");
    drop((d_x, d_w, d_y));

    let rms_bytes = (n_rms as u64) * 8 + (cols as u64) * 4;
    let rms_base_bw = effective_bandwidth_gbs(rms_bytes, rms_base_stats.median_us);
    let rms_vec4_bw = effective_bandwidth_gbs(rms_bytes, rms_vec4_stats.median_us);

    eprintln!(
        "  P05 LIVE RTX 5070 vector_add 1M (float4): median={:.2} us IQR={:.2} us BW={:.1} GB/s",
        va_res.kernel_only_stats.median_us,
        va_res.kernel_only_stats.iqr_us,
        va_res.effective_bandwidth_gbs
    );
    eprintln!(
        "  P05 LIVE RTX 5070 rmsnorm 128x4096 A/B: scalar={:.2} us ({:.1} GB/s) vs float4={:.2} us ({:.1} GB/s) speedup={:.3}x ({:?})",
        rms_base_stats.median_us, rms_base_bw,
        rms_vec4_stats.median_us, rms_vec4_bw,
        rms_ab.speedup, rms_ab.outcome
    );
    eprintln!(
        "  P05 LIVE RTX 5070 softmax 128x4096: median={:.2} us IQR={:.2} us BW={:.1} GB/s",
        sm_res.kernel_only_stats.median_us,
        sm_res.kernel_only_stats.iqr_us,
        sm_res.effective_bandwidth_gbs
    );

    // Save raw real evidence artifact into evidence/p05/rtx5070_benchmark_suite.json
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates")
        .parent()
        .expect("root")
        .to_path_buf();
    let ev_dir = repo_root.join("evidence").join("p05");
    let _ = std::fs::create_dir_all(&ev_dir);
    let summary = serde_json::json!({
        "schema_version": 1,
        "execution_mode": "real_gpu",
        "device": ctx.device_info().name,
        "target_arch": ctx.device_info().sm_arch(),
        "vector_add_1m_float4": va_res,
        "softmax_128x4096_warp": sm_res,
        "rmsnorm_128x4096_interleaved_ab": {
            "declared_bytes": rms_bytes,
            "scalar_baseline_median_us": rms_base_stats.median_us,
            "scalar_baseline_iqr_us": rms_base_stats.iqr_us,
            "scalar_baseline_bw_gbs": rms_base_bw,
            "float4_candidate_median_us": rms_vec4_stats.median_us,
            "float4_candidate_iqr_us": rms_vec4_stats.iqr_us,
            "float4_candidate_bw_gbs": rms_vec4_bw,
            "ab_comparison": rms_ab
        }
    });
    let _ = std::fs::write(
        ev_dir.join("rtx5070_benchmark_suite.json"),
        serde_json::to_string_pretty(&summary).expect("serialize p05 summary") + "\n",
    );

    assert!(va_res.kernel_only_stats.median_us > 0.0);
    assert!(sm_res.kernel_only_stats.median_us > 0.0);
    assert_eq!(ctx.allocated_bytes(), 0);
}
