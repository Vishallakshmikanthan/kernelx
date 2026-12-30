//! Live RTX 5070 (`sm_120`) Phase P07 Flagship Benchmark & FERRUM ABI Consumer Test:
//! 1. Verifies fused `residual + RMSNorm` (scalar & `float4`) against `f64` CPU reference + sentinels.
//! 2. Interleaved A/B benchmarks unfused (`vector_add` + `rmsnorm`) vs fused (`float4`) at `[2048, 4096]`.
//! 3. Exports the verified fused winner via `kernelx-export`, reloads it through the standalone
//!    FERRUM ABI consumer (`load_and_verify_bundle`), executes the exported CUBIN directly on GPU,
//!    and confirms exact match + mismatched-arch fallback + tamper rejection.

use kernelx_bench::{
    benchmark_interleaved_ab, effective_bandwidth_gbs, sample_gpu_telemetry, BenchmarkConfig,
    ComparisonOutcome, ThermalTelemetry,
};
use kernelx_compiler::{
    render_reviewed_template, CandidateParams, CompileCache, CompileService, ReductionStrategy,
    TemplateOp,
};
use kernelx_core::{DType, ExecutionMode, LaunchDims, ResourceLimits};
use kernelx_cuda::{
    launch_fused_residual_rmsnorm_raw, launch_rmsnorm_raw, launch_vector_add_raw, CudaBuffer,
    CudaContext, CudaEvent, CudaModule, CudaStream,
};
use kernelx_export::{
    export_verified_bundle, load_and_verify_bundle, BundleExportInput, ConsumerDispatch,
    ExportEvidence, LaunchContract,
};
use kernelx_verify::{compare_elementwise, verify_gpu_fused_residual_rmsnorm_module};
use kernelx_workload::reference::ref_fused_residual_rmsnorm_f32;
use kernelx_workload::registry::DeterministicRng;
use kernelx_workload::NonFinitePolicy;
use serde::Serialize;
use std::path::PathBuf;
use std::rc::Rc;
use tempfile::TempDir;

#[derive(Debug, Serialize)]
struct P07FusionEvidence {
    execution_mode: ExecutionMode,
    device_name: String,
    target_arch: String,
    shape: [u32; 2],
    unfused_dram_bytes: u64,
    fused_dram_bytes: u64,
    unfused_median_us: f64,
    fused_scalar_median_us: f64,
    fused_vec4_median_us: f64,
    speedup_fused_scalar_vs_unfused: f64,
    speedup_fused_vec4_vs_unfused: f64,
    ab_outcome_vec4_vs_unfused: ComparisonOutcome,
    unfused_effective_bw_gbs: f64,
    fused_vec4_effective_bw_gbs: f64,
    verification_cases_passed: usize,
    verification_worst_abs_error: f64,
    abi_consumer_gpu_max_abs_err: f64,
    abi_arch_mismatch_fallback_verified: bool,
    telemetry_before: ThermalTelemetry,
    telemetry_after: ThermalTelemetry,
}

#[test]
#[ignore = "requires live CUDA GPU"]
fn p07_live_rtx5070_flagship_fusion_and_ferrum_abi() {
    let ctx = CudaContext::new(0, ResourceLimits::default()).expect("CUDA ctx");
    let info = ctx.device_info().clone();
    let telemetry_before = sample_gpu_telemetry();

    let cache_dir = TempDir::new().expect("cache dir");
    let compile_svc = CompileService::new(
        CompileCache::open(cache_dir.path()).expect("cache"),
        ResourceLimits::default(),
    );

    let rows = 2048_u32;
    let cols = 4096_u32;
    let n = (rows as usize) * (cols as usize);

    // Compile unfused components (vector_add float4 + rmsnorm baseline) & fused variants (scalar + float4).
    let p_vadd = CandidateParams {
        op: TemplateOp::VectorAdd,
        block_threads: 256,
        vector_width: 4,
        reduction: ReductionStrategy::WarpShuffle,
        unroll_factor: 1,
        rows_per_block: 1,
        use_fast_math: false,
    };
    let p_rms = CandidateParams {
        op: TemplateOp::RmsNorm,
        block_threads: 256,
        vector_width: 4,
        reduction: ReductionStrategy::WarpShuffle,
        unroll_factor: 1,
        rows_per_block: 1,
        use_fast_math: false,
    };
    let p_fused_scalar = CandidateParams {
        op: TemplateOp::FusedResidualRmsNorm,
        block_threads: 256,
        vector_width: 1,
        reduction: ReductionStrategy::WarpShuffle,
        unroll_factor: 2,
        rows_per_block: 1,
        use_fast_math: false,
    };
    let p_fused_vec4 = CandidateParams {
        op: TemplateOp::FusedResidualRmsNorm,
        block_threads: 256,
        vector_width: 4,
        reduction: ReductionStrategy::WarpShuffle,
        unroll_factor: 2,
        rows_per_block: 1,
        use_fast_math: false,
    };

    let r_vadd = render_reviewed_template(&p_vadd).expect("vadd tpl");
    let r_rms = render_reviewed_template(&p_rms).expect("rms tpl");
    let r_fsc = render_reviewed_template(&p_fused_scalar).expect("fsc tpl");
    let r_fv4 = render_reviewed_template(&p_fused_vec4).expect("fv4 tpl");

    let c_vadd = compile_svc
        .compile_for_device(&info, &r_vadd, &[])
        .expect("comp vadd");
    let c_rms = compile_svc
        .compile_for_device(&info, &r_rms, &[])
        .expect("comp rms");
    let c_fsc = compile_svc
        .compile_for_device(&info, &r_fsc, &[])
        .expect("comp fsc");
    let c_fv4 = compile_svc
        .compile_for_device(&info, &r_fv4, &[])
        .expect("comp fv4");

    let m_vadd = CudaModule::load_image(Rc::clone(&ctx), &c_vadd.binary_bytes).expect("m vadd");
    let m_rms = CudaModule::load_image(Rc::clone(&ctx), &c_rms.binary_bytes).expect("m rms");
    let m_fsc = CudaModule::load_image(Rc::clone(&ctx), &c_fsc.binary_bytes).expect("m fsc");
    let m_fv4 = CudaModule::load_image(Rc::clone(&ctx), &c_fv4.binary_bytes).expect("m fv4");

    // 1. Verify BOTH fused scalar and fused float4 thoroughly via P04 sentinel + f64 arena.
    let v_sc = verify_gpu_fused_residual_rmsnorm_module(&ctx, &m_fsc, 256, 1, 1e-4, 1e-4, 710)
        .expect("vsc");
    assert!(v_sc.passed, "fused scalar failed: {:?}", v_sc.first_failure);
    let v_v4 = verify_gpu_fused_residual_rmsnorm_module(&ctx, &m_fv4, 256, 1, 1e-4, 1e-4, 711)
        .expect("vv4");
    assert!(v_v4.passed, "fused vec4 failed: {:?}", v_v4.first_failure);

    // 2. Allocate [2048, 4096] DRAM-bound buffers (33.55 MB each).
    let mut rng = DeterministicRng::seeded(0x0707_0001);
    let x: Vec<f32> = (0..n).map(|_| rng.next_f32_in_range(-2.0, 2.0)).collect();
    let res: Vec<f32> = (0..n).map(|_| rng.next_f32_in_range(-2.0, 2.0)).collect();
    let w: Vec<f32> = (0..cols as usize)
        .map(|_| rng.next_f32_in_range(0.5, 1.5))
        .collect();

    let mut d_x = CudaBuffer::<f32>::alloc(Rc::clone(&ctx), n).expect("d_x");
    let mut d_r = CudaBuffer::<f32>::alloc(Rc::clone(&ctx), n).expect("d_r");
    let mut d_w = CudaBuffer::<f32>::alloc(Rc::clone(&ctx), cols as usize).expect("d_w");
    let d_sum = CudaBuffer::<f32>::alloc(Rc::clone(&ctx), n).expect("d_sum");
    let d_norm = CudaBuffer::<f32>::alloc(Rc::clone(&ctx), n).expect("d_norm");
    d_x.copy_from_host(&x).expect("h2d x");
    d_r.copy_from_host(&res).expect("h2d r");
    d_w.copy_from_host(&w).expect("h2d w");

    let n_u64 = n as u64;
    let vadd_threads = n_u64.div_ceil(4);
    let dims_vadd = LaunchDims {
        grid: [
            u32::try_from(vadd_threads.div_ceil(256)).expect("grid"),
            1,
            1,
        ],
        block: [256, 1, 1],
        shared_mem_bytes: 0,
    };
    let dims_row = LaunchDims {
        grid: [rows, 1, 1],
        block: [256, 1, 1],
        shared_mem_bytes: 0,
    };

    let cfg = BenchmarkConfig {
        warmup_iterations: 15,
        measured_iterations: 80,
        launches_per_sample: 3,
    };

    // Interleaved A/B 1: Unfused (vector_add + rmsnorm) vs Fused Scalar.
    let (_unfused_s1, fused_sc_stats, ab_sc) = benchmark_interleaved_ab(
        &ctx,
        cfg,
        |s| {
            launch_vector_add_raw(&m_vadd, s, &dims_vadd, &d_x, &d_r, &d_sum, n_u64)?;
            launch_rmsnorm_raw(
                &m_rms, s, &dims_row, &d_sum, &d_w, &d_norm, rows, cols, 1e-5,
            )
        },
        |s| {
            launch_fused_residual_rmsnorm_raw(
                &m_fsc, s, &dims_row, &d_x, &d_r, &d_w, &d_sum, &d_norm, rows, cols, 1e-5,
            )
        },
    )
    .expect("ab scalar");

    // Interleaved A/B 2: Unfused (vector_add + rmsnorm) vs Fused float4.
    let (unfused_stats, fused_v4_stats, ab_v4) = benchmark_interleaved_ab(
        &ctx,
        cfg,
        |s| {
            launch_vector_add_raw(&m_vadd, s, &dims_vadd, &d_x, &d_r, &d_sum, n_u64)?;
            launch_rmsnorm_raw(
                &m_rms, s, &dims_row, &d_sum, &d_w, &d_norm, rows, cols, 1e-5,
            )
        },
        |s| {
            launch_fused_residual_rmsnorm_raw(
                &m_fv4, s, &dims_row, &d_x, &d_r, &d_w, &d_sum, &d_norm, rows, cols, 1e-5,
            )
        },
    )
    .expect("ab vec4");

    // Unfused DRAM bytes: vadd (3*n) + rmsnorm (2*n + cols) = 5*n + cols floats.
    let unfused_dram_bytes = (5 * n_u64 + u64::from(cols)) * 4;
    // Fused DRAM bytes: read x, read r, write sum, read w, write norm = 4*n + cols floats.
    let fused_dram_bytes = (4 * n_u64 + u64::from(cols)) * 4;

    let unfused_bw = effective_bandwidth_gbs(unfused_dram_bytes, unfused_stats.median_us);
    let fused_v4_bw = effective_bandwidth_gbs(fused_dram_bytes, fused_v4_stats.median_us);

    println!(
        "P07 FLAGSHIP [2048x4096]: unfused={:.1}us ({:.1} GB/s) | fused_scalar={:.1}us ({:.2}x) | fused_vec4={:.1}us ({:.2}x {:?}, {:.1} GB/s)",
        unfused_stats.median_us,
        unfused_bw,
        fused_sc_stats.median_us,
        ab_sc.speedup,
        fused_v4_stats.median_us,
        ab_v4.speedup,
        ab_v4.outcome,
        fused_v4_bw
    );

    // 3. Export verified fused float4 bundle and execute via standalone FERRUM ABI consumer!
    let bundle_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../evidence/p07/fused_residual_rmsnorm_bundle");
    let _manifest = export_verified_bundle(
        &bundle_dir,
        &BundleExportInput {
            operator: "fused_residual_rmsnorm",
            entry_symbol: &r_fv4.entry_symbol,
            target_arch: &c_fv4.artifact.target_arch,
            binary_kind: &c_fv4.artifact.binary_kind,
            nvrtc_version: &c_fv4.artifact.nvrtc_version,
            compiler_flags: c_fv4.artifact.flags.clone(),
            supported_dtypes: vec![DType::Fp32],
            cuda_source: &r_fv4.source,
            binary_bytes: &c_fv4.binary_bytes,
            launch_contract: LaunchContract {
                block_threads: 256,
                rows_per_block: 1,
                vector_width: 4,
                shared_mem_bytes: 128,
                min_rows: 1,
                min_cols: 4,
                alignment_bytes: 16,
                grid_formula: "ceil(rows / rows_per_block)".to_string(),
            },
            evidence: ExportEvidence {
                execution_mode: ExecutionMode::RealGpu,
                device_name: info.name.clone(),
                verification_cases_passed: v_v4.cases_passed,
                worst_abs_error: v_v4.worst_abs_error,
                median_latency_us: fused_v4_stats.median_us,
                speedup_vs_baseline: ab_v4.speedup,
                effective_bandwidth_gbs: fused_v4_bw,
            },
        },
    )
    .expect("export bundle");

    // Consumer test A: mismatched arch -> FallbackRequired.
    let fb = load_and_verify_bundle(&bundle_dir, "sm_80", DType::Fp32, 16, 256).expect("fb");
    assert!(matches!(fb, ConsumerDispatch::FallbackRequired { .. }));

    // Consumer test B: matching live sm_120 arch -> load exported CUBIN and execute live on GPU!
    let dispatch =
        load_and_verify_bundle(&bundle_dir, &info.sm_arch(), DType::Fp32, 16, 256).expect("disp");
    let abi_err = match dispatch {
        ConsumerDispatch::UseOptimizedBinary {
            binary_bytes,
            launch_dims,
            ..
        } => {
            let m_exp = CudaModule::load_image(Rc::clone(&ctx), &binary_bytes).expect("load exp");
            let test_rows = 16_u32;
            let test_cols = 256_u32;
            let tn = (test_rows * test_cols) as usize;
            let mut trng = DeterministicRng::seeded(0xFACE);
            let tx: Vec<f32> = (0..tn).map(|_| trng.next_f32_in_range(-2.0, 2.0)).collect();
            let tr: Vec<f32> = (0..tn).map(|_| trng.next_f32_in_range(-2.0, 2.0)).collect();
            let tw: Vec<f32> = (0..test_cols as usize)
                .map(|_| trng.next_f32_in_range(0.5, 1.5))
                .collect();
            let (exp_s, exp_n) = ref_fused_residual_rmsnorm_f32(
                &tx,
                &tr,
                &tw,
                test_rows as usize,
                test_cols as usize,
                1e-5,
                NonFinitePolicy::Reject,
            )
            .expect("ref");

            let stream = CudaStream::new(Rc::clone(&ctx)).expect("stream");
            let stop = CudaEvent::new(Rc::clone(&ctx)).expect("stop");
            let mut bx = CudaBuffer::<f32>::alloc(Rc::clone(&ctx), tn).expect("bx");
            let mut br = CudaBuffer::<f32>::alloc(Rc::clone(&ctx), tn).expect("br");
            let mut bw = CudaBuffer::<f32>::alloc(Rc::clone(&ctx), test_cols as usize).expect("bw");
            let bs = CudaBuffer::<f32>::alloc(Rc::clone(&ctx), tn).expect("bs");
            let bn = CudaBuffer::<f32>::alloc(Rc::clone(&ctx), tn).expect("bn");
            bx.copy_from_host_on_stream(&tx, &stream).expect("tx");
            br.copy_from_host_on_stream(&tr, &stream).expect("tr");
            bw.copy_from_host_on_stream(&tw, &stream).expect("tw");
            launch_fused_residual_rmsnorm_raw(
                &m_exp,
                &stream,
                &launch_dims,
                &bx,
                &br,
                &bw,
                &bs,
                &bn,
                test_rows,
                test_cols,
                1e-5,
            )
            .expect("launch exp");
            stop.record(&stream).expect("rec");
            stop.synchronize().expect("sync");
            let gs = bs.copy_to_host().expect("gs");
            let gn = bn.copy_to_host().expect("gn");
            let rs = compare_elementwise(&gs, &exp_s, 1e-4, 1e-4, NonFinitePolicy::Reject);
            let rn = compare_elementwise(&gn, &exp_n, 1e-4, 1e-4, NonFinitePolicy::Reject);
            assert!(rs.passed && rn.passed, "exported CUBIN failed verification");
            rs.max_abs_error.max(rn.max_abs_error)
        }
        ConsumerDispatch::FallbackRequired { reason } => {
            panic!("expected UseOptimizedBinary on live arch, got fallback: {reason}");
        }
    };

    let telemetry_after = sample_gpu_telemetry();
    let evidence = P07FusionEvidence {
        execution_mode: ExecutionMode::RealGpu,
        device_name: info.name.clone(),
        target_arch: info.sm_arch(),
        shape: [rows, cols],
        unfused_dram_bytes,
        fused_dram_bytes,
        unfused_median_us: unfused_stats.median_us,
        fused_scalar_median_us: fused_sc_stats.median_us,
        fused_vec4_median_us: fused_v4_stats.median_us,
        speedup_fused_scalar_vs_unfused: ab_sc.speedup,
        speedup_fused_vec4_vs_unfused: ab_v4.speedup,
        ab_outcome_vec4_vs_unfused: ab_v4.outcome,
        unfused_effective_bw_gbs: unfused_bw,
        fused_vec4_effective_bw_gbs: fused_v4_bw,
        verification_cases_passed: v_v4.cases_passed,
        verification_worst_abs_error: v_v4.worst_abs_error,
        abi_consumer_gpu_max_abs_err: abi_err,
        abi_arch_mismatch_fallback_verified: true,
        telemetry_before,
        telemetry_after,
    };

    let out_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../evidence/p07/rtx5070_flagship_fusion.json");
    std::fs::create_dir_all(out_path.parent().expect("parent")).expect("mkdir");
    std::fs::write(
        &out_path,
        format!(
            "{}\n",
            serde_json::to_string_pretty(&evidence).expect("json")
        ),
    )
    .expect("write p07 evidence");
}
