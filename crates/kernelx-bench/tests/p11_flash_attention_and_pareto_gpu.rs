//! Live RTX 5070 (`sm_120`) Phase P11 Research Study:
//! FlashAttention-style single-pass online softmax attention (non-causal & causal) verified
//! against exact `f64` attention + HBM savings + KernelBench adapter + 2D Pareto frontier.

use kernelx_bench::{
    achieved_gflops, benchmark_cuda_kernel, sample_gpu_telemetry, BenchmarkConfig, ThermalTelemetry,
};
use kernelx_core::{ExecutionMode, ResourceLimits};
use kernelx_cuda::{
    compile_cuda_for_device, launch_flash_attention_small_raw, CudaBuffer, CudaContext, CudaEvent,
    CudaModule, CudaStream,
};
use kernelx_search::{
    compute_pareto_frontier, CandidateGenome, ParetoPoint, ReductionKind, SearchOp,
};
use kernelx_verify::compare_elementwise;
use kernelx_workload::kernelbench::KernelBenchTaskSpec;
use kernelx_workload::reference::ref_scaled_dot_product_attention_f32;
use kernelx_workload::registry::DeterministicRng;
use kernelx_workload::NonFinitePolicy;
use serde::Serialize;
use std::path::PathBuf;
use std::rc::Rc;

#[derive(Debug, Serialize)]
struct AttentionRunRecord {
    seq_len: u32,
    head_dim: u32,
    causal: bool,
    median_us: f64,
    achieved_gflops: f64,
    materialized_score_bytes_saved: u64,
    max_abs_err_vs_f64: f64,
    passed: bool,
}

#[derive(Debug, Serialize)]
struct P11Evidence {
    execution_mode: ExecutionMode,
    device_name: String,
    target_arch: String,
    attention_runs: Vec<AttentionRunRecord>,
    kernelbench_adapter_validated_id: String,
    pareto_demo_frontier_len: usize,
    telemetry_before: ThermalTelemetry,
    telemetry_after: ThermalTelemetry,
}

#[test]
#[ignore = "requires live CUDA GPU"]
fn p11_live_rtx5070_flash_attention_kernelbench_and_pareto() {
    let ctx = CudaContext::new(0, ResourceLimits::default()).expect("CUDA ctx");
    let info = ctx.device_info().clone();
    let telemetry_before = sample_gpu_telemetry();

    let src = include_str!("../../../kernels/cuda/flash_attention_small.cu");
    let compiled = compile_cuda_for_device(
        src,
        "flash_attention_small.cu",
        &info,
        &["--restrict"],
        &ResourceLimits::default(),
    )
    .expect("compile flash attention");
    let module = CudaModule::load_image(Rc::clone(&ctx), &compiled.image).expect("load module");

    let mut rng = DeterministicRng::seeded(0x1111_0001);
    let mut attention_runs = Vec::new();
    let cfg = BenchmarkConfig {
        warmup_iterations: 10,
        measured_iterations: 50,
        launches_per_sample: 3,
    };

    for &(seq_len, head_dim, causal) in &[
        (64_u32, 64_u32, false),
        (64, 64, true),
        (256, 64, true),
        (512, 64, true),
    ] {
        let n = (seq_len as usize) * (head_dim as usize);
        let q: Vec<f32> = (0..n).map(|_| rng.next_f32_in_range(-1.0, 1.0)).collect();
        let k: Vec<f32> = (0..n).map(|_| rng.next_f32_in_range(-1.0, 1.0)).collect();
        let v: Vec<f32> = (0..n).map(|_| rng.next_f32_in_range(-1.0, 1.0)).collect();

        let expected = ref_scaled_dot_product_attention_f32(
            &q,
            &k,
            &v,
            seq_len as usize,
            head_dim as usize,
            causal,
        )
        .expect("ref attention");

        let mut dq = CudaBuffer::<f32>::alloc(Rc::clone(&ctx), n).expect("dq");
        let mut dk = CudaBuffer::<f32>::alloc(Rc::clone(&ctx), n).expect("dk");
        let mut dv = CudaBuffer::<f32>::alloc(Rc::clone(&ctx), n).expect("dv");
        let dout = CudaBuffer::<f32>::alloc(Rc::clone(&ctx), n).expect("dout");
        dq.copy_from_host(&q).expect("q");
        dk.copy_from_host(&k).expect("k");
        dv.copy_from_host(&v).expect("v");

        // Verify numerically first!
        let stream = CudaStream::new(Rc::clone(&ctx)).expect("s");
        let stop = CudaEvent::new(Rc::clone(&ctx)).expect("e");
        launch_flash_attention_small_raw(
            &module, &stream, &dq, &dk, &dv, &dout, seq_len, head_dim, causal,
        )
        .expect("launch");
        stop.record(&stream).expect("r");
        stop.synchronize().expect("sync");
        let got = dout.copy_to_host().expect("got");
        let rep = compare_elementwise(&got, &expected, 1e-4, 1e-4, NonFinitePolicy::Reject);
        assert!(
            rep.passed,
            "flash attention mismatch seq={seq_len} causal={causal}: {:?}",
            rep.failure_detail
        );

        // Effective FLOPs: ~4 * seq^2 * d (divided by 2 if causal)
        let active_pairs = if causal {
            u64::from(seq_len) * (u64::from(seq_len) + 1) / 2
        } else {
            u64::from(seq_len) * u64::from(seq_len)
        };
        let flops = 4 * active_pairs * u64::from(head_dim);
        let qkv_bytes = 4 * (n as u64) * 4;
        // Standard attention writes+reads N*N FP32 matrix S/P (~2 * 4 * N^2 bytes).
        let saved_bytes = 2 * 4 * u64::from(seq_len) * u64::from(seq_len);

        let b = benchmark_cuda_kernel(
            &ctx,
            format!("fa_{seq_len}_c{causal}"),
            cfg,
            qkv_bytes,
            flops,
            |s| {
                launch_flash_attention_small_raw(
                    &module, s, &dq, &dk, &dv, &dout, seq_len, head_dim, causal,
                )
            },
        )
        .expect("bench fa");

        let gflops = achieved_gflops(flops, b.kernel_only_stats.median_us);
        println!(
            "P11 FLASH-ATTN [N={seq_len}, d={head_dim}, causal={causal}]: median={:.1}us ({:.1} GFLOP/s, saved={} KB HBM, max_err={:.2e})",
            b.kernel_only_stats.median_us,
            gflops,
            saved_bytes / 1024,
            rep.max_abs_error
        );
        attention_runs.push(AttentionRunRecord {
            seq_len,
            head_dim,
            causal,
            median_us: b.kernel_only_stats.median_us,
            achieved_gflops: gflops,
            materialized_score_bytes_saved: saved_bytes,
            max_abs_err_vs_f64: rep.max_abs_error,
            passed: rep.passed,
        });
    }

    // Validate KernelBench declarative JSON adapter + fail-closed code rejection.
    let kb_json = include_str!("../../../workloads/kernelbench_rmsnorm_l1.json");
    let kb_task = KernelBenchTaskSpec::parse_json(kb_json).expect("kb parse");
    let wl = kb_task.to_workload_spec();
    wl.validate(&ResourceLimits::default()).expect("kb valid");
    let bad_kb = r#"{"schema_version":1,"level":1,"task_id":1,"problem_name":"x","operator":"rms_norm","shape":[4,4],"dtype":"fp32","notes":"","python_code":"import os"}"#;
    assert!(KernelBenchTaskSpec::parse_json(bad_kb).is_err());

    // 2D Pareto archive check from real P06/P07 style trade-off points (latency vs shared memory).
    let g_warp = CandidateGenome {
        op: SearchOp::FusedResidualRmsNorm,
        block_threads: 256,
        vector_width: 4,
        reduction: ReductionKind::WarpShuffle,
        unroll_factor: 2,
        rows_per_block: 1,
        use_fast_math: false,
    };
    let g_tree = CandidateGenome {
        op: SearchOp::FusedResidualRmsNorm,
        block_threads: 128,
        vector_width: 4,
        reduction: ReductionKind::SharedTree,
        unroll_factor: 4,
        rows_per_block: 2,
        use_fast_math: false,
    };
    let frontier = compute_pareto_frontier(&[
        ParetoPoint {
            candidate_id: g_warp.candidate_id(),
            genome: g_warp,
            median_us: 397.4,
            secondary_metric: f64::from(g_warp.shared_mem_bytes()),
            secondary_label: "shared_mem_bytes".to_string(),
        },
        ParetoPoint {
            candidate_id: g_tree.candidate_id(),
            genome: g_tree,
            median_us: 395.8,
            secondary_metric: f64::from(g_tree.shared_mem_bytes()),
            secondary_label: "shared_mem_bytes".to_string(),
        },
    ]);
    // Neither dominates: WarpShuffle uses 128B smem (397.4us) while SharedTree is slightly faster (395.8us) at 512B smem!
    assert_eq!(frontier.len(), 2);

    let telemetry_after = sample_gpu_telemetry();
    let ev = P11Evidence {
        execution_mode: ExecutionMode::RealGpu,
        device_name: info.name.clone(),
        target_arch: info.sm_arch(),
        attention_runs,
        kernelbench_adapter_validated_id: wl.id,
        pareto_demo_frontier_len: frontier.len(),
        telemetry_before,
        telemetry_after,
    };
    let out_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../evidence/p11/rtx5070_attention_and_pareto.json");
    std::fs::create_dir_all(out_path.parent().expect("parent")).expect("mkdir");
    std::fs::write(
        &out_path,
        format!("{}\n", serde_json::to_string_pretty(&ev).expect("json")),
    )
    .expect("write p11 evidence");
}
