use kernelx_profile::{analyze_roofline, parse_ncu_csv_report, BottleneckKind, RooflineCeiling};

#[test]
fn roofline_classifies_memory_bound_rmsnorm_and_compute_bound_gemm() {
    // Example illustrative ceiling (measured vector_add BW ~300 GB/s, peak FP32 ~15000 GFLOP/s)
    let ceiling = RooflineCeiling {
        peak_fp32_gflops: 15_000.0,
        peak_memory_bandwidth_gbs: 300.0,
    };

    // RMSNorm 128x4096: ~4.21 MB, ~2.10 MFLOPs -> AI ~0.50 FLOP/B < ridge 50 FLOP/B -> MemoryBound
    let rms = analyze_roofline("rmsnorm_128x4096", 4_210_688, 2_097_152, 20.0, ceiling)
        .expect("roofline rms");
    assert_eq!(rms.bottleneck, BottleneckKind::MemoryBandwidthBound);
    assert!((rms.ridge_point_flop_per_byte - 50.0).abs() < 1e-6);
    assert!(rms.achieved_bandwidth_gbs > 200.0);

    // Dense GEMM 2048x2048x2048: 2*2048^3 FLOPs = 17.18 GFLOPs, 3*2048^2*4 = 50.3 MB -> AI ~341 > 50 -> ComputeBound
    let gemm = analyze_roofline("gemm_2048", 50_331_648, 17_179_869_184, 1500.0, ceiling)
        .expect("roofline gemm");
    assert_eq!(gemm.bottleneck, BottleneckKind::ComputeBound);
}

#[test]
fn parses_nsight_compute_csv_metrics() {
    let sample_csv = "\
==PROF== Connected to process 1234
\"Kernel Name\",\"Metric Name\",\"Metric Unit\",\"Metric Value\"
\"rmsnorm_rowwise_f32\",\"dram__throughput.avg.pct_of_peak_sustained_elapsed\",\"%\",\"74.35\"
\"rmsnorm_rowwise_f32\",\"sm__warps_active.avg.pct_of_peak_sustained_active\",\"%\",\"62.10\"
";
    let rows = parse_ncu_csv_report(sample_csv).expect("parse ncu csv");
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].kernel_name, "rmsnorm_rowwise_f32");
    assert!((rows[0].metric_value - 74.35).abs() < 1e-6);
    assert!((rows[1].metric_value - 62.10).abs() < 1e-6);
}
