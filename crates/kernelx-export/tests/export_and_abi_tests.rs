use kernelx_core::{DType, ExecutionMode, KernelxError};
use kernelx_export::{
    export_verified_bundle, load_and_verify_bundle, BundleExportInput, ConsumerDispatch,
    ExportEvidence, LaunchContract, FERRUM_ABI_VERSION_V1,
};
use tempfile::TempDir;

fn sample_input<'a>() -> BundleExportInput<'a> {
    BundleExportInput {
        operator: "fused_residual_rmsnorm",
        entry_symbol: "fused_residual_rmsnorm_f32",
        target_arch: "sm_120",
        binary_kind: "cubin",
        nvrtc_version: "13.5",
        compiler_flags: vec!["--restrict".to_string()],
        supported_dtypes: vec![DType::Fp32],
        cuda_source: "extern \"C\" __global__ void fused_residual_rmsnorm_f32() {}",
        binary_bytes: b"\x7fELF_FAKE_CUBIN_PAYLOAD_FOR_CPU_ABI_TEST",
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
            execution_mode: ExecutionMode::CpuSimulation,
            device_name: "CPU ABI Unit Test".to_string(),
            verification_cases_passed: 4,
            worst_abs_error: 1.2e-6,
            median_latency_us: 150.0,
            speedup_vs_baseline: 1.32,
            effective_bandwidth_gbs: 350.0,
        },
    }
}

#[test]
fn exports_verifies_dispatches_and_falls_back_cleanly_for_ferrum_abi() {
    let dir = TempDir::new().expect("tempdir");
    let manifest = export_verified_bundle(dir.path(), &sample_input()).expect("export");
    assert_eq!(manifest.abi_version, FERRUM_ABI_VERSION_V1);
    assert!(dir.path().join("manifest.json").exists());
    assert!(dir.path().join("kernel.cu").exists());
    assert!(dir.path().join("kernel.cubin").exists());
    assert!(dir.path().join("BUILD_RECIPE.md").exists());

    // 1. Matching arch + dtype + shape -> UseOptimizedBinary with exact LaunchDims.
    let dispatch =
        load_and_verify_bundle(dir.path(), "sm_120", DType::Fp32, 2048, 4096).expect("load");
    match dispatch {
        ConsumerDispatch::UseOptimizedBinary {
            launch_dims,
            binary_bytes,
            ..
        } => {
            assert_eq!(launch_dims.grid, [2048, 1, 1]);
            assert_eq!(launch_dims.block, [256, 1, 1]);
            assert!(!binary_bytes.is_empty());
        }
        other => panic!("expected UseOptimizedBinary, got {other:?}"),
    }

    // 2. Mismatched GPU arch -> clean FallbackRequired (never mis-launches!).
    let arch_fb =
        load_and_verify_bundle(dir.path(), "sm_89", DType::Fp32, 2048, 4096).expect("arch fb");
    assert!(matches!(arch_fb, ConsumerDispatch::FallbackRequired { .. }));

    // 3. Unsupported dtype -> clean FallbackRequired.
    let dtype_fb =
        load_and_verify_bundle(dir.path(), "sm_120", DType::Fp16, 2048, 4096).expect("dtype fb");
    assert!(matches!(
        dtype_fb,
        ConsumerDispatch::FallbackRequired { .. }
    ));

    // 4. Below minimum cols -> clean FallbackRequired.
    let shape_fb =
        load_and_verify_bundle(dir.path(), "sm_120", DType::Fp32, 1, 2).expect("shape fb");
    assert!(matches!(
        shape_fb,
        ConsumerDispatch::FallbackRequired { .. }
    ));

    // 5. Tampered binary on disk -> hard DigestMismatch failure!
    std::fs::write(dir.path().join("kernel.cubin"), b"CORRUPTED_BINARY").expect("tamper");
    let err = load_and_verify_bundle(dir.path(), "sm_120", DType::Fp32, 2048, 4096);
    assert!(matches!(err, Err(KernelxError::DigestMismatch { .. })));
}

#[test]
fn refuses_to_export_unverified_kernel() {
    let dir = TempDir::new().expect("tempdir");
    let mut bad = sample_input();
    bad.evidence.verification_cases_passed = 0;
    let err = export_verified_bundle(dir.path(), &bad);
    assert!(matches!(err, Err(KernelxError::InvalidWorkload { .. })));
}
