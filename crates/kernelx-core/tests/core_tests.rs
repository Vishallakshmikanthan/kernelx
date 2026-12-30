use kernelx_core::{
    CandidateId, CheckStatus, DType, ExecutionMode, KernelxError, LaunchDims, ResourceLimits,
    RunId, Sha256Digest, Shape,
};

#[test]
fn rejects_empty_and_zero_dimension_shapes() {
    let empty = Shape::new(vec![]);
    assert!(matches!(empty, Err(KernelxError::InvalidShape { .. })));

    let zero = Shape::new(vec![128, 0, 64]);
    assert!(matches!(zero, Err(KernelxError::InvalidShape { .. })));

    let valid = Shape::new(vec![128, 4096]).expect("valid 2D shape");
    assert_eq!(valid.dims(), &[128, 4096]);
    assert_eq!(valid.element_count().expect("elements"), 524_288);
    assert_eq!(valid.byte_size(DType::Fp32).expect("fp32 bytes"), 2_097_152);
    assert_eq!(valid.byte_size(DType::Fp16).expect("fp16 bytes"), 1_048_576);
    assert_eq!(valid.byte_size(DType::Fp64).expect("fp64 bytes"), 4_194_304);
}

#[test]
fn detects_element_count_and_byte_size_overflow() {
    let huge = Shape::new(vec![1_000_000_000_000, 1_000_000_000_000]).expect("positive dims");
    assert!(matches!(
        huge.element_count(),
        Err(KernelxError::ArithmeticOverflow {
            operation: "shape_element_count"
        })
    ));

    let byte_overflow = Shape::new(vec![u64::MAX / 2]).expect("positive dim");
    assert!(matches!(
        byte_overflow.byte_size(DType::Fp32),
        Err(KernelxError::ArithmeticOverflow {
            operation: "tensor_byte_size"
        })
    ));
}

#[test]
fn enforces_allocation_memory_budget_limit() {
    let limits = ResourceLimits::default(); // 1024 MiB cap
    let ok_shape = Shape::new(vec![128, 4096]).expect("valid shape");
    assert_eq!(
        limits
            .validate_tensor_allocation(&ok_shape, DType::Fp32)
            .expect("2 MiB fits"),
        2_097_152
    );

    let too_big = Shape::new(vec![32_768, 16_384]).expect("valid shape"); // 2048 MiB in fp32
    assert!(matches!(
        limits.validate_tensor_allocation(&too_big, DType::Fp32),
        Err(KernelxError::LimitExceeded {
            resource: "device_memory_bytes",
            ..
        })
    ));
}

#[test]
fn enforces_cuda_launch_dimension_bounds_and_source_size() {
    let limits = ResourceLimits::default();

    let valid = LaunchDims {
        grid: [3, 1, 1],
        block: [256, 1, 1],
        shared_mem_bytes: 16 * 1024,
    };
    assert_eq!(limits.validate_launch_dims(&valid).expect("valid"), 768);

    let zero_grid = LaunchDims {
        grid: [0, 1, 1],
        block: [128, 1, 1],
        shared_mem_bytes: 0,
    };
    assert!(matches!(
        limits.validate_launch_dims(&zero_grid),
        Err(KernelxError::InvalidLaunchDims { .. })
    ));

    let too_many_threads = LaunchDims {
        grid: [1, 1, 1],
        block: [32, 64, 1], // 2048 > 1024
        shared_mem_bytes: 0,
    };
    assert!(matches!(
        limits.validate_launch_dims(&too_many_threads),
        Err(KernelxError::LimitExceeded {
            resource: "threads_per_block",
            ..
        })
    ));

    let too_much_smem = LaunchDims {
        grid: [1, 1, 1],
        block: [256, 1, 1],
        shared_mem_bytes: 64 * 1024, // 64 KiB > 48 KiB portable default cap
    };
    assert!(matches!(
        limits.validate_launch_dims(&too_much_smem),
        Err(KernelxError::LimitExceeded {
            resource: "shared_mem_per_block_bytes",
            ..
        })
    ));

    assert!(limits.validate_source_size(1024).is_ok());
    assert!(matches!(
        limits.validate_source_size(limits.max_source_bytes + 1),
        Err(KernelxError::LimitExceeded {
            resource: "source_bytes",
            ..
        })
    ));
}

#[test]
fn sha256_digest_matches_known_nist_vector_and_rejects_corruption() {
    let empty = Sha256Digest::of_bytes(b"");
    assert_eq!(
        empty.as_str(),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );

    let abc = Sha256Digest::of_bytes(b"abc");
    assert_eq!(
        abc.as_str(),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );

    abc.verify_bytes("abc.txt", b"abc")
        .expect("identical bytes must verify");
    assert!(matches!(
        abc.verify_bytes("abc.txt", b"abd"),
        Err(KernelxError::DigestMismatch { .. })
    ));

    let parsed =
        Sha256Digest::parse_hex("BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD")
            .expect("uppercase hex should normalize");
    assert_eq!(parsed, abc);

    assert!(matches!(
        Sha256Digest::parse_hex("not-a-sha256"),
        Err(KernelxError::InvalidDigest { .. })
    ));
}

#[test]
fn validates_ids_and_canonical_status_serialization() {
    let run = RunId("run_2026_12_30-01".to_string());
    let cand = CandidateId("cand-001".to_string());
    assert_eq!(run.0, "run_2026_12_30-01");
    assert_eq!(cand.0, "cand-001");

    assert_eq!(
        serde_json::to_string(&ExecutionMode::CpuProbeOnly).expect("serialize mode"),
        "\"cpu_probe_only\""
    );
    assert_eq!(
        serde_json::to_string(&CheckStatus::Blocked).expect("serialize status"),
        "\"BLOCKED\""
    );
}

#[test]
fn kernelx_core_manifest_has_no_forbidden_dependencies() {
    let manifest = include_str!("../Cargo.toml");
    let deps_section = manifest
        .split("[dependencies]")
        .nth(1)
        .expect("[dependencies] section must exist")
        .split('[')
        .next()
        .unwrap_or("");

    let forbidden = [
        "cuda",
        "nvrtc",
        "nvml",
        "rusqlite",
        "sqlx",
        "tokio",
        "kernelx-hardware",
        "kernelx-cli",
        "kernelx-cuda",
    ];
    for banned in forbidden {
        assert!(
            !deps_section.contains(banned),
            "kernelx-core must NOT depend on `{banned}` (ADR-0002 DAG violation)"
        );
    }
}
