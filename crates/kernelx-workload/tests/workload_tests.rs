use std::path::PathBuf;

use kernelx_core::{DType, KernelxError, ResourceLimits, Shape};
use kernelx_workload::{
    parse_workload_json, parse_workload_yaml, InputDomain, MemoryLayout, NonFinitePolicy,
    OperatorKind, TensorMeta, WorkloadSpec,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

fn valid_rmsnorm_spec() -> WorkloadSpec {
    WorkloadSpec {
        schema_version: 1,
        id: "rmsnorm_128x4096_fp16".to_string(),
        op: OperatorKind::RmsNorm,
        semantic_version: "1.0.0".to_string(),
        shape: vec![128, 4096],
        dtype: DType::Fp16,
        accumulation: DType::Fp32,
        layout: MemoryLayout::ContiguousRowMajor,
        strides: None,
        epsilon: Some(1e-5),
        domain: InputDomain {
            min_value: -10.0,
            max_value: 10.0,
            non_finite: NonFinitePolicy::Reject,
            require_non_empty: true,
        },
        reference_id: "cpu_f64_rmsnorm_v1".to_string(),
        test_suite_id: "rmsnorm_v1".to_string(),
    }
}

#[test]
fn contiguous_and_strided_tensor_metadata_compute_checked_offsets_and_spans() {
    let shape = Shape::new(vec![3, 4]).expect("valid 2D shape");
    let contig = TensorMeta::contiguous("x", shape.clone(), DType::Fp32).expect("contiguous");
    assert_eq!(contig.strides(), &[4, 1]);
    assert_eq!(contig.element_count().expect("elems"), 12);
    assert_eq!(contig.byte_size().expect("bytes"), 48);
    assert_eq!(contig.span_elements().expect("span"), 12);
    assert_eq!(contig.span_bytes().expect("span bytes"), 48);
    assert_eq!(contig.offset_of(&[2, 3]).expect("offset"), 11);

    // Padded row-major stride [8, 1] has logical 12 elements but 20-element (80-byte) span
    let padded = TensorMeta::strided("x_pad", shape, DType::Fp32, vec![8, 1]).expect("padded");
    assert_eq!(padded.span_elements().expect("span"), 20);
    assert_eq!(padded.span_bytes().expect("span bytes"), 80);
    assert_eq!(padded.offset_of(&[2, 3]).expect("offset"), 19);
    assert!(padded.offset_of(&[3, 0]).is_err());
}

#[test]
fn rejects_zero_overlapping_mismatched_and_overflowing_strides() {
    let shape = Shape::new(vec![3, 4]).expect("valid shape");

    // Wrong rank
    assert!(matches!(
        TensorMeta::strided("bad_rank", shape.clone(), DType::Fp32, vec![1]),
        Err(KernelxError::InvalidStride { .. })
    ));

    // Zero stride (silent aliasing hazard)
    assert!(matches!(
        TensorMeta::strided("zero_stride", shape.clone(), DType::Fp32, vec![0, 1]),
        Err(KernelxError::InvalidStride { .. })
    ));

    // Overlapping rows (row stride 2 < cols 4)
    assert!(matches!(
        TensorMeta::strided("overlap", shape.clone(), DType::Fp32, vec![2, 1]),
        Err(KernelxError::InvalidStride { .. })
    ));

    // Overflowing span calculation
    let huge = TensorMeta::strided("huge", shape, DType::Fp32, vec![u64::MAX / 2, 1]);
    assert!(matches!(huge, Err(KernelxError::ArithmeticOverflow { .. })));
}

#[test]
fn validates_workload_spec_and_rejects_unsupported_dtype_and_bad_epsilon() {
    let limits = ResourceLimits::default();
    let spec = valid_rmsnorm_spec();
    let validated = spec.validate(&limits).expect("valid rmsnorm spec");
    assert_eq!(validated.required_allocation_bytes, 128 * 4096 * 2);

    // Unsupported integer dtype for RMSNorm
    let mut bad_dtype = valid_rmsnorm_spec();
    bad_dtype.dtype = DType::Int8;
    assert!(matches!(
        bad_dtype.validate(&limits),
        Err(KernelxError::UnsupportedDType { .. })
    ));

    // Unsupported fp16 accumulation precision (must be fp32 or fp64)
    let mut bad_acc = valid_rmsnorm_spec();
    bad_acc.accumulation = DType::Fp16;
    assert!(matches!(
        bad_acc.validate(&limits),
        Err(KernelxError::UnsupportedDType { .. })
    ));

    // Missing or non-positive epsilon for RMSNorm
    let mut bad_eps = valid_rmsnorm_spec();
    bad_eps.epsilon = Some(0.0);
    assert!(matches!(
        bad_eps.validate(&limits),
        Err(KernelxError::InvalidWorkload { .. })
    ));

    // Wrong rank for row-wise RMSNorm (requires 2D [rows, cols])
    let mut bad_rank = valid_rmsnorm_spec();
    bad_rank.shape = vec![4096];
    assert!(matches!(
        bad_rank.validate(&limits),
        Err(KernelxError::InvalidShape { .. })
    ));

    // Exceeding VRAM budget rejected cleanly
    let mut too_big = valid_rmsnorm_spec();
    too_big.shape = vec![65_536, 32_768]; // 4 GiB in fp16 > 1 GiB default limit
    assert!(matches!(
        too_big.validate(&limits),
        Err(KernelxError::LimitExceeded { .. })
    ));

    // Overflowing shape rejected cleanly
    let mut overflow = valid_rmsnorm_spec();
    overflow.shape = vec![1_000_000_000_000, 1_000_000_000_000];
    assert!(matches!(
        overflow.validate(&limits),
        Err(KernelxError::ArithmeticOverflow { .. })
    ));
}

#[test]
fn validates_input_domain_and_non_finite_policy() {
    let domain = InputDomain {
        min_value: -5.0,
        max_value: 5.0,
        non_finite: NonFinitePolicy::Reject,
        require_non_empty: true,
    };
    assert!(domain.validate().is_ok());
    assert!(domain.check_value(0.0).is_ok());
    assert!(domain.check_value(5.0).is_ok());
    assert!(domain.check_value(5.1).is_err());
    assert!(domain.check_value(f64::NAN).is_err());
    assert!(domain.check_value(f64::INFINITY).is_err());

    let inverted = InputDomain {
        min_value: 10.0,
        max_value: -1.0,
        non_finite: NonFinitePolicy::Reject,
        require_non_empty: true,
    };
    assert!(matches!(
        inverted.validate(),
        Err(KernelxError::InvalidWorkload { .. })
    ));
}

#[test]
fn parses_repo_yaml_workload_and_rejects_malformed_or_unknown_fields() {
    let yaml_path = repo_root().join("workloads").join("rmsnorm_small.yaml");
    let yaml_text = std::fs::read_to_string(&yaml_path).expect("read rmsnorm_small.yaml");
    let spec = parse_workload_yaml(&yaml_text).expect("valid yaml parses");
    let validated = spec
        .validate(&ResourceLimits::default())
        .expect("repo workload must validate");
    assert_eq!(validated.spec.op, OperatorKind::RmsNorm);
    assert_eq!(validated.primary_tensor.shape().dims(), &[128, 4096]);
    assert_eq!(validated.primary_tensor.dtype(), DType::Fp16);

    // Unknown field typo (`epsiln`) rejected fail-closed
    let typo_yaml = yaml_text.replace("epsilon:", "epsiln:");
    assert!(parse_workload_yaml(&typo_yaml).is_err());

    // Unsupported dtype string rejected fail-closed
    let bad_dtype_yaml = yaml_text.replace("dtype: fp16", "dtype: fp4_magic");
    assert!(parse_workload_yaml(&bad_dtype_yaml).is_err());

    // Malformed JSON rejected fail-closed
    assert!(matches!(
        parse_workload_json("{ broken json"),
        Err(KernelxError::Json { .. })
    ));

    // Malformed YAML with tab indentation rejected fail-closed
    assert!(parse_workload_yaml("schema_version: 1\n\tbad_tab: true\n").is_err());
}
