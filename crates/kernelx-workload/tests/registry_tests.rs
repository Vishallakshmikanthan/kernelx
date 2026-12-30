use kernelx_core::{DType, ResourceLimits};
use kernelx_workload::registry::{
    generate_deterministic_fixture, DeterministicRng, MaskPolicy, TolerancePolicy, WorkloadRegistry,
};
use kernelx_workload::OperatorKind;

#[test]
fn tolerance_policy_scales_by_dtype_and_operator() {
    let va_fp32 = TolerancePolicy::for_workload(OperatorKind::VectorAdd, DType::Fp32, DType::Fp32)
        .expect("va fp32");
    let rms_fp16 = TolerancePolicy::for_workload(OperatorKind::RmsNorm, DType::Fp16, DType::Fp32)
        .expect("rms fp16");
    let rms_bf16 = TolerancePolicy::for_workload(OperatorKind::RmsNorm, DType::Bf16, DType::Fp32)
        .expect("rms bf16");

    assert!(va_fp32.atol < rms_fp16.atol);
    assert!(rms_fp16.atol < rms_bf16.atol);
    assert!(!rms_bf16.rationale.is_empty());
    assert_eq!(va_fp32.mask_policy, MaskPolicy::None);
}

#[test]
fn standard_registry_contains_valid_core_workloads() {
    let reg = WorkloadRegistry::standard();
    let specs = reg.list();
    assert!(specs.len() >= 5);

    let limits = ResourceLimits::default();
    for spec in specs {
        assert!(
            spec.validate(&limits).is_ok(),
            "standard workload {} must validate",
            spec.id
        );
    }

    assert!(reg.get("vector_add_1023_fp32").is_some());
    assert!(reg.get("softmax_32x127_fp32").is_some());
    assert!(reg.get("rmsnorm_32x127_fp32").is_some());
    assert!(reg.get("swiglu_128x1024_fp32").is_some());
}

#[test]
fn deterministic_rng_and_fixture_generator_are_bit_reproducible() {
    let mut r1 = DeterministicRng::seeded(1729);
    let mut r2 = DeterministicRng::seeded(1729);
    let mut r3 = DeterministicRng::seeded(1730);
    let seq1: Vec<u64> = (0..8).map(|_| r1.next_u64()).collect();
    let seq2: Vec<u64> = (0..8).map(|_| r2.next_u64()).collect();
    let seq3: Vec<u64> = (0..8).map(|_| r3.next_u64()).collect();
    assert_eq!(seq1, seq2);
    assert_ne!(seq1, seq3);

    let reg = WorkloadRegistry::standard();
    let spec = reg.get("rmsnorm_32x127_fp32").expect("rmsnorm spec");
    let validated = spec.validate(&ResourceLimits::default()).expect("valid");

    let f1 = generate_deterministic_fixture(&validated, 42).expect("fixture 1");
    let f2 = generate_deterministic_fixture(&validated, 42).expect("fixture 2");
    let f3 = generate_deterministic_fixture(&validated, 43).expect("fixture 3");
    assert_eq!(f1.canonical_sha256, f2.canonical_sha256);
    assert_ne!(f1.canonical_sha256, f3.canonical_sha256);
    assert_eq!(f1.expected_output.len(), 32 * 127);
    assert!(f1.expected_output.iter().all(|v| v.is_finite()));
}
