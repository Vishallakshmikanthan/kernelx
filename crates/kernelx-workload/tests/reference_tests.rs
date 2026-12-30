use std::path::PathBuf;

use kernelx_core::schema::{
    load_and_verify_fixture_manifest, load_verified_json_with_digest, RmsNormFixture,
    SoftmaxFixture, VectorAddFixture,
};
use kernelx_core::KernelxError;
use kernelx_workload::kernelbench::KernelBenchTaskSpec;
use kernelx_workload::reference::{
    ref_dequant_group_int8_f32, ref_dequant_packed_int4_f32, ref_fused_elementwise_f32,
    ref_fused_residual_rmsnorm_f32, ref_rmsnorm_rowwise_f32, ref_scaled_dot_product_attention_f32,
    ref_softmax_rowwise_f32, ref_swiglu_f32, ref_vector_add_f32, sum_f32_vs_f64,
};
use kernelx_workload::NonFinitePolicy;

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates")
        .parent()
        .expect("repo root")
        .join("tests")
        .join("fixtures")
}

#[test]
fn reference_operators_match_all_p00_verified_fixtures() {
    let dir = fixtures_dir();
    let manifest = load_and_verify_fixture_manifest(&dir).expect("manifest");

    // 1. Vector add
    let va_meta = manifest
        .fixtures
        .iter()
        .find(|f| f.id == "vector_add_small")
        .expect("va");
    let va: VectorAddFixture =
        load_verified_json_with_digest(&dir.join(&va_meta.path), &va_meta.sha256, "va")
            .expect("load va");
    let va_out = ref_vector_add_f32(&va.a, &va.b, NonFinitePolicy::Reject).expect("ref va");
    assert_eq!(va_out.len(), va.expected_c.len());
    for (got, exp) in va_out.iter().zip(va.expected_c.iter()) {
        assert!(f64::from((got - exp).abs()) <= va.atol);
    }

    // 2. Softmax
    let sm_meta = manifest
        .fixtures
        .iter()
        .find(|f| f.id == "softmax_small")
        .expect("sm");
    let sm: SoftmaxFixture =
        load_verified_json_with_digest(&dir.join(&sm_meta.path), &sm_meta.sha256, "sm")
            .expect("load sm");
    let sm_out = ref_softmax_rowwise_f32(&sm.input, 1, 4, NonFinitePolicy::Reject).expect("ref sm");
    for (got, exp) in sm_out.iter().zip(sm.expected_output.iter()) {
        assert!(f64::from((got - exp).abs()) <= sm.atol);
    }

    // 3. RMSNorm
    let rms_meta = manifest
        .fixtures
        .iter()
        .find(|f| f.id == "rmsnorm_small")
        .expect("rms");
    let rms: RmsNormFixture =
        load_verified_json_with_digest(&dir.join(&rms_meta.path), &rms_meta.sha256, "rms")
            .expect("load rms");
    let rms_out = ref_rmsnorm_rowwise_f32(
        &rms.input,
        &rms.weight,
        1,
        4,
        rms.epsilon,
        NonFinitePolicy::Reject,
    )
    .expect("ref rms");
    for (got, exp) in rms_out.iter().zip(rms.expected_output.iter()) {
        assert!(f64::from((got - exp).abs()) <= rms.atol);
    }
}

#[test]
fn stable_softmax_handles_extreme_logits_without_overflow() {
    let input = vec![1000.0_f32, 1001.0, 999.0, -1000.0, -999.0, -1001.0];
    let out = ref_softmax_rowwise_f32(&input, 2, 3, NonFinitePolicy::Reject).expect("stable");
    assert!(out.iter().all(|v| v.is_finite() && *v >= 0.0));

    // Row 0: [1000, 1001, 999] -> shifted [-1, 0, -2]
    let sum0: f64 = out[0..3].iter().map(|&v| f64::from(v)).sum();
    assert!((sum0 - 1.0).abs() < 1e-6);
    assert!((out[0] - 0.244_728_47).abs() < 1e-6);
    assert!((out[1] - 0.665_240_96).abs() < 1e-6);
    assert!((out[2] - 0.090_030_57).abs() < 1e-6);

    // Row 1: [-1000, -999, -1001] has identical relative offsets -> identical probabilities!
    for j in 0..3 {
        assert!((out[j] - out[3 + j]).abs() < 1e-6);
    }
}

#[test]
fn fused_elementwise_and_swiglu_match_analytical_values() {
    // silu(0) = 0, silu(1) = 1 / (1 + e^-1) = 0.73105858, silu(-1) = -0.26894142
    let a = vec![1.0_f32, 2.0, -1.0];
    let b = vec![0.0_f32, 0.5, 2.0];
    let c = vec![0.0_f32, 0.0, 1.0]; // a*b + c = [0.0, 1.0, -1.0]
    let y = ref_fused_elementwise_f32(&a, &b, &c, NonFinitePolicy::Reject).expect("fused");
    assert!((y[0] - 0.0).abs() < 1e-6);
    assert!((y[1] - 0.731_058_6).abs() < 1e-6);
    assert!((y[2] - (-0.268_941_42)).abs() < 1e-6);

    let gate = vec![0.0_f32, 1.0, -1.0];
    let up = vec![5.0_f32, 2.0, 4.0];
    let swi = ref_swiglu_f32(&gate, &up, NonFinitePolicy::Reject).expect("swiglu");
    assert!((swi[0] - 0.0).abs() < 1e-6);
    assert!((swi[1] - (2.0 * 0.731_058_6)).abs() < 1e-6);
    assert!((swi[2] - (4.0 * -0.268_941_42)).abs() < 1e-6);
}

#[test]
fn demonstrates_f32_accumulation_drift_vs_f64_reference() {
    // Adding 1.0 five million times in naive f32 stops incrementing at 2^24?
    // Even clearer: 16_777_216.0 + 1.0 in f32 loses the +1.0 completely because ULP(2^24) = 2.0!
    let mut values = Vec::with_capacity(1001);
    values.push(16_777_216.0_f32);
    values.extend(std::iter::repeat_n(1.0_f32, 1000));
    let (naive_f32, accurate_f64) = sum_f32_vs_f64(&values);
    assert_eq!(naive_f32, 16_777_216.0_f32); // lost ALL 1000 additions!
    assert!((accurate_f64 - 16_778_216.0_f64).abs() < 1e-9);
}

#[test]
fn rejects_mismatched_shapes_invalid_epsilon_and_non_finite_inputs() {
    assert!(matches!(
        ref_vector_add_f32(&[1.0, 2.0], &[1.0], NonFinitePolicy::Reject),
        Err(KernelxError::InvalidShape { .. })
    ));
    assert!(matches!(
        ref_vector_add_f32(&[f32::NAN], &[1.0], NonFinitePolicy::Reject),
        Err(KernelxError::InvalidWorkload { .. })
    ));
    assert!(matches!(
        ref_softmax_rowwise_f32(&[1.0, 2.0], 0, 2, NonFinitePolicy::Reject),
        Err(KernelxError::InvalidShape { .. })
    ));
    assert!(matches!(
        ref_rmsnorm_rowwise_f32(&[1.0, 2.0], &[1.0, 1.0], 1, 2, 0.0, NonFinitePolicy::Reject),
        Err(KernelxError::InvalidWorkload { .. })
    ));
    assert!(matches!(
        ref_rmsnorm_rowwise_f32(&[1.0, 2.0], &[1.0], 1, 2, 1e-5, NonFinitePolicy::Reject),
        Err(KernelxError::InvalidShape { .. })
    ));
}

#[test]
fn reference_dequant_int8_int4_and_fused_residual_rmsnorm_match_worked_examples() {
    // Worked example from P09: byte 0xA6 -> lo=6 (-2), hi=10 (+2) * 0.25 -> [-0.5, +0.5].
    let i4 = ref_dequant_packed_int4_f32(&[0xA6], &[0.25], 2, 4).expect("i4");
    assert_eq!(i4, vec![-0.5_f32, 0.5_f32]);

    let i8 = ref_dequant_group_int8_f32(&[-4, 8, -2, 6], &[0.5, 0.25], 2).expect("i8");
    assert_eq!(i8, vec![-2.0_f32, 4.0_f32, -0.5_f32, 1.5_f32]);

    // Worked example from P07: x=[1,-2,3,0], r=[1,2,-1,2], w=[1,1,1,1], eps=1e-5.
    let (sum, norm) = ref_fused_residual_rmsnorm_f32(
        &[1.0, -2.0, 3.0, 0.0],
        &[1.0, 2.0, -1.0, 2.0],
        &[1.0, 1.0, 1.0, 1.0],
        1,
        4,
        1e-5,
        NonFinitePolicy::Reject,
    )
    .expect("fused ref");
    assert_eq!(sum, vec![2.0, 0.0, 2.0, 2.0]);
    assert!((norm[0] - 1.154_698_6_f32).abs() < 1e-5);
    assert_eq!(norm[1], 0.0_f32);
}

#[test]
fn reference_attention_and_kernelbench_adapter_work_and_reject_python_injection() {
    // Worked example from P11: q0=[1,0], k=[[1,0],[2,0]], v=[[10,0],[0,20]], non-causal -> row 0 ~ [3.302, 13.395].
    let q = [1.0_f32, 0.0, 0.0, 1.0];
    let k = [1.0_f32, 0.0, 2.0, 0.0];
    let v = [10.0_f32, 0.0, 0.0, 20.0];
    let out = ref_scaled_dot_product_attention_f32(&q, &k, &v, 2, 2, false).expect("attn");
    assert!((out[0] - 3.302_384_4_f32).abs() < 1e-4);
    assert!((out[1] - 13.395_231_f32).abs() < 1e-4);

    // Causal row 0 attends ONLY to j=0 -> exact v[0] = [10.0, 0.0]!
    let causal_out = ref_scaled_dot_product_attention_f32(&q, &k, &v, 2, 2, true).expect("causal");
    assert!((causal_out[0] - 10.0).abs() < 1e-6);
    assert!(causal_out[1].abs() < 1e-6);

    // KernelBench declarative JSON adapter accepts valid spec and rejects executable Python fields.
    let valid = include_str!("../../../workloads/kernelbench_rmsnorm_l1.json");
    let task = KernelBenchTaskSpec::parse_json(valid).expect("kb valid");
    let spec = task.to_workload_spec();
    assert_eq!(spec.id, "kb_l1_40_rmsnorm_2048x4096_fp32");

    let injected = r#"{"schema_version":1,"level":1,"task_id":1,"problem_name":"p","operator":"rms_norm","shape":[4,4],"dtype":"fp32","notes":"","python_code":"__import__('os').system('id')"}"#;
    assert!(KernelBenchTaskSpec::parse_json(injected).is_err());
}
