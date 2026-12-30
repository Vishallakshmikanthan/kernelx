use std::path::PathBuf;

use kernelx_core::schema::{
    load_and_verify_benchmark_manifest, load_and_verify_fixture_manifest,
    load_verified_json_with_digest, parse_vector_add_fixture, verify_schema_version,
    RmsNormFixture, SoftmaxFixture, VectorAddFixture, SCHEMA_VERSION_V1,
};
use kernelx_core::{CheckStatus, ExecutionMode, KernelxError};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

#[test]
fn verifies_schema_version_fail_closed() {
    assert!(verify_schema_version("test_record", SCHEMA_VERSION_V1).is_ok());
    assert!(matches!(
        verify_schema_version("test_record", 999),
        Err(KernelxError::SchemaVersionMismatch {
            expected: 1,
            actual: 999,
            ..
        })
    ));
}

#[test]
fn verifies_all_deterministic_fixtures_and_reference_values() {
    let fixtures_dir = repo_root().join("tests").join("fixtures");
    let manifest =
        load_and_verify_fixture_manifest(&fixtures_dir).expect("all valid fixtures must verify");
    assert_eq!(manifest.schema_version, SCHEMA_VERSION_V1);
    assert!(manifest.fixtures.len() >= 3);

    // 1. Vector add mathematical check
    let va_entry = manifest
        .fixtures
        .iter()
        .find(|f| f.id == "vector_add_small")
        .expect("vector_add_small entry");
    let va: VectorAddFixture = load_verified_json_with_digest(
        &fixtures_dir.join(&va_entry.path),
        &va_entry.sha256,
        "vector_add_small",
    )
    .expect("load vector_add_small");
    assert_eq!(va.a.len(), va.b.len());
    assert_eq!(va.a.len(), va.expected_c.len());
    for i in 0..va.a.len() {
        let diff = f64::from((va.a[i] + va.b[i]) - va.expected_c[i]).abs();
        assert!(diff <= va.atol, "vector_add mismatch at index {i}");
    }

    // 2. Softmax probability invariants (non-negative and row sums to 1.0)
    let sm_entry = manifest
        .fixtures
        .iter()
        .find(|f| f.id == "softmax_small")
        .expect("softmax_small entry");
    let sm: SoftmaxFixture = load_verified_json_with_digest(
        &fixtures_dir.join(&sm_entry.path),
        &sm_entry.sha256,
        "softmax_small",
    )
    .expect("load softmax_small");
    assert!(sm
        .expected_output
        .iter()
        .all(|&v| v >= 0.0 && v.is_finite()));
    let row_sum: f64 = sm.expected_output.iter().map(|&v| f64::from(v)).sum();
    assert!((row_sum - 1.0).abs() <= 1e-5, "softmax sum must be ~1.0");

    // 3. RMSNorm finite mathematical sanity check
    let rms_entry = manifest
        .fixtures
        .iter()
        .find(|f| f.id == "rmsnorm_small")
        .expect("rmsnorm_small entry");
    let rms: RmsNormFixture = load_verified_json_with_digest(
        &fixtures_dir.join(&rms_entry.path),
        &rms_entry.sha256,
        "rmsnorm_small",
    )
    .expect("load rmsnorm_small");
    let mean_sq: f64 = rms
        .input
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        / (rms.input.len() as f64);
    let inv_rms = 1.0 / (mean_sq + rms.epsilon).sqrt();
    for i in 0..rms.input.len() {
        let expected = f64::from(rms.input[i]) * f64::from(rms.weight[i]) * inv_rms;
        let diff = (expected - f64::from(rms.expected_output[i])).abs();
        assert!(
            diff <= rms.atol,
            "rmsnorm mismatch at index {i}: diff={diff}"
        );
    }
}

#[test]
fn rejects_corrupted_digest_bad_schema_version_and_malformed_json_fixtures() {
    let fixtures_dir = repo_root().join("tests").join("fixtures");
    let manifest = load_and_verify_fixture_manifest(&fixtures_dir).expect("manifest loads cleanly");
    let va_entry = manifest
        .fixtures
        .iter()
        .find(|f| f.id == "vector_add_small")
        .expect("vector_add_small entry");

    // 1. 1-character tampered file fails with DigestMismatch
    let tampered = load_verified_json_with_digest::<VectorAddFixture>(
        &fixtures_dir.join("corrupted_bad_digest.json"),
        &va_entry.sha256,
        "corrupted_bad_digest",
    );
    assert!(matches!(tampered, Err(KernelxError::DigestMismatch { .. })));

    // 2. Unsupported schema version (999) fails with SchemaVersionMismatch
    let bad_ver_bytes = std::fs::read(fixtures_dir.join("corrupted_bad_schema_version.json"))
        .expect("read bad schema fixture");
    let bad_ver = parse_vector_add_fixture(&bad_ver_bytes);
    assert!(matches!(
        bad_ver,
        Err(KernelxError::SchemaVersionMismatch {
            expected: 1,
            actual: 999,
            ..
        })
    ));

    // 3. Truncated/malformed JSON fails with Json error
    let malformed_bytes = std::fs::read(fixtures_dir.join("corrupted_malformed.json"))
        .expect("read malformed fixture");
    let malformed = parse_vector_add_fixture(&malformed_bytes);
    assert!(matches!(malformed, Err(KernelxError::Json { .. })));
}

#[test]
fn verifies_p00_benchmark_manifest_honesty_and_evidence_digest() {
    let manifest =
        load_and_verify_benchmark_manifest(&repo_root()).expect("benchmark manifest must verify");
    assert_eq!(manifest.schema_version, SCHEMA_VERSION_V1);
    assert_eq!(manifest.execution_mode, ExecutionMode::CpuProbeOnly);
    assert!(!manifest.benchmarks.is_empty());
    for entry in &manifest.benchmarks {
        assert_eq!(
            entry.status,
            CheckStatus::Blocked,
            "P00 must never claim executed GPU benchmarks"
        );
        assert_eq!(entry.measured_samples, 0);
        assert!(entry.median_device_latency_us.is_none());
    }
}
