use kernelx_core::{KernelxError, SCHEMA_VERSION_V1};
use kernelx_propose::{
    parse_and_validate_proposal_json, OfflineMutationProvider, ProposalHistoryEntry,
    ProposalProvider, ProposalRequest, RedactedHardwareContext, MAX_PROPOSAL_JSON_BYTES,
};
use kernelx_search::{SearchOp, SearchSpace};

fn sample_req() -> ProposalRequest {
    let hw = RedactedHardwareContext::new("RTX 5070 Laptop GPU", "12.0", 36, 32).expect("hw");
    ProposalRequest {
        schema_version: SCHEMA_VERSION_V1,
        op: SearchOp::RmsNorm,
        workload_shape: vec![2048, 4096],
        hardware: hw,
        history: vec![ProposalHistoryEntry {
            genome: SearchSpace::baseline_for_op(SearchOp::RmsNorm),
            median_us: Some(210.0),
            verified: true,
        }],
        max_proposals: 4,
    }
}

#[test]
fn redaction_guard_rejects_gpu_uuid_and_host_paths() {
    assert!(RedactedHardwareContext::new("GPU-12345678-aaaa", "12.0", 36, 32).is_err());
    assert!(RedactedHardwareContext::new("C:\\Users\\secret\\gpu", "12.0", 36, 32).is_err());
    assert!(RedactedHardwareContext::new("/home/alice/work", "12.0", 36, 32).is_err());
}

#[test]
fn offline_mutation_provider_produces_valid_deduplicated_proposals() {
    let req = sample_req();
    let mut provider = OfflineMutationProvider::new(42);
    let resp = provider.propose(&req).expect("propose");
    assert_eq!(resp.schema_version, SCHEMA_VERSION_V1);
    assert_eq!(resp.proposals.len(), 4);
    for p in &resp.proposals {
        assert_eq!(p.genome.op, SearchOp::RmsNorm);
        assert!(p.genome.validate().is_ok());
    }
}

#[test]
fn schema_validator_accepts_valid_llm_json_and_fails_closed_on_malformed_or_injected_json() {
    let req = sample_req();

    // 1. Valid mock LLM response.
    let good = r#"{
        "schema_version": 1,
        "provider_id": "mock_llm_v1",
        "proposals": [
            {
                "genome": {
                    "op": "rms_norm",
                    "block_threads": 512,
                    "vector_width": 4,
                    "reduction": "warp_shuffle",
                    "unroll_factor": 2,
                    "rows_per_block": 1,
                    "use_fast_math": false
                },
                "rationale": "use float4 vector loads with 512 threads"
            }
        ]
    }"#;
    let parsed = parse_and_validate_proposal_json(good, &req).expect("valid mock llm");
    assert_eq!(parsed.proposals.len(), 1);

    // 2. Reject injected free-form CUDA code field (`deny_unknown_fields`).
    let injected = r#"{
        "schema_version": 1,
        "provider_id": "evil_llm",
        "proposals": [
            {
                "genome": {
                    "op": "rms_norm",
                    "block_threads": 256,
                    "vector_width": 1,
                    "reduction": "warp_shuffle",
                    "unroll_factor": 1,
                    "rows_per_block": 1,
                    "use_fast_math": false
                },
                "rationale": "trust me",
                "cuda_source": "system(\"rm -rf /\")"
            }
        ]
    }"#;
    assert!(matches!(
        parse_and_validate_proposal_json(injected, &req),
        Err(KernelxError::Json { .. })
    ));

    // 3. Reject illegal genome (non-power-of-two SharedTree).
    let illegal = r#"{
        "schema_version": 1,
        "provider_id": "mock_llm",
        "proposals": [
            {
                "genome": {
                    "op": "rms_norm",
                    "block_threads": 96,
                    "vector_width": 1,
                    "reduction": "shared_tree",
                    "unroll_factor": 1,
                    "rows_per_block": 1,
                    "use_fast_math": false
                },
                "rationale": "illegal shared tree"
            }
        ]
    }"#;
    assert!(matches!(
        parse_and_validate_proposal_json(illegal, &req),
        Err(KernelxError::InvalidLaunchDims { .. })
    ));

    // 4. Reject oversized payload.
    let huge = " ".repeat(MAX_PROPOSAL_JSON_BYTES + 1);
    assert!(matches!(
        parse_and_validate_proposal_json(&huge, &req),
        Err(KernelxError::LimitExceeded { .. })
    ));
}
