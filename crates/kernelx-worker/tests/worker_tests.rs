use kernelx_core::{KernelxError, RunId, SCHEMA_VERSION_V1};
use kernelx_search::{SearchOp, SearchSpace};
use kernelx_worker::{ExclusiveGpuLease, WorkerRequest};
use tempfile::TempDir;

#[test]
fn exclusive_gpu_lease_blocks_concurrent_holder_and_releases_on_drop() {
    let dir = TempDir::new().expect("tempdir");
    let run_a = RunId("run_a".to_string());
    let run_b = RunId("run_b".to_string());

    {
        let lease_a = ExclusiveGpuLease::acquire(dir.path(), 0, &run_a).expect("acquire A");
        assert_eq!(lease_a.metadata().gpu_ordinal, 0);
        assert!(lease_a.lock_path().exists());

        // Second concurrent acquire on same GPU ordinal must fail closed with Blocked!
        let err = ExclusiveGpuLease::acquire(dir.path(), 0, &run_b);
        assert!(matches!(err, Err(KernelxError::Blocked { .. })));

        // Different GPU ordinal succeeds independently.
        let _lease_gpu1 = ExclusiveGpuLease::acquire(dir.path(), 1, &run_b).expect("acquire GPU1");
    }

    // After RAII Drop of lease_a, GPU 0 can be cleanly acquired again.
    let lease_b = ExclusiveGpuLease::acquire(dir.path(), 0, &run_b).expect("reacquire GPU0");
    assert_eq!(lease_b.metadata().run_id, "run_b");
}

#[test]
fn worker_request_validates_schema_timeout_and_genome() {
    let req = WorkerRequest {
        schema_version: SCHEMA_VERSION_V1,
        run_id: RunId("run_w1".to_string()),
        gpu_ordinal: 0,
        genome: SearchSpace::baseline_for_op(SearchOp::RmsNorm),
        timeout_ms: 30_000,
    };
    assert!(req.validate().is_ok());

    let mut bad_timeout = req.clone();
    bad_timeout.timeout_ms = 0;
    assert!(matches!(
        bad_timeout.validate(),
        Err(KernelxError::LimitExceeded { .. })
    ));

    let mut bad_schema = req;
    bad_schema.schema_version = 99;
    assert!(matches!(
        bad_schema.validate(),
        Err(KernelxError::SchemaVersionMismatch { .. })
    ));
}
