use kernelx_core::{ExecutionMode, KernelxError, RunId};
use kernelx_store::{ExperimentStore, QuarantineRecord, RunManifest, RunStatus};
use serde::{Deserialize, Serialize};
use std::fs::OpenOptions;
use std::io::Write;
use tempfile::TempDir;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct DummyEval {
    idx: u32,
    cand: String,
    ok: bool,
}

#[test]
fn store_persists_runs_checkpoints_and_rejects_bad_run_ids() {
    let dir = TempDir::new().expect("tempdir");
    let store = ExperimentStore::open(dir.path()).expect("open");

    let run_id = RunId("run_p06_test_01".to_string());
    let manifest = RunManifest::new_running(
        run_id.clone(),
        "rms_norm",
        vec![2048, 4096],
        "evolutionary",
        42,
        24,
        ExecutionMode::CpuSimulation,
    );
    store.create_run(&manifest).expect("create");
    let loaded = store.load_run(&run_id).expect("load");
    assert_eq!(loaded.status, RunStatus::Running);
    assert_eq!(loaded.workload_shape, vec![2048, 4096]);

    let updated = store
        .update_run_status(&run_id, RunStatus::Completed, 24, Some("done".to_string()))
        .expect("update");
    assert_eq!(updated.status, RunStatus::Completed);
    assert_eq!(updated.evaluations_completed, 24);
    assert_eq!(store.list_runs().expect("list").len(), 1);

    // Checkpoint round-trip.
    let ckpt = DummyEval {
        idx: 7,
        cand: "cand_abc".to_string(),
        ok: true,
    };
    store.save_checkpoint(&run_id, &ckpt).expect("save ckpt");
    let got: Option<DummyEval> = store.load_checkpoint(&run_id).expect("load ckpt");
    assert_eq!(got, Some(ckpt));

    // Reject path traversal run IDs fail-closed.
    let bad = RunId("../escape".to_string());
    assert!(matches!(
        store.load_run(&bad),
        Err(KernelxError::InvalidWorkload { .. })
    ));
}

#[test]
fn wal_recovers_cleanly_after_simulated_torn_crash_line() {
    let dir = TempDir::new().expect("tempdir");
    let store = ExperimentStore::open(dir.path()).expect("open");
    let run_id = RunId("run_crash_wal".to_string());
    let manifest = RunManifest::new_running(
        run_id.clone(),
        "softmax",
        vec![128, 4096],
        "random",
        9,
        10,
        ExecutionMode::CpuSimulation,
    );
    store.create_run(&manifest).expect("create");

    let e0 = DummyEval {
        idx: 0,
        cand: "c0".to_string(),
        ok: true,
    };
    let e1 = DummyEval {
        idx: 1,
        cand: "c1".to_string(),
        ok: false,
    };
    store.append_wal_record(&run_id, 0, &e0).expect("wal 0");
    store.append_wal_record(&run_id, 1, &e1).expect("wal 1");

    // Simulate power loss leaving a torn half-written JSON line at EOF.
    let wal_path = dir
        .path()
        .join("runs")
        .join(&run_id.0)
        .join("evaluations.jsonl");
    let mut f = OpenOptions::new()
        .append(true)
        .open(&wal_path)
        .expect("open wal");
    writeln!(
        f,
        "{{\"seq\":2,\"payload_sha256\":\"deadbeef\",\"payload_json\":\"{{"
    )
    .expect("corrupt");

    let (recovered, report): (Vec<DummyEval>, _) =
        store.recover_wal_records(&run_id).expect("recover");
    assert_eq!(recovered, vec![e0, e1]);
    assert_eq!(report.valid_entries, 2);
    assert_eq!(report.truncated_tail_lines, 1);

    // Second recovery after self-heal sees 0 torn lines.
    let (recovered2, report2): (Vec<DummyEval>, _) =
        store.recover_wal_records(&run_id).expect("recover 2");
    assert_eq!(recovered2.len(), 2);
    assert_eq!(report2.truncated_tail_lines, 0);
}

#[test]
fn content_addressed_blob_detects_tampering_and_exports_valid_sqlite_sql() {
    let dir = TempDir::new().expect("tempdir");
    let store = ExperimentStore::open(dir.path()).expect("open");

    let payload = b"extern \"C\" __global__ void k() {}";
    let digest = store.put_blob(payload).expect("put");
    assert_eq!(store.get_blob(&digest).expect("get"), payload);

    // Tamper blob bytes on disk -> must fail closed with DigestMismatch.
    let blob_path = dir.path().join("blobs").join(digest.as_str());
    std::fs::write(&blob_path, b"TAMPERED_KERNEL").expect("tamper");
    assert!(matches!(
        store.get_blob(&digest),
        Err(KernelxError::DigestMismatch { .. })
    ));

    // Quarantine + SQLite SQL export.
    let run_id = RunId("run_sql_export".to_string());
    let manifest = RunManifest::new_running(
        run_id.clone(),
        "rms_norm",
        vec![2048, 4096],
        "grid",
        1,
        4,
        ExecutionMode::CpuSimulation,
    );
    store.create_run(&manifest).expect("create");
    store
        .append_wal_record(
            &run_id,
            0,
            &DummyEval {
                idx: 0,
                cand: "c0".to_string(),
                ok: true,
            },
        )
        .expect("wal");
    store
        .record_quarantine(
            &run_id,
            &QuarantineRecord {
                seq: 0,
                candidate_id: "cand_bad".to_string(),
                reason: "illegal memory access".to_string(),
                artifact_digests: vec![digest.to_string()],
                recorded_at_epoch_secs: 1_700_000_000,
            },
        )
        .expect("quarantine");
    assert_eq!(store.list_quarantine(&run_id).expect("list q").len(), 1);

    let sql = store.export_run_sql(&run_id).expect("export sql");
    assert!(sql.contains("CREATE TABLE IF NOT EXISTS runs"));
    assert!(sql.contains("INSERT OR REPLACE INTO runs VALUES ('run_sql_export'"));
    assert!(sql.contains("INSERT OR REPLACE INTO evaluations VALUES ('run_sql_export', 0"));
    assert!(
        sql.contains("INSERT OR REPLACE INTO quarantine VALUES ('run_sql_export', 0, 'cand_bad'")
    );
}
