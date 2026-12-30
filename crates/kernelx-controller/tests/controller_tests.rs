use kernelx_controller::{CandidateStage, CandidateStateMachine, ControllerBudget, RunController};
use kernelx_core::{CandidateId, ExecutionMode, KernelxError, RunId};
use kernelx_search::{
    CandidateEvaluator, CandidateGenome, EvaluationOutcome, SearchConfig, SearchOp, SearchSpace,
    SearchStrategy,
};
use kernelx_store::RunStatus;
use tempfile::TempDir;

struct FaultInjectingEval {
    fatal_on_call: Option<usize>,
    calls: usize,
}

impl CandidateEvaluator for FaultInjectingEval {
    fn execution_mode(&self) -> ExecutionMode {
        ExecutionMode::CpuSimulation
    }

    fn evaluate(&mut self, genome: &CandidateGenome) -> kernelx_core::Result<EvaluationOutcome> {
        self.calls += 1;
        if self.fatal_on_call == Some(self.calls) {
            return Ok(EvaluationOutcome::FatalQuarantined {
                reason: "CUDA_ERROR_ILLEGAL_ADDRESS in candidate".to_string(),
            });
        }
        Ok(EvaluationOutcome::Verified {
            median_us: 100.0 - f64::from(genome.vector_width) * 5.0,
            iqr_us: 0.5,
            p95_us: 101.0,
            compile_ms: 10.0,
            shared_mem_bytes: genome.shared_mem_bytes(),
            effective_bandwidth_gbs: 300.0,
            sample_count: 20,
        })
    }
}

#[test]
fn state_machine_forbids_skipping_verification_before_benchmarking() {
    let mut sm = CandidateStateMachine::new(CandidateId("cand_1".to_string()));
    sm.transition(CandidateStage::Validating).expect("valid");
    sm.transition(CandidateStage::Compiling).expect("compile");

    // Skipping Verifying -> Benchmarking directly MUST fail closed!
    assert!(sm.transition(CandidateStage::Benchmarking).is_err());

    // Legal path succeeds.
    sm.transition(CandidateStage::Verifying).expect("verify");
    sm.transition(CandidateStage::Benchmarking).expect("bench");
    sm.transition(CandidateStage::Evaluated).expect("eval");
    sm.transition(CandidateStage::HeldOutValidated)
        .expect("held out");
    sm.transition(CandidateStage::Exported).expect("export");
    assert_eq!(sm.stage, CandidateStage::Exported);
}

#[test]
fn fatal_gpu_error_quarantines_run_halts_queue_and_blocks_auto_resume() {
    let dir = TempDir::new().expect("tempdir");
    let ctrl = RunController::open(dir.path(), 0, ControllerBudget::default()).expect("open");
    let run_id = RunId("run_fatal_quarantine".to_string());
    let space = SearchSpace::default_for_op(SearchOp::RmsNorm);
    let baseline = SearchSpace::baseline_for_op(SearchOp::RmsNorm);
    let cfg = SearchConfig::new(SearchStrategy::Grid, 1, 10, baseline);

    let mut eval = FaultInjectingEval {
        fatal_on_call: Some(2),
        calls: 0,
    };
    let report = ctrl
        .run(
            &run_id,
            space.clone(),
            cfg.clone(),
            vec![128, 4096],
            &mut eval,
        )
        .expect("run");

    assert_eq!(report.final_status, RunStatus::Quarantined);
    assert_eq!(report.summary.total_evaluations, 2);
    assert_eq!(report.quarantine_records.len(), 1);
    assert_eq!(report.state_traces[1].stage, CandidateStage::Quarantined);

    // Attempting to auto-resume a quarantined run must fail closed with Blocked!
    let err = ctrl.run(&run_id, space, cfg, vec![128, 4096], &mut eval);
    assert!(matches!(err, Err(KernelxError::Blocked { .. })));
}

#[test]
fn controller_completes_normal_run_and_queries_redacted_offline_proposer() {
    let dir = TempDir::new().expect("tempdir");
    let ctrl = RunController::open(dir.path(), 0, ControllerBudget::default()).expect("open");
    let run_id = RunId("run_propose_ok".to_string());
    let space = SearchSpace::default_for_op(SearchOp::RmsNorm);
    let baseline = SearchSpace::baseline_for_op(SearchOp::RmsNorm);
    let cfg = SearchConfig::new(SearchStrategy::Random, 7, 5, baseline);
    let mut eval = FaultInjectingEval {
        fatal_on_call: None,
        calls: 0,
    };

    let rep = ctrl
        .run(&run_id, space, cfg, vec![128, 4096], &mut eval)
        .expect("run");
    assert_eq!(rep.final_status, RunStatus::Completed);
    assert_eq!(rep.summary.total_evaluations, 5);

    let hw = kernelx_propose::RedactedHardwareContext::new("RTX 5070 Laptop GPU", "12.0", 36, 32)
        .expect("hw");
    let mut provider = kernelx_propose::OfflineMutationProvider::new(99);
    let props = ctrl
        .request_proposals(
            &run_id,
            SearchOp::RmsNorm,
            vec![128, 4096],
            hw,
            3,
            &mut provider,
        )
        .expect("proposals");
    assert_eq!(props.proposals.len(), 3);
}
