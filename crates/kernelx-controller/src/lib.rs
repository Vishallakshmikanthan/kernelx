//! Fault-tolerant experiment controller state machine, strict budgets, and fatal GPU quarantine (Phase P08).

use kernelx_core::{CandidateId, KernelxError, Result, RunId, SCHEMA_VERSION_V1};
use kernelx_propose::{
    ProposalHistoryEntry, ProposalProvider, ProposalRequest, ProposalResponse,
    RedactedHardwareContext,
};
use kernelx_search::{
    CandidateEvaluator, EvaluationOutcome, EvaluationRecord, PromotionDecision, SearchConfig,
    SearchEngine, SearchOp, SearchSpace, SearchSummary,
};
use kernelx_store::{ExperimentStore, QuarantineRecord, RunManifest, RunStatus};
use kernelx_worker::ExclusiveGpuLease;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

/// Strict lifecycle stages for a candidate kernel inside KERNELX.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CandidateStage {
    Queued,
    Validating,
    Compiling,
    Verifying,
    Benchmarking,
    Evaluated,
    HeldOutValidated,
    Exported,
    Failed,
    TimedOut,
    Cancelled,
    Quarantined,
}

/// Checked state machine enforcing legal candidate transitions (never skips `Verifying`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CandidateStateMachine {
    pub candidate_id: CandidateId,
    pub stage: CandidateStage,
    pub history: Vec<CandidateStage>,
}

impl CandidateStateMachine {
    #[must_use]
    pub fn new(candidate_id: CandidateId) -> Self {
        Self {
            candidate_id,
            stage: CandidateStage::Queued,
            history: vec![CandidateStage::Queued],
        }
    }

    /// Transitions to `next` if permitted by the lifecycle graph, otherwise fails closed.
    pub fn transition(&mut self, next: CandidateStage) -> Result<()> {
        let allowed = matches!(
            (self.stage, next),
            (
                CandidateStage::Queued,
                CandidateStage::Validating | CandidateStage::Cancelled
            ) | (
                CandidateStage::Validating,
                CandidateStage::Compiling | CandidateStage::Failed | CandidateStage::Cancelled
            ) | (
                CandidateStage::Compiling,
                CandidateStage::Verifying
                    | CandidateStage::Failed
                    | CandidateStage::TimedOut
                    | CandidateStage::Quarantined
            ) | (
                CandidateStage::Verifying,
                CandidateStage::Benchmarking
                    | CandidateStage::Failed
                    | CandidateStage::TimedOut
                    | CandidateStage::Quarantined
            ) | (
                CandidateStage::Benchmarking,
                CandidateStage::Evaluated
                    | CandidateStage::TimedOut
                    | CandidateStage::Failed
                    | CandidateStage::Quarantined
            ) | (
                CandidateStage::Evaluated,
                CandidateStage::HeldOutValidated | CandidateStage::Failed
            ) | (
                CandidateStage::HeldOutValidated,
                CandidateStage::Exported | CandidateStage::Failed
            )
        );
        if !allowed {
            return Err(KernelxError::InvalidWorkload {
                reason: format!(
                    "illegal candidate state transition {:?} -> {:?} for {}",
                    self.stage, next, self.candidate_id.0
                ),
            });
        }
        self.stage = next;
        self.history.push(next);
        Ok(())
    }
}

/// Hard execution budgets enforced by [`RunController`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ControllerBudget {
    pub max_evaluations: usize,
    pub max_consecutive_failures: usize,
}

impl Default for ControllerBudget {
    fn default() -> Self {
        Self {
            max_evaluations: 32,
            max_consecutive_failures: 8,
        }
    }
}

/// Execution report returned by [`RunController::run`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ControlledRunReport {
    pub run_id: RunId,
    pub final_status: RunStatus,
    pub summary: SearchSummary,
    pub state_traces: Vec<CandidateStateMachine>,
    pub quarantine_records: Vec<QuarantineRecord>,
}

/// Orchestrates exclusive GPU leasing, WAL persistence, strict state transitions, and quarantine halt.
#[derive(Debug, Clone)]
pub struct RunController {
    store: ExperimentStore,
    budget: ControllerBudget,
    gpu_ordinal: u32,
}

impl RunController {
    pub fn open(store_root: &Path, gpu_ordinal: u32, budget: ControllerBudget) -> Result<Self> {
        let store = ExperimentStore::open(store_root)?;
        Ok(Self {
            store,
            budget,
            gpu_ordinal,
        })
    }

    /// Builds a redacted [`ProposalRequest`] from persisted WAL history and queries `provider`.
    pub fn request_proposals(
        &self,
        run_id: &RunId,
        op: SearchOp,
        workload_shape: Vec<u64>,
        hardware: RedactedHardwareContext,
        max_proposals: usize,
        provider: &mut dyn ProposalProvider,
    ) -> Result<ProposalResponse> {
        let (records, _): (Vec<EvaluationRecord>, _) = self.store.recover_wal_records(run_id)?;
        let history = records
            .into_iter()
            .map(|r| ProposalHistoryEntry {
                genome: r.genome,
                median_us: r.outcome.rankable_latency_us(),
                verified: r.outcome.is_verified(),
            })
            .collect();
        let req = ProposalRequest {
            schema_version: SCHEMA_VERSION_V1,
            op,
            workload_shape,
            hardware,
            history,
            max_proposals,
        };
        provider.propose(&req)
    }

    /// Runs (or resumes) an experiment under an exclusive GPU lease with strict failure/quarantine handling.
    pub fn run(
        &self,
        run_id: &RunId,
        space: SearchSpace,
        mut config: SearchConfig,
        workload_shape: Vec<u64>,
        evaluator: &mut dyn CandidateEvaluator,
    ) -> Result<ControlledRunReport> {
        // Clamp search budget to controller hard ceiling.
        config.max_evaluations = config.max_evaluations.min(self.budget.max_evaluations);

        // Acquire exclusive GPU lease before touching the run or hardware.
        let lock_dir = self.store.root().join("locks");
        let _lease = ExclusiveGpuLease::acquire(&lock_dir, self.gpu_ordinal, run_id)?;

        // Refuse to automatically resume a quarantined run until manual recovery clears it.
        if let Ok(existing) = self.store.load_run(run_id) {
            if existing.status == RunStatus::Quarantined {
                return Err(KernelxError::Blocked {
                    capability: "resume_quarantined_run".to_string(),
                    reason: format!(
                        "run '{}' is QUARANTINED after a fatal GPU error; manual inspection required before resuming",
                        run_id.0
                    ),
                });
            }
        } else {
            let manifest = RunManifest::new_running(
                run_id.clone(),
                space.op.as_str(),
                workload_shape,
                format!("{:?}", config.strategy).to_lowercase(),
                config.seed,
                config.max_evaluations,
                evaluator.execution_mode(),
            );
            self.store.create_run(&manifest)?;
        }

        let mut engine = if let Some(ckpt) = self.store.load_checkpoint(run_id)? {
            SearchEngine::from_checkpoint(space, ckpt)?
        } else {
            SearchEngine::new(space, config)?
        };

        let mut traces = Vec::new();
        let mut consecutive_failures = 0_usize;
        let mut quarantine_seq = self.store.list_quarantine(run_id)?.len() as u64;
        let mut halted_by_quarantine = false;

        while let Some(rec) = engine.step(evaluator)? {
            let mut sm = CandidateStateMachine::new(rec.candidate_id.clone());
            sm.transition(CandidateStage::Validating)?;
            sm.transition(CandidateStage::Compiling)?;

            match &rec.outcome {
                EvaluationOutcome::Verified { .. } => {
                    sm.transition(CandidateStage::Verifying)?;
                    sm.transition(CandidateStage::Benchmarking)?;
                    sm.transition(CandidateStage::Evaluated)?;
                    consecutive_failures = 0;
                }
                EvaluationOutcome::CompileFailed { .. } => {
                    sm.transition(CandidateStage::Failed)?;
                    consecutive_failures += 1;
                }
                EvaluationOutcome::CorrectnessFailed { .. } => {
                    sm.transition(CandidateStage::Verifying)?;
                    sm.transition(CandidateStage::Failed)?;
                    consecutive_failures += 1;
                }
                EvaluationOutcome::TimedOut { .. } => {
                    sm.transition(CandidateStage::Verifying)?;
                    sm.transition(CandidateStage::TimedOut)?;
                    consecutive_failures += 1;
                }
                EvaluationOutcome::FatalQuarantined { reason } => {
                    sm.transition(CandidateStage::Verifying)?;
                    sm.transition(CandidateStage::Quarantined)?;
                    halted_by_quarantine = true;
                    let qrec = QuarantineRecord {
                        seq: quarantine_seq,
                        candidate_id: rec.candidate_id.0.clone(),
                        reason: reason.clone(),
                        artifact_digests: vec![rec.genome_digest.clone()],
                        recorded_at_epoch_secs: now_epoch_secs(),
                    };
                    quarantine_seq += 1;
                    self.store.record_quarantine(run_id, &qrec)?;
                }
            }
            traces.push(sm);

            self.store
                .append_wal_record(run_id, rec.eval_index as u64, &rec)?;
            self.store.save_checkpoint(run_id, &engine.checkpoint())?;

            if halted_by_quarantine {
                break;
            }
            if consecutive_failures >= self.budget.max_consecutive_failures {
                break;
            }
        }

        let summary = engine.summary(evaluator.execution_mode());
        let final_status = if halted_by_quarantine
            || matches!(summary.decision, PromotionDecision::HaltedQuarantine { .. })
        {
            RunStatus::Quarantined
        } else if consecutive_failures >= self.budget.max_consecutive_failures {
            RunStatus::Failed
        } else {
            RunStatus::Completed
        };

        self.store
            .update_run_status(run_id, final_status, summary.total_evaluations, None)?;

        let quarantine_records = self.store.list_quarantine(run_id)?;
        Ok(ControlledRunReport {
            run_id: run_id.clone(),
            final_status,
            summary,
            state_traces: traces,
            quarantine_records,
        })
    }
}

fn now_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}
