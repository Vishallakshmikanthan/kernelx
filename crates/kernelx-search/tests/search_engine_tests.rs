use kernelx_core::ExecutionMode;
use kernelx_search::{
    compute_pareto_frontier, CandidateEvaluator, CandidateGenome, EvaluationOutcome, ParetoPoint,
    PromotionDecision, ReductionKind, SearchConfig, SearchEngine, SearchOp, SearchSpace,
    SearchStrategy,
};
use std::collections::BTreeSet;

/// Deterministic synthetic CPU cost surface tagged explicitly `CpuSimulation`.
struct SyntheticSurface {
    fail_shared_tree: bool,
    quarantine_on_unroll_4: bool,
    flat_noise_only: bool,
    call_count: usize,
    seen_calls: BTreeSet<String>,
}

impl SyntheticSurface {
    fn new() -> Self {
        Self {
            fail_shared_tree: false,
            quarantine_on_unroll_4: false,
            flat_noise_only: false,
            call_count: 0,
            seen_calls: BTreeSet::new(),
        }
    }
}

impl CandidateEvaluator for SyntheticSurface {
    fn execution_mode(&self) -> ExecutionMode {
        ExecutionMode::CpuSimulation
    }

    fn evaluate(&mut self, genome: &CandidateGenome) -> kernelx_core::Result<EvaluationOutcome> {
        self.call_count += 1;
        let digest = genome.digest().to_string();
        assert!(
            self.seen_calls.insert(digest),
            "duplicate genome must never reach evaluator"
        );

        if self.quarantine_on_unroll_4 && genome.unroll_factor == 4 {
            return Ok(EvaluationOutcome::FatalQuarantined {
                reason: "simulated CUDA_ERROR_ILLEGAL_ADDRESS".to_string(),
            });
        }
        if self.fail_shared_tree && genome.reduction == ReductionKind::SharedTree {
            return Ok(EvaluationOutcome::CorrectnessFailed {
                max_abs_err: 0.42,
                reason: "simulated verification failure".to_string(),
            });
        }

        if self.flat_noise_only {
            // Every candidate is within +/-0.5% of 100.0 us (below 2.0% noise floor).
            let delta = if genome.vector_width == 4 { -0.4 } else { 0.2 };
            return Ok(EvaluationOutcome::Verified {
                median_us: 100.0 + delta,
                iqr_us: 1.5,
                p95_us: 103.0,
                compile_ms: 12.0,
                shared_mem_bytes: genome.shared_mem_bytes(),
                effective_bandwidth_gbs: 200.0,
                sample_count: 40,
            });
        }

        // Smooth synthetic landscape: optimum at block_threads=256, vec=4, WarpShuffle, unroll=2, rpb=2.
        let mut lat = 120.0_f64;
        if genome.vector_width == 4 {
            lat -= 38.0;
        }
        if genome.reduction == ReductionKind::WarpShuffle {
            lat -= 14.0;
        }
        lat += match genome.block_threads {
            256 => 0.0,
            128 | 512 => 6.0,
            _ => 18.0,
        };
        lat += match genome.unroll_factor {
            2 => 0.0,
            4 => 4.0,
            _ => 9.0,
        };
        lat += match genome.rows_per_block {
            2 => 0.0,
            1 => 5.0,
            _ => 8.0,
        };

        let compile_ms =
            8.0 + f64::from(genome.unroll_factor) * 2.5 + f64::from(genome.vector_width);
        Ok(EvaluationOutcome::Verified {
            median_us: lat,
            iqr_us: 0.5,
            p95_us: lat * 1.02,
            compile_ms,
            shared_mem_bytes: genome.shared_mem_bytes(),
            effective_bandwidth_gbs: 6400.0 / lat,
            sample_count: 40,
        })
    }
}

#[test]
fn dag_guard_kernelx_search_has_zero_cuda_dependencies() {
    let manifest = include_str!("../Cargo.toml");
    assert!(
        !manifest.contains("kernelx-cuda"),
        "kernelx-search must never depend on kernelx-cuda"
    );
    assert!(
        !manifest.contains("kernelx-compiler"),
        "kernelx-search must never depend transitively on kernelx-cuda via kernelx-compiler"
    );
}

#[test]
fn legal_space_excludes_non_power_of_two_shared_tree() {
    let space = SearchSpace {
        op: SearchOp::RmsNorm,
        block_threads: vec![96, 128, 192, 256],
        vector_widths: vec![1, 4],
        reductions: vec![ReductionKind::WarpShuffle, ReductionKind::SharedTree],
        unroll_factors: vec![1],
        rows_per_block: vec![1],
        fast_math_options: vec![false],
    };
    let legal = space.enumerate_legal().expect("enumerate legal");
    // 96 and 192 are legal ONLY with WarpShuffle (4 genomes), 128 and 256 with both (8 genomes) => 12 total.
    assert_eq!(legal.len(), 12);
    assert!(
        legal
            .iter()
            .all(|g| !(g.reduction == ReductionKind::SharedTree
                && !g.block_threads.is_power_of_two()))
    );
}

#[test]
fn failed_candidates_never_rank_and_baseline_always_evaluated_first() {
    let space = SearchSpace::default_for_op(SearchOp::RmsNorm);
    let baseline = SearchSpace::baseline_for_op(SearchOp::RmsNorm);
    let cfg = SearchConfig::new(SearchStrategy::Grid, 7, 16, baseline);
    let mut engine = SearchEngine::new(space, cfg).expect("engine");
    let mut surface = SyntheticSurface::new();
    surface.fail_shared_tree = true;

    let summary = engine.run_to_completion(&mut surface).expect("run");
    assert_eq!(summary.execution_mode, ExecutionMode::CpuSimulation);
    assert_eq!(summary.records[0].genome, baseline);
    assert!(summary.failed_count > 0);
    let best = summary.best_record.expect("best verified");
    assert!(best.outcome.is_verified());
    assert_ne!(best.genome.reduction, ReductionKind::SharedTree);
}

#[test]
fn retains_baseline_when_gain_is_inside_noise_floor() {
    let space = SearchSpace::default_for_op(SearchOp::RmsNorm);
    let baseline = SearchSpace::baseline_for_op(SearchOp::RmsNorm);
    let mut cfg = SearchConfig::new(SearchStrategy::Random, 11, 10, baseline);
    cfg.noise_floor_pct = 2.0;

    let mut engine = SearchEngine::new(space, cfg).expect("engine");
    let mut surface = SyntheticSurface::new();
    surface.flat_noise_only = true;

    let summary = engine.run_to_completion(&mut surface).expect("run");
    assert!(
        matches!(summary.decision, PromotionDecision::RetainBaseline { .. }),
        "expected RetainBaseline inside 2% noise floor, got {:?}",
        summary.decision
    );
}

#[test]
fn fatal_quarantine_halts_search_immediately() {
    let space = SearchSpace::default_for_op(SearchOp::RmsNorm);
    let baseline = SearchSpace::baseline_for_op(SearchOp::RmsNorm);
    let cfg = SearchConfig::new(SearchStrategy::Grid, 1, 20, baseline);
    let mut engine = SearchEngine::new(space, cfg).expect("engine");
    let mut surface = SyntheticSurface::new();
    surface.quarantine_on_unroll_4 = true;

    let summary = engine.run_to_completion(&mut surface).expect("run");
    assert!(matches!(
        summary.decision,
        PromotionDecision::HaltedQuarantine { .. }
    ));
    assert!(
        summary.total_evaluations < 20,
        "fatal quarantine must halt before exhausting remaining budget"
    );
}

#[test]
fn checkpoint_resume_is_bit_for_bit_identical_across_all_strategies() {
    let space = SearchSpace::default_for_op(SearchOp::RmsNorm);
    let baseline = SearchSpace::baseline_for_op(SearchOp::RmsNorm);

    for strategy in [
        SearchStrategy::Grid,
        SearchStrategy::Random,
        SearchStrategy::Evolutionary,
    ] {
        // 1. Uninterrupted run of 20 evaluations.
        let cfg = SearchConfig::new(strategy, 2026, 20, baseline);
        let mut full_engine = SearchEngine::new(space.clone(), cfg.clone()).expect("full");
        let mut full_eval = SyntheticSurface::new();
        let full_summary = full_engine
            .run_to_completion(&mut full_eval)
            .expect("full run");

        // 2. Interrupted after 7 evaluations, serialized to JSON, restored, and resumed to 20.
        let mut part_engine = SearchEngine::new(space.clone(), cfg).expect("part");
        let mut part_eval = SyntheticSurface::new();
        for _ in 0..7 {
            part_engine.step(&mut part_eval).expect("step");
        }
        let ckpt_json = serde_json::to_string(&part_engine.checkpoint()).expect("ser ckpt");
        let restored_ckpt = serde_json::from_str(&ckpt_json).expect("de ckpt");

        let mut resumed_engine =
            SearchEngine::from_checkpoint(space.clone(), restored_ckpt).expect("resume");
        let resumed_summary = resumed_engine
            .run_to_completion(&mut part_eval)
            .expect("resumed run");

        assert_eq!(full_summary.records.len(), resumed_summary.records.len());
        for (a, b) in full_summary
            .records
            .iter()
            .zip(resumed_summary.records.iter())
        {
            assert_eq!(a.eval_index, b.eval_index);
            assert_eq!(a.candidate_id, b.candidate_id);
            assert_eq!(a.genome_digest, b.genome_digest);
            assert_eq!(a.genome, b.genome);
            assert_eq!(a.generation, b.generation);
            assert_eq!(a.parent_ids, b.parent_ids);
            assert_eq!(a.execution_mode, b.execution_mode);
            match (&a.outcome, &b.outcome) {
                (
                    EvaluationOutcome::Verified {
                        median_us: m1,
                        effective_bandwidth_gbs: bw1,
                        ..
                    },
                    EvaluationOutcome::Verified {
                        median_us: m2,
                        effective_bandwidth_gbs: bw2,
                        ..
                    },
                ) => {
                    assert!((m1 - m2).abs() < 1e-12);
                    assert!((bw1 - bw2).abs() < 1e-12);
                }
                _ => assert_eq!(a.outcome, b.outcome),
            }
        }
        assert_eq!(full_summary.decision, resumed_summary.decision);
        assert_eq!(full_eval.call_count, part_eval.call_count);
    }
}

#[test]
fn evolutionary_search_converges_near_synthetic_optimum_and_computes_pareto_frontier() {
    let space = SearchSpace::default_for_op(SearchOp::RmsNorm);
    let baseline = SearchSpace::baseline_for_op(SearchOp::RmsNorm);
    let cfg = SearchConfig::new(SearchStrategy::Evolutionary, 42, 32, baseline);
    let mut engine = SearchEngine::new(space, cfg).expect("engine");
    let mut surface = SyntheticSurface::new();

    let summary = engine.run_to_completion(&mut surface).expect("run");
    assert_eq!(summary.total_evaluations, 32);
    assert!(matches!(
        summary.decision,
        PromotionDecision::PromoteCandidate { speedup_pct, .. } if speedup_pct > 20.0
    ));
    let best = summary.best_record.expect("best");
    let best_lat = best.outcome.rankable_latency_us().expect("lat");
    // Exact global minimum is 68.0 us (120 - 38 - 14); evolutionary must reach <= 74.0 us in 32 evals.
    assert!(best_lat <= 74.0, "expected <= 74.0 us, got {best_lat}");
    assert!(!summary.pareto_latency_vs_compile.is_empty());

    // Verify 2D Pareto dominance math directly.
    let pts = vec![
        ParetoPoint {
            candidate_id: baseline.candidate_id(),
            genome: baseline,
            median_us: 10.0,
            secondary_metric: 50.0,
            secondary_label: "compile_ms".to_string(),
        },
        ParetoPoint {
            candidate_id: kernelx_core::CandidateId("c_dom".to_string()),
            genome: baseline,
            median_us: 12.0,
            secondary_metric: 60.0,
            secondary_label: "compile_ms".to_string(),
        },
        ParetoPoint {
            candidate_id: kernelx_core::CandidateId("c_fast_compile".to_string()),
            genome: baseline,
            median_us: 15.0,
            secondary_metric: 20.0,
            secondary_label: "compile_ms".to_string(),
        },
    ];
    let frontier = compute_pareto_frontier(&pts);
    assert_eq!(frontier.len(), 2);
    assert_eq!(frontier[0].median_us, 10.0);
    assert_eq!(frontier[1].secondary_metric, 20.0);
}
