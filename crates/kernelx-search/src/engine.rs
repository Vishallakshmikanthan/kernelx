//! Deterministic offline search engine supporting Grid, Random, and Evolutionary strategies.

use crate::genome::{CandidateGenome, SearchSpace};
use crate::pareto::{compute_pareto_frontier, ParetoPoint};
use crate::rng::SearchRng;
use kernelx_core::{CandidateId, ExecutionMode, KernelxError, Result, SCHEMA_VERSION_V1};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, VecDeque};

/// Supported offline deterministic search algorithms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchStrategy {
    Grid,
    Random,
    Evolutionary,
}

/// Outcome of evaluating a single candidate kernel genome.
///
/// Only [`EvaluationOutcome::Verified`] carries a rankable latency score.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum EvaluationOutcome {
    Verified {
        median_us: f64,
        iqr_us: f64,
        p95_us: f64,
        compile_ms: f64,
        shared_mem_bytes: u32,
        effective_bandwidth_gbs: f64,
        sample_count: usize,
    },
    CompileFailed {
        reason: String,
    },
    CorrectnessFailed {
        max_abs_err: f64,
        reason: String,
    },
    TimedOut {
        reason: String,
    },
    FatalQuarantined {
        reason: String,
    },
}

impl EvaluationOutcome {
    #[must_use]
    pub const fn is_verified(&self) -> bool {
        matches!(self, Self::Verified { .. })
    }

    #[must_use]
    pub const fn is_fatal(&self) -> bool {
        matches!(self, Self::FatalQuarantined { .. })
    }

    /// Returns a rankable latency ONLY for `Verified` candidates with finite positive median.
    #[must_use]
    pub fn rankable_latency_us(&self) -> Option<f64> {
        match *self {
            Self::Verified { median_us, .. } if median_us.is_finite() && median_us > 0.0 => {
                Some(median_us)
            }
            _ => None,
        }
    }
}

/// Immutable evaluation record emitted for each non-duplicate candidate evaluated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvaluationRecord {
    pub eval_index: usize,
    pub candidate_id: CandidateId,
    pub genome_digest: String,
    pub genome: CandidateGenome,
    pub generation: usize,
    pub parent_ids: Vec<String>,
    pub execution_mode: ExecutionMode,
    pub outcome: EvaluationOutcome,
}

/// Final promotion verdict comparing best verified candidate against the baseline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "decision", rename_all = "snake_case")]
pub enum PromotionDecision {
    PromoteCandidate {
        candidate_id: CandidateId,
        speedup_ratio: f64,
        speedup_pct: f64,
    },
    RetainBaseline {
        reason: String,
    },
    NoVerifiedCandidate {
        reason: String,
    },
    HaltedQuarantine {
        reason: String,
    },
}

/// Configuration for a deterministic offline search run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchConfig {
    pub strategy: SearchStrategy,
    pub seed: u64,
    pub max_evaluations: usize,
    pub population_size: usize,
    pub elite_count: usize,
    pub tournament_k: usize,
    pub mutation_rate_pct: u32,
    pub noise_floor_pct: f64,
    pub baseline: CandidateGenome,
}

impl SearchConfig {
    /// Constructs a validated default config for `strategy`, `seed`, and `max_evaluations`.
    #[must_use]
    pub fn new(
        strategy: SearchStrategy,
        seed: u64,
        max_evaluations: usize,
        baseline: CandidateGenome,
    ) -> Self {
        Self {
            strategy,
            seed,
            max_evaluations,
            population_size: 8,
            elite_count: 2,
            tournament_k: 3,
            mutation_rate_pct: 45,
            noise_floor_pct: 2.0,
            baseline,
        }
    }

    pub fn validate(&self) -> Result<()> {
        self.baseline.validate()?;
        if self.max_evaluations == 0 {
            return Err(KernelxError::InvalidWorkload {
                reason: "max_evaluations must be >= 1".to_string(),
            });
        }
        if self.population_size < 2 {
            return Err(KernelxError::InvalidWorkload {
                reason: "population_size must be >= 2".to_string(),
            });
        }
        if self.elite_count == 0 || self.elite_count > self.population_size {
            return Err(KernelxError::InvalidWorkload {
                reason: "elite_count must be in 1..=population_size".to_string(),
            });
        }
        if self.tournament_k == 0 {
            return Err(KernelxError::InvalidWorkload {
                reason: "tournament_k must be >= 1".to_string(),
            });
        }
        if !self.noise_floor_pct.is_finite() || self.noise_floor_pct < 0.0 {
            return Err(KernelxError::InvalidWorkload {
                reason: "noise_floor_pct must be finite and >= 0.0".to_string(),
            });
        }
        Ok(())
    }
}

/// Trait implemented by CPU test mocks or real GPU evaluators.
///
/// Keeping this trait abstract ensures `kernelx-search` has zero CUDA dependencies.
pub trait CandidateEvaluator {
    fn execution_mode(&self) -> ExecutionMode;
    fn evaluate(&mut self, genome: &CandidateGenome) -> Result<EvaluationOutcome>;
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct QueuedCandidate {
    genome: CandidateGenome,
    generation: usize,
    parent_ids: Vec<String>,
}

/// Exact serializable state of a running or paused search for bit-for-bit resume.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchCheckpoint {
    pub schema_version: u32,
    pub config: SearchConfig,
    pub rng: SearchRng,
    pub next_grid_index: usize,
    pub generation: usize,
    pub baseline_queued: bool,
    pending_queue: VecDeque<QueuedCandidate>,
    pub evaluated_digests: BTreeSet<String>,
    pub records: Vec<EvaluationRecord>,
    pub duplicates_skipped: usize,
    pub halted_reason: Option<String>,
}

/// Complete final report returned at the end of a search run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchSummary {
    pub execution_mode: ExecutionMode,
    pub strategy: SearchStrategy,
    pub seed: u64,
    pub total_evaluations: usize,
    pub verified_count: usize,
    pub failed_count: usize,
    pub duplicates_skipped: usize,
    pub baseline_record: Option<EvaluationRecord>,
    pub best_record: Option<EvaluationRecord>,
    pub decision: PromotionDecision,
    pub pareto_latency_vs_compile: Vec<ParetoPoint>,
    pub pareto_latency_vs_smem: Vec<ParetoPoint>,
    pub records: Vec<EvaluationRecord>,
}

/// Stateful, deterministic, resumable offline search engine.
#[derive(Debug, Clone)]
pub struct SearchEngine {
    space: SearchSpace,
    legal_genomes: Vec<CandidateGenome>,
    state: SearchCheckpoint,
}

impl SearchEngine {
    /// Creates a new search engine anchored to `config.baseline` as evaluation 0.
    pub fn new(space: SearchSpace, config: SearchConfig) -> Result<Self> {
        config.validate()?;
        if config.baseline.op != space.op {
            return Err(KernelxError::InvalidWorkload {
                reason: format!(
                    "baseline op {} does not match search space op {}",
                    config.baseline.op.as_str(),
                    space.op.as_str()
                ),
            });
        }
        let legal_genomes = space.enumerate_legal()?;
        let rng = SearchRng::new(config.seed);
        let state = SearchCheckpoint {
            schema_version: SCHEMA_VERSION_V1,
            config,
            rng,
            next_grid_index: 0,
            generation: 0,
            baseline_queued: false,
            pending_queue: VecDeque::new(),
            evaluated_digests: BTreeSet::new(),
            records: Vec::new(),
            duplicates_skipped: 0,
            halted_reason: None,
        };
        Ok(Self {
            space,
            legal_genomes,
            state,
        })
    }

    /// Restores an interrupted search engine from a previously persisted [`SearchCheckpoint`].
    pub fn from_checkpoint(space: SearchSpace, checkpoint: SearchCheckpoint) -> Result<Self> {
        if checkpoint.schema_version != SCHEMA_VERSION_V1 {
            return Err(KernelxError::SchemaVersionMismatch {
                record: "search_checkpoint".to_string(),
                expected: SCHEMA_VERSION_V1,
                actual: checkpoint.schema_version,
            });
        }
        checkpoint.config.validate()?;
        let legal_genomes = space.enumerate_legal()?;
        Ok(Self {
            space,
            legal_genomes,
            state: checkpoint,
        })
    }

    /// Exports a snapshot suitable for atomic persistence after every evaluation.
    #[must_use]
    pub fn checkpoint(&self) -> SearchCheckpoint {
        self.state.clone()
    }

    /// Returns whether the engine has exhausted its budget, space, or halted on fatal quarantine.
    #[must_use]
    pub fn is_finished(&self) -> bool {
        self.state.halted_reason.is_some()
            || self.state.records.len() >= self.state.config.max_evaluations
            || self.state.evaluated_digests.len() > self.legal_genomes.len()
    }

    /// Executes at most one novel candidate evaluation and returns the recorded outcome.
    pub fn step(
        &mut self,
        evaluator: &mut dyn CandidateEvaluator,
    ) -> Result<Option<EvaluationRecord>> {
        if self.state.halted_reason.is_some()
            || self.state.records.len() >= self.state.config.max_evaluations
        {
            return Ok(None);
        }

        let Some(next) = self.next_novel_candidate() else {
            return Ok(None);
        };

        let digest = next.genome.digest().to_string();
        let candidate_id = next.genome.candidate_id();
        let outcome = evaluator.evaluate(&next.genome)?;
        let eval_index = self.state.records.len();

        let rec = EvaluationRecord {
            eval_index,
            candidate_id,
            genome_digest: digest.clone(),
            genome: next.genome,
            generation: next.generation,
            parent_ids: next.parent_ids,
            execution_mode: evaluator.execution_mode(),
            outcome: outcome.clone(),
        };

        self.state.evaluated_digests.insert(digest);
        self.state.records.push(rec.clone());

        if let EvaluationOutcome::FatalQuarantined { reason } = outcome {
            self.state.halted_reason = Some(reason);
        }

        Ok(Some(rec))
    }

    /// Runs the search to completion, invoking `on_record` after each evaluated candidate.
    pub fn run_with_callback<F>(
        &mut self,
        evaluator: &mut dyn CandidateEvaluator,
        mut on_record: F,
    ) -> Result<SearchSummary>
    where
        F: FnMut(&EvaluationRecord, &SearchCheckpoint) -> Result<()>,
    {
        while let Some(rec) = self.step(evaluator)? {
            let ckpt = self.checkpoint();
            on_record(&rec, &ckpt)?;
        }
        Ok(self.summary(evaluator.execution_mode()))
    }

    /// Runs the search to completion without an external persistence callback.
    pub fn run_to_completion(
        &mut self,
        evaluator: &mut dyn CandidateEvaluator,
    ) -> Result<SearchSummary> {
        self.run_with_callback(evaluator, |_, _| Ok(()))
    }

    /// Summarizes current verified winners, baseline decision, and 2D Pareto frontiers.
    #[must_use]
    pub fn summary(&self, execution_mode: ExecutionMode) -> SearchSummary {
        let total_evaluations = self.state.records.len();
        let verified: Vec<&EvaluationRecord> = self
            .state
            .records
            .iter()
            .filter(|r| r.outcome.rankable_latency_us().is_some())
            .collect();
        let verified_count = verified.len();
        let failed_count = total_evaluations.saturating_sub(verified_count);

        let baseline_digest = self.state.config.baseline.digest().to_string();
        let baseline_record = self
            .state
            .records
            .iter()
            .find(|r| r.genome_digest == baseline_digest)
            .cloned();

        let best_record = verified
            .iter()
            .copied()
            .min_by(|a, b| {
                let la = a.outcome.rankable_latency_us().unwrap_or(f64::INFINITY);
                let lb = b.outcome.rankable_latency_us().unwrap_or(f64::INFINITY);
                la.total_cmp(&lb)
                    .then_with(|| a.eval_index.cmp(&b.eval_index))
            })
            .cloned();

        let decision = if let Some(reason) = &self.state.halted_reason {
            PromotionDecision::HaltedQuarantine {
                reason: reason.clone(),
            }
        } else {
            match (&baseline_record, &best_record) {
                (_, None) => PromotionDecision::NoVerifiedCandidate {
                    reason: "zero candidates passed correctness verification".to_string(),
                },
                (Some(base), Some(best)) => {
                    match (
                        base.outcome.rankable_latency_us(),
                        best.outcome.rankable_latency_us(),
                    ) {
                        (Some(base_us), Some(best_us)) => {
                            let speedup_ratio = base_us / best_us;
                            let speedup_pct = ((base_us - best_us) / base_us) * 100.0;
                            if best.genome_digest == base.genome_digest {
                                PromotionDecision::RetainBaseline {
                                    reason: "baseline remained the fastest verified configuration"
                                        .to_string(),
                                }
                            } else if speedup_pct > self.state.config.noise_floor_pct {
                                PromotionDecision::PromoteCandidate {
                                    candidate_id: best.candidate_id.clone(),
                                    speedup_ratio,
                                    speedup_pct,
                                }
                            } else {
                                PromotionDecision::RetainBaseline {
                                    reason: format!(
                                        "best speedup ({speedup_pct:.2}%) did not exceed noise floor ({:.2}%)",
                                        self.state.config.noise_floor_pct
                                    ),
                                }
                            }
                        }
                        (None, Some(_)) => PromotionDecision::PromoteCandidate {
                            candidate_id: best.candidate_id.clone(),
                            speedup_ratio: 1.0,
                            speedup_pct: 0.0,
                        },
                        _ => PromotionDecision::NoVerifiedCandidate {
                            reason: "no verified latency available".to_string(),
                        },
                    }
                }
                (None, Some(best)) => PromotionDecision::PromoteCandidate {
                    candidate_id: best.candidate_id.clone(),
                    speedup_ratio: 1.0,
                    speedup_pct: 0.0,
                },
            }
        };

        let mut compile_pts = Vec::with_capacity(verified.len());
        let mut smem_pts = Vec::with_capacity(verified.len());
        for rec in verified {
            if let EvaluationOutcome::Verified {
                median_us,
                compile_ms,
                shared_mem_bytes,
                ..
            } = rec.outcome
            {
                compile_pts.push(ParetoPoint {
                    candidate_id: rec.candidate_id.clone(),
                    genome: rec.genome,
                    median_us,
                    secondary_metric: compile_ms,
                    secondary_label: "compile_ms".to_string(),
                });
                smem_pts.push(ParetoPoint {
                    candidate_id: rec.candidate_id.clone(),
                    genome: rec.genome,
                    median_us,
                    secondary_metric: f64::from(shared_mem_bytes),
                    secondary_label: "shared_mem_bytes".to_string(),
                });
            }
        }

        SearchSummary {
            execution_mode,
            strategy: self.state.config.strategy,
            seed: self.state.config.seed,
            total_evaluations,
            verified_count,
            failed_count,
            duplicates_skipped: self.state.duplicates_skipped,
            baseline_record,
            best_record,
            decision,
            pareto_latency_vs_compile: compute_pareto_frontier(&compile_pts),
            pareto_latency_vs_smem: compute_pareto_frontier(&smem_pts),
            records: self.state.records.clone(),
        }
    }

    fn next_novel_candidate(&mut self) -> Option<QueuedCandidate> {
        // Evaluation 0 is always the configured baseline genome.
        if !self.state.baseline_queued {
            self.state.baseline_queued = true;
            let base_digest = self.state.config.baseline.digest().to_string();
            if !self.state.evaluated_digests.contains(&base_digest) {
                return Some(QueuedCandidate {
                    genome: self.state.config.baseline,
                    generation: 0,
                    parent_ids: Vec::new(),
                });
            }
        }

        match self.state.config.strategy {
            SearchStrategy::Grid => self.next_grid_candidate(),
            SearchStrategy::Random => self.next_random_candidate(),
            SearchStrategy::Evolutionary => self.next_evolutionary_candidate(),
        }
    }

    fn next_grid_candidate(&mut self) -> Option<QueuedCandidate> {
        while self.state.next_grid_index < self.legal_genomes.len() {
            let g = self.legal_genomes[self.state.next_grid_index];
            self.state.next_grid_index += 1;
            let d = g.digest().to_string();
            if self.state.evaluated_digests.contains(&d) {
                self.state.duplicates_skipped += 1;
                continue;
            }
            return Some(QueuedCandidate {
                genome: g,
                generation: 0,
                parent_ids: Vec::new(),
            });
        }
        None
    }

    fn next_random_candidate(&mut self) -> Option<QueuedCandidate> {
        let total = self.legal_genomes.len();
        let max_probes = total.saturating_mul(4).max(16);
        for _ in 0..max_probes {
            let idx = self.state.rng.gen_range(total);
            let g = self.legal_genomes[idx];
            let d = g.digest().to_string();
            if self.state.evaluated_digests.contains(&d) {
                self.state.duplicates_skipped += 1;
                continue;
            }
            return Some(QueuedCandidate {
                genome: g,
                generation: 0,
                parent_ids: Vec::new(),
            });
        }
        // Deterministic fallback scan so random search exhausts small spaces without spinning.
        self.first_unvisited_legal(0)
    }

    fn next_evolutionary_candidate(&mut self) -> Option<QueuedCandidate> {
        loop {
            if let Some(cand) = self.state.pending_queue.pop_front() {
                let d = cand.genome.digest().to_string();
                if self.state.evaluated_digests.contains(&d) {
                    self.state.duplicates_skipped += 1;
                    continue;
                }
                return Some(cand);
            }
            if !self.refill_evolutionary_generation() {
                return None;
            }
        }
    }

    fn refill_evolutionary_generation(&mut self) -> bool {
        let pop_size = self.state.config.population_size;
        let mut queued_digests: BTreeSet<String> = self.state.evaluated_digests.clone();

        // Generation 0: seed initial diverse population from legal genomes.
        if self.state.generation == 0 && self.state.records.len() < pop_size {
            let needed = pop_size.saturating_sub(self.state.records.len());
            for _ in 0..needed {
                if let Some(g) = self.sample_unseen_random(&queued_digests) {
                    queued_digests.insert(g.digest().to_string());
                    self.state.pending_queue.push_back(QueuedCandidate {
                        genome: g,
                        generation: 0,
                        parent_ids: Vec::new(),
                    });
                }
            }
            if !self.state.pending_queue.is_empty() {
                return true;
            }
        }

        // Advance to next generation using tournament selection + crossover + legal mutation.
        self.state.generation += 1;
        let gen = self.state.generation;
        let verified_pool: Vec<EvaluationRecord> = self
            .state
            .records
            .iter()
            .filter(|r| r.outcome.rankable_latency_us().is_some())
            .cloned()
            .collect();

        if verified_pool.is_empty() {
            // No verified parents yet: explore unseen random legal genomes.
            for _ in 0..pop_size {
                if let Some(g) = self.sample_unseen_random(&queued_digests) {
                    queued_digests.insert(g.digest().to_string());
                    self.state.pending_queue.push_back(QueuedCandidate {
                        genome: g,
                        generation: gen,
                        parent_ids: Vec::new(),
                    });
                }
            }
            return !self.state.pending_queue.is_empty();
        }

        // Sort verified pool by latency ascending for elitism seeding.
        let mut sorted_pool = verified_pool;
        sorted_pool.sort_by(|a, b| {
            let la = a.outcome.rankable_latency_us().unwrap_or(f64::INFINITY);
            let lb = b.outcome.rankable_latency_us().unwrap_or(f64::INFINITY);
            la.total_cmp(&lb)
                .then_with(|| a.eval_index.cmp(&b.eval_index))
        });

        let elite_n = self.state.config.elite_count.min(sorted_pool.len());
        let mut produced = 0_usize;
        let attempts_limit = pop_size.saturating_mul(12).max(24);
        let mut attempts = 0_usize;

        while produced < pop_size && attempts < attempts_limit {
            attempts += 1;
            let parent_a = if produced < elite_n {
                sorted_pool[produced].clone()
            } else {
                self.tournament_select(&sorted_pool)
            };
            let parent_b = self.tournament_select(&sorted_pool);
            let child = self.crossover_and_mutate(parent_a.genome, parent_b.genome);
            if child.validate().is_err() {
                continue;
            }
            let digest = child.digest().to_string();
            if queued_digests.contains(&digest) {
                self.state.duplicates_skipped += 1;
                continue;
            }
            queued_digests.insert(digest);
            let mut parents = vec![parent_a.candidate_id.0.clone()];
            if parent_b.candidate_id.0 != parent_a.candidate_id.0 {
                parents.push(parent_b.candidate_id.0.clone());
            }
            self.state.pending_queue.push_back(QueuedCandidate {
                genome: child,
                generation: gen,
                parent_ids: parents,
            });
            produced += 1;
        }

        // If mutations saturated around elites in a compact space, fill remaining slots with unseen legal genomes.
        while produced < pop_size {
            let Some(g) = self.sample_unseen_random(&queued_digests) else {
                break;
            };
            queued_digests.insert(g.digest().to_string());
            self.state.pending_queue.push_back(QueuedCandidate {
                genome: g,
                generation: gen,
                parent_ids: Vec::new(),
            });
            produced += 1;
        }

        !self.state.pending_queue.is_empty()
    }

    fn tournament_select(&mut self, pool: &[EvaluationRecord]) -> EvaluationRecord {
        let k = self.state.config.tournament_k.min(pool.len()).max(1);
        let mut best_idx = self.state.rng.gen_range(pool.len());
        let mut best_lat = pool[best_idx]
            .outcome
            .rankable_latency_us()
            .unwrap_or(f64::INFINITY);
        for _ in 1..k {
            let idx = self.state.rng.gen_range(pool.len());
            let lat = pool[idx]
                .outcome
                .rankable_latency_us()
                .unwrap_or(f64::INFINITY);
            if lat < best_lat {
                best_lat = lat;
                best_idx = idx;
            }
        }
        pool[best_idx].clone()
    }

    fn crossover_and_mutate(&mut self, a: CandidateGenome, b: CandidateGenome) -> CandidateGenome {
        let mut child = CandidateGenome {
            op: self.space.op,
            block_threads: if self.state.rng.chance_pct(50) {
                a.block_threads
            } else {
                b.block_threads
            },
            vector_width: if self.state.rng.chance_pct(50) {
                a.vector_width
            } else {
                b.vector_width
            },
            reduction: if self.state.rng.chance_pct(50) {
                a.reduction
            } else {
                b.reduction
            },
            unroll_factor: if self.state.rng.chance_pct(50) {
                a.unroll_factor
            } else {
                b.unroll_factor
            },
            rows_per_block: if self.state.rng.chance_pct(50) {
                a.rows_per_block
            } else {
                b.rows_per_block
            },
            use_fast_math: if self.state.rng.chance_pct(50) {
                a.use_fast_math
            } else {
                b.use_fast_math
            },
        };

        let m = self.state.config.mutation_rate_pct;
        if self.state.rng.chance_pct(m) && !self.space.block_threads.is_empty() {
            let i = self.state.rng.gen_range(self.space.block_threads.len());
            child.block_threads = self.space.block_threads[i];
        }
        if self.state.rng.chance_pct(m) && !self.space.vector_widths.is_empty() {
            let i = self.state.rng.gen_range(self.space.vector_widths.len());
            child.vector_width = self.space.vector_widths[i];
        }
        if self.state.rng.chance_pct(m) && !self.space.reductions.is_empty() {
            let i = self.state.rng.gen_range(self.space.reductions.len());
            child.reduction = self.space.reductions[i];
        }
        if self.state.rng.chance_pct(m) && !self.space.unroll_factors.is_empty() {
            let i = self.state.rng.gen_range(self.space.unroll_factors.len());
            child.unroll_factor = self.space.unroll_factors[i];
        }
        if self.state.rng.chance_pct(m) && !self.space.rows_per_block.is_empty() {
            let i = self.state.rng.gen_range(self.space.rows_per_block.len());
            child.rows_per_block = self.space.rows_per_block[i];
        }
        if self.state.rng.chance_pct(m) && !self.space.fast_math_options.is_empty() {
            let i = self.state.rng.gen_range(self.space.fast_math_options.len());
            child.use_fast_math = self.space.fast_math_options[i];
        }
        child
    }

    fn sample_unseen_random(&mut self, excluded: &BTreeSet<String>) -> Option<CandidateGenome> {
        let total = self.legal_genomes.len();
        let probes = total.saturating_mul(2).max(12);
        for _ in 0..probes {
            let idx = self.state.rng.gen_range(total);
            let g = self.legal_genomes[idx];
            if !excluded.contains(&g.digest().to_string()) {
                return Some(g);
            }
        }
        self.legal_genomes
            .iter()
            .find(|&&g| !excluded.contains(&g.digest().to_string()))
            .copied()
    }

    fn first_unvisited_legal(&self, generation: usize) -> Option<QueuedCandidate> {
        for &g in &self.legal_genomes {
            if !self
                .state
                .evaluated_digests
                .contains(&g.digest().to_string())
            {
                return Some(QueuedCandidate {
                    genome: g,
                    generation,
                    parent_ids: Vec::new(),
                });
            }
        }
        None
    }
}
