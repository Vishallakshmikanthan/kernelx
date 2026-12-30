//! Deterministic offline search engine (grid, random, evolutionary, Pareto archive) for KERNELX.
//!
//! Strictly CUDA-free by architecture: evaluates candidates exclusively via [`CandidateEvaluator`].

pub mod engine;
pub mod genome;
pub mod pareto;
pub mod rng;

pub use engine::{
    CandidateEvaluator, EvaluationOutcome, EvaluationRecord, PromotionDecision, SearchCheckpoint,
    SearchConfig, SearchEngine, SearchStrategy, SearchSummary,
};
pub use genome::{CandidateGenome, ReductionKind, SearchOp, SearchSpace};
pub use pareto::{compute_pareto_frontier, ParetoPoint};
pub use rng::SearchRng;
