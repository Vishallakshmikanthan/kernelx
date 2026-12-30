//! Two-dimensional Pareto frontier archive for multi-objective kernel trade-offs.

use crate::genome::CandidateGenome;
use kernelx_core::CandidateId;
use serde::{Deserialize, Serialize};

/// A verified candidate point on a 2D minimization objective space `(median_us, secondary_metric)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParetoPoint {
    pub candidate_id: CandidateId,
    pub genome: CandidateGenome,
    pub median_us: f64,
    pub secondary_metric: f64,
    pub secondary_label: String,
}

/// Computes the exact non-dominated 2D Pareto frontier minimizing `(median_us, secondary_metric)`.
///
/// Point A dominates point B iff `A.median_us <= B.median_us`,
/// `A.secondary_metric <= B.secondary_metric`, and at least one inequality is strict.
#[must_use]
pub fn compute_pareto_frontier(points: &[ParetoPoint]) -> Vec<ParetoPoint> {
    let mut frontier = Vec::new();
    for (i, cand) in points.iter().enumerate() {
        let dominated = points.iter().enumerate().any(|(j, other)| {
            if i == j {
                return false;
            }
            let le_both = other.median_us <= cand.median_us
                && other.secondary_metric <= cand.secondary_metric;
            let lt_one =
                other.median_us < cand.median_us || other.secondary_metric < cand.secondary_metric;
            le_both && lt_one
        });
        if !dominated {
            frontier.push(cand.clone());
        }
    }
    frontier.sort_by(|a, b| {
        a.median_us
            .total_cmp(&b.median_us)
            .then_with(|| a.secondary_metric.total_cmp(&b.secondary_metric))
            .then_with(|| a.candidate_id.0.cmp(&b.candidate_id.0))
    });
    frontier
}
