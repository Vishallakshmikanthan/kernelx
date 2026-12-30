//! Robust statistical summaries and speedup classification for GPU microbenchmarks (P05-T02).

use kernelx_core::{KernelxError, Result};
use serde::{Deserialize, Serialize};

/// Statistical distribution computed over raw timing samples (in microseconds).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TimingStats {
    pub sample_count: usize,
    pub min_us: f64,
    pub p25_us: f64,
    pub median_us: f64,
    pub p75_us: f64,
    pub iqr_us: f64,
    pub mean_us: f64,
    pub std_dev_us: f64,
    pub p95_us: Option<f64>,
    pub p99_us: Option<f64>,
    pub samples_us: Vec<f64>,
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    let last = sorted.len() - 1;
    #[allow(clippy::cast_precision_loss)]
    let pos = p * (last as f64);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let lo = (pos.floor() as usize).min(last);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let hi = (pos.ceil() as usize).min(last);
    #[allow(clippy::cast_precision_loss)]
    let frac = pos - (lo as f64);
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

/// Computes median, quartiles, IQR, mean, std dev, and (when sample count >= 20 / 100) p95/p99.
pub fn summarize_samples_us(samples_us: &[f64]) -> Result<TimingStats> {
    if samples_us.is_empty() {
        return Err(KernelxError::InvalidWorkload {
            reason: "cannot summarize empty timing samples".to_string(),
        });
    }
    if samples_us.iter().any(|v| !v.is_finite() || *v < 0.0) {
        return Err(KernelxError::InvalidWorkload {
            reason: "timing samples must all be finite and non-negative".to_string(),
        });
    }

    let mut sorted = samples_us.to_vec();
    sorted.sort_by(f64::total_cmp);

    let n = sorted.len();
    #[allow(clippy::cast_precision_loss)]
    let n_f = n as f64;
    let mean_us = sorted.iter().sum::<f64>() / n_f;
    let variance = sorted
        .iter()
        .map(|v| {
            let d = v - mean_us;
            d * d
        })
        .sum::<f64>()
        / n_f;
    let std_dev_us = variance.sqrt();

    let min_us = sorted[0];
    let p25_us = percentile_sorted(&sorted, 0.25);
    let median_us = percentile_sorted(&sorted, 0.50);
    let p75_us = percentile_sorted(&sorted, 0.75);
    let iqr_us = p75_us - p25_us;
    let p95_us = (n >= 20).then(|| percentile_sorted(&sorted, 0.95));
    let p99_us = (n >= 100).then(|| percentile_sorted(&sorted, 0.99));

    Ok(TimingStats {
        sample_count: n,
        min_us,
        p25_us,
        median_us,
        p75_us,
        iqr_us,
        mean_us,
        std_dev_us,
        p95_us,
        p99_us,
        samples_us: samples_us.to_vec(),
    })
}

/// Outcome of an interleaved A/B latency comparison (`baseline` vs `candidate`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComparisonOutcome {
    CandidateFaster,
    InconclusiveNoise,
    BaselineRetained,
}

/// Structured A/B speedup comparison under a matched protocol.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AbComparison {
    pub baseline_median_us: f64,
    pub candidate_median_us: f64,
    pub speedup: f64,
    pub combined_iqr_us: f64,
    pub outcome: ComparisonOutcome,
}

/// Compares baseline vs candidate distributions honestly: speedups smaller than combined noise
/// (`max(1% of baseline, 0.5 * combined_iqr)`) are labeled `InconclusiveNoise`.
#[must_use]
pub fn compare_ab(baseline: &TimingStats, candidate: &TimingStats) -> AbComparison {
    let speedup = if candidate.median_us > 0.0 {
        baseline.median_us / candidate.median_us
    } else {
        0.0
    };
    let combined_iqr_us = baseline.iqr_us + candidate.iqr_us;
    let delta = baseline.median_us - candidate.median_us;
    let noise_floor = (baseline.median_us * 0.01).max(combined_iqr_us * 0.5);

    let outcome = if delta > noise_floor {
        ComparisonOutcome::CandidateFaster
    } else if delta.abs() <= noise_floor {
        ComparisonOutcome::InconclusiveNoise
    } else {
        ComparisonOutcome::BaselineRetained
    };

    AbComparison {
        baseline_median_us: baseline.median_us,
        candidate_median_us: candidate.median_us,
        speedup,
        combined_iqr_us,
        outcome,
    }
}

/// Effective algorithmic bandwidth in GB/s (`declared_bytes / seconds / 1e9`).
#[must_use]
pub fn effective_bandwidth_gbs(declared_bytes: u64, latency_us: f64) -> f64 {
    if latency_us <= 0.0 {
        return 0.0;
    }
    #[allow(clippy::cast_precision_loss)]
    let bytes_f = declared_bytes as f64;
    // bytes / (us * 1e-6) / 1e9 = bytes / (us * 1e3)
    bytes_f / (latency_us * 1e3)
}

/// Achieved throughput in GFLOP/s (`declared_flops / seconds / 1e9`).
#[must_use]
pub fn achieved_gflops(declared_flops: u64, latency_us: f64) -> f64 {
    if latency_us <= 0.0 {
        return 0.0;
    }
    #[allow(clippy::cast_precision_loss)]
    let flops_f = declared_flops as f64;
    flops_f / (latency_us * 1e3)
}
