//! Typed, bounded kernel parameter genomes and legal search space enumeration.

use kernelx_core::{CandidateId, KernelxError, Result, Sha256Digest};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Supported reviewed kernel operator families in the typed search space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchOp {
    VectorAdd,
    FusedElementwise,
    Softmax,
    RmsNorm,
    SwiGlu,
    FusedResidualRmsNorm,
}

impl SearchOp {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::VectorAdd => "vector_add",
            Self::FusedElementwise => "fused_elementwise",
            Self::Softmax => "softmax",
            Self::RmsNorm => "rms_norm",
            Self::SwiGlu => "swiglu",
            Self::FusedResidualRmsNorm => "fused_residual_rmsnorm",
        }
    }

    #[must_use]
    pub const fn is_row_reduction(self) -> bool {
        matches!(
            self,
            Self::Softmax | Self::RmsNorm | Self::FusedResidualRmsNorm
        )
    }
}

/// Parallel block reduction strategy for row-wise operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReductionKind {
    WarpShuffle,
    SharedTree,
}

/// Typed, bounded kernel configuration genome (no free-form source strings).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CandidateGenome {
    pub op: SearchOp,
    pub block_threads: u32,
    pub vector_width: u32,
    pub reduction: ReductionKind,
    pub unroll_factor: u32,
    pub rows_per_block: u32,
    pub use_fast_math: bool,
}

impl CandidateGenome {
    /// Validates every parameter against legal hardware and template invariants.
    pub fn validate(&self) -> Result<()> {
        if !matches!(
            self.block_threads,
            32 | 64 | 96 | 128 | 192 | 256 | 512 | 1024
        ) {
            return Err(KernelxError::InvalidLaunchDims {
                reason: format!(
                    "block_threads {} must be one of [32, 64, 96, 128, 192, 256, 512, 1024]",
                    self.block_threads
                ),
            });
        }
        if self.op.is_row_reduction()
            && self.reduction == ReductionKind::SharedTree
            && !self.block_threads.is_power_of_two()
        {
            return Err(KernelxError::InvalidLaunchDims {
                reason: format!(
                    "shared_tree reduction requires power-of-two block_threads, got {}",
                    self.block_threads
                ),
            });
        }
        if !matches!(self.vector_width, 1 | 2 | 4) {
            return Err(KernelxError::InvalidWorkload {
                reason: format!("vector_width {} must be 1, 2, or 4", self.vector_width),
            });
        }
        if !matches!(self.unroll_factor, 1 | 2 | 4) {
            return Err(KernelxError::InvalidWorkload {
                reason: format!("unroll_factor {} must be 1, 2, or 4", self.unroll_factor),
            });
        }
        if !matches!(self.rows_per_block, 1 | 2 | 4) {
            return Err(KernelxError::InvalidWorkload {
                reason: format!("rows_per_block {} must be 1, 2, or 4", self.rows_per_block),
            });
        }
        Ok(())
    }

    /// Computes a canonical SHA-256 digest for global deduplication.
    #[must_use]
    pub fn digest(&self) -> Sha256Digest {
        let canonical = format!(
            "op={};bt={};vw={};red={:?};unroll={};rpb={};fm={}",
            self.op.as_str(),
            self.block_threads,
            self.vector_width,
            self.reduction,
            self.unroll_factor,
            self.rows_per_block,
            self.use_fast_math
        );
        Sha256Digest::of_bytes(canonical.as_bytes())
    }

    /// Returns a deterministic short `CandidateId` derived from the canonical genome digest.
    #[must_use]
    pub fn candidate_id(&self) -> CandidateId {
        let hex = self.digest().to_string();
        CandidateId(format!("cand_{}", &hex[..16]))
    }

    /// Returns static shared-memory footprint in bytes used by this genome's reduction template.
    #[must_use]
    pub const fn shared_mem_bytes(&self) -> u32 {
        if !self.op.is_row_reduction() {
            return 0;
        }
        match self.reduction {
            ReductionKind::WarpShuffle => 32 * 4,
            ReductionKind::SharedTree => self.block_threads * 4,
        }
    }
}

/// Bounded discrete search space for a single operator family.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchSpace {
    pub op: SearchOp,
    pub block_threads: Vec<u32>,
    pub vector_widths: Vec<u32>,
    pub reductions: Vec<ReductionKind>,
    pub unroll_factors: Vec<u32>,
    pub rows_per_block: Vec<u32>,
    pub fast_math_options: Vec<bool>,
}

impl SearchSpace {
    /// Returns a conservative, validated baseline genome for `op`.
    #[must_use]
    pub const fn baseline_for_op(op: SearchOp) -> CandidateGenome {
        CandidateGenome {
            op,
            block_threads: 256,
            vector_width: 1,
            reduction: ReductionKind::WarpShuffle,
            unroll_factor: 1,
            rows_per_block: 1,
            use_fast_math: false,
        }
    }

    /// Returns a bounded, hardware-realistic search space tailored to `op`.
    #[must_use]
    pub fn default_for_op(op: SearchOp) -> Self {
        match op {
            SearchOp::VectorAdd | SearchOp::FusedElementwise | SearchOp::SwiGlu => Self {
                op,
                block_threads: vec![128, 256, 512],
                vector_widths: vec![1, 2, 4],
                reductions: vec![ReductionKind::WarpShuffle],
                unroll_factors: vec![1, 2, 4],
                rows_per_block: vec![1],
                fast_math_options: vec![false, true],
            },
            SearchOp::Softmax => Self {
                op,
                block_threads: vec![64, 128, 256, 512],
                vector_widths: vec![1],
                reductions: vec![ReductionKind::WarpShuffle, ReductionKind::SharedTree],
                unroll_factors: vec![1, 2, 4],
                rows_per_block: vec![1, 2, 4],
                fast_math_options: vec![false],
            },
            SearchOp::RmsNorm | SearchOp::FusedResidualRmsNorm => Self {
                op,
                block_threads: vec![64, 128, 256, 512],
                vector_widths: vec![1, 4],
                reductions: vec![ReductionKind::WarpShuffle, ReductionKind::SharedTree],
                unroll_factors: vec![1, 2, 4],
                rows_per_block: vec![1, 2, 4],
                fast_math_options: vec![false],
            },
        }
    }

    /// Enumerates every legal, deduplicated genome in deterministic canonical order.
    pub fn enumerate_legal(&self) -> Result<Vec<CandidateGenome>> {
        let mut seen = BTreeSet::new();
        let mut legal = Vec::new();
        for &bt in &self.block_threads {
            for &vw in &self.vector_widths {
                for &red in &self.reductions {
                    for &unroll in &self.unroll_factors {
                        for &rpb in &self.rows_per_block {
                            for &fm in &self.fast_math_options {
                                let g = CandidateGenome {
                                    op: self.op,
                                    block_threads: bt,
                                    vector_width: vw,
                                    reduction: red,
                                    unroll_factor: unroll,
                                    rows_per_block: rpb,
                                    use_fast_math: fm,
                                };
                                if g.validate().is_ok() {
                                    let d = g.digest().to_string();
                                    if seen.insert(d) {
                                        legal.push(g);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if legal.is_empty() {
            return Err(KernelxError::InvalidWorkload {
                reason: format!(
                    "search space for {} produced zero legal candidate genomes",
                    self.op.as_str()
                ),
            });
        }
        Ok(legal)
    }
}
