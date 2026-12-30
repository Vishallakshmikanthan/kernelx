//! Provider-independent typed kernel proposal schemas, offline deterministic mutation proposer,
//! privacy redaction guards, and fail-closed JSON response validation (Phase P08).
//!
//! No external network requests are made and no free-form GPU source code strings are accepted.

use kernelx_core::{KernelxError, Result, SCHEMA_VERSION_V1};
use kernelx_search::{CandidateGenome, SearchOp, SearchRng, SearchSpace};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Strict upper bound on raw JSON proposal payload bytes (32 KiB).
pub const MAX_PROPOSAL_JSON_BYTES: usize = 32 * 1024;

/// Sanitized public hardware summary safe to serialize into proposal requests (no UUIDs/paths).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RedactedHardwareContext {
    pub gpu_model_class: String,
    pub compute_capability: String,
    pub multiprocessor_count: u32,
    pub warp_size: u32,
}

impl RedactedHardwareContext {
    /// Builds a validated public hardware summary, rejecting private identifiers fail-closed.
    pub fn new(
        gpu_model_class: impl Into<String>,
        compute_capability: impl Into<String>,
        multiprocessor_count: u32,
        warp_size: u32,
    ) -> Result<Self> {
        let model = gpu_model_class.into();
        let cc = compute_capability.into();
        for (field, val) in [("gpu_model_class", &model), ("compute_capability", &cc)] {
            if val.contains("GPU-")
                || val.contains(":\\")
                || val.contains("/home/")
                || val.contains("/Users/")
            {
                return Err(KernelxError::InvalidWorkload {
                    reason: format!(
                        "redaction guard rejected private identifier or path in {field}"
                    ),
                });
            }
        }
        Ok(Self {
            gpu_model_class: model,
            compute_capability: cc,
            multiprocessor_count,
            warp_size,
        })
    }
}

/// Compact summary of one prior verified evaluation fed back to a proposer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProposalHistoryEntry {
    pub genome: CandidateGenome,
    pub median_us: Option<f64>,
    pub verified: bool,
}

/// Versioned, redacted request sent to any [`ProposalProvider`] (offline or optional external).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProposalRequest {
    pub schema_version: u32,
    pub op: SearchOp,
    pub workload_shape: Vec<u64>,
    pub hardware: RedactedHardwareContext,
    pub history: Vec<ProposalHistoryEntry>,
    pub max_proposals: usize,
}

/// One typed parameter-space proposal with short human rationale (never free-form code).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CandidateProposal {
    pub genome: CandidateGenome,
    pub rationale: String,
}

/// Versioned response returned by any [`ProposalProvider`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProposalResponse {
    pub schema_version: u32,
    pub provider_id: String,
    pub proposals: Vec<CandidateProposal>,
}

/// Parses and validates raw JSON returned by an optional external or mock LLM provider.
///
/// Fails closed on oversized payloads, unknown fields (such as injected `cuda_source`),
/// wrong schema version, excess proposals, mismatched operator, or illegal launch parameters.
pub fn parse_and_validate_proposal_json(
    raw_json: &str,
    req: &ProposalRequest,
) -> Result<ProposalResponse> {
    if raw_json.len() > MAX_PROPOSAL_JSON_BYTES {
        return Err(KernelxError::LimitExceeded {
            resource: "proposal_json_bytes",
            requested: raw_json.len() as u64,
            limit: MAX_PROPOSAL_JSON_BYTES as u64,
        });
    }
    let resp: ProposalResponse =
        serde_json::from_str(raw_json).map_err(|source| KernelxError::Json {
            context: "parse proposal response".to_string(),
            source,
        })?;
    validate_proposal_response(&resp, req)?;
    Ok(resp)
}

/// Validates a typed [`ProposalResponse`] against `req` invariants.
pub fn validate_proposal_response(resp: &ProposalResponse, req: &ProposalRequest) -> Result<()> {
    if resp.schema_version != SCHEMA_VERSION_V1 {
        return Err(KernelxError::SchemaVersionMismatch {
            record: "proposal_response".to_string(),
            expected: SCHEMA_VERSION_V1,
            actual: resp.schema_version,
        });
    }
    if resp.proposals.len() > req.max_proposals {
        return Err(KernelxError::LimitExceeded {
            resource: "proposal_count",
            requested: resp.proposals.len() as u64,
            limit: req.max_proposals as u64,
        });
    }
    for prop in &resp.proposals {
        if prop.genome.op != req.op {
            return Err(KernelxError::InvalidWorkload {
                reason: format!(
                    "proposed op {} does not match requested op {}",
                    prop.genome.op.as_str(),
                    req.op.as_str()
                ),
            });
        }
        prop.genome.validate()?;
        if prop.rationale.len() > 512 {
            return Err(KernelxError::LimitExceeded {
                resource: "proposal_rationale_bytes",
                requested: prop.rationale.len() as u64,
                limit: 512,
            });
        }
    }
    Ok(())
}

/// Provider-independent proposal interface (offline default; optional external adapter).
pub trait ProposalProvider {
    fn provider_id(&self) -> &str;
    fn propose(&mut self, req: &ProposalRequest) -> Result<ProposalResponse>;
}

/// Default deterministic offline mutation proposer requiring zero network or paid APIs.
#[derive(Debug, Clone)]
pub struct OfflineMutationProvider {
    rng: SearchRng,
}

impl OfflineMutationProvider {
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self {
            rng: SearchRng::new(seed),
        }
    }
}

impl ProposalProvider for OfflineMutationProvider {
    fn provider_id(&self) -> &str {
        "offline_deterministic_mutation_v1"
    }

    fn propose(&mut self, req: &ProposalRequest) -> Result<ProposalResponse> {
        let space = SearchSpace::default_for_op(req.op);
        let legal = space.enumerate_legal()?;
        let mut seen: BTreeSet<String> = req
            .history
            .iter()
            .map(|h| h.genome.digest().to_string())
            .collect();

        // Pick best verified historical parent if available, else baseline.
        let best_parent = req
            .history
            .iter()
            .filter(|h| h.verified && h.median_us.is_some())
            .min_by(|a, b| {
                a.median_us
                    .unwrap_or(f64::INFINITY)
                    .total_cmp(&b.median_us.unwrap_or(f64::INFINITY))
            })
            .map_or_else(|| SearchSpace::baseline_for_op(req.op), |h| h.genome);

        let mut proposals = Vec::new();
        let mut attempts = 0_usize;
        let max_attempts = req.max_proposals.saturating_mul(16).max(32);

        while proposals.len() < req.max_proposals && attempts < max_attempts {
            attempts += 1;
            let mut cand = best_parent;
            let gene = self.rng.gen_range(5);
            let reason = match gene {
                0 => {
                    cand.block_threads =
                        space.block_threads[self.rng.gen_range(space.block_threads.len())];
                    "mutate block_threads for SM occupancy balance"
                }
                1 => {
                    cand.vector_width =
                        space.vector_widths[self.rng.gen_range(space.vector_widths.len())];
                    "mutate vector_width for coalesced 128-bit memory transactions"
                }
                2 => {
                    cand.reduction = space.reductions[self.rng.gen_range(space.reductions.len())];
                    "mutate reduction strategy between warp_shuffle and shared_tree"
                }
                3 => {
                    cand.unroll_factor =
                        space.unroll_factors[self.rng.gen_range(space.unroll_factors.len())];
                    "mutate loop unroll_factor to hide load latency"
                }
                _ => {
                    cand.rows_per_block =
                        space.rows_per_block[self.rng.gen_range(space.rows_per_block.len())];
                    "mutate rows_per_block to amortize block launch overhead"
                }
            };
            if cand.validate().is_err() {
                continue;
            }
            let d = cand.digest().to_string();
            if seen.insert(d) {
                proposals.push(CandidateProposal {
                    genome: cand,
                    rationale: reason.to_string(),
                });
            }
        }

        // Fill remaining slots from legal unseen genomes if single-gene mutations saturated.
        for g in legal {
            if proposals.len() >= req.max_proposals {
                break;
            }
            if seen.insert(g.digest().to_string()) {
                proposals.push(CandidateProposal {
                    genome: g,
                    rationale: "unseen legal space exploration fallback".to_string(),
                });
            }
        }

        let resp = ProposalResponse {
            schema_version: SCHEMA_VERSION_V1,
            provider_id: self.provider_id().to_string(),
            proposals,
        };
        validate_proposal_response(&resp, req)?;
        Ok(resp)
    }
}
