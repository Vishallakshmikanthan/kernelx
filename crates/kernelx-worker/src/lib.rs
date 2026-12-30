//! Isolated worker IPC protocol, cross-process exclusive GPU lease, and fault classification (Phase P08).

use kernelx_core::{KernelxError, Result, RunId, SCHEMA_VERSION_V1};
use kernelx_search::{CandidateGenome, EvaluationOutcome};
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Versioned request sent from controller to an isolated GPU worker process.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerRequest {
    pub schema_version: u32,
    pub run_id: RunId,
    pub gpu_ordinal: u32,
    pub genome: CandidateGenome,
    pub timeout_ms: u64,
}

/// Terminal classification of a worker execution attempt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "worker_state", rename_all = "snake_case")]
pub enum WorkerOutcome {
    Evaluated {
        outcome: EvaluationOutcome,
    },
    TimedOut {
        elapsed_ms: u64,
    },
    ProcessCrashed {
        exit_code: Option<i32>,
        stderr_tail: String,
    },
    FatalGpuError {
        cuda_error: String,
    },
}

/// Versioned response emitted by a worker back to the controller.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerResponse {
    pub schema_version: u32,
    pub run_id: RunId,
    pub worker_pid: u32,
    pub heartbeat_epoch_secs: u64,
    pub result: WorkerOutcome,
}

impl WorkerRequest {
    /// Validates request invariants before dispatching to a worker.
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != SCHEMA_VERSION_V1 {
            return Err(KernelxError::SchemaVersionMismatch {
                record: "worker_request".to_string(),
                expected: SCHEMA_VERSION_V1,
                actual: self.schema_version,
            });
        }
        if self.timeout_ms == 0 || self.timeout_ms > 600_000 {
            return Err(KernelxError::LimitExceeded {
                resource: "worker_timeout_ms",
                requested: self.timeout_ms,
                limit: 600_000,
            });
        }
        self.genome.validate()
    }
}

/// Metadata written inside an exclusive GPU lockfile for diagnostics.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LeaseMetadata {
    pub gpu_ordinal: u32,
    pub owner_pid: u32,
    pub run_id: String,
    pub acquired_epoch_secs: u64,
}

/// Cross-process RAII exclusive GPU lease backed by atomic `create_new(true)` lockfile creation.
///
/// Guarantees two workers never microbenchmark or allocate VRAM concurrently on the same GPU.
#[derive(Debug)]
pub struct ExclusiveGpuLease {
    lock_path: PathBuf,
    meta: LeaseMetadata,
}

impl ExclusiveGpuLease {
    /// Attempts to atomically acquire an exclusive lease for `gpu_ordinal` inside `lock_dir`.
    ///
    /// Fails closed with [`KernelxError::Blocked`] if another process already holds the lease.
    pub fn acquire(lock_dir: &Path, gpu_ordinal: u32, run_id: &RunId) -> Result<Self> {
        fs::create_dir_all(lock_dir).map_err(|source| KernelxError::Io {
            path: lock_dir.display().to_string(),
            source,
        })?;
        let lock_path = lock_dir.join(format!("gpu_{gpu_ordinal}.lock"));
        let meta = LeaseMetadata {
            gpu_ordinal,
            owner_pid: std::process::id(),
            run_id: run_id.0.clone(),
            acquired_epoch_secs: now_epoch_secs(),
        };
        let payload = serde_json::to_vec_pretty(&meta).map_err(|source| KernelxError::Json {
            context: "serialize lease metadata".to_string(),
            source,
        })?;

        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path)
        {
            Ok(mut file) => {
                file.write_all(&payload)
                    .map_err(|source| KernelxError::Io {
                        path: lock_path.display().to_string(),
                        source,
                    })?;
                file.sync_all().map_err(|source| KernelxError::Io {
                    path: lock_path.display().to_string(),
                    source,
                })?;
                Ok(Self { lock_path, meta })
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                let holder = fs::read_to_string(&lock_path).unwrap_or_default();
                Err(KernelxError::Blocked {
                    capability: format!("exclusive_gpu_lease_{gpu_ordinal}"),
                    reason: format!(
                        "GPU {gpu_ordinal} lease already held at {} (holder={})",
                        lock_path.display(),
                        holder.trim()
                    ),
                })
            }
            Err(source) => Err(KernelxError::Io {
                path: lock_path.display().to_string(),
                source,
            }),
        }
    }

    #[must_use]
    pub const fn metadata(&self) -> &LeaseMetadata {
        &self.meta
    }

    #[must_use]
    pub fn lock_path(&self) -> &Path {
        &self.lock_path
    }
}

impl Drop for ExclusiveGpuLease {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.lock_path);
    }
}

fn now_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}
