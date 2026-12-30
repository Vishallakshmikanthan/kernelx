//! Content-addressed compilation cache with atomic writes and SHA-256 verification (P03-T03).

use kernelx_core::schema::{verify_schema_version, SCHEMA_VERSION_V1};
use kernelx_core::{KernelxError, Result, Sha256Digest};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Persisted metadata alongside each content-addressed compiled PTX/CUBIN artifact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BuildArtifactRecord {
    pub schema_version: u32,
    pub cache_key: Sha256Digest,
    pub source_sha256: Sha256Digest,
    pub binary_sha256: Sha256Digest,
    pub template_id: String,
    pub template_version: String,
    pub entry_symbol: String,
    pub target_arch: String,
    pub nvrtc_version: String,
    pub binary_kind: String,
    pub flags: Vec<String>,
    pub compile_time_ms: u64,
    pub diagnostics: String,
    pub binary_bytes_len: usize,
}

/// Computes the canonical SHA-256 cache key over all build inputs so any change invalidates cache.
#[must_use]
pub fn compute_compile_cache_key(
    source_sha256: &Sha256Digest,
    template_version: &str,
    target_arch: &str,
    nvrtc_version: &str,
    flags: &[String],
) -> Sha256Digest {
    let mut payload = String::new();
    payload.push_str("kernelx_compile_cache_v1|");
    payload.push_str(source_sha256.as_str());
    payload.push('|');
    payload.push_str(template_version);
    payload.push('|');
    payload.push_str(target_arch);
    payload.push('|');
    payload.push_str(nvrtc_version);
    for f in flags {
        payload.push('|');
        payload.push_str(f);
    }
    Sha256Digest::of_bytes(payload.as_bytes())
}

/// Content-addressed filesystem compilation cache.
#[derive(Debug, Clone)]
pub struct CompileCache {
    root: PathBuf,
}

impl CompileCache {
    pub fn open(root: impl AsRef<Path>) -> Result<Self> {
        let root_path = root.as_ref().to_path_buf();
        std::fs::create_dir_all(&root_path).map_err(|source| KernelxError::Io {
            path: root_path.display().to_string(),
            source,
        })?;
        Ok(Self { root: root_path })
    }

    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    #[must_use]
    pub fn binary_path(&self, key: &Sha256Digest) -> PathBuf {
        self.root.join(format!("{}.bin", key.as_str()))
    }

    #[must_use]
    pub fn metadata_path(&self, key: &Sha256Digest) -> PathBuf {
        self.root.join(format!("{}.meta.json", key.as_str()))
    }

    /// Looks up `key`, verifies metadata schema version and binary SHA-256 digest fail-closed.
    pub fn get(&self, key: &Sha256Digest) -> Result<Option<(BuildArtifactRecord, Vec<u8>)>> {
        let meta_path = self.metadata_path(key);
        let bin_path = self.binary_path(key);
        if !meta_path.exists() || !bin_path.exists() {
            return Ok(None);
        }

        let meta_bytes = std::fs::read(&meta_path).map_err(|source| KernelxError::Io {
            path: meta_path.display().to_string(),
            source,
        })?;
        let record: BuildArtifactRecord =
            serde_json::from_slice(&meta_bytes).map_err(|source| KernelxError::Json {
                context: "compile_cache_meta".to_string(),
                source,
            })?;
        verify_schema_version("compile_cache_meta", record.schema_version)?;
        if record.cache_key != *key {
            return Err(KernelxError::DigestMismatch {
                artifact: meta_path.display().to_string(),
                expected: key.as_str().to_string(),
                actual: record.cache_key.as_str().to_string(),
            });
        }

        let bin_bytes = std::fs::read(&bin_path).map_err(|source| KernelxError::Io {
            path: bin_path.display().to_string(),
            source,
        })?;
        record
            .binary_sha256
            .verify_bytes(&bin_path.display().to_string(), &bin_bytes)?;
        Ok(Some((record, bin_bytes)))
    }

    /// Atomically persists binary bytes and metadata JSON (temp file + rename).
    pub fn put(&self, record: &BuildArtifactRecord, binary: &[u8]) -> Result<()> {
        verify_schema_version("compile_cache_meta", record.schema_version)?;
        record
            .binary_sha256
            .verify_bytes("compile_cache_put_binary", binary)?;

        let bin_target = self.binary_path(&record.cache_key);
        let meta_target = self.metadata_path(&record.cache_key);
        atomic_write(&bin_target, binary)?;
        let meta_bytes =
            serde_json::to_vec_pretty(record).map_err(|source| KernelxError::Json {
                context: "compile_cache_meta_serialize".to_string(),
                source,
            })?;
        atomic_write(&meta_target, &meta_bytes)?;
        Ok(())
    }
}

fn atomic_write(target: &Path, bytes: &[u8]) -> Result<()> {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("artifact");
    let tmp = target.with_file_name(format!("{file_name}.tmp.{pid}.{seq}"));

    std::fs::write(&tmp, bytes).map_err(|source| KernelxError::Io {
        path: tmp.display().to_string(),
        source,
    })?;

    // On Windows, `std::fs::rename` fails if destination already exists; remove cleanly first.
    if target.exists() {
        let _ = std::fs::remove_file(target);
    }
    std::fs::rename(&tmp, target).map_err(|source| KernelxError::Io {
        path: target.display().to_string(),
        source,
    })?;
    Ok(())
}

/// Helper verifying `SCHEMA_VERSION_V1` is embedded on newly created records.
#[must_use]
pub const fn artifact_schema_version() -> u32 {
    SCHEMA_VERSION_V1
}
