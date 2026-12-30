//! Crash-safe experiment lineage store, checksummed append-only WAL, content-addressed
//! artifact blobs, quarantine log, and normalized SQLite SQL export (Phase P06).

use kernelx_core::{ExecutionMode, KernelxError, Result, RunId, Sha256Digest, SCHEMA_VERSION_V1};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Lifecycle state of a persisted experiment run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunStatus {
    Running,
    Completed,
    Interrupted,
    Quarantined,
    Failed,
}

/// Top-level metadata manifest persisted atomically at `runs/<run_id>/run.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunManifest {
    pub schema_version: u32,
    pub run_id: RunId,
    pub op_name: String,
    pub workload_shape: Vec<u64>,
    pub strategy_name: String,
    pub seed: u64,
    pub max_evaluations: usize,
    pub execution_mode: ExecutionMode,
    pub status: RunStatus,
    pub evaluations_completed: usize,
    pub created_at_epoch_secs: u64,
    pub updated_at_epoch_secs: u64,
    pub notes: String,
}

impl RunManifest {
    /// Creates a new `Running` manifest stamped with current UTC epoch seconds.
    #[must_use]
    pub fn new_running(
        run_id: RunId,
        op_name: impl Into<String>,
        workload_shape: Vec<u64>,
        strategy_name: impl Into<String>,
        seed: u64,
        max_evaluations: usize,
        execution_mode: ExecutionMode,
    ) -> Self {
        let now = now_epoch_secs();
        Self {
            schema_version: SCHEMA_VERSION_V1,
            run_id,
            op_name: op_name.into(),
            workload_shape,
            strategy_name: strategy_name.into(),
            seed,
            max_evaluations,
            execution_mode,
            status: RunStatus::Running,
            evaluations_completed: 0,
            created_at_epoch_secs: now,
            updated_at_epoch_secs: now,
            notes: String::new(),
        }
    }
}

/// Checksummed Write-Ahead Log envelope persisted one JSON line per evaluation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct WalEnvelope {
    seq: u64,
    payload_sha256: String,
    payload_json: String,
}

/// Summary of WAL replay and crash-tail recovery.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveryReport {
    pub valid_entries: usize,
    pub truncated_tail_lines: usize,
}

/// Record describing a quarantined artifact or fatal candidate execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuarantineRecord {
    pub seq: u64,
    pub candidate_id: String,
    pub reason: String,
    pub artifact_digests: Vec<String>,
    pub recorded_at_epoch_secs: u64,
}

/// Durable experiment lineage and content-addressed blob store.
#[derive(Debug, Clone)]
pub struct ExperimentStore {
    root: PathBuf,
}

impl ExperimentStore {
    /// Opens (or initializes) a store rooted at `root`.
    pub fn open(root: impl AsRef<Path>) -> Result<Self> {
        let root = root.as_ref().to_path_buf();
        let runs_dir = root.join("runs");
        let blobs_dir = root.join("blobs");
        fs::create_dir_all(&runs_dir).map_err(|source| KernelxError::Io {
            path: runs_dir.display().to_string(),
            source,
        })?;
        fs::create_dir_all(&blobs_dir).map_err(|source| KernelxError::Io {
            path: blobs_dir.display().to_string(),
            source,
        })?;
        Ok(Self { root })
    }

    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    fn run_dir(&self, run_id: &RunId) -> Result<PathBuf> {
        validate_run_id(&run_id.0)?;
        Ok(self.root.join("runs").join(&run_id.0))
    }

    /// Creates a new run directory and atomically persists `run.json`.
    pub fn create_run(&self, manifest: &RunManifest) -> Result<()> {
        let dir = self.run_dir(&manifest.run_id)?;
        fs::create_dir_all(&dir).map_err(|source| KernelxError::Io {
            path: dir.display().to_string(),
            source,
        })?;
        let bytes = serde_json::to_vec_pretty(manifest).map_err(|source| KernelxError::Json {
            context: "serialize run manifest".to_string(),
            source,
        })?;
        atomic_write(&dir.join("run.json"), &bytes)
    }

    /// Loads `runs/<run_id>/run.json` and checks schema version.
    pub fn load_run(&self, run_id: &RunId) -> Result<RunManifest> {
        let path = self.run_dir(run_id)?.join("run.json");
        let text = fs::read_to_string(&path).map_err(|source| KernelxError::Io {
            path: path.display().to_string(),
            source,
        })?;
        let manifest: RunManifest =
            serde_json::from_str(&text).map_err(|source| KernelxError::Json {
                context: format!("parse {}", path.display()),
                source,
            })?;
        if manifest.schema_version != SCHEMA_VERSION_V1 {
            return Err(KernelxError::SchemaVersionMismatch {
                record: "run_manifest".to_string(),
                expected: SCHEMA_VERSION_V1,
                actual: manifest.schema_version,
            });
        }
        Ok(manifest)
    }

    /// Atomically updates run status and completed evaluation count.
    pub fn update_run_status(
        &self,
        run_id: &RunId,
        status: RunStatus,
        evaluations_completed: usize,
        notes: Option<String>,
    ) -> Result<RunManifest> {
        let mut manifest = self.load_run(run_id)?;
        manifest.status = status;
        manifest.evaluations_completed = evaluations_completed;
        manifest.updated_at_epoch_secs = now_epoch_secs();
        if let Some(n) = notes {
            manifest.notes = n;
        }
        self.create_run(&manifest)?;
        Ok(manifest)
    }

    /// Lists all persisted runs sorted by `run_id`.
    pub fn list_runs(&self) -> Result<Vec<RunManifest>> {
        let runs_dir = self.root.join("runs");
        let mut ids = Vec::new();
        for entry in fs::read_dir(&runs_dir).map_err(|source| KernelxError::Io {
            path: runs_dir.display().to_string(),
            source,
        })? {
            let entry = entry.map_err(|source| KernelxError::Io {
                path: runs_dir.display().to_string(),
                source,
            })?;
            if entry.path().is_dir() {
                if let Some(name) = entry.file_name().to_str() {
                    ids.push(RunId(name.to_string()));
                }
            }
        }
        ids.sort_by(|a, b| a.0.cmp(&b.0));
        let mut manifests = Vec::new();
        for id in ids {
            if self.run_dir(&id)?.join("run.json").exists() {
                manifests.push(self.load_run(&id)?);
            }
        }
        Ok(manifests)
    }

    /// Appends a checksummed JSON record to `runs/<run_id>/evaluations.jsonl` and syncs to disk.
    pub fn append_wal_record<T: Serialize>(
        &self,
        run_id: &RunId,
        seq: u64,
        record: &T,
    ) -> Result<()> {
        let path = self.run_dir(run_id)?.join("evaluations.jsonl");
        let payload_json = serde_json::to_string(record).map_err(|source| KernelxError::Json {
            context: "serialize wal payload".to_string(),
            source,
        })?;
        let payload_sha256 = Sha256Digest::of_bytes(payload_json.as_bytes()).to_string();
        let envelope = WalEnvelope {
            seq,
            payload_sha256,
            payload_json,
        };
        let mut line = serde_json::to_string(&envelope).map_err(|source| KernelxError::Json {
            context: "serialize wal envelope".to_string(),
            source,
        })?;
        line.push('\n');

        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|source| KernelxError::Io {
                path: path.display().to_string(),
                source,
            })?;
        file.write_all(line.as_bytes())
            .map_err(|source| KernelxError::Io {
                path: path.display().to_string(),
                source,
            })?;
        file.sync_data().map_err(|source| KernelxError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Ok(())
    }

    /// Reads all valid WAL entries, safely discarding any torn/corrupted trailing lines from a crash.
    pub fn recover_wal_records<T: DeserializeOwned>(
        &self,
        run_id: &RunId,
    ) -> Result<(Vec<T>, RecoveryReport)> {
        let path = self.run_dir(run_id)?.join("evaluations.jsonl");
        if !path.exists() {
            return Ok((
                Vec::new(),
                RecoveryReport {
                    valid_entries: 0,
                    truncated_tail_lines: 0,
                },
            ));
        }

        let file = fs::File::open(&path).map_err(|source| KernelxError::Io {
            path: path.display().to_string(),
            source,
        })?;
        let reader = BufReader::new(file);
        let mut records = Vec::new();
        let mut valid_lines = Vec::new();
        let mut truncated_tail_lines = 0_usize;
        let mut hit_corruption = false;

        for line_res in reader.lines() {
            let line = line_res.map_err(|source| KernelxError::Io {
                path: path.display().to_string(),
                source,
            })?;
            if line.trim().is_empty() {
                continue;
            }
            if hit_corruption {
                truncated_tail_lines += 1;
                continue;
            }
            let Ok(env) = serde_json::from_str::<WalEnvelope>(&line) else {
                hit_corruption = true;
                truncated_tail_lines += 1;
                continue;
            };
            let actual_hash = Sha256Digest::of_bytes(env.payload_json.as_bytes()).to_string();
            if actual_hash != env.payload_sha256 {
                hit_corruption = true;
                truncated_tail_lines += 1;
                continue;
            }
            let Ok(parsed) = serde_json::from_str::<T>(&env.payload_json) else {
                hit_corruption = true;
                truncated_tail_lines += 1;
                continue;
            };
            records.push(parsed);
            valid_lines.push(line);
        }

        // Rewrite clean WAL atomically if torn tail lines were trimmed.
        if truncated_tail_lines > 0 {
            let mut clean = valid_lines.join("\n");
            if !clean.is_empty() {
                clean.push('\n');
            }
            atomic_write(&path, clean.as_bytes())?;
        }

        let report = RecoveryReport {
            valid_entries: records.len(),
            truncated_tail_lines,
        };
        Ok((records, report))
    }

    /// Atomically persists a search checkpoint at `runs/<run_id>/checkpoint.json`.
    pub fn save_checkpoint<T: Serialize>(&self, run_id: &RunId, checkpoint: &T) -> Result<()> {
        let path = self.run_dir(run_id)?.join("checkpoint.json");
        let bytes = serde_json::to_vec_pretty(checkpoint).map_err(|source| KernelxError::Json {
            context: "serialize checkpoint".to_string(),
            source,
        })?;
        atomic_write(&path, &bytes)
    }

    /// Loads `runs/<run_id>/checkpoint.json` if present.
    pub fn load_checkpoint<T: DeserializeOwned>(&self, run_id: &RunId) -> Result<Option<T>> {
        let path = self.run_dir(run_id)?.join("checkpoint.json");
        if !path.exists() {
            return Ok(None);
        }
        let text = fs::read_to_string(&path).map_err(|source| KernelxError::Io {
            path: path.display().to_string(),
            source,
        })?;
        let parsed = serde_json::from_str(&text).map_err(|source| KernelxError::Json {
            context: format!("parse {}", path.display()),
            source,
        })?;
        Ok(Some(parsed))
    }

    /// Stores arbitrary bytes content-addressed by SHA-256 at `blobs/<sha256>`.
    pub fn put_blob(&self, data: &[u8]) -> Result<Sha256Digest> {
        let digest = Sha256Digest::of_bytes(data);
        let path = self.root.join("blobs").join(digest.as_str());
        if !path.exists() {
            atomic_write(&path, data)?;
        }
        Ok(digest)
    }

    /// Reads content-addressed bytes and verifies SHA-256 fail-closed (`DigestMismatch` on tamper).
    pub fn get_blob(&self, expected: &Sha256Digest) -> Result<Vec<u8>> {
        let path = self.root.join("blobs").join(expected.as_str());
        let bytes = fs::read(&path).map_err(|source| KernelxError::Io {
            path: path.display().to_string(),
            source,
        })?;
        let actual = Sha256Digest::of_bytes(&bytes);
        if &actual != expected {
            return Err(KernelxError::DigestMismatch {
                artifact: path.display().to_string(),
                expected: expected.as_str().to_string(),
                actual: actual.to_string(),
            });
        }
        Ok(bytes)
    }

    /// Appends a quarantine entry for a fatal GPU error or rejected artifact.
    pub fn record_quarantine(&self, run_id: &RunId, record: &QuarantineRecord) -> Result<()> {
        let path = self.run_dir(run_id)?.join("quarantine.jsonl");
        let mut line = serde_json::to_string(record).map_err(|source| KernelxError::Json {
            context: "serialize quarantine record".to_string(),
            source,
        })?;
        line.push('\n');
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|source| KernelxError::Io {
                path: path.display().to_string(),
                source,
            })?;
        file.write_all(line.as_bytes())
            .map_err(|source| KernelxError::Io {
                path: path.display().to_string(),
                source,
            })?;
        file.sync_data().map_err(|source| KernelxError::Io {
            path: path.display().to_string(),
            source,
        })
    }

    /// Reads all recorded quarantine entries for `run_id`.
    pub fn list_quarantine(&self, run_id: &RunId) -> Result<Vec<QuarantineRecord>> {
        let path = self.run_dir(run_id)?.join("quarantine.jsonl");
        if !path.exists() {
            return Ok(Vec::new());
        }
        let text = fs::read_to_string(&path).map_err(|source| KernelxError::Io {
            path: path.display().to_string(),
            source,
        })?;
        let mut out = Vec::new();
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            let rec: QuarantineRecord =
                serde_json::from_str(line).map_err(|source| KernelxError::Json {
                    context: format!("parse quarantine line in {}", path.display()),
                    source,
                })?;
            out.push(rec);
        }
        Ok(out)
    }

    /// Returns normalized SQLite DDL matching KERNELX run, evaluation, and quarantine tables.
    #[must_use]
    pub const fn sqlite_ddl() -> &'static str {
        r"CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    op_name TEXT NOT NULL,
    workload_shape TEXT NOT NULL,
    strategy_name TEXT NOT NULL,
    seed INTEGER NOT NULL,
    max_evaluations INTEGER NOT NULL,
    execution_mode TEXT NOT NULL,
    status TEXT NOT NULL,
    evaluations_completed INTEGER NOT NULL,
    created_at_epoch_secs INTEGER NOT NULL,
    updated_at_epoch_secs INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS evaluations (
    run_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    payload_sha256 TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (run_id, seq),
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);
CREATE TABLE IF NOT EXISTS quarantine (
    run_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    candidate_id TEXT NOT NULL,
    reason TEXT NOT NULL,
    recorded_at_epoch_secs INTEGER NOT NULL,
    PRIMARY KEY (run_id, seq),
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);"
    }

    /// Exports a run's manifest, WAL entries, and quarantine log as transactional SQLite SQL.
    pub fn export_run_sql(&self, run_id: &RunId) -> Result<String> {
        let m = self.load_run(run_id)?;
        let shape_json =
            serde_json::to_string(&m.workload_shape).map_err(|source| KernelxError::Json {
                context: "serialize shape".to_string(),
                source,
            })?;
        let mut sql = String::new();
        sql.push_str("BEGIN TRANSACTION;\n");
        sql.push_str(Self::sqlite_ddl());
        sql.push('\n');
        sql.push_str(&format!(
            "INSERT OR REPLACE INTO runs VALUES ('{}', '{}', '{}', '{}', {}, {}, '{}', '{:?}', {}, {}, {});\n",
            sql_escape(&m.run_id.0),
            sql_escape(&m.op_name),
            sql_escape(&shape_json),
            sql_escape(&m.strategy_name),
            m.seed,
            m.max_evaluations,
            sql_escape(&m.execution_mode.to_string()),
            m.status,
            m.evaluations_completed,
            m.created_at_epoch_secs,
            m.updated_at_epoch_secs
        ));

        let wal_path = self.run_dir(run_id)?.join("evaluations.jsonl");
        if wal_path.exists() {
            let text = fs::read_to_string(&wal_path).map_err(|source| KernelxError::Io {
                path: wal_path.display().to_string(),
                source,
            })?;
            for line in text.lines().filter(|l| !l.trim().is_empty()) {
                if let Ok(env) = serde_json::from_str::<WalEnvelope>(line) {
                    sql.push_str(&format!(
                        "INSERT OR REPLACE INTO evaluations VALUES ('{}', {}, '{}', '{}');\n",
                        sql_escape(&m.run_id.0),
                        env.seq,
                        sql_escape(&env.payload_sha256),
                        sql_escape(&env.payload_json)
                    ));
                }
            }
        }

        for q in self.list_quarantine(run_id)? {
            sql.push_str(&format!(
                "INSERT OR REPLACE INTO quarantine VALUES ('{}', {}, '{}', '{}', {});\n",
                sql_escape(&m.run_id.0),
                q.seq,
                sql_escape(&q.candidate_id),
                sql_escape(&q.reason),
                q.recorded_at_epoch_secs
            ));
        }
        sql.push_str("COMMIT;\n");
        Ok(sql)
    }
}

fn validate_run_id(id: &str) -> Result<()> {
    if id.is_empty()
        || id.len() > 64
        || !id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
    {
        return Err(KernelxError::InvalidWorkload {
            reason: format!("invalid run_id '{id}': only [A-Za-z0-9_-] up to 64 chars allowed"),
        });
    }
    Ok(())
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path.parent().ok_or_else(|| KernelxError::InvalidWorkload {
        reason: format!("path {} has no parent directory", path.display()),
    })?;
    fs::create_dir_all(parent).map_err(|source| KernelxError::Io {
        path: parent.display().to_string(),
        source,
    })?;
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    {
        let mut f = fs::File::create(&tmp).map_err(|source| KernelxError::Io {
            path: tmp.display().to_string(),
            source,
        })?;
        f.write_all(bytes).map_err(|source| KernelxError::Io {
            path: tmp.display().to_string(),
            source,
        })?;
        f.sync_all().map_err(|source| KernelxError::Io {
            path: tmp.display().to_string(),
            source,
        })?;
    }
    // Windows rename fails if destination already exists; remove before rename safely after tmp is fsynced.
    if path.exists() {
        fs::remove_file(path).map_err(|source| KernelxError::Io {
            path: path.display().to_string(),
            source,
        })?;
    }
    fs::rename(&tmp, path).map_err(|source| KernelxError::Io {
        path: path.display().to_string(),
        source,
    })
}

fn sql_escape(s: &str) -> String {
    s.replace('\'', "''")
}

fn now_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}
