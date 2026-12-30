//! Versioned schemas for benchmark manifests, evidence records, and deterministic fixtures.

use serde::{Deserialize, Serialize};
use std::path::Path;

use crate::digest::Sha256Digest;
use crate::error::{KernelxError, Result};
use crate::types::{CheckStatus, DType, ExecutionMode};

/// Current schema version enforced across all KERNELX v1 records.
pub const SCHEMA_VERSION_V1: u32 = 1;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FixtureEntry {
    pub id: String,
    pub op: String,
    pub path: String,
    pub dtype: DType,
    pub sha256: String,
    pub description: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FixtureManifest {
    pub schema_version: u32,
    pub fixtures: Vec<FixtureEntry>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorAddFixture {
    pub schema_version: u32,
    pub op: String,
    pub dtype: DType,
    pub shape: Vec<u64>,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
    pub expected_c: Vec<f32>,
    pub atol: f64,
    pub rtol: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SoftmaxFixture {
    pub schema_version: u32,
    pub op: String,
    pub dtype: DType,
    pub shape: Vec<u64>,
    pub input: Vec<f32>,
    pub expected_output: Vec<f32>,
    pub atol: f64,
    pub rtol: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RmsNormFixture {
    pub schema_version: u32,
    pub op: String,
    pub dtype: DType,
    pub shape: Vec<u64>,
    pub epsilon: f64,
    pub input: Vec<f32>,
    pub weight: Vec<f32>,
    pub expected_output: Vec<f32>,
    pub atol: f64,
    pub rtol: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchmarkEntry {
    pub id: String,
    pub op: String,
    pub status: CheckStatus,
    pub execution_mode: ExecutionMode,
    pub measured_samples: u32,
    pub median_device_latency_us: Option<u64>,
    pub notes: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchmarkManifest {
    pub schema_version: u32,
    pub phase: String,
    pub execution_mode: ExecutionMode,
    pub machine_manifest_path: String,
    pub machine_manifest_sha256: String,
    pub benchmarks: Vec<BenchmarkEntry>,
}

/// Validates that `actual == SCHEMA_VERSION_V1`, failing closed otherwise.
pub fn verify_schema_version(record: &str, actual: u32) -> Result<()> {
    if actual != SCHEMA_VERSION_V1 {
        return Err(KernelxError::SchemaVersionMismatch {
            record: record.to_string(),
            expected: SCHEMA_VERSION_V1,
            actual,
        });
    }
    Ok(())
}

fn read_bytes(path: &Path) -> Result<Vec<u8>> {
    std::fs::read(path).map_err(|source| KernelxError::Io {
        path: path.display().to_string(),
        source,
    })
}

/// Reads a single JSON file, verifies its expected SHA-256 digest, and parses `T`.
pub fn load_verified_json_with_digest<T>(
    path: &Path,
    expected_sha256: &str,
    record_name: &str,
) -> Result<T>
where
    T: serde::de::DeserializeOwned,
{
    let expected = Sha256Digest::parse_hex(expected_sha256)?;
    let bytes = read_bytes(path)?;
    expected.verify_bytes(record_name, &bytes)?;
    serde_json::from_slice(&bytes).map_err(|source| KernelxError::Json {
        context: record_name.to_string(),
        source,
    })
}

/// Reads and parses a [`FixtureManifest`], verifying schema version and SHA-256 of every listed fixture.
pub fn load_and_verify_fixture_manifest(fixtures_dir: &Path) -> Result<FixtureManifest> {
    let manifest_path = fixtures_dir.join("manifest.json");
    let bytes = read_bytes(&manifest_path)?;
    let manifest: FixtureManifest =
        serde_json::from_slice(&bytes).map_err(|source| KernelxError::Json {
            context: "fixture_manifest".to_string(),
            source,
        })?;
    verify_schema_version("fixture_manifest", manifest.schema_version)?;

    for entry in &manifest.fixtures {
        let fixture_path = fixtures_dir.join(&entry.path);
        let expected = Sha256Digest::parse_hex(&entry.sha256)?;
        let fixture_bytes = read_bytes(&fixture_path)?;
        expected.verify_bytes(&entry.id, &fixture_bytes)?;
    }

    Ok(manifest)
}

/// Parses a [`VectorAddFixture`] from JSON bytes and enforces `schema_version == 1`.
pub fn parse_vector_add_fixture(bytes: &[u8]) -> Result<VectorAddFixture> {
    let fixture: VectorAddFixture =
        serde_json::from_slice(bytes).map_err(|source| KernelxError::Json {
            context: "vector_add_fixture".to_string(),
            source,
        })?;
    verify_schema_version("vector_add_fixture", fixture.schema_version)?;
    Ok(fixture)
}

/// Loads and validates `benchmarks/manifest.json` along with its linked `machine_manifest.json` digest.
pub fn load_and_verify_benchmark_manifest(repo_root: &Path) -> Result<BenchmarkManifest> {
    let manifest_path = repo_root.join("benchmarks").join("manifest.json");
    let bytes = read_bytes(&manifest_path)?;
    let manifest: BenchmarkManifest =
        serde_json::from_slice(&bytes).map_err(|source| KernelxError::Json {
            context: "benchmark_manifest".to_string(),
            source,
        })?;
    verify_schema_version("benchmark_manifest", manifest.schema_version)?;

    let machine_path = repo_root.join(&manifest.machine_manifest_path);
    let expected = Sha256Digest::parse_hex(&manifest.machine_manifest_sha256)?;
    let machine_bytes = read_bytes(&machine_path)?;
    expected.verify_bytes(&manifest.machine_manifest_path, &machine_bytes)?;

    Ok(manifest)
}
