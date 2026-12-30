//! Versioned portable verified kernel bundle exporter and FERRUM ABI consumer validator (Phase P07).
//!
//! Exports a verified CUDA source file, compiled binary (CUBIN/PTX), SHA-256 integrity digests,
//! launch contract, fallback rules, and provenance manifest so downstream engines like FERRUM
//! can consume optimized kernels fail-closed with clean baseline fallback.

use kernelx_core::{
    DType, ExecutionMode, KernelxError, LaunchDims, Result, Sha256Digest, SCHEMA_VERSION_V1,
};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

/// Frozen version tag for the KERNELX <-> FERRUM binary dispatch contract.
pub const FERRUM_ABI_VERSION_V1: &str = "kernelx_ferrum_abi_v1";

/// Exact launch parameter and shape contract required by a consumer runtime.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaunchContract {
    pub block_threads: u32,
    pub rows_per_block: u32,
    pub vector_width: u32,
    pub shared_mem_bytes: u32,
    pub min_rows: u32,
    pub min_cols: u32,
    pub alignment_bytes: u32,
    pub grid_formula: String,
}

impl LaunchContract {
    /// Computes validated [`LaunchDims`] for a `[rows, cols]` dispatch.
    pub fn compute_launch_dims(&self, rows: u32, cols: u32) -> Result<LaunchDims> {
        if rows < self.min_rows || cols < self.min_cols {
            return Err(KernelxError::InvalidShape {
                reason: format!(
                    "shape [{rows}, {cols}] violates minimum contract [{}, {}]",
                    self.min_rows, self.min_cols
                ),
            });
        }
        if self.block_threads == 0 || self.rows_per_block == 0 {
            return Err(KernelxError::InvalidLaunchDims {
                reason: "block_threads and rows_per_block must both be > 0".to_string(),
            });
        }
        Ok(LaunchDims {
            grid: [rows.div_ceil(self.rows_per_block), 1, 1],
            block: [self.block_threads, 1, 1],
            shared_mem_bytes: 0,
        })
    }
}

/// Summary of numerical verification and real benchmark evidence attached to an exported artifact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExportEvidence {
    pub execution_mode: ExecutionMode,
    pub device_name: String,
    pub verification_cases_passed: usize,
    pub worst_abs_error: f64,
    pub median_latency_us: f64,
    pub speedup_vs_baseline: f64,
    pub effective_bandwidth_gbs: f64,
}

/// Versioned, tamper-evident export manifest persisted as `manifest.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExportManifest {
    pub schema_version: u32,
    pub abi_version: String,
    pub license: String,
    pub operator: String,
    pub entry_symbol: String,
    pub target_arch: String,
    pub binary_kind: String,
    pub nvrtc_version: String,
    pub compiler_flags: Vec<String>,
    pub supported_dtypes: Vec<DType>,
    pub source_file: String,
    pub source_sha256: Sha256Digest,
    pub binary_file: String,
    pub binary_sha256: Sha256Digest,
    pub launch_contract: LaunchContract,
    pub fallback_policy: String,
    pub evidence: ExportEvidence,
}

/// Input payload passed to [`export_verified_bundle`].
#[derive(Debug, Clone)]
pub struct BundleExportInput<'a> {
    pub operator: &'a str,
    pub entry_symbol: &'a str,
    pub target_arch: &'a str,
    pub binary_kind: &'a str,
    pub nvrtc_version: &'a str,
    pub compiler_flags: Vec<String>,
    pub supported_dtypes: Vec<DType>,
    pub cuda_source: &'a str,
    pub binary_bytes: &'a [u8],
    pub launch_contract: LaunchContract,
    pub evidence: ExportEvidence,
}

/// Result returned to a downstream engine (such as FERRUM) after validating an export bundle.
#[derive(Debug, Clone, PartialEq)]
pub enum ConsumerDispatch {
    UseOptimizedBinary {
        manifest: Box<ExportManifest>,
        binary_bytes: Vec<u8>,
        launch_dims: LaunchDims,
    },
    FallbackRequired {
        reason: String,
    },
}

/// Exports a verified kernel artifact bundle to `out_dir` (`manifest.json`, `kernel.cu`, binary, `BUILD_RECIPE.md`).
pub fn export_verified_bundle(
    out_dir: &Path,
    input: &BundleExportInput<'_>,
) -> Result<ExportManifest> {
    if input.evidence.verification_cases_passed == 0 {
        return Err(KernelxError::InvalidWorkload {
            reason: "cannot export unverified kernel (verification_cases_passed == 0)".to_string(),
        });
    }
    if input.binary_bytes.is_empty() || input.cuda_source.is_empty() {
        return Err(KernelxError::InvalidWorkload {
            reason: "cannot export empty CUDA source or compiled binary".to_string(),
        });
    }

    fs::create_dir_all(out_dir).map_err(|source| KernelxError::Io {
        path: out_dir.display().to_string(),
        source,
    })?;

    let source_file = "kernel.cu".to_string();
    let binary_ext = if input.binary_kind == "cubin" {
        "cubin"
    } else {
        "ptx"
    };
    let binary_file = format!("kernel.{binary_ext}");

    let source_sha256 = Sha256Digest::of_bytes(input.cuda_source.as_bytes());
    let binary_sha256 = Sha256Digest::of_bytes(input.binary_bytes);

    let manifest = ExportManifest {
        schema_version: SCHEMA_VERSION_V1,
        abi_version: FERRUM_ABI_VERSION_V1.to_string(),
        license: "MIT".to_string(),
        operator: input.operator.to_string(),
        entry_symbol: input.entry_symbol.to_string(),
        target_arch: input.target_arch.to_string(),
        binary_kind: input.binary_kind.to_string(),
        nvrtc_version: input.nvrtc_version.to_string(),
        compiler_flags: input.compiler_flags.clone(),
        supported_dtypes: input.supported_dtypes.clone(),
        source_file: source_file.clone(),
        source_sha256,
        binary_file: binary_file.clone(),
        binary_sha256,
        launch_contract: input.launch_contract.clone(),
        fallback_policy: "Fallback cleanly to trusted baseline if target_arch, dtype, or minimum shape contract does not match; fail hard on SHA-256 digest mismatch.".to_string(),
        evidence: input.evidence.clone(),
    };

    write_file_checked(&out_dir.join(&source_file), input.cuda_source.as_bytes())?;
    write_file_checked(&out_dir.join(&binary_file), input.binary_bytes)?;

    let manifest_json =
        serde_json::to_string_pretty(&manifest).map_err(|source| KernelxError::Json {
            context: "serialize export manifest".to_string(),
            source,
        })?;
    write_file_checked(
        &out_dir.join("manifest.json"),
        format!("{manifest_json}\n").as_bytes(),
    )?;

    let recipe = format!(
        "# KERNELX Build Recipe\n\n\
         - **ABI Version:** `{}`\n\
         - **Operator:** `{}` (`{}`)\n\
         - **Target Architecture:** `{}` (`{}`)\n\
         - **NVRTC Version:** `{}`\n\
         - **Flags:** `{}`\n\
         - **Source SHA-256:** `{}`\n\
         - **Binary SHA-256:** `{}`\n\
         - **Launch Contract:** `block_threads={}`, `rows_per_block={}`, `vector_width={}`, `grid={}`\n\
         - **Verified Evidence:** mode=`{}`, cases=`{}`, worst_abs_err=`{:.3e}`, median=`{:.2} us`, speedup=`{:.3}x`, bw=`{:.1} GB/s`\n",
        manifest.abi_version,
        manifest.operator,
        manifest.entry_symbol,
        manifest.target_arch,
        manifest.binary_kind,
        manifest.nvrtc_version,
        manifest.compiler_flags.join(" "),
        manifest.source_sha256.as_str(),
        manifest.binary_sha256.as_str(),
        manifest.launch_contract.block_threads,
        manifest.launch_contract.rows_per_block,
        manifest.launch_contract.vector_width,
        manifest.launch_contract.grid_formula,
        manifest.evidence.execution_mode,
        manifest.evidence.verification_cases_passed,
        manifest.evidence.worst_abs_error,
        manifest.evidence.median_latency_us,
        manifest.evidence.speedup_vs_baseline,
        manifest.evidence.effective_bandwidth_gbs,
    );
    write_file_checked(&out_dir.join("BUILD_RECIPE.md"), recipe.as_bytes())?;

    Ok(manifest)
}

/// Standalone FERRUM ABI consumer loader and contract validator.
///
/// - **Hard errors (`Err`):** schema/ABI mismatch or SHA-256 tampering (`DigestMismatch`).
/// - **Clean fallback (`Ok(ConsumerDispatch::FallbackRequired)`):** runtime GPU arch, dtype, or
///   shape does not satisfy the exported kernel contract.
pub fn load_and_verify_bundle(
    bundle_dir: &Path,
    runtime_arch: &str,
    dtype: DType,
    rows: u32,
    cols: u32,
) -> Result<ConsumerDispatch> {
    let manifest_path = bundle_dir.join("manifest.json");
    let text = fs::read_to_string(&manifest_path).map_err(|source| KernelxError::Io {
        path: manifest_path.display().to_string(),
        source,
    })?;
    let manifest: ExportManifest =
        serde_json::from_str(&text).map_err(|source| KernelxError::Json {
            context: format!("parse {}", manifest_path.display()),
            source,
        })?;

    if manifest.schema_version != SCHEMA_VERSION_V1 {
        return Err(KernelxError::SchemaVersionMismatch {
            record: "export_manifest".to_string(),
            expected: SCHEMA_VERSION_V1,
            actual: manifest.schema_version,
        });
    }
    if manifest.abi_version != FERRUM_ABI_VERSION_V1 {
        return Err(KernelxError::InvalidWorkload {
            reason: format!(
                "unsupported ABI version '{}', expected '{FERRUM_ABI_VERSION_V1}'",
                manifest.abi_version
            ),
        });
    }

    // Always verify SHA-256 of BOTH source and binary fail-closed before dispatch!
    let src_path = bundle_dir.join(&manifest.source_file);
    let src_bytes = fs::read(&src_path).map_err(|source| KernelxError::Io {
        path: src_path.display().to_string(),
        source,
    })?;
    manifest
        .source_sha256
        .verify_bytes(&manifest.source_file, &src_bytes)?;

    let bin_path = bundle_dir.join(&manifest.binary_file);
    let binary_bytes = fs::read(&bin_path).map_err(|source| KernelxError::Io {
        path: bin_path.display().to_string(),
        source,
    })?;
    manifest
        .binary_sha256
        .verify_bytes(&manifest.binary_file, &binary_bytes)?;

    // Architecture / dtype / shape compatibility -> clean fallback (never mis-launch!).
    if manifest.target_arch != runtime_arch {
        return Ok(ConsumerDispatch::FallbackRequired {
            reason: format!(
                "binary compiled for '{}' does not match runtime GPU architecture '{}'",
                manifest.target_arch, runtime_arch
            ),
        });
    }
    if !manifest.supported_dtypes.contains(&dtype) {
        return Ok(ConsumerDispatch::FallbackRequired {
            reason: format!("dtype '{dtype}' is not in supported_dtypes"),
        });
    }
    let Ok(launch_dims) = manifest.launch_contract.compute_launch_dims(rows, cols) else {
        return Ok(ConsumerDispatch::FallbackRequired {
            reason: format!(
                "shape [{rows}, {cols}] violates contract min=[{}, {}]",
                manifest.launch_contract.min_rows, manifest.launch_contract.min_cols
            ),
        });
    };

    Ok(ConsumerDispatch::UseOptimizedBinary {
        manifest: Box::new(manifest),
        binary_bytes,
        launch_dims,
    })
}

fn write_file_checked(path: &Path, bytes: &[u8]) -> Result<()> {
    fs::write(path, bytes).map_err(|source| KernelxError::Io {
        path: path.display().to_string(),
        source,
    })
}
