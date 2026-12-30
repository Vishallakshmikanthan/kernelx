//! Versioned compile worker protocol and NVRTC compilation service (P03-T01/T04).

use crate::cache::{
    artifact_schema_version, compute_compile_cache_key, BuildArtifactRecord, CompileCache,
};
use crate::flags::validate_nvrtc_flags;
use crate::template::RenderedKernel;
use kernelx_core::schema::verify_schema_version;
use kernelx_core::{KernelxError, ResourceLimits, Result, Sha256Digest};
use kernelx_cuda::ffi::NvrtcApi;
use kernelx_cuda::{compile_cuda_for_device, CompiledBinaryKind, CudaDeviceInfo};
use serde::{Deserialize, Serialize};
use std::time::Instant;

/// Versioned, typed compile request sent to a compiler worker (no arbitrary command strings).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompileRequest {
    pub schema_version: u32,
    pub rendered: RenderedKernel,
    pub flags: Vec<String>,
    pub target_arch: String,
}

/// Versioned compile response returned by the compiler service/worker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompileResponse {
    pub schema_version: u32,
    pub cache_hit: bool,
    pub artifact: BuildArtifactRecord,
    pub binary_bytes: Vec<u8>,
}

/// Trusted NVRTC compiler service combining flag allowlisting, limits, and content-addressed cache.
#[derive(Debug, Clone)]
pub struct CompileService {
    cache: CompileCache,
    limits: ResourceLimits,
}

impl CompileService {
    #[must_use]
    pub const fn new(cache: CompileCache, limits: ResourceLimits) -> Self {
        Self { cache, limits }
    }

    #[must_use]
    pub const fn cache(&self) -> &CompileCache {
        &self.cache
    }

    /// Validates a [`CompileRequest`] without touching NVRTC (100% CPU-safe).
    pub fn validate_request(&self, req: &CompileRequest) -> Result<Vec<String>> {
        verify_schema_version("compile_request", req.schema_version)?;
        req.rendered.params.validate()?;
        self.limits
            .validate_source_size(u64::try_from(req.rendered.source.len()).unwrap_or(u64::MAX))?;
        req.rendered
            .source_sha256
            .verify_bytes("rendered_source", req.rendered.source.as_bytes())?;
        validate_nvrtc_flags(&req.flags)
    }

    /// Compiles `rendered` for live `device_info`, serving verified cache hits or invoking NVRTC.
    pub fn compile_for_device(
        &self,
        device_info: &CudaDeviceInfo,
        rendered: &RenderedKernel,
        extra_flags: &[String],
    ) -> Result<CompileResponse> {
        let mut all_flags = rendered.params.compiler_flags();
        all_flags.extend(extra_flags.iter().cloned());

        let req = CompileRequest {
            schema_version: artifact_schema_version(),
            rendered: rendered.clone(),
            flags: all_flags,
            target_arch: device_info.sm_arch(),
        };
        let canonical_flags = self.validate_request(&req)?;

        let nvrtc = NvrtcApi::load()?;
        let (maj, min) = nvrtc.version()?;
        let nvrtc_ver = format!("{maj}.{min}");

        let key = compute_compile_cache_key(
            &rendered.source_sha256,
            &rendered.template_version,
            &req.target_arch,
            &nvrtc_ver,
            &canonical_flags,
        );

        if let Some((record, binary_bytes)) = self.cache.get(&key)? {
            return Ok(CompileResponse {
                schema_version: artifact_schema_version(),
                cache_hit: true,
                artifact: record,
                binary_bytes,
            });
        }

        let flag_refs: Vec<&str> = canonical_flags.iter().map(String::as_str).collect();
        let t0 = Instant::now();
        let compiled = compile_cuda_for_device(
            &rendered.source,
            &format!("{}.cu", rendered.template_id),
            device_info,
            &flag_refs,
            &self.limits,
        )?;
        let compile_time_ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);

        let binary_kind = match compiled.kind {
            CompiledBinaryKind::Cubin => "cubin",
            CompiledBinaryKind::Ptx => "ptx",
        };
        let binary_sha256 = Sha256Digest::of_bytes(&compiled.image);
        let record = BuildArtifactRecord {
            schema_version: artifact_schema_version(),
            cache_key: key,
            source_sha256: rendered.source_sha256.clone(),
            binary_sha256,
            template_id: rendered.template_id.clone(),
            template_version: rendered.template_version.clone(),
            entry_symbol: rendered.entry_symbol.clone(),
            target_arch: compiled.target_arch,
            nvrtc_version: nvrtc_ver,
            binary_kind: binary_kind.to_string(),
            flags: canonical_flags,
            compile_time_ms,
            diagnostics: compiled.log,
            binary_bytes_len: compiled.image.len(),
        };

        self.cache.put(&record, &compiled.image)?;
        Ok(CompileResponse {
            schema_version: artifact_schema_version(),
            cache_hit: false,
            artifact: record,
            binary_bytes: compiled.image,
        })
    }
}

/// Rejects attempts to compile with unsupported empty architectures.
pub fn check_supported_target_arch(arch: &str) -> Result<()> {
    if !(arch.starts_with("sm_") || arch.starts_with("compute_")) {
        return Err(KernelxError::InvalidWorkload {
            reason: format!("unsupported CUDA target architecture '{arch}'"),
        });
    }
    Ok(())
}
