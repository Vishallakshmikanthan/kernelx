//! Strict allowlist validator for NVRTC compiler flags (P03-T01/T02).

use kernelx_core::{KernelxError, Result};

/// Strictly allowlisted NVRTC flags permitted in KERNELX candidate builds.
pub const ALLOWLISTED_NVRTC_FLAGS: &[&str] = &[
    "--use_fast_math",
    "--fmad=true",
    "--fmad=false",
    "-lineinfo",
    "--std=c++17",
    "--restrict",
];

/// Validates every requested compiler flag against [`ALLOWLISTED_NVRTC_FLAGS`], failing closed.
pub fn validate_nvrtc_flags(flags: &[String]) -> Result<Vec<String>> {
    let mut canonical = Vec::with_capacity(flags.len());
    for flag in flags {
        let trimmed = flag.trim();
        if !ALLOWLISTED_NVRTC_FLAGS.contains(&trimmed) {
            return Err(KernelxError::InvalidWorkload {
                reason: format!("compiler flag '{trimmed}' is not in the KERNELX NVRTC allowlist"),
            });
        }
        canonical.push(trimmed.to_string());
    }
    canonical.sort();
    canonical.dedup();
    Ok(canonical)
}
