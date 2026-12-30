//! SHA-256 content addressing and digest verification.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fmt;
use std::fmt::Write as _;

use crate::error::{KernelxError, Result};

/// Canonical lowercase 64-character hexadecimal SHA-256 digest.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Sha256Digest(String);

impl Sha256Digest {
    /// Computes the canonical lowercase hex SHA-256 digest of `bytes`.
    #[must_use]
    pub fn of_bytes(bytes: &[u8]) -> Self {
        let hash = Sha256::digest(bytes);
        let mut hex = String::with_capacity(64);
        for byte in hash {
            let _ = write!(hex, "{byte:02x}");
        }
        Self(hex)
    }

    /// Parses and canonicalizes a 64-character hexadecimal SHA-256 digest.
    pub fn parse_hex(hex: &str) -> Result<Self> {
        let trimmed = hex.trim();
        if trimmed.len() != 64 {
            return Err(KernelxError::InvalidDigest {
                value: trimmed.to_string(),
                reason: "SHA-256 hex digest must be exactly 64 characters",
            });
        }
        if !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(KernelxError::InvalidDigest {
                value: trimmed.to_string(),
                reason: "SHA-256 hex digest must contain only ASCII hex digits",
            });
        }
        Ok(Self(trimmed.to_ascii_lowercase()))
    }

    /// Returns the lowercase 64-character hex string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Verifies that `bytes` hashes to `self`, returning [`KernelxError::DigestMismatch`] otherwise.
    pub fn verify_bytes(&self, artifact: &str, bytes: &[u8]) -> Result<()> {
        let actual = Self::of_bytes(bytes);
        if actual != *self {
            return Err(KernelxError::DigestMismatch {
                artifact: artifact.to_string(),
                expected: self.0.clone(),
                actual: actual.0,
            });
        }
        Ok(())
    }
}

impl fmt::Display for Sha256Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
