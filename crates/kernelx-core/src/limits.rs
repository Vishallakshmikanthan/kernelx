//! Checked resource limits and launch-dimension validators.

use serde::{Deserialize, Serialize};

use crate::error::{KernelxError, Result};
use crate::types::{DType, Shape};

/// 3D CUDA grid and block launch dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaunchDims {
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared_mem_bytes: u32,
}

/// Safe upper bounds checked before compilation, VRAM allocation, or kernel launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceLimits {
    pub max_device_memory_bytes: u64,
    pub max_source_bytes: u64,
    pub max_threads_per_block: u32,
    pub max_shared_mem_per_block_bytes: u32,
    pub max_grid_dim_x: u32,
    pub max_grid_dim_y: u32,
    pub max_grid_dim_z: u32,
}

impl Default for ResourceLimits {
    fn default() -> Self {
        Self {
            max_device_memory_bytes: 1024 * 1024 * 1024, // 1 GiB conservative default
            max_source_bytes: 256 * 1024,                // 256 KiB source limit
            max_threads_per_block: 1024,
            max_shared_mem_per_block_bytes: 48 * 1024,
            max_grid_dim_x: 65_535,
            max_grid_dim_y: 65_535,
            max_grid_dim_z: 65_535,
        }
    }
}

impl ResourceLimits {
    /// Computes tensor byte size with checked arithmetic and enforces `max_device_memory_bytes`.
    pub fn validate_tensor_allocation(&self, shape: &Shape, dtype: DType) -> Result<u64> {
        let bytes = shape.byte_size(dtype)?;
        if bytes > self.max_device_memory_bytes {
            return Err(KernelxError::LimitExceeded {
                resource: "device_memory_bytes",
                requested: bytes,
                limit: self.max_device_memory_bytes,
            });
        }
        Ok(bytes)
    }

    /// Validates candidate source payload byte length against `max_source_bytes`.
    pub fn validate_source_size(&self, source_bytes: u64) -> Result<()> {
        if source_bytes > self.max_source_bytes {
            return Err(KernelxError::LimitExceeded {
                resource: "source_bytes",
                requested: source_bytes,
                limit: self.max_source_bytes,
            });
        }
        Ok(())
    }

    /// Validates grid, block, thread count, and dynamic shared memory bounds.
    /// Returns the total launched thread count (`grid_blocks * threads_per_block`).
    pub fn validate_launch_dims(&self, dims: &LaunchDims) -> Result<u64> {
        if dims.grid.contains(&0) {
            return Err(KernelxError::InvalidLaunchDims {
                reason: format!("grid dimensions {:?} must all be > 0", dims.grid),
            });
        }
        if dims.block.contains(&0) {
            return Err(KernelxError::InvalidLaunchDims {
                reason: format!("block dimensions {:?} must all be > 0", dims.block),
            });
        }

        let grid_limits = [
            ("grid_dim_x", dims.grid[0], self.max_grid_dim_x),
            ("grid_dim_y", dims.grid[1], self.max_grid_dim_y),
            ("grid_dim_z", dims.grid[2], self.max_grid_dim_z),
        ];
        for (name, requested, limit) in grid_limits {
            if requested > limit {
                return Err(KernelxError::LimitExceeded {
                    resource: name,
                    requested: u64::from(requested),
                    limit: u64::from(limit),
                });
            }
        }

        let threads_per_block = u64::from(dims.block[0])
            .checked_mul(u64::from(dims.block[1]))
            .and_then(|v| v.checked_mul(u64::from(dims.block[2])))
            .ok_or(KernelxError::ArithmeticOverflow {
                operation: "threads_per_block",
            })?;

        if threads_per_block > u64::from(self.max_threads_per_block) {
            return Err(KernelxError::LimitExceeded {
                resource: "threads_per_block",
                requested: threads_per_block,
                limit: u64::from(self.max_threads_per_block),
            });
        }

        if dims.shared_mem_bytes > self.max_shared_mem_per_block_bytes {
            return Err(KernelxError::LimitExceeded {
                resource: "shared_mem_per_block_bytes",
                requested: u64::from(dims.shared_mem_bytes),
                limit: u64::from(self.max_shared_mem_per_block_bytes),
            });
        }

        let total_blocks = u64::from(dims.grid[0])
            .checked_mul(u64::from(dims.grid[1]))
            .and_then(|v| v.checked_mul(u64::from(dims.grid[2])))
            .ok_or(KernelxError::ArithmeticOverflow {
                operation: "total_grid_blocks",
            })?;

        total_blocks
            .checked_mul(threads_per_block)
            .ok_or(KernelxError::ArithmeticOverflow {
                operation: "total_launched_threads",
            })
    }
}
