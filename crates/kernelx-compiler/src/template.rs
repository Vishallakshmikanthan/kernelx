//! Reviewed CUDA C++ template rendering from typed, allowlisted candidate parameters (P03-T02).
//!
//! No free-form strings or shell snippets are ever interpolated into generated CUDA source.

use kernelx_core::{KernelxError, Result, Sha256Digest};
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;

/// Template family version tag included in content-addressed build cache keys.
pub const TEMPLATE_VERSION: &str = "tpl_v1";

/// Supported reviewed CUDA template operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TemplateOp {
    VectorAdd,
    FusedElementwise,
    Softmax,
    RmsNorm,
    SwiGlu,
    FusedResidualRmsNorm,
}

impl TemplateOp {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::VectorAdd => "vector_add",
            Self::FusedElementwise => "fused_elementwise",
            Self::Softmax => "softmax",
            Self::RmsNorm => "rms_norm",
            Self::SwiGlu => "swiglu",
            Self::FusedResidualRmsNorm => "fused_residual_rmsnorm",
        }
    }

    #[must_use]
    pub const fn entry_symbol(self) -> &'static str {
        match self {
            Self::VectorAdd => "vector_add_f32",
            Self::FusedElementwise => "fused_elementwise_f32",
            Self::Softmax => "softmax_rowwise_f32",
            Self::RmsNorm => "rmsnorm_rowwise_f32",
            Self::SwiGlu => "swiglu_f32",
            Self::FusedResidualRmsNorm => "fused_residual_rmsnorm_f32",
        }
    }
}

/// Parallel block reduction strategy for row-wise operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReductionStrategy {
    WarpShuffle,
    SharedTree,
}

/// Typed, bounded kernel configuration genome (no arbitrary strings allowed).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CandidateParams {
    pub op: TemplateOp,
    pub block_threads: u32,
    pub vector_width: u32,
    pub reduction: ReductionStrategy,
    pub unroll_factor: u32,
    pub rows_per_block: u32,
    pub use_fast_math: bool,
}

impl CandidateParams {
    /// Validates every parameter against legal hardware and template invariants.
    pub fn validate(&self) -> Result<()> {
        if !matches!(
            self.block_threads,
            32 | 64 | 96 | 128 | 192 | 256 | 512 | 1024
        ) {
            return Err(KernelxError::InvalidLaunchDims {
                reason: format!(
                    "block_threads {} must be one of [32, 64, 96, 128, 192, 256, 512, 1024]",
                    self.block_threads
                ),
            });
        }
        // SharedTree requires a power-of-two block size for balanced halving tree reduction.
        if matches!(
            self.op,
            TemplateOp::Softmax | TemplateOp::RmsNorm | TemplateOp::FusedResidualRmsNorm
        ) && self.reduction == ReductionStrategy::SharedTree
            && !self.block_threads.is_power_of_two()
        {
            return Err(KernelxError::InvalidLaunchDims {
                reason: format!(
                    "shared_tree reduction requires power-of-two block_threads, got {}",
                    self.block_threads
                ),
            });
        }
        if !matches!(self.vector_width, 1 | 2 | 4) {
            return Err(KernelxError::InvalidWorkload {
                reason: format!("vector_width {} must be 1, 2, or 4", self.vector_width),
            });
        }
        if !matches!(self.unroll_factor, 1 | 2 | 4) {
            return Err(KernelxError::InvalidWorkload {
                reason: format!("unroll_factor {} must be 1, 2, or 4", self.unroll_factor),
            });
        }
        if !matches!(self.rows_per_block, 1 | 2 | 4) {
            return Err(KernelxError::InvalidWorkload {
                reason: format!("rows_per_block {} must be 1, 2, or 4", self.rows_per_block),
            });
        }
        Ok(())
    }

    /// Returns canonical allowlisted NVRTC flags implied by this candidate configuration.
    #[must_use]
    pub fn compiler_flags(&self) -> Vec<String> {
        let mut flags = vec!["--restrict".to_string()];
        if self.use_fast_math {
            flags.push("--use_fast_math".to_string());
        }
        flags
    }
}

/// Rendered CUDA C++ source artifact ready for NVRTC compilation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderedKernel {
    pub template_id: String,
    pub template_version: String,
    pub entry_symbol: String,
    pub params: CandidateParams,
    pub source: String,
    pub source_sha256: Sha256Digest,
}

fn emit_reduction_helpers(out: &mut String, reduction: ReductionStrategy, block_threads: u32) {
    match reduction {
        ReductionStrategy::WarpShuffle => {
            let _ = writeln!(
                out,
                r"__device__ __forceinline__ float warp_sum(float v) {{
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}}
__device__ __forceinline__ float warp_max(float v) {{
    for (int off = 16; off > 0; off >>= 1) {{
        float o = __shfl_down_sync(0xffffffffu, v, off);
        v = (o > v) ? o : v;
    }}
    return v;
}}
__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {{
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int wid = tid >> 5u;
    unsigned int nwarps = (blockDim.x + 31u) >> 5u;
    v = warp_sum(v);
    if (lane == 0u) smem[wid] = v;
    __syncthreads();
    float b = (tid < nwarps) ? smem[lane] : 0.0f;
    if (wid == 0u) {{
        b = warp_sum(b);
        if (lane == 0u) smem[0] = b;
    }}
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}}
__device__ __forceinline__ float block_reduce_max(float v, float* smem) {{
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int wid = tid >> 5u;
    unsigned int nwarps = (blockDim.x + 31u) >> 5u;
    v = warp_max(v);
    if (lane == 0u) smem[wid] = v;
    __syncthreads();
    float b = (tid < nwarps) ? smem[lane] : -3.402823466e+38f;
    if (wid == 0u) {{
        b = warp_max(b);
        if (lane == 0u) smem[0] = b;
    }}
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}}
static constexpr unsigned int SMEM_ELEMS = 32u;"
            );
        }
        ReductionStrategy::SharedTree => {
            let _ = writeln!(
                out,
                r"__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {{
    unsigned int tid = threadIdx.x;
    smem[tid] = v;
    __syncthreads();
    for (unsigned int stride = blockDim.x >> 1u; stride > 0u; stride >>= 1u) {{
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }}
    float res = smem[0];
    __syncthreads();
    return res;
}}
__device__ __forceinline__ float block_reduce_max(float v, float* smem) {{
    unsigned int tid = threadIdx.x;
    smem[tid] = v;
    __syncthreads();
    for (unsigned int stride = blockDim.x >> 1u; stride > 0u; stride >>= 1u) {{
        if (tid < stride) {{
            float o = smem[tid + stride];
            if (o > smem[tid]) smem[tid] = o;
        }}
        __syncthreads();
    }}
    float res = smem[0];
    __syncthreads();
    return res;
}}
static constexpr unsigned int SMEM_ELEMS = {block_threads}u;"
            );
        }
    }
}

/// Renders a reviewed, race-free CUDA C++ kernel source from validated [`CandidateParams`].
pub fn render_reviewed_template(params: &CandidateParams) -> Result<RenderedKernel> {
    params.validate()?;
    let mut src = String::with_capacity(2048);
    let _ = writeln!(
        src,
        "// KERNELX reviewed template ({TEMPLATE_VERSION}) op={} block={} vec={} unroll={} rows_per_block={}",
        params.op.as_str(),
        params.block_threads,
        params.vector_width,
        params.unroll_factor,
        params.rows_per_block
    );

    match params.op {
        TemplateOp::VectorAdd => {
            let vw = params.vector_width;
            let _ = writeln!(
                src,
                r#"extern "C" __global__ void vector_add_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    unsigned long long n
) {{
    unsigned long long tid =
        static_cast<unsigned long long>(blockIdx.x) * static_cast<unsigned long long>(blockDim.x) +
        static_cast<unsigned long long>(threadIdx.x);
    unsigned long long base = tid * {vw}ULL;
    if ({vw} == 4 && base + 3ULL < n && (reinterpret_cast<unsigned long long>(a) & 15ULL) == 0ULL
        && (reinterpret_cast<unsigned long long>(b) & 15ULL) == 0ULL
        && (reinterpret_cast<unsigned long long>(c) & 15ULL) == 0ULL) {{
        float4 va = reinterpret_cast<const float4*>(a)[tid];
        float4 vb = reinterpret_cast<const float4*>(b)[tid];
        float4 vc;
        vc.x = va.x + vb.x; vc.y = va.y + vb.y; vc.z = va.z + vb.z; vc.w = va.w + vb.w;
        reinterpret_cast<float4*>(c)[tid] = vc;
    }} else {{
        #pragma unroll
        for (unsigned int k = 0u; k < {vw}u; ++k) {{
            unsigned long long idx = base + k;
            if (idx < n) c[idx] = a[idx] + b[idx];
        }}
    }}
}}"#
            );
        }
        TemplateOp::FusedElementwise => {
            let vw = params.vector_width;
            let _ = writeln!(
                src,
                r#"__device__ __forceinline__ float silu_f32(float z) {{
    if (z >= 0.0f) return z / (1.0f + expf(-z));
    float ez = expf(z);
    return z * (ez / (1.0f + ez));
}}
extern "C" __global__ void fused_elementwise_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ c,
    float* __restrict__ y,
    unsigned long long n
) {{
    unsigned long long tid =
        static_cast<unsigned long long>(blockIdx.x) * static_cast<unsigned long long>(blockDim.x) +
        static_cast<unsigned long long>(threadIdx.x);
    unsigned long long base = tid * {vw}ULL;
    #pragma unroll
    for (unsigned int k = 0u; k < {vw}u; ++k) {{
        unsigned long long idx = base + k;
        if (idx < n) y[idx] = silu_f32(fmaf(a[idx], b[idx], c[idx]));
    }}
}}"#
            );
        }
        TemplateOp::SwiGlu => {
            let vw = params.vector_width;
            let _ = writeln!(
                src,
                r#"__device__ __forceinline__ float silu_f32(float z) {{
    if (z >= 0.0f) return z / (1.0f + expf(-z));
    float ez = expf(z);
    return z * (ez / (1.0f + ez));
}}
extern "C" __global__ void swiglu_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ y,
    unsigned long long n
) {{
    unsigned long long tid =
        static_cast<unsigned long long>(blockIdx.x) * static_cast<unsigned long long>(blockDim.x) +
        static_cast<unsigned long long>(threadIdx.x);
    unsigned long long base = tid * {vw}ULL;
    #pragma unroll
    for (unsigned int k = 0u; k < {vw}u; ++k) {{
        unsigned long long idx = base + k;
        if (idx < n) y[idx] = silu_f32(gate[idx]) * up[idx];
    }}
}}"#
            );
        }
        TemplateOp::Softmax => {
            emit_reduction_helpers(&mut src, params.reduction, params.block_threads);
            let unroll = params.unroll_factor;
            let rpb = params.rows_per_block;
            let _ = writeln!(
                src,
                r#"extern "C" __global__ void softmax_rowwise_f32(
    const float* __restrict__ x,
    float* __restrict__ y,
    unsigned int rows,
    unsigned int cols
) {{
    __shared__ float smem[SMEM_ELEMS];
    unsigned int row_start = blockIdx.x * {rpb}u;
    for (unsigned int r_off = 0u; r_off < {rpb}u; ++r_off) {{
        unsigned int row = row_start + r_off;
        if (row >= rows) return;
        const float* row_x = x + static_cast<unsigned long long>(row) * static_cast<unsigned long long>(cols);
        float* row_y = y + static_cast<unsigned long long>(row) * static_cast<unsigned long long>(cols);

        float local_max = -3.402823466e+38f;
        #pragma unroll {unroll}
        for (unsigned int j = threadIdx.x; j < cols; j += blockDim.x) {{
            float v = row_x[j];
            if (v > local_max) local_max = v;
        }}
        float row_max = block_reduce_max(local_max, smem);

        float local_sum = 0.0f;
        #pragma unroll {unroll}
        for (unsigned int j = threadIdx.x; j < cols; j += blockDim.x) {{
            local_sum += expf(row_x[j] - row_max);
        }}
        float inv_sum = 1.0f / block_reduce_sum(local_sum, smem);

        #pragma unroll {unroll}
        for (unsigned int j = threadIdx.x; j < cols; j += blockDim.x) {{
            row_y[j] = expf(row_x[j] - row_max) * inv_sum;
        }}
    }}
}}"#
            );
        }
        TemplateOp::RmsNorm => {
            emit_reduction_helpers(&mut src, params.reduction, params.block_threads);
            let unroll = params.unroll_factor;
            let vw = params.vector_width;
            let rpb = params.rows_per_block;
            let _ = writeln!(
                src,
                r#"extern "C" __global__ void rmsnorm_rowwise_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    unsigned int rows,
    unsigned int cols,
    float eps
) {{
    __shared__ float smem[SMEM_ELEMS];
    unsigned int row_start = blockIdx.x * {rpb}u;
    for (unsigned int r_off = 0u; r_off < {rpb}u; ++r_off) {{
        unsigned int row = row_start + r_off;
        if (row >= rows) return;
        const float* row_x = x + static_cast<unsigned long long>(row) * static_cast<unsigned long long>(cols);
        float* row_y = y + static_cast<unsigned long long>(row) * static_cast<unsigned long long>(cols);

        float local_sq = 0.0f;
        bool vec4_ok = ({vw} == 4) && ((cols & 3u) == 0u)
            && ((reinterpret_cast<unsigned long long>(row_x) & 15ULL) == 0ULL)
            && ((reinterpret_cast<unsigned long long>(w) & 15ULL) == 0ULL)
            && ((reinterpret_cast<unsigned long long>(row_y) & 15ULL) == 0ULL);
        if (vec4_ok) {{
            unsigned int vcols = cols >> 2u;
            const float4* rx4 = reinterpret_cast<const float4*>(row_x);
            #pragma unroll {unroll}
            for (unsigned int j = threadIdx.x; j < vcols; j += blockDim.x) {{
                float4 v = rx4[j];
                local_sq = fmaf(v.x, v.x, local_sq);
                local_sq = fmaf(v.y, v.y, local_sq);
                local_sq = fmaf(v.z, v.z, local_sq);
                local_sq = fmaf(v.w, v.w, local_sq);
            }}
        }} else {{
            #pragma unroll {unroll}
            for (unsigned int j = threadIdx.x; j < cols; j += blockDim.x) {{
                float v = row_x[j];
                local_sq = fmaf(v, v, local_sq);
            }}
        }}

        float sum_sq = block_reduce_sum(local_sq, smem);
        float inv_rms = rsqrtf(sum_sq / static_cast<float>(cols) + eps);

        if (vec4_ok) {{
            unsigned int vcols = cols >> 2u;
            const float4* rx4 = reinterpret_cast<const float4*>(row_x);
            const float4* w4 = reinterpret_cast<const float4*>(w);
            float4* ry4 = reinterpret_cast<float4*>(row_y);
            #pragma unroll {unroll}
            for (unsigned int j = threadIdx.x; j < vcols; j += blockDim.x) {{
                float4 v = rx4[j];
                float4 wt = w4[j];
                float4 o;
                o.x = v.x * wt.x * inv_rms;
                o.y = v.y * wt.y * inv_rms;
                o.z = v.z * wt.z * inv_rms;
                o.w = v.w * wt.w * inv_rms;
                ry4[j] = o;
            }}
        }} else {{
            #pragma unroll {unroll}
            for (unsigned int j = threadIdx.x; j < cols; j += blockDim.x) {{
                row_y[j] = row_x[j] * w[j] * inv_rms;
            }}
        }}
    }}
}}"#
            );
        }
        TemplateOp::FusedResidualRmsNorm => {
            emit_reduction_helpers(&mut src, params.reduction, params.block_threads);
            let unroll = params.unroll_factor;
            let vw = params.vector_width;
            let rpb = params.rows_per_block;
            let _ = writeln!(
                src,
                r#"extern "C" __global__ void fused_residual_rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ residual,
    const float* __restrict__ w,
    float* __restrict__ sum_out,
    float* __restrict__ norm_out,
    unsigned int rows,
    unsigned int cols,
    float eps
) {{
    __shared__ float smem[SMEM_ELEMS];
    unsigned int row_start = blockIdx.x * {rpb}u;
    for (unsigned int r_off = 0u; r_off < {rpb}u; ++r_off) {{
        unsigned int row = row_start + r_off;
        if (row >= rows) return;
        unsigned long long off = static_cast<unsigned long long>(row) * static_cast<unsigned long long>(cols);
        const float* rx = x + off;
        const float* rr = residual + off;
        float* rs = sum_out + off;
        float* ry = norm_out + off;

        float local_sq = 0.0f;
        bool vec4_ok = ({vw} == 4) && ((cols & 3u) == 0u)
            && ((reinterpret_cast<unsigned long long>(rx) & 15ULL) == 0ULL)
            && ((reinterpret_cast<unsigned long long>(rr) & 15ULL) == 0ULL)
            && ((reinterpret_cast<unsigned long long>(w) & 15ULL) == 0ULL)
            && ((reinterpret_cast<unsigned long long>(rs) & 15ULL) == 0ULL)
            && ((reinterpret_cast<unsigned long long>(ry) & 15ULL) == 0ULL);

        if (vec4_ok) {{
            unsigned int vcols = cols >> 2u;
            const float4* rx4 = reinterpret_cast<const float4*>(rx);
            const float4* rr4 = reinterpret_cast<const float4*>(rr);
            float4* rs4 = reinterpret_cast<float4*>(rs);
            #pragma unroll {unroll}
            for (unsigned int j = threadIdx.x; j < vcols; j += blockDim.x) {{
                float4 vx = rx4[j];
                float4 vr = rr4[j];
                float4 h;
                h.x = vx.x + vr.x;
                h.y = vx.y + vr.y;
                h.z = vx.z + vr.z;
                h.w = vx.w + vr.w;
                rs4[j] = h;
                local_sq = fmaf(h.x, h.x, local_sq);
                local_sq = fmaf(h.y, h.y, local_sq);
                local_sq = fmaf(h.z, h.z, local_sq);
                local_sq = fmaf(h.w, h.w, local_sq);
            }}
        }} else {{
            #pragma unroll {unroll}
            for (unsigned int j = threadIdx.x; j < cols; j += blockDim.x) {{
                float h = rx[j] + rr[j];
                rs[j] = h;
                local_sq = fmaf(h, h, local_sq);
            }}
        }}

        float sum_sq = block_reduce_sum(local_sq, smem);
        float inv_rms = rsqrtf(sum_sq / static_cast<float>(cols) + eps);

        if (vec4_ok) {{
            unsigned int vcols = cols >> 2u;
            const float4* rs4 = reinterpret_cast<const float4*>(rs);
            const float4* w4 = reinterpret_cast<const float4*>(w);
            float4* ry4 = reinterpret_cast<float4*>(ry);
            #pragma unroll {unroll}
            for (unsigned int j = threadIdx.x; j < vcols; j += blockDim.x) {{
                float4 h = rs4[j];
                float4 wt = w4[j];
                float4 o;
                o.x = h.x * wt.x * inv_rms;
                o.y = h.y * wt.y * inv_rms;
                o.z = h.z * wt.z * inv_rms;
                o.w = h.w * wt.w * inv_rms;
                ry4[j] = o;
            }}
        }} else {{
            #pragma unroll {unroll}
            for (unsigned int j = threadIdx.x; j < cols; j += blockDim.x) {{
                ry[j] = rs[j] * w[j] * inv_rms;
            }}
        }}
    }}
}}"#
            );
        }
    }

    let source_sha256 = Sha256Digest::of_bytes(src.as_bytes());
    Ok(RenderedKernel {
        template_id: format!("{}_{}", params.op.as_str(), TEMPLATE_VERSION),
        template_version: TEMPLATE_VERSION.to_string(),
        entry_symbol: params.op.entry_symbol().to_string(),
        params: *params,
        source: src,
        source_sha256,
    })
}
