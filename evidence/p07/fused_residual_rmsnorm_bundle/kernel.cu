// KERNELX reviewed template (tpl_v1) op=fused_residual_rmsnorm block=256 vec=4 unroll=2 rows_per_block=1
__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_down_sync(0xffffffffu, v, off);
        v = (o > v) ? o : v;
    }
    return v;
}
__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int wid = tid >> 5u;
    unsigned int nwarps = (blockDim.x + 31u) >> 5u;
    v = warp_sum(v);
    if (lane == 0u) smem[wid] = v;
    __syncthreads();
    float b = (tid < nwarps) ? smem[lane] : 0.0f;
    if (wid == 0u) {
        b = warp_sum(b);
        if (lane == 0u) smem[0] = b;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}
__device__ __forceinline__ float block_reduce_max(float v, float* smem) {
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int wid = tid >> 5u;
    unsigned int nwarps = (blockDim.x + 31u) >> 5u;
    v = warp_max(v);
    if (lane == 0u) smem[wid] = v;
    __syncthreads();
    float b = (tid < nwarps) ? smem[lane] : -3.402823466e+38f;
    if (wid == 0u) {
        b = warp_max(b);
        if (lane == 0u) smem[0] = b;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}
static constexpr unsigned int SMEM_ELEMS = 32u;
extern "C" __global__ void fused_residual_rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ residual,
    const float* __restrict__ w,
    float* __restrict__ sum_out,
    float* __restrict__ norm_out,
    unsigned int rows,
    unsigned int cols,
    float eps
) {
    __shared__ float smem[SMEM_ELEMS];
    unsigned int row_start = blockIdx.x * 1u;
    for (unsigned int r_off = 0u; r_off < 1u; ++r_off) {
        unsigned int row = row_start + r_off;
        if (row >= rows) return;
        unsigned long long off = static_cast<unsigned long long>(row) * static_cast<unsigned long long>(cols);
        const float* rx = x + off;
        const float* rr = residual + off;
        float* rs = sum_out + off;
        float* ry = norm_out + off;

        float local_sq = 0.0f;
        bool vec4_ok = (4 == 4) && ((cols & 3u) == 0u)
            && ((reinterpret_cast<unsigned long long>(rx) & 15ULL) == 0ULL)
            && ((reinterpret_cast<unsigned long long>(rr) & 15ULL) == 0ULL)
            && ((reinterpret_cast<unsigned long long>(w) & 15ULL) == 0ULL)
            && ((reinterpret_cast<unsigned long long>(rs) & 15ULL) == 0ULL)
            && ((reinterpret_cast<unsigned long long>(ry) & 15ULL) == 0ULL);

        if (vec4_ok) {
            unsigned int vcols = cols >> 2u;
            const float4* rx4 = reinterpret_cast<const float4*>(rx);
            const float4* rr4 = reinterpret_cast<const float4*>(rr);
            float4* rs4 = reinterpret_cast<float4*>(rs);
            #pragma unroll 2
            for (unsigned int j = threadIdx.x; j < vcols; j += blockDim.x) {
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
            }
        } else {
            #pragma unroll 2
            for (unsigned int j = threadIdx.x; j < cols; j += blockDim.x) {
                float h = rx[j] + rr[j];
                rs[j] = h;
                local_sq = fmaf(h, h, local_sq);
            }
        }

        float sum_sq = block_reduce_sum(local_sq, smem);
        float inv_rms = rsqrtf(sum_sq / static_cast<float>(cols) + eps);

        if (vec4_ok) {
            unsigned int vcols = cols >> 2u;
            const float4* rs4 = reinterpret_cast<const float4*>(rs);
            const float4* w4 = reinterpret_cast<const float4*>(w);
            float4* ry4 = reinterpret_cast<float4*>(ry);
            #pragma unroll 2
            for (unsigned int j = threadIdx.x; j < vcols; j += blockDim.x) {
                float4 h = rs4[j];
                float4 wt = w4[j];
                float4 o;
                o.x = h.x * wt.x * inv_rms;
                o.y = h.y * wt.y * inv_rms;
                o.z = h.z * wt.z * inv_rms;
                o.w = h.w * wt.w * inv_rms;
                ry4[j] = o;
            }
        } else {
            #pragma unroll 2
            for (unsigned int j = threadIdx.x; j < cols; j += blockDim.x) {
                ry[j] = rs[j] * w[j] * inv_rms;
            }
        }
    }
}
