// Reviewed KERNELX baseline kernel (P02-T02): row-wise FP32 RMSNorm.
// y[r, j] = x[r, j] * w[j] * rsqrt(mean(x[r, :]^2) + eps).
// One thread block computes one row; blockDim.x must be a multiple of 32 and <= 1024.

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

extern "C" __global__ void rmsnorm_rowwise_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    unsigned int rows,
    unsigned int cols,
    float eps
) {
    unsigned int row = blockIdx.x;
    if (row >= rows) {
        return;
    }

    const float* row_x = x + static_cast<unsigned long long>(row) * static_cast<unsigned long long>(cols);
    float* row_y = y + static_cast<unsigned long long>(row) * static_cast<unsigned long long>(cols);

    __shared__ float shared[32];
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp_id = tid >> 5u;
    unsigned int num_warps = (blockDim.x + 31u) >> 5u;

    float local_sq = 0.0f;
    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        float v = row_x[j];
        local_sq = fmaf(v, v, local_sq);
    }
    local_sq = warp_reduce_sum(local_sq);
    if (lane == 0u) {
        shared[warp_id] = local_sq;
    }
    __syncthreads();

    float block_sq = (tid < num_warps) ? shared[lane] : 0.0f;
    if (warp_id == 0u) {
        block_sq = warp_reduce_sum(block_sq);
        if (lane == 0u) {
            shared[0] = rsqrtf(block_sq / static_cast<float>(cols) + eps);
        }
    }
    __syncthreads();
    float inv_rms = shared[0];

    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        row_y[j] = row_x[j] * w[j] * inv_rms;
    }
}
