// Reviewed KERNELX baseline kernel (P02-T02): numerically stable row-wise FP32 softmax.
// One thread block computes one row of length `cols` (supports arbitrary widths via block-stride loop).
// Requirement: blockDim.x must be a multiple of 32 and <= 1024 (at most 32 warps).

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_down_sync(0xffffffffu, val, offset);
        val = (other > val) ? other : val;
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

extern "C" __global__ void softmax_rowwise_f32(
    const float* __restrict__ x,
    float* __restrict__ y,
    unsigned int rows,
    unsigned int cols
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

    // Pass 1: find row maximum across all columns.
    float local_max = -3.402823466e+38f;
    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        float v = row_x[j];
        if (v > local_max) {
            local_max = v;
        }
    }
    local_max = warp_reduce_max(local_max);
    if (lane == 0u) {
        shared[warp_id] = local_max;
    }
    __syncthreads();

    float block_max = (tid < num_warps) ? shared[lane] : -3.402823466e+38f;
    if (warp_id == 0u) {
        block_max = warp_reduce_max(block_max);
        if (lane == 0u) {
            shared[0] = block_max;
        }
    }
    __syncthreads();
    float row_max = shared[0];
    // Barrier required before reusing `shared[]` in Pass 2 to prevent a WAR race
    // where Warp 0 writes `shared[0] = local_sum` before slower warps read `row_max`.
    __syncthreads();

    // Pass 2: accumulate sum of shifted exponentials.
    float local_sum = 0.0f;
    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        local_sum += expf(row_x[j] - row_max);
    }
    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0u) {
        shared[warp_id] = local_sum;
    }
    __syncthreads();

    float block_sum = (tid < num_warps) ? shared[lane] : 0.0f;
    if (warp_id == 0u) {
        block_sum = warp_reduce_sum(block_sum);
        if (lane == 0u) {
            shared[0] = block_sum;
        }
    }
    __syncthreads();
    float inv_sum = 1.0f / shared[0];

    // Pass 3: write normalized probabilities.
    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        row_y[j] = expf(row_x[j] - row_max) * inv_sum;
    }
}
