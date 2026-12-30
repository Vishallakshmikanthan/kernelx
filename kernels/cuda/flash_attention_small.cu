// KERNELX Phase P11 reviewed FlashAttention-style single-pass online softmax attention kernel.
// Eliminates O(N^2) global HBM score/probability matrix materialization.
// One block computes one query row i in [0, seq_len), with one thread per head_dim element
// (head_dim <= 128; blockDim.x >= head_dim and multiple of 32).

__device__ __forceinline__ float warp_sum_fa(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

extern "C" __global__ void flash_attention_small_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    unsigned int seq_len,
    unsigned int head_dim,
    unsigned int causal
) {
    unsigned int qi = blockIdx.x;
    unsigned int d = threadIdx.x;
    if (qi >= seq_len) return;

    __shared__ float smem_reduce[32];
    __shared__ float s_score;

    float q_val = (d < head_dim) ? q[static_cast<unsigned long long>(qi) * head_dim + d] : 0.0f;
    float scale = rsqrtf(static_cast<float>(head_dim));

    float running_max = -3.402823466e+38f;
    float running_sum = 0.0f;
    float acc_o = 0.0f;

    unsigned int max_k = (causal != 0u) ? (qi + 1u) : seq_len;
    if (max_k > seq_len) max_k = seq_len;

    unsigned int lane = d & 31u;
    unsigned int wid = d >> 5u;
    unsigned int nwarps = (blockDim.x + 31u) >> 5u;

    for (unsigned int kj = 0u; kj < max_k; ++kj) {
        float k_val = (d < head_dim) ? k[static_cast<unsigned long long>(kj) * head_dim + d] : 0.0f;
        float partial = warp_sum_fa(q_val * k_val);
        if (lane == 0u) smem_reduce[wid] = partial;
        __syncthreads();

        if (wid == 0u) {
            float total = (d < nwarps) ? smem_reduce[lane] : 0.0f;
            total = warp_sum_fa(total);
            if (lane == 0u) s_score = total * scale;
        }
        __syncthreads();

        float score = s_score;
        __syncthreads();

        float new_max = (score > running_max) ? score : running_max;
        float alpha = (running_sum > 0.0f) ? expf(running_max - new_max) : 0.0f;
        float p = expf(score - new_max);

        float v_val = (d < head_dim) ? v[static_cast<unsigned long long>(kj) * head_dim + d] : 0.0f;
        acc_o = fmaf(acc_o, alpha, p * v_val);
        running_sum = fmaf(running_sum, alpha, p);
        running_max = new_max;
    }

    if (d < head_dim) {
        // Explicit finite all-masked row policy: emit 0.0f rather than NaN if running_sum == 0.
        out[static_cast<unsigned long long>(qi) * head_dim + d] =
            (running_sum > 0.0f) ? (acc_o / running_sum) : 0.0f;
    }
}
