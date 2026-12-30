// Reviewed KERNELX baseline kernel (P02-T02): SwiGLU y[i] = silu(gate[i]) * up[i].

__device__ __forceinline__ float silu_stable_f32(float z) {
    if (z >= 0.0f) {
        return z / (1.0f + expf(-z));
    } else {
        float ez = expf(z);
        return z * (ez / (1.0f + ez));
    }
}

extern "C" __global__ void swiglu_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ y,
    unsigned long long n
) {
    unsigned long long idx =
        static_cast<unsigned long long>(blockIdx.x) * static_cast<unsigned long long>(blockDim.x) +
        static_cast<unsigned long long>(threadIdx.x);
    if (idx < n) {
        y[idx] = silu_stable_f32(gate[idx]) * up[idx];
    }
}
