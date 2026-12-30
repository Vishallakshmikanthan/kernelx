// Reviewed KERNELX baseline kernel (P02-T02): fused elementwise chain y[i] = silu(a[i]*b[i] + c[i]).

__device__ __forceinline__ float silu_stable_f32(float z) {
    if (z >= 0.0f) {
        return z / (1.0f + expf(-z));
    } else {
        float ez = expf(z);
        return z * (ez / (1.0f + ez));
    }
}

extern "C" __global__ void fused_elementwise_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ c,
    float* __restrict__ y,
    unsigned long long n
) {
    unsigned long long idx =
        static_cast<unsigned long long>(blockIdx.x) * static_cast<unsigned long long>(blockDim.x) +
        static_cast<unsigned long long>(threadIdx.x);
    if (idx < n) {
        float linear = fmaf(a[idx], b[idx], c[idx]);
        y[idx] = silu_stable_f32(linear);
    }
}
