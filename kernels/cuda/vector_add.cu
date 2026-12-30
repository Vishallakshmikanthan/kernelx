// Reviewed KERNELX baseline kernel (P02-T01): FP32 vector addition.
// Mathematical contract: c[i] = a[i] + b[i] for 0 <= i < n.
// Memory traffic: 12 * n bytes minimum (read a, read b, write c); bandwidth-bound (~1/12 FLOP/B).

extern "C" __global__ void vector_add_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    unsigned long long n
) {
    unsigned long long idx =
        static_cast<unsigned long long>(blockIdx.x) * static_cast<unsigned long long>(blockDim.x) +
        static_cast<unsigned long long>(threadIdx.x);
    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}
