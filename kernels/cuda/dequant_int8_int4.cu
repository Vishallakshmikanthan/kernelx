// KERNELX Phase P09 reviewed group-quantized INT8 (4x compression) and packed INT4 (8x compression)
// weight dequantization kernels using grid-stride loops (bounded grid_dim_x <= 65535).

extern "C" __global__ void dequant_group_int8_f32(
    const signed char* __restrict__ q,
    const float* __restrict__ scales,
    float* __restrict__ out,
    unsigned int n,
    unsigned int group_size
) {
    unsigned int stride = gridDim.x * blockDim.x;
    for (unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride) {
        unsigned int g = idx / group_size;
        out[idx] = static_cast<float>(q[idx]) * scales[g];
    }
}

// Two 4-bit offset-encoded weights per byte:
//   even index (2*b)     -> (packed[b] & 0x0F) - 8   in [-8, +7]
//   odd  index (2*b + 1) -> (packed[b] >> 4)   - 8   in [-8, +7]
extern "C" __global__ void dequant_packed_int4_f32(
    const unsigned char* __restrict__ packed,
    const float* __restrict__ scales,
    float* __restrict__ out,
    unsigned int n,
    unsigned int group_size
) {
    unsigned int n_bytes = (n + 1u) >> 1u;
    unsigned int stride = gridDim.x * blockDim.x;
    for (unsigned int byte_idx = blockIdx.x * blockDim.x + threadIdx.x; byte_idx < n_bytes; byte_idx += stride) {
        unsigned int i0 = byte_idx * 2u;
        unsigned char b = packed[byte_idx];
        int q0 = static_cast<int>(b & 0x0Fu) - 8;
        out[i0] = static_cast<float>(q0) * scales[i0 / group_size];
        unsigned int i1 = i0 + 1u;
        if (i1 < n) {
            int q1 = static_cast<int>((b >> 4u) & 0x0Fu) - 8;
            out[i1] = static_cast<float>(q1) * scales[i1 / group_size];
        }
    }
}
