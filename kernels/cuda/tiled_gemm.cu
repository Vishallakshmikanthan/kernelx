// KERNELX Phase P09 reviewed shared-memory tiled SGEMM kernel (row-major C = A * B).
// Tile size 16x16 with explicit bounds checks for odd M, N, K dimensions.

static constexpr unsigned int TILE = 16u;

extern "C" __global__ void tiled_sgemm_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    unsigned int m,
    unsigned int n,
    unsigned int k
) {
    __shared__ float tile_a[TILE][TILE];
    __shared__ float tile_b[TILE][TILE];

    unsigned int row = blockIdx.y * TILE + threadIdx.y;
    unsigned int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.0f;

    unsigned int num_tiles = (k + TILE - 1u) / TILE;
    for (unsigned int t = 0u; t < num_tiles; ++t) {
        unsigned int a_col = t * TILE + threadIdx.x;
        unsigned int b_row = t * TILE + threadIdx.y;

        tile_a[threadIdx.y][threadIdx.x] =
            (row < m && a_col < k) ? a[static_cast<unsigned long long>(row) * k + a_col] : 0.0f;
        tile_b[threadIdx.y][threadIdx.x] =
            (b_row < k && col < n) ? b[static_cast<unsigned long long>(b_row) * n + col] : 0.0f;

        __syncthreads();

        #pragma unroll
        for (unsigned int p = 0u; p < TILE; ++p) {
            acc = fmaf(tile_a[threadIdx.y][p], tile_b[p][threadIdx.x], acc);
        }

        __syncthreads();
    }

    if (row < m && col < n) {
        c[static_cast<unsigned long long>(row) * n + col] = acc;
    }
}
