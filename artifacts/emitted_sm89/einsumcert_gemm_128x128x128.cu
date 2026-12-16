/*
 * EinsumCert v1.0.0 — Static Zero-Header NVRTC 13.0 sm_89 Tiled Contraction Kernel
 * Kernel: einsumcert_gemm_128x128x128 | Shape: M=128, N=128, K=128 | Tile: 16x16 (XOR swizzle 4-bit)
 * Static KernelGuard WF1-WF5 DRF certified (ZERO Phase-1 GPU launches, 0 B VRAM).
 */

extern "C" __global__ void einsumcert_gemm_128x128x128(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M,
    int N,
    int K) {
    __shared__ float sA[16][16];
    __shared__ float sB[16][16];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * 16 + ty;
    const int col = blockIdx.x * 16 + tx;
    const int swz_col = tx ^ ty; /* EC3b: 4-bit XOR bank-conflict-free swizzle */

    float acc = 0.0f;
    const int num_tiles = (K + 16 - 1) / 16;

    for (int t = 0; t < num_tiles; ++t) {
        const int a_col = t * 16 + tx;
        const int b_row = t * 16 + ty;

        /* Predicated loads: zero thread-divergent early return before barriers (WF3) */
        sA[ty][swz_col] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
        sB[ty][swz_col] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;

        __syncthreads(); /* KERNELGUARD_BARRIER_RAW */

        for (int k = 0; k < 16; ++k) {
            float av = sA[ty][k ^ ty];
            float bv = sB[k][tx ^ k];
            /* Explicit zero-FMA IEEE-754 binary32 RNE multiply + add */
            float prod = __fmul_rn(av, bv);
            acc = __fadd_rn(acc, prod);
        }

        __syncthreads(); /* KERNELGUARD_BARRIER_WAR */
    }

    if (row < M && col < N) {
        C[row * N + col] = acc;
    }
}
