/*
 * EinsumCert v1.0.0 — Frozen C-ABI Header for Zero-FMA AVX-512F & C11 Reference Kernels
 * License: MIT (code)
 * Author: Jordan D. Endres (ORCID 0009-0007-1081-324X)
 *
 * Enforces compiler-scoped zero-FMA /fp:precise semantics for 0.0-ULP raw
 * IEEE-754 uint32 bit parity between C11 scalar reference and AVX-512F kernels.
 */

#ifndef EINSUMCERT_KERNELS_H
#define EINSUMCERT_KERNELS_H

#include <stdint.h>

#ifdef _WIN32
#  ifdef EINSUMCERT_BUILDING_DLL
#    define EC_API __declspec(dllexport)
#  else
#    define EC_API __declspec(dllimport)
#  endif
#else
#  define EC_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Runtime CPUID + XGETBV check for AVX-512F OSXSAVE support (returns 1 if supported, 0 otherwise). */
EC_API int32_t ec_cpu_supports_avx512f(void);

/* Exact C11 scalar reference GEMM over int64 (C[M, N] = A[M, K] * B[K, N]). */
EC_API int32_t ec_gemm_ref_i64(
    const int64_t* A,
    const int64_t* B,
    int64_t* C,
    int64_t M,
    int64_t N,
    int64_t K);

/* Zero-FMA C11 scalar reference GEMM over FP32 (exact sequential k=0..K-1 order). */
EC_API int32_t ec_gemm_ref_f32(
    const float* A,
    const float* B,
    float* C,
    int64_t M,
    int64_t N,
    int64_t K);

/* Zero-FMA register-blocked AVX-512F GEMM over FP32 with masked non-multiple tails (0.0-ULP parity). */
EC_API int32_t ec_gemm_avx512_f32(
    const float* A,
    const float* B,
    float* C,
    int64_t M,
    int64_t N,
    int64_t K);

/* Zero-FMA C11 scalar reference Batched GEMM over FP32 (C[b, M, N] = A[b, M, K] * B[b, K, N]). */
EC_API int32_t ec_batched_gemm_ref_f32(
    const float* A,
    const float* B,
    float* C,
    int64_t batch,
    int64_t M,
    int64_t N,
    int64_t K);

/* Zero-FMA AVX-512F Batched GEMM over FP32 with masked non-multiple tails (0.0-ULP parity). */
EC_API int32_t ec_batched_gemm_avx512_f32(
    const float* A,
    const float* B,
    float* C,
    int64_t batch,
    int64_t M,
    int64_t N,
    int64_t K);

/* Zero-FMA C11 scalar reference GEMV over FP32 (y[M] = A[M, K] * x[K]). */
EC_API int32_t ec_gemv_ref_f32(
    const float* A,
    const float* x,
    float* y,
    int64_t M,
    int64_t K);

/* Zero-FMA AVX-512F masked-tail GEMV over FP32 using _mm512_maskz_loadu_ps on non-multiple K. */
EC_API int32_t ec_gemv_masked_avx512_f32(
    const float* A,
    const float* x,
    float* y,
    int64_t M,
    int64_t K);

/* Certified hierarchical tiled layout pack/unpack matching Lean `TiledLayout.addr` & `Valid`. */
EC_API int32_t ec_tiled_layout_pack_f32(
    const float* src,
    float* dst,
    int64_t rows,
    int64_t cols,
    int64_t tile_r,
    int64_t tile_c,
    int64_t stride_row,
    int64_t stride_col,
    int64_t buf_len);

EC_API int32_t ec_tiled_layout_unpack_f32(
    const float* src,
    float* dst,
    int64_t rows,
    int64_t cols,
    int64_t tile_r,
    int64_t tile_c,
    int64_t stride_row,
    int64_t stride_col,
    int64_t buf_len);

/* Power-of-2 XOR bank-swizzle matching Lean `xorSwizzle`. Returns 0 on valid args, -1 otherwise. */
EC_API int32_t ec_xor_swizzle_u32(
    uint32_t bits,
    uint32_t r,
    uint32_t c,
    uint32_t* out_r,
    uint32_t* out_c);

/* Zero-FMA vs FMA raw IEEE-754 uint32 bit-parity probe (ATK-08 verification). */
EC_API void ec_fma_drift_probe_u32(
    float a,
    float b,
    float c,
    uint32_t* out_zero_fma_bits,
    uint32_t* out_fma_bits);

#ifdef __cplusplus
}
#endif

#endif /* EINSUMCERT_KERNELS_H */
