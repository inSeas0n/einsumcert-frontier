/*
 * EinsumCert v1.0.0 — Zero-FMA C++20 / AVX-512F Packed Contraction & Layout Micro-Kernels
 * License: MIT (code)
 * Author: Jordan D. Endres (ORCID 0009-0007-1081-324X)
 *
 * Build on Windows (VS 2022 BuildTools):
 *   cmd /c '"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul && cl /nologo /O2 /arch:AVX512 /fp:precise /std:c++20 /LD /W3 csrc\einsumcert_kernels.cpp /Fe:artifacts\build\einsumcert_kernels.dll'
 */

#define EINSUMCERT_BUILDING_DLL 1

#if defined(_MSC_VER)
#  pragma float_control(precise, on, push)
#  pragma fp_contract(off)
#elif defined(__clang__)
#  pragma float_control(precise, on, push)
#  pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#  pragma GCC push_options
#  pragma GCC optimize("fp-contract=off")
#endif

#include "einsumcert_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#if defined(_MSC_VER)
#  include <intrin.h>
#  include <immintrin.h>
#elif defined(__x86_64__) || defined(_M_X64)
#  include <immintrin.h>
#endif

namespace {

inline int64_t ceil_div_i64(int64_t a, int64_t b) {
    return (a + b - 1) / b;
}

inline bool tiled_layout_valid(
    int64_t rows,
    int64_t cols,
    int64_t tile_r,
    int64_t tile_c,
    int64_t stride_row,
    int64_t stride_col,
    int64_t buf_len) {
    if (rows < 0 || cols < 0 || tile_r <= 0 || tile_c <= 0 || buf_len < 0) {
        return false;
    }
    if (stride_col < tile_r * tile_c) {
        return false;
    }
    int64_t tile_cols = (cols == 0) ? 0 : ceil_div_i64(cols, tile_c);
    if (stride_row < tile_cols * stride_col) {
        return false;
    }
    if (rows > 0 && cols > 0) {
        int64_t max_addr =
            ((rows - 1) / tile_r) * stride_row +
            ((cols - 1) / tile_c) * stride_col +
            (tile_r - 1) * tile_c +
            (tile_c - 1);
        if (max_addr >= buf_len) {
            return false;
        }
    }
    return true;
}

#if defined(__AVX512F__) || (defined(_MSC_VER) && defined(__AVX512F__))
#  define EC_HAS_AVX512F_COMPILE 1
#else
#  define EC_HAS_AVX512F_COMPILE 0
#endif

#if EC_HAS_AVX512F_COMPILE

/*
 * Zero-FMA AVX-512F 6x32 micro-kernel (12 ZMM accumulators, zero ZMM spills).
 * Iterates k = 0 .. K_len-1 sequentially with separate _mm512_mul_ps + _mm512_add_ps
 * so every output lane matches C11 scalar reference bit-for-bit (0.0 ULP).
 */
static inline void microkernel_6x32_avx512_f32(
    const float* __restrict A,
    int64_t lda,
    const float* __restrict Bp,
    float* __restrict C,
    int64_t ldc,
    int64_t mr,
    int64_t nr,
    int64_t k_len,
    bool first_k_block) {
    __mmask16 m0 = (nr >= 16) ? static_cast<__mmask16>(0xFFFFu)
                              : static_cast<__mmask16>((1u << nr) - 1u);
    __mmask16 m1 = (nr > 16)
                       ? ((nr >= 32) ? static_cast<__mmask16>(0xFFFFu)
                                     : static_cast<__mmask16>((1u << (nr - 16)) - 1u))
                       : static_cast<__mmask16>(0u);

    __m512 c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
    if (first_k_block) {
        c00 = _mm512_setzero_ps(); c01 = _mm512_setzero_ps();
        c10 = _mm512_setzero_ps(); c11 = _mm512_setzero_ps();
        c20 = _mm512_setzero_ps(); c21 = _mm512_setzero_ps();
        c30 = _mm512_setzero_ps(); c31 = _mm512_setzero_ps();
        c40 = _mm512_setzero_ps(); c41 = _mm512_setzero_ps();
        c50 = _mm512_setzero_ps(); c51 = _mm512_setzero_ps();
    } else {
        c00 = (mr > 0) ? _mm512_maskz_loadu_ps(m0, C + 0 * ldc) : _mm512_setzero_ps();
        c01 = (mr > 0 && m1) ? _mm512_maskz_loadu_ps(m1, C + 0 * ldc + 16) : _mm512_setzero_ps();
        c10 = (mr > 1) ? _mm512_maskz_loadu_ps(m0, C + 1 * ldc) : _mm512_setzero_ps();
        c11 = (mr > 1 && m1) ? _mm512_maskz_loadu_ps(m1, C + 1 * ldc + 16) : _mm512_setzero_ps();
        c20 = (mr > 2) ? _mm512_maskz_loadu_ps(m0, C + 2 * ldc) : _mm512_setzero_ps();
        c21 = (mr > 2 && m1) ? _mm512_maskz_loadu_ps(m1, C + 2 * ldc + 16) : _mm512_setzero_ps();
        c30 = (mr > 3) ? _mm512_maskz_loadu_ps(m0, C + 3 * ldc) : _mm512_setzero_ps();
        c31 = (mr > 3 && m1) ? _mm512_maskz_loadu_ps(m1, C + 3 * ldc + 16) : _mm512_setzero_ps();
        c40 = (mr > 4) ? _mm512_maskz_loadu_ps(m0, C + 4 * ldc) : _mm512_setzero_ps();
        c41 = (mr > 4 && m1) ? _mm512_maskz_loadu_ps(m1, C + 4 * ldc + 16) : _mm512_setzero_ps();
        c50 = (mr > 5) ? _mm512_maskz_loadu_ps(m0, C + 5 * ldc) : _mm512_setzero_ps();
        c51 = (mr > 5 && m1) ? _mm512_maskz_loadu_ps(m1, C + 5 * ldc + 16) : _mm512_setzero_ps();
    }

    if (mr == 6 && nr == 32) {
        const float* a0 = A + 0 * lda;
        const float* a1 = A + 1 * lda;
        const float* a2 = A + 2 * lda;
        const float* a3 = A + 3 * lda;
        const float* a4 = A + 4 * lda;
        const float* a5 = A + 5 * lda;
        const float* bp = Bp;
        for (int64_t k = 0; k < k_len; ++k) {
            __m512 b0 = _mm512_loadu_ps(bp);
            __m512 b1 = _mm512_loadu_ps(bp + 16);
            bp += 32;

            __m512 va0 = _mm512_set1_ps(a0[k]);
            c00 = _mm512_add_ps(c00, _mm512_mul_ps(va0, b0));
            c01 = _mm512_add_ps(c01, _mm512_mul_ps(va0, b1));

            __m512 va1 = _mm512_set1_ps(a1[k]);
            c10 = _mm512_add_ps(c10, _mm512_mul_ps(va1, b0));
            c11 = _mm512_add_ps(c11, _mm512_mul_ps(va1, b1));

            __m512 va2 = _mm512_set1_ps(a2[k]);
            c20 = _mm512_add_ps(c20, _mm512_mul_ps(va2, b0));
            c21 = _mm512_add_ps(c21, _mm512_mul_ps(va2, b1));

            __m512 va3 = _mm512_set1_ps(a3[k]);
            c30 = _mm512_add_ps(c30, _mm512_mul_ps(va3, b0));
            c31 = _mm512_add_ps(c31, _mm512_mul_ps(va3, b1));

            __m512 va4 = _mm512_set1_ps(a4[k]);
            c40 = _mm512_add_ps(c40, _mm512_mul_ps(va4, b0));
            c41 = _mm512_add_ps(c41, _mm512_mul_ps(va4, b1));

            __m512 va5 = _mm512_set1_ps(a5[k]);
            c50 = _mm512_add_ps(c50, _mm512_mul_ps(va5, b0));
            c51 = _mm512_add_ps(c51, _mm512_mul_ps(va5, b1));
        }
        _mm512_storeu_ps(C + 0 * ldc, c00); _mm512_storeu_ps(C + 0 * ldc + 16, c01);
        _mm512_storeu_ps(C + 1 * ldc, c10); _mm512_storeu_ps(C + 1 * ldc + 16, c11);
        _mm512_storeu_ps(C + 2 * ldc, c20); _mm512_storeu_ps(C + 2 * ldc + 16, c21);
        _mm512_storeu_ps(C + 3 * ldc, c30); _mm512_storeu_ps(C + 3 * ldc + 16, c31);
        _mm512_storeu_ps(C + 4 * ldc, c40); _mm512_storeu_ps(C + 4 * ldc + 16, c41);
        _mm512_storeu_ps(C + 5 * ldc, c50); _mm512_storeu_ps(C + 5 * ldc + 16, c51);
        return;
    }

    if (mr == 6 && nr <= 16) {
        const float* a0 = A + 0 * lda;
        const float* a1 = A + 1 * lda;
        const float* a2 = A + 2 * lda;
        const float* a3 = A + 3 * lda;
        const float* a4 = A + 4 * lda;
        const float* a5 = A + 5 * lda;
        const float* bp = Bp;
        for (int64_t k = 0; k < k_len; ++k) {
            __m512 b0 = _mm512_loadu_ps(bp);
            bp += 32;
            c00 = _mm512_add_ps(c00, _mm512_mul_ps(_mm512_set1_ps(a0[k]), b0));
            c10 = _mm512_add_ps(c10, _mm512_mul_ps(_mm512_set1_ps(a1[k]), b0));
            c20 = _mm512_add_ps(c20, _mm512_mul_ps(_mm512_set1_ps(a2[k]), b0));
            c30 = _mm512_add_ps(c30, _mm512_mul_ps(_mm512_set1_ps(a3[k]), b0));
            c40 = _mm512_add_ps(c40, _mm512_mul_ps(_mm512_set1_ps(a4[k]), b0));
            c50 = _mm512_add_ps(c50, _mm512_mul_ps(_mm512_set1_ps(a5[k]), b0));
        }
        _mm512_mask_storeu_ps(C + 0 * ldc, m0, c00);
        _mm512_mask_storeu_ps(C + 1 * ldc, m0, c10);
        _mm512_mask_storeu_ps(C + 2 * ldc, m0, c20);
        _mm512_mask_storeu_ps(C + 3 * ldc, m0, c30);
        _mm512_mask_storeu_ps(C + 4 * ldc, m0, c40);
        _mm512_mask_storeu_ps(C + 5 * ldc, m0, c50);
        return;
    }

    const float* bp = Bp;
    for (int64_t k = 0; k < k_len; ++k) {
        __m512 b0 = _mm512_maskz_loadu_ps(m0, bp);
        __m512 b1 = m1 ? _mm512_maskz_loadu_ps(m1, bp + 16) : _mm512_setzero_ps();
        bp += 32;

        if (mr > 0) {
            __m512 va = _mm512_set1_ps(A[0 * lda + k]);
            c00 = _mm512_add_ps(c00, _mm512_mul_ps(va, b0));
            if (m1) c01 = _mm512_add_ps(c01, _mm512_mul_ps(va, b1));
        }
        if (mr > 1) {
            __m512 va = _mm512_set1_ps(A[1 * lda + k]);
            c10 = _mm512_add_ps(c10, _mm512_mul_ps(va, b0));
            if (m1) c11 = _mm512_add_ps(c11, _mm512_mul_ps(va, b1));
        }
        if (mr > 2) {
            __m512 va = _mm512_set1_ps(A[2 * lda + k]);
            c20 = _mm512_add_ps(c20, _mm512_mul_ps(va, b0));
            if (m1) c21 = _mm512_add_ps(c21, _mm512_mul_ps(va, b1));
        }
        if (mr > 3) {
            __m512 va = _mm512_set1_ps(A[3 * lda + k]);
            c30 = _mm512_add_ps(c30, _mm512_mul_ps(va, b0));
            if (m1) c31 = _mm512_add_ps(c31, _mm512_mul_ps(va, b1));
        }
        if (mr > 4) {
            __m512 va = _mm512_set1_ps(A[4 * lda + k]);
            c40 = _mm512_add_ps(c40, _mm512_mul_ps(va, b0));
            if (m1) c41 = _mm512_add_ps(c41, _mm512_mul_ps(va, b1));
        }
        if (mr > 5) {
            __m512 va = _mm512_set1_ps(A[5 * lda + k]);
            c50 = _mm512_add_ps(c50, _mm512_mul_ps(va, b0));
            if (m1) c51 = _mm512_add_ps(c51, _mm512_mul_ps(va, b1));
        }
    }

    if (mr > 0) {
        _mm512_mask_storeu_ps(C + 0 * ldc, m0, c00);
        if (m1) _mm512_mask_storeu_ps(C + 0 * ldc + 16, m1, c01);
    }
    if (mr > 1) {
        _mm512_mask_storeu_ps(C + 1 * ldc, m0, c10);
        if (m1) _mm512_mask_storeu_ps(C + 1 * ldc + 16, m1, c11);
    }
    if (mr > 2) {
        _mm512_mask_storeu_ps(C + 2 * ldc, m0, c20);
        if (m1) _mm512_mask_storeu_ps(C + 2 * ldc + 16, m1, c21);
    }
    if (mr > 3) {
        _mm512_mask_storeu_ps(C + 3 * ldc, m0, c30);
        if (m1) _mm512_mask_storeu_ps(C + 3 * ldc + 16, m1, c31);
    }
    if (mr > 4) {
        _mm512_mask_storeu_ps(C + 4 * ldc, m0, c40);
        if (m1) _mm512_mask_storeu_ps(C + 4 * ldc + 16, m1, c41);
    }
    if (mr > 5) {
        _mm512_mask_storeu_ps(C + 5 * ldc, m0, c50);
        if (m1) _mm512_mask_storeu_ps(C + 5 * ldc + 16, m1, c51);
    }
}

#endif /* EC_HAS_AVX512F_COMPILE */

}  // namespace

extern "C" {

EC_API int32_t ec_cpu_supports_avx512f(void) {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int cpu_info[4] = {0, 0, 0, 0};
    __cpuid(cpu_info, 0);
    if (cpu_info[0] < 7) {
        return 0;
    }
    __cpuid(cpu_info, 1);
    bool osxsave = (cpu_info[2] & (1 << 27)) != 0;
    if (!osxsave) {
        return 0;
    }
    unsigned long long xcr0 = _xgetbv(0);
    // Check XMM (bit 1), YMM (bit 2), OPMASK (bit 5), ZMM_Hi256 (bit 6), Hi16_ZMM (bit 7) -> 0xE6
    if ((xcr0 & 0xE6ULL) != 0xE6ULL) {
        return 0;
    }
    __cpuidex(cpu_info, 7, 0);
    return (cpu_info[1] & (1 << 16)) != 0 ? 1 : 0;
#elif defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    return __builtin_cpu_supports("avx512f") ? 1 : 0;
#else
    return 0;
#endif
}

EC_API int32_t ec_gemm_ref_i64(
    const int64_t* A,
    const int64_t* B,
    int64_t* C,
    int64_t M,
    int64_t N,
    int64_t K) {
    if (M < 0 || N < 0 || K < 0) return -1;
    if ((M > 0 && K > 0 && !A) || (K > 0 && N > 0 && !B) || (M > 0 && N > 0 && !C)) return -1;
    for (int64_t i = 0; i < M; ++i) {
        for (int64_t j = 0; j < N; ++j) {
            int64_t acc = 0;
            for (int64_t k = 0; k < K; ++k) {
                acc += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = acc;
        }
    }
    return 0;
}

EC_API int32_t ec_gemm_ref_f32(
    const float* A,
    const float* B,
    float* C,
    int64_t M,
    int64_t N,
    int64_t K) {
    if (M < 0 || N < 0 || K < 0) return -1;
    if ((M > 0 && K > 0 && !A) || (K > 0 && N > 0 && !B) || (M > 0 && N > 0 && !C)) return -1;
    for (int64_t i = 0; i < M; ++i) {
        for (int64_t j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (int64_t k = 0; k < K; ++k) {
                float prod = A[i * K + k] * B[k * N + j];
                acc = acc + prod;
            }
            C[i * N + j] = acc;
        }
    }
    return 0;
}

EC_API int32_t ec_gemm_avx512_f32(
    const float* A,
    const float* B,
    float* C,
    int64_t M,
    int64_t N,
    int64_t K) {
    if (M < 0 || N < 0 || K < 0) return -1;
    if ((M > 0 && K > 0 && !A) || (K > 0 && N > 0 && !B) || (M > 0 && N > 0 && !C)) return -1;
    if (M == 0 || N == 0) return 0;
    if (K == 0) {
        std::memset(C, 0, static_cast<size_t>(M * N) * sizeof(float));
        return 0;
    }

#if EC_HAS_AVX512F_COMPILE
    if (!ec_cpu_supports_avx512f()) {
        return ec_gemm_ref_f32(A, B, C, M, N, K);
    }

    constexpr int64_t KC = 256;
    constexpr int64_t NR = 32;
    constexpr int64_t MR = 6;

    // Thread-local 64-byte-friendly reusable scratch for packed B panels (KC * NR floats = 32 KiB)
    thread_local std::vector<float> b_pack;
    if (b_pack.size() < static_cast<size_t>(KC * NR)) {
        b_pack.resize(static_cast<size_t>(KC * NR), 0.0f);
    }

    for (int64_t kb = 0; kb < K; kb += KC) {
        int64_t k_len = std::min(KC, K - kb);
        bool first_k = (kb == 0);
        for (int64_t jb = 0; jb < N; jb += NR) {
            int64_t nr = std::min(NR, N - jb);
            // Pack B[kb : kb+k_len, jb : jb+nr] into contiguous 32-wide panel with masked tail zeros
            __mmask16 m0 = (nr >= 16) ? static_cast<__mmask16>(0xFFFFu)
                                      : static_cast<__mmask16>((1u << nr) - 1u);
            __mmask16 m1 = (nr > 16)
                               ? ((nr >= 32) ? static_cast<__mmask16>(0xFFFFu)
                                             : static_cast<__mmask16>((1u << (nr - 16)) - 1u))
                               : static_cast<__mmask16>(0u);
            float* dst = b_pack.data();
            for (int64_t k = 0; k < k_len; ++k) {
                const float* src = B + (kb + k) * N + jb;
                __m512 v0 = _mm512_maskz_loadu_ps(m0, src);
                __m512 v1 = m1 ? _mm512_maskz_loadu_ps(m1, src + 16) : _mm512_setzero_ps();
                _mm512_storeu_ps(dst, v0);
                _mm512_storeu_ps(dst + 16, v1);
                dst += 32;
            }
            for (int64_t ib = 0; ib < M; ib += MR) {
                int64_t mr = std::min(MR, M - ib);
                microkernel_6x32_avx512_f32(
                    A + ib * K + kb,
                    K,
                    b_pack.data(),
                    C + ib * N + jb,
                    N,
                    mr,
                    nr,
                    k_len,
                    first_k);
            }
        }
    }
    return 0;
#else
    return ec_gemm_ref_f32(A, B, C, M, N, K);
#endif
}

EC_API int32_t ec_batched_gemm_ref_f32(
    const float* A,
    const float* B,
    float* C,
    int64_t batch,
    int64_t M,
    int64_t N,
    int64_t K) {
    if (batch < 0) return -1;
    int64_t stride_a = M * K;
    int64_t stride_b = K * N;
    int64_t stride_c = M * N;
    for (int64_t b = 0; b < batch; ++b) {
        int32_t rc = ec_gemm_ref_f32(
            A + b * stride_a, B + b * stride_b, C + b * stride_c, M, N, K);
        if (rc != 0) return rc;
    }
    return 0;
}

EC_API int32_t ec_batched_gemm_avx512_f32(
    const float* A,
    const float* B,
    float* C,
    int64_t batch,
    int64_t M,
    int64_t N,
    int64_t K) {
    if (batch < 0) return -1;
    int64_t stride_a = M * K;
    int64_t stride_b = K * N;
    int64_t stride_c = M * N;
    for (int64_t b = 0; b < batch; ++b) {
        int32_t rc = ec_gemm_avx512_f32(
            A + b * stride_a, B + b * stride_b, C + b * stride_c, M, N, K);
        if (rc != 0) return rc;
    }
    return 0;
}

EC_API int32_t ec_gemv_ref_f32(
    const float* A,
    const float* x,
    float* y,
    int64_t M,
    int64_t K) {
    if (M < 0 || K < 0) return -1;
    if ((M > 0 && K > 0 && (!A || !x)) || (M > 0 && !y)) return -1;
    for (int64_t i = 0; i < M; ++i) {
        float acc = 0.0f;
        const float* row = A + i * K;
        for (int64_t k = 0; k < K; ++k) {
            float prod = row[k] * x[k];
            acc = acc + prod;
        }
        y[i] = acc;
    }
    return 0;
}

EC_API int32_t ec_gemv_masked_avx512_f32(
    const float* A,
    const float* x,
    float* y,
    int64_t M,
    int64_t K) {
    if (M < 0 || K < 0) return -1;
    if ((M > 0 && K > 0 && (!A || !x)) || (M > 0 && !y)) return -1;

#if EC_HAS_AVX512F_COMPILE
    if (!ec_cpu_supports_avx512f()) {
        return ec_gemv_ref_f32(A, x, y, M, K);
    }

    int64_t full = (K / 16) * 16;
    int64_t rem = K - full;
    __mmask16 tail_mask = (rem > 0) ? static_cast<__mmask16>((1u << rem) - 1u)
                                    : static_cast<__mmask16>(0u);

    for (int64_t i = 0; i < M; ++i) {
        const float* row = A + i * K;
        __m512 vacc = _mm512_setzero_ps();
        for (int64_t k = 0; k < full; k += 16) {
            __m512 va = _mm512_loadu_ps(row + k);
            __m512 vx = _mm512_loadu_ps(x + k);
            __m512 vp = _mm512_mul_ps(va, vx);
            vacc = _mm512_add_ps(vacc, vp);
        }
        if (rem > 0) {
            // EC4: zero-fill masked tail lanes so garbage beyond K can never bleed in
            __m512 va = _mm512_maskz_loadu_ps(tail_mask, row + full);
            __m512 vx = _mm512_maskz_loadu_ps(tail_mask, x + full);
            __m512 vp = _mm512_mul_ps(va, vx);
            vacc = _mm512_add_ps(vacc, vp);
        }
        alignas(64) float lanes[16];
        _mm512_store_ps(lanes, vacc);
        float sum = 0.0f;
        for (int lane = 0; lane < 16; ++lane) {
            sum = sum + lanes[lane];
        }
        y[i] = sum;
    }
    return 0;
#else
    return ec_gemv_ref_f32(A, x, y, M, K);
#endif
}

EC_API int32_t ec_tiled_layout_pack_f32(
    const float* src,
    float* dst,
    int64_t rows,
    int64_t cols,
    int64_t tile_r,
    int64_t tile_c,
    int64_t stride_row,
    int64_t stride_col,
    int64_t buf_len) {
    if (!tiled_layout_valid(rows, cols, tile_r, tile_c, stride_row, stride_col, buf_len)) {
        return -1;
    }
    if (rows > 0 && cols > 0 && (!src || !dst)) {
        return -1;
    }
    if (buf_len > 0 && dst) {
        std::memset(dst, 0, static_cast<size_t>(buf_len) * sizeof(float));
    }
    for (int64_t i = 0; i < rows; ++i) {
        for (int64_t j = 0; j < cols; ++j) {
            int64_t addr =
                (i / tile_r) * stride_row +
                (j / tile_c) * stride_col +
                (i % tile_r) * tile_c +
                (j % tile_c);
            dst[addr] = src[i * cols + j];
        }
    }
    return 0;
}

EC_API int32_t ec_tiled_layout_unpack_f32(
    const float* src,
    float* dst,
    int64_t rows,
    int64_t cols,
    int64_t tile_r,
    int64_t tile_c,
    int64_t stride_row,
    int64_t stride_col,
    int64_t buf_len) {
    if (!tiled_layout_valid(rows, cols, tile_r, tile_c, stride_row, stride_col, buf_len)) {
        return -1;
    }
    if (rows > 0 && cols > 0 && (!src || !dst)) {
        return -1;
    }
    for (int64_t i = 0; i < rows; ++i) {
        for (int64_t j = 0; j < cols; ++j) {
            int64_t addr =
                (i / tile_r) * stride_row +
                (j / tile_c) * stride_col +
                (i % tile_r) * tile_c +
                (j % tile_c);
            dst[i * cols + j] = src[addr];
        }
    }
    return 0;
}

EC_API int32_t ec_xor_swizzle_u32(
    uint32_t bits,
    uint32_t r,
    uint32_t c,
    uint32_t* out_r,
    uint32_t* out_c) {
    if (bits == 0 || bits > 16 || !out_r || !out_c) {
        return -1;
    }
    uint32_t limit = 1u << bits;
    if (r >= limit || c >= limit) {
        return -1;
    }
    *out_r = r;
    *out_c = c ^ r;
    return 0;
}

EC_API void ec_fma_drift_probe_u32(
    float a,
    float b,
    float c,
    uint32_t* out_zero_fma_bits,
    uint32_t* out_fma_bits) {
    float prod = a * b;
    float zero_fma = prod + c;
    float fma_val = std::fmaf(a, b, c);
    uint32_t u0 = 0, u1 = 0;
    std::memcpy(&u0, &zero_fma, sizeof(uint32_t));
    std::memcpy(&u1, &fma_val, sizeof(uint32_t));
    if (out_zero_fma_bits) *out_zero_fma_bits = u0;
    if (out_fma_bits) *out_fma_bits = u1;
}

}  // extern "C"

#if defined(_MSC_VER)
#  pragma float_control(pop)
#elif defined(__clang__)
#  pragma float_control(pop)
#elif defined(__GNUC__)
#  pragma GCC pop_options
#endif
