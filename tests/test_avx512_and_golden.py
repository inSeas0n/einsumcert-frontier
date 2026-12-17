"""Tests for zero-FMA AVX-512F DLL, raw uint32 bit parity, and 3-way Lean golden vectors."""

from __future__ import annotations

import os

import numpy as np

from einsumcert.codegen_avx512 import (
    batched_gemm_avx512_f32,
    batched_gemm_ref_f32,
    cpu_supports_avx512f,
    fma_drift_probe_u32,
    gemm_avx512_f32,
    gemm_ref_f32,
    gemv_masked_avx512_f32,
    gemv_ref_f32,
)
from einsumcert.verify import verify_all_golden_vectors


def test_avx512_cpu_flag_and_zero_ulp_gemm_tails() -> None:
    assert isinstance(cpu_supports_avx512f(), bool)
    if os.name == "nt":
        assert cpu_supports_avx512f() is True
    rng = np.random.default_rng(42)
    # Non-multiple shapes including K=120 and N=13
    for m, k, n in ((7, 17, 13), (19, 120, 37), (32, 64, 48)):
        a = rng.uniform(-5.0, 5.0, size=(m, k)).astype(np.float32)
        b = rng.uniform(-5.0, 5.0, size=(k, n)).astype(np.float32)
        ref = gemm_ref_f32(a, b)
        avx = gemm_avx512_f32(a, b)
        assert np.array_equal(ref.view(np.uint32), avx.view(np.uint32))


def test_batched_gemm_and_k120_gemv_bit_exact() -> None:
    rng = np.random.default_rng(7)
    a = rng.uniform(-2.0, 2.0, size=(5, 11, 29)).astype(np.float32)
    b = rng.uniform(-2.0, 2.0, size=(5, 29, 13)).astype(np.float32)
    ref = batched_gemm_ref_f32(a, b)
    avx = batched_gemm_avx512_f32(a, b)
    assert np.array_equal(ref.view(np.uint32), avx.view(np.uint32))

    # Small integer K=120 GEMV is 0-ULP exact across C11 ref and masked AVX-512F
    a_v = rng.integers(-4, 5, size=(5, 120)).astype(np.float32)
    x_v = rng.integers(-4, 5, size=(120,)).astype(np.float32)
    y_ref = gemv_ref_f32(a_v, x_v)
    y_avx = gemv_masked_avx512_f32(a_v, x_v)
    assert np.array_equal(y_ref.view(np.uint32), y_avx.view(np.uint32))


def test_fma_drift_probe_detects_contract_difference() -> None:
    a = float(np.float32(1.0 + 2.0**-23))
    b = float(np.float32(1.0 + 2.0**-23))
    c = float(np.float32(-(1.0 + 2.0**-22)))
    probe = fma_drift_probe_u32(a, b, c)
    assert probe["drift_detected"] is True


def test_three_way_lean_golden_vectors_12_of_12() -> None:
    report = verify_all_golden_vectors()
    assert report["total_contractions"] == 12
    assert report["passed_contractions"] == 12
    assert report["tiled_layout_8x13_parity"] is True
    assert report["xor_swizzle_3bit_parity"] is True
    assert report["avx512_masked_tail_k120_parity"] is True
    assert report["kernelguard_sm89_schedule_parity"] is True
    assert report["reltaylor_bug2_envelope_parity"] is True
    assert report["all_passed"] is True
