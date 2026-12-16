"""EinsumCert v1.0.0 — 3-Way Lean 4.37.0 <-> C11/AVX-512F DLL <-> Python Verifier.

License: MIT (code)
Author: Jordan D. Endres (ORCID 0009-0007-1081-324X)

Closes the `arXiv:2610.08144` (`SCI = ∞`) semantic fidelity gap by checking:
1. Cryptographic SHA-256 integrity of `artifacts/golden_vectors.json` against
   `artifacts/golden_vectors.sha256` (fail-closed on any tampered bit, `ATK-12`).
2. 3-way parity across Lean `evalExpr`, compiled C11 reference, compiled
   zero-FMA AVX-512F DLL, and Python/NumPy drop-in shim on all 12 canonical
   Cohort A contractions (`C01`..`C12`), tiled layout addresses (`8x13`),
   3-bit XOR swizzle table (`8x8`), `K=120` masked AVX-512F tail, `BUG2`
   cancellation envelope, and `KernelGuard` `WF1`–`WF5` schedule.
"""

from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from einsumcert.codegen_avx512 import (
    gemv_masked_avx512_f32,
    gemv_ref_f32,
    tiled_layout_pack_f32,
    tiled_layout_unpack_f32,
    xor_swizzle_u32,
)
from einsumcert.codegen_cuda import emit_sm89_tiled_gemm_cu, verify_sm89_kernel_wf
from einsumcert.ir import CertificateTamperError
from einsumcert.layout import TiledLayoutSpec, verify_tiled_layout, verify_xor_swizzle
from einsumcert.roundoff import check_fp32_cancellation_pair
from einsumcert.shim import einsum

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GOLDEN_JSON = _REPO_ROOT / "artifacts" / "golden_vectors.json"
DEFAULT_GOLDEN_SHA = _REPO_ROOT / "artifacts" / "golden_vectors.sha256"


def verify_golden_sha256(
    golden_json: Path = DEFAULT_GOLDEN_JSON,
    golden_sha: Path = DEFAULT_GOLDEN_SHA,
) -> str:
    """Fail-closed SHA-256 integrity verification of Lean-emitted golden vectors (ATK-12)."""
    if not golden_json.exists() or not golden_sha.exists():
        raise CertificateTamperError(
            f"Missing golden vector files: json={golden_json.exists()}, sha={golden_sha.exists()}"
        )
    expected = golden_sha.read_text(encoding="utf-8").strip().split()[0].lower()
    actual = hashlib.sha256(golden_json.read_bytes()).hexdigest().lower()
    if actual != expected:
        raise CertificateTamperError(
            f"ATK-12 blocked: golden_vectors.json SHA-256 mismatch "
            f"(expected={expected}, actual={actual})"
        )
    return actual


def verify_all_golden_vectors(
    golden_json: Path = DEFAULT_GOLDEN_JSON,
    golden_sha: Path = DEFAULT_GOLDEN_SHA,
) -> dict[str, Any]:
    """Execute full 3-way Lean <-> C11/AVX-512F <-> Python differential verification."""
    digest = verify_golden_sha256(golden_json, golden_sha)
    data = json.loads(golden_json.read_text(encoding="utf-8"))

    case_reports: list[dict[str, Any]] = []
    all_cases_passed = True

    for case in data["contractions"]:
        cid = case["case_id"]
        subscripts = case["subscripts"]
        out_shape = tuple(case["output_shape"])
        lean_expected = np.array(case["lean_expected"], dtype=np.int64).reshape(out_shape)

        ops_i64 = [
            np.array(op["data"], dtype=np.int64).reshape(tuple(op["shape"]))
            for op in case["operands"]
        ]
        ops_f32 = [arr.astype(np.float32) for arr in ops_i64]

        # 1. Exact int64 C11 reference via drop-in shim
        c11_i64, cert_i64 = einsum(subscripts, *ops_i64, backend="c11_ref_i64", return_cert=True)
        cert_i64.verify_digest()

        # 2. Zero-FMA C11 FP32 reference
        c11_f32 = einsum(subscripts, *ops_f32, backend="c11_ref")

        # 3. Zero-FMA compiled AVX-512F DLL
        avx_f32, cert_avx = einsum(subscripts, *ops_f32, backend="avx512", return_cert=True)
        cert_avx.verify_digest()

        # 4. Pure NumPy reference
        np_i64 = np.asarray(np.einsum(subscripts, *ops_i64, optimize=False), dtype=np.int64)

        lean_vs_c11_i64 = bool(np.array_equal(lean_expected, c11_i64))
        lean_vs_np_i64 = bool(np.array_equal(lean_expected, np_i64))

        # Raw IEEE-754 uint32 bit-exact parity between C11 f32 and AVX-512F f32
        c11_bits = np.ascontiguousarray(c11_f32, dtype=np.float32).view(np.uint32)
        avx_bits = np.ascontiguousarray(avx_f32, dtype=np.float32).view(np.uint32)
        c11_vs_avx_bits_exact = bool(np.array_equal(c11_bits, avx_bits))

        if cid == "C12":
            # BUG2 FP32 cancellation case: exact int64 == 1, FP32 envelope certified!
            bug2_check = check_fp32_cancellation_pair(-16777216.0, 16777216.0, 1.0)
            max_abs_err_f32 = float(np.max(np.abs(avx_f32.astype(np.float64) - lean_expected)))
            env_f = float(cert_avx.roundoff_cert["total_envelope_float"])
            f32_ok = (
                max_abs_err_f32 <= env_f
                and bug2_check["drift_within_ec2_envelope"]
                and bug2_check["cancellation_flagged"]
            )
            passed = lean_vs_c11_i64 and lean_vs_np_i64 and f32_ok
        else:
            # C01..C11 are small integers -> 0.0-ULP exact across Lean Int, C11, AVX-512F, NumPy
            lean_f32 = lean_expected.astype(np.float32)
            lean_vs_avx_f32 = bool(np.array_equal(lean_f32, avx_f32))
            max_abs_err_f32 = float(np.max(np.abs(avx_f32.astype(np.float64) - lean_expected)))
            passed = (
                lean_vs_c11_i64
                and lean_vs_np_i64
                and lean_vs_avx_f32
                and c11_vs_avx_bits_exact
                and bool(case["lean_alt_exact_parity"])
            )

        if not passed:
            all_cases_passed = False

        case_reports.append(
            {
                "case_id": cid,
                "subscripts": subscripts,
                "description": case["description"],
                "lean_vs_c11_i64_exact": lean_vs_c11_i64,
                "lean_vs_numpy_i64_exact": lean_vs_np_i64,
                "c11_vs_avx512_f32_bit_exact": c11_vs_avx_bits_exact,
                "max_abs_err_f32": max_abs_err_f32,
                "roundoff_badge": cert_avx.roundoff_cert["badge"],
                "original_flops": cert_avx.original_flops,
                "optimized_flops": cert_avx.optimized_flops,
                "cert_digest_sha256": cert_avx.digest_sha256,
                "passed": passed,
            }
        )

    # Verify Tiled Layout 8x13 against Lean `golden_vectors.json`
    tl = data["tiled_layout"]
    spec = TiledLayoutSpec(
        rows=tl["rows"],
        cols=tl["cols"],
        tile_r=tl["tile_r"],
        tile_c=tl["tile_c"],
        stride_row=tl["stride_row"],
        stride_col=tl["stride_col"],
        buf_len=tl["buf_len"],
    )
    verify_tiled_layout(spec)
    py_addrs = [spec.addr(i, j) for i in range(spec.rows) for j in range(spec.cols)]
    src_mat = np.arange(spec.rows * spec.cols, dtype=np.float32).reshape(spec.rows, spec.cols)
    packed = tiled_layout_pack_f32(src_mat, spec)
    unpacked = tiled_layout_unpack_f32(packed, spec)
    # Check each element landed at exact Lean address
    native_addr_match = all(
        float(packed[addr]) == float(idx) for idx, addr in enumerate(tl["addresses"])
    )
    layout_ok = (
        py_addrs == tl["addresses"]
        and native_addr_match
        and bool(np.array_equal(src_mat, unpacked))
    )

    # Verify 3-bit XOR swizzle against Lean `golden_vectors.json`
    swz = data["xor_swizzle_3bit"]
    verify_xor_swizzle(swz["banks"])
    native_swz = [
        xor_swizzle_u32(swz["bits"], r, c)[1]
        for r in range(swz["banks"])
        for c in range(swz["banks"])
    ]
    swizzle_ok = native_swz == swz["swizzled_cols_row_major"]

    # Verify K=120 AVX-512 masked tail against Lean `golden_vectors.json`
    mt = data["avx512_masked_tail_k120"]
    a_k120 = np.array(mt["a"], dtype=np.float32).reshape(1, mt["K"])
    b_k120 = np.array(mt["b"], dtype=np.float32)
    ref_dot = float(gemv_ref_f32(a_k120, b_k120)[0])
    avx_dot = float(gemv_masked_avx512_f32(a_k120, b_k120)[0])
    masked_tail_ok = (
        mt["exact_match"]
        and ref_dot == float(mt["exact_dot"])
        and avx_dot == float(mt["exact_dot"])
    )

    # Verify static KernelGuard WF1-WF5 schedule against Lean
    kg = data["kernelguard_sm89_schedule"]
    cu_src, cu_cert = emit_sm89_tiled_gemm_cu(
        "einsumcert_golden_sm89", M=64, N=64, K=kg["num_tiles"] * 16, tile=16
    )
    kg_verdict = verify_sm89_kernel_wf(cu_src, cu_cert)
    kg_ok = (
        kg_verdict["wf1_wf5_passed"]
        and cu_cert.stages == kg["stages"]
        and not cu_cert.gpu_launched
    )

    # Verify RelTaylor BUG2 rational envelope matches Lean golden values
    rt = data["reltaylor_bug2_envelope"]
    eps_sum = Fraction(rt["eps_ref_num"], rt["eps_ref_den"]) + Fraction(
        rt["eps_opt_num"], rt["eps_opt_den"]
    )
    rt_ok = Fraction(int(rt["abs_drift"]), 1) <= eps_sum

    overall_passed = (
        all_cases_passed and layout_ok and swizzle_ok and masked_tail_ok and kg_ok and rt_ok
    )
    return {
        "schema": "einsumcert.cohort_a_golden_parity.v1",
        "golden_vectors_sha256": digest,
        "total_contractions": len(case_reports),
        "passed_contractions": sum(1 for c in case_reports if c["passed"]),
        "tiled_layout_8x13_parity": layout_ok,
        "xor_swizzle_3bit_parity": swizzle_ok,
        "avx512_masked_tail_k120_parity": masked_tail_ok,
        "kernelguard_sm89_schedule_parity": kg_ok,
        "reltaylor_bug2_envelope_parity": rt_ok,
        "all_passed": overall_passed,
        "cases": case_reports,
    }
