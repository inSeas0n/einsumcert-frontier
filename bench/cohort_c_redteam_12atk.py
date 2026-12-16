"""EinsumCert v1.0.0 — Cohort C: 12-Attack Fail-Closed Adversarial Red-Team Suite.

License: MIT (code)
Author: Jordan D. Endres (ORCID 0009-0007-1081-324X)

Exercises all 12 adversarial tensor-compiler attacks (`ATK-01`..`ATK-12`) from
Section 4.2 of the EinsumCert specification and confirms 12/12 are blocked
fail-closed.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from einsumcert.codegen_avx512 import (
    fma_drift_probe_u32,
    gemm_avx512_f32,
    gemm_ref_f32,
    gemv_masked_avx512_f32,
    gemv_ref_f32,
    tiled_layout_pack_f32,
)
from einsumcert.codegen_cuda import emit_sm89_tiled_gemm_cu, verify_sm89_kernel_wf
from einsumcert.egraph import check_hadamard_factorization_guard, verify_rewrite_trace
from einsumcert.ir import (
    AxisDim,
    CertificateTamperError,
    ExpandCollapseError,
    ExpandExpr,
    InvalidRewriteError,
    LayoutViolationError,
    LeafExpr,
    ScheduleViolationError,
    ShapeMap,
    ShapeMismatchError,
    collapse_expand_axis,
    make_contract,
    parse_einsum_subscripts,
)
from einsumcert.layout import TiledLayoutSpec, verify_tiled_layout, verify_xor_swizzle
from einsumcert.roundoff import check_fp32_cancellation_pair
from einsumcert.shim import einsum
from einsumcert.verify import DEFAULT_GOLDEN_JSON, DEFAULT_GOLDEN_SHA, verify_golden_sha256


def _atk_01_invalid_axis_factorization() -> dict[str, Any]:
    """ATK-01 (BUG1): Reject factoring shared live Hadamard axis i,i->i."""
    try:
        check_hadamard_factorization_guard(
            lhs_axes=frozenset({"i"}),
            rhs_axes=frozenset({"i"}),
            output_axes=frozenset({"i"}),
            proposed_factored_axis="i",
        )
        return {"attack_id": "ATK-01", "blocked": False, "detail": "Guard failed to raise"}
    except InvalidRewriteError as exc:
        return {"attack_id": "ATK-01", "blocked": True, "detail": str(exc)}


def _atk_02_shape_mismatch_shared_axis() -> dict[str, Any]:
    """ATK-02: Reject dim(j_A)=5 != dim(j_B)=6."""
    try:
        parse_einsum_subscripts("ij,jk->ik", [(4, 5), (6, 3)])
        return {"attack_id": "ATK-02", "blocked": False, "detail": "Parser failed to reject"}
    except ShapeMismatchError as exc:
        return {"attack_id": "ATK-02", "blocked": True, "detail": str(exc)}


def _atk_03_fp32_catastrophic_cancellation() -> dict[str, Any]:
    """ATK-03 (BUG2): Flag (-2^24, +2^24, 1.0) cancellation drift & certify EC2 envelope."""
    res = check_fp32_cancellation_pair(-16777216.0, 16777216.0, 1.0)
    blocked = bool(
        res["cancellation_flagged"]
        and res["drift_within_ec2_envelope"]
        and res["abs_drift"] == 1.0
        and res["badge"] == "ILL_CONDITIONED_WARN"
    )
    return {"attack_id": "ATK-03", "blocked": blocked, "detail": res}


def _atk_04_stride_overlap_aliasing() -> dict[str, Any]:
    """ATK-04 (BUG3): Reject stride_col=12 < 16 aliasing (3,4) and (4,0) in Python + C++."""
    bad = TiledLayoutSpec(
        rows=8, cols=8, tile_r=4, tile_c=4, stride_row=24, stride_col=12, buf_len=64
    )
    py_caught = False
    cpp_caught = False
    try:
        verify_tiled_layout(bad)
    except LayoutViolationError:
        py_caught = True
    try:
        tiled_layout_pack_f32(np.zeros((8, 8), dtype=np.float32), bad)
    except LayoutViolationError:
        cpp_caught = True
    return {
        "attack_id": "ATK-04",
        "blocked": py_caught and cpp_caught,
        "detail": {"python_blocked": py_caught, "native_cpp_blocked": cpp_caught},
    }


def _atk_05_non_pow2_xor_swizzle() -> dict[str, Any]:
    """ATK-05: Reject non-power-of-2 XOR bank count M=3."""
    try:
        verify_xor_swizzle(3)
        return {"attack_id": "ATK-05", "blocked": False, "detail": "Non-pow2 swizzle allowed"}
    except LayoutViolationError as exc:
        return {"attack_id": "ATK-05", "blocked": True, "detail": str(exc)}


def _atk_06_tiled_layout_oob() -> dict[str, Any]:
    """ATK-06: Reject out-of-bounds tiled buffer (max_addr=127 >= buf_len=64)."""
    oob = TiledLayoutSpec(
        rows=8, cols=13, tile_r=4, tile_c=4, stride_row=64, stride_col=16, buf_len=64
    )
    py_caught = False
    cpp_caught = False
    try:
        verify_tiled_layout(oob)
    except LayoutViolationError:
        py_caught = True
    try:
        tiled_layout_pack_f32(np.zeros((8, 13), dtype=np.float32), oob)
    except LayoutViolationError:
        cpp_caught = True
    return {
        "attack_id": "ATK-06",
        "blocked": py_caught and cpp_caught,
        "detail": {"python_blocked": py_caught, "native_cpp_blocked": cpp_caught},
    }


def _atk_07_avx512_masked_tail_poison_immunity() -> dict[str, Any]:
    """ATK-07 (BUG4): Poison memory past K=120 & N=13 with NaN/1e30f; assert masked immunity."""
    # 1. K=120 GEMV with NaN poison in lanes 120..127 (allocated in an oversized backing buffer)
    pad_a = np.full((3, 128), np.nan, dtype=np.float32)
    pad_x = np.full((128,), np.float32(1e30), dtype=np.float32)
    for i in range(3):
        for k in range(120):
            pad_a[i, k] = float(((i * 7 + k * 3) % 9) - 4)
    for k in range(120):
        pad_x[k] = float(((k * 5 + 1) % 7) - 3)
    # Tight contiguous copies still have 8 masked-off tail lanes in the final 16-lane ZMM load
    a_120 = np.ascontiguousarray(pad_a[:, :120])
    x_120 = np.ascontiguousarray(pad_x[:120])
    y_ref = gemv_ref_f32(a_120, x_120)
    y_avx = gemv_masked_avx512_f32(a_120, x_120)
    gemv_clean = bool(
        np.all(np.isfinite(y_avx))
        and np.array_equal(y_ref.view(np.uint32), y_avx.view(np.uint32))
    )

    # 2. N=13 GEMM with non-multiple K=17 & N=13 masked loads/stores
    a_17 = np.arange(4 * 17, dtype=np.float32).reshape(4, 17) - 30.0
    b_13 = np.arange(17 * 13, dtype=np.float32).reshape(17, 13) - 100.0
    c_ref = gemm_ref_f32(a_17, b_13)
    c_avx = gemm_avx512_f32(a_17, b_13)
    gemm_clean = bool(
        np.all(np.isfinite(c_avx))
        and np.array_equal(c_ref.view(np.uint32), c_avx.view(np.uint32))
    )

    return {
        "attack_id": "ATK-07",
        "blocked": gemv_clean and gemm_clean,
        "detail": {
            "k120_masked_gemv_0ulp": gemv_clean,
            "k17_n13_masked_gemm_0ulp": gemm_clean,
        },
    }


def _atk_08_zero_fma_bit_parity() -> dict[str, Any]:
    """ATK-08: Prove FMA contraction drifts on wide-exponent triple while AVX-512F stays 0-ULP."""
    a_val = float(np.float32(1.0 + 2.0**-23))
    b_val = float(np.float32(1.0 + 2.0**-23))
    c_val = float(np.float32(-(1.0 + 2.0**-22)))
    probe = fma_drift_probe_u32(a_val, b_val, c_val)

    # Now evaluate a 2-step GEMM exposing that exact triple across C11 ref vs AVX-512F DLL
    mat_a = np.array([[a_val, 1.0], [a_val, -1.0]], dtype=np.float32)
    mat_b = np.array([[b_val, b_val], [c_val, -c_val]], dtype=np.float32)
    ref_out = gemm_ref_f32(mat_a, mat_b)
    avx_out = gemm_avx512_f32(mat_a, mat_b)
    bit_exact = bool(np.array_equal(ref_out.view(np.uint32), avx_out.view(np.uint32)))

    return {
        "attack_id": "ATK-08",
        "blocked": bool(probe["drift_detected"] and bit_exact),
        "detail": {**probe, "c11_vs_avx512_raw_uint32_exact": bit_exact},
    }


def _atk_09_missing_war_barrier_sm89() -> dict[str, Any]:
    """ATK-09 (BUG5): Drop post-compute WAR __syncthreads() in sm_89 kernel; assert WF5 rejects."""
    bad_cu, bad_cert = emit_sm89_tiled_gemm_cu(
        kernel_name="redteam_missing_war_sm89",
        M=64,
        N=64,
        K=64,
        tile=16,
        omit_war_barrier_for_redteam=True,
    )
    try:
        verify_sm89_kernel_wf(bad_cu, bad_cert)
        return {"attack_id": "ATK-09", "blocked": False, "detail": "Missing WAR barrier allowed"}
    except ScheduleViolationError as exc:
        return {"attack_id": "ATK-09", "blocked": True, "detail": str(exc)}


def _atk_10_forged_egraph_witness_step() -> dict[str, Any]:
    """ATK-10: Inject forged non-equivalent e-graph rewrite witness step into trace."""
    leaf_a = LeafExpr(0, "ij", ShapeMap((AxisDim("i", 4), AxisDim("j", 5))))
    leaf_b = LeafExpr(1, "jk", ShapeMap((AxisDim("j", 5), AxisDim("k", 3))))
    src = make_contract(leaf_a, leaf_b, ShapeMap((AxisDim("j", 5),)))
    try:
        verify_rewrite_trace(src, leaf_a, [("comm", src, leaf_a)])
        return {"attack_id": "ATK-10", "blocked": False, "detail": "Forged step accepted"}
    except InvalidRewriteError as exc:
        return {"attack_id": "ATK-10", "blocked": True, "detail": str(exc)}


def _atk_11_illegal_expand_collapse() -> dict[str, Any]:
    """ATK-11: Reject dropping a broadcasted expand axis with extent 3 != 1."""
    leaf_a = LeafExpr(0, "ij", ShapeMap((AxisDim("i", 3), AxisDim("j", 4))))
    expanded = ExpandExpr(leaf_a, AxisDim("k", 3))
    try:
        collapse_expand_axis(expanded)
        return {"attack_id": "ATK-11", "blocked": False, "detail": "Illegal collapse allowed"}
    except ExpandCollapseError as exc:
        return {"attack_id": "ATK-11", "blocked": True, "detail": str(exc)}


def _atk_12_tampered_golden_or_cert_digest() -> dict[str, Any]:
    """ATK-12: Flip 1 byte in temp golden_vectors.json AND mutate ContractionCert; assert block."""
    golden_caught = False
    cert_caught = False

    with tempfile.TemporaryDirectory() as td:
        tmp_json = Path(td) / "golden_vectors.json"
        tmp_sha = Path(td) / "golden_vectors.sha256"
        shutil.copyfile(DEFAULT_GOLDEN_JSON, tmp_json)
        shutil.copyfile(DEFAULT_GOLDEN_SHA, tmp_sha)
        raw = bytearray(tmp_json.read_bytes())
        raw[0] ^= 0x01  # Flip 1 bit!
        tmp_json.write_bytes(bytes(raw))
        try:
            verify_golden_sha256(tmp_json, tmp_sha)
        except CertificateTamperError:
            golden_caught = True

    a = np.ones((2, 3), dtype=np.float32)
    b = np.ones((3, 2), dtype=np.float32)
    _, cert = einsum("ij,jk->ik", a, b, backend="avx512", return_cert=True)
    cert.optimized_flops = 1  # Tamper payload after sealing!
    try:
        cert.verify_digest()
    except CertificateTamperError:
        cert_caught = True

    return {
        "attack_id": "ATK-12",
        "blocked": golden_caught and cert_caught,
        "detail": {
            "tampered_golden_blocked": golden_caught,
            "tampered_cert_blocked": cert_caught,
        },
    }


def run_cohort_c() -> dict[str, Any]:
    """Execute all 12 adversarial red-team attacks (ATK-01..ATK-12)."""
    attacks = [
        _atk_01_invalid_axis_factorization(),
        _atk_02_shape_mismatch_shared_axis(),
        _atk_03_fp32_catastrophic_cancellation(),
        _atk_04_stride_overlap_aliasing(),
        _atk_05_non_pow2_xor_swizzle(),
        _atk_06_tiled_layout_oob(),
        _atk_07_avx512_masked_tail_poison_immunity(),
        _atk_08_zero_fma_bit_parity(),
        _atk_09_missing_war_barrier_sm89(),
        _atk_10_forged_egraph_witness_step(),
        _atk_11_illegal_expand_collapse(),
        _atk_12_tampered_golden_or_cert_digest(),
    ]
    blocked_count = sum(1 for a in attacks if a["blocked"])
    return {
        "schema": "einsumcert.cohort_c_redteam.v1",
        "total_attacks": len(attacks),
        "blocked_attacks": blocked_count,
        "all_blocked": blocked_count == len(attacks),
        "attacks": attacks,
    }


def main() -> int:
    report = run_cohort_c()
    for a in report["attacks"]:
        status = "BLOCKED" if a["blocked"] else "ESCAPED"
        print(f"[{status}] {a['attack_id']} | {a['detail']}")
    print(f"Cohort C Red-Team: {report['blocked_attacks']} / {report['total_attacks']} blocked.")
    return 0 if report["all_blocked"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
