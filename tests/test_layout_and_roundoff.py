"""Tests for hierarchical tiled layouts, XOR bank-swizzles, and RelTaylor-FP EC2 envelopes."""

from __future__ import annotations

import numpy as np
import pytest

from einsumcert.ir import LayoutViolationError, parse_einsum_subscripts
from einsumcert.layout import (
    TiledLayoutSpec,
    solve_tiled_layout,
    verify_tiled_layout,
    verify_xor_swizzle,
)
from einsumcert.roundoff import analyze_reassociation_envelope, check_fp32_cancellation_pair


def test_solve_and_verify_tiled_layout_8x13() -> None:
    spec = solve_tiled_layout(rows=8, cols=13, tile_r=4, tile_c=4)
    assert spec.stride_col == 16
    assert spec.stride_row == 64
    assert spec.buf_len == 128
    cert = verify_tiled_layout(spec)
    assert cert["valid"] is True
    assert cert["injective"] is True
    assert cert["exhaustive_checked"] is True


def test_bug3_stride_overlap_rejected() -> None:
    bad = TiledLayoutSpec(8, 8, 4, 4, stride_row=24, stride_col=12, buf_len=64)
    assert bad.addr(3, 4) == bad.addr(4, 0) == 24
    with pytest.raises(LayoutViolationError):
        verify_tiled_layout(bad)


def test_oob_tiled_layout_rejected() -> None:
    oob = TiledLayoutSpec(8, 13, 4, 4, stride_row=64, stride_col=16, buf_len=64)
    with pytest.raises(LayoutViolationError):
        verify_tiled_layout(oob)


def test_xor_swizzle_pow2_vs_non_pow2() -> None:
    ok = verify_xor_swizzle(8)
    assert ok["bits"] == 3
    assert ok["bijective"] is True
    with pytest.raises(LayoutViolationError):
        verify_xor_swizzle(3)
    with pytest.raises(LayoutViolationError):
        verify_xor_swizzle(6)


def test_reltaylor_badges_and_bug2_cancellation() -> None:
    parsed = parse_einsum_subscripts("ij,jk->ik", [(4, 5), (5, 3)])
    expr = parsed.to_left_associated_expr()
    a_i = np.ones((4, 5), dtype=np.int64)
    b_i = np.ones((5, 3), dtype=np.int64)
    c_int = analyze_reassociation_envelope(expr, expr, [a_i, b_i], dtype="int64")
    assert c_int.badge == "EXACT_INT"
    assert c_int.total_envelope_float == 0.0

    c_fp32 = analyze_reassociation_envelope(
        expr, expr, [a_i.astype(np.float32), b_i.astype(np.float32)], dtype="float32"
    )
    assert c_fp32.badge == "CERTIFIED_FP_ENVELOPE"

    bug2 = check_fp32_cancellation_pair(-16777216.0, 16777216.0, 1.0)
    assert bug2["abs_drift"] == 1.0
    assert bug2["drift_within_ec2_envelope"] is True
    assert bug2["badge"] == "ILL_CONDITIONED_WARN"
