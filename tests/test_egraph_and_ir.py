"""Tests for NamedTensorIR, e-graph witness saturation, and ContractionCert sealing."""

from __future__ import annotations

import numpy as np
import pytest

from einsumcert.egraph import (
    check_hadamard_factorization_guard,
    saturate_contraction_egraph,
    verify_rewrite_trace,
)
from einsumcert.ir import (
    AxisDim,
    CertificateTamperError,
    ExpandCollapseError,
    ExpandExpr,
    InvalidRewriteError,
    LeafExpr,
    ShapeMap,
    ShapeMismatchError,
    collapse_expand_axis,
    make_contract,
    parse_einsum_subscripts,
)
from einsumcert.shim import einsum


def test_parse_and_egraph_chain_flop_drop() -> None:
    parsed = parse_einsum_subscripts("ij,jk,kl->il", [(4, 6), (6, 5), (5, 2)])
    sat = saturate_contraction_egraph(parsed)
    assert sat.original_flops == 320
    assert sat.optimized_flops == 216
    assert len(sat.witness_trace) >= 1
    verified = verify_rewrite_trace(sat.original_expr, sat.optimal_expr, list(sat.raw_steps))
    assert len(verified) == len(sat.witness_trace)


def test_parse_rejects_shared_axis_mismatch() -> None:
    with pytest.raises(ShapeMismatchError):
        parse_einsum_subscripts("ij,jk->ik", [(4, 5), (7, 3)])


def test_bug1_hadamard_factorization_blocked() -> None:
    with pytest.raises(InvalidRewriteError):
        check_hadamard_factorization_guard(
            frozenset({"i"}), frozenset({"i"}), frozenset({"i"}), "i"
        )


def test_expand_collapse_unit_vs_non_unit() -> None:
    leaf = LeafExpr(0, "ij", ShapeMap((AxisDim("i", 3), AxisDim("j", 4))))
    ok_exp = ExpandExpr(leaf, AxisDim("k", 1))
    assert collapse_expand_axis(ok_exp) == leaf

    bad_exp = ExpandExpr(leaf, AxisDim("k", 3))
    with pytest.raises(ExpandCollapseError):
        collapse_expand_axis(bad_exp)


def test_forged_rewrite_step_rejected() -> None:
    a = LeafExpr(0, "ij", ShapeMap((AxisDim("i", 2), AxisDim("j", 3))))
    b = LeafExpr(1, "jk", ShapeMap((AxisDim("j", 3), AxisDim("k", 2))))
    c = make_contract(a, b, ShapeMap((AxisDim("j", 3),)))
    with pytest.raises(InvalidRewriteError):
        verify_rewrite_trace(c, a, [("comm", c, a)])


def test_contraction_cert_tamper_detected() -> None:
    x = np.ones((3, 4), dtype=np.float32)
    y = np.ones((4, 2), dtype=np.float32)
    _, cert = einsum("ij,jk->ik", x, y, backend="avx512", return_cert=True)
    cert.verify_digest()
    cert.original_flops = 999999
    with pytest.raises(CertificateTamperError):
        cert.verify_digest()
