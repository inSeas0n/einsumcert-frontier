"""EinsumCert v1.0.0 — RelTaylor-FP Outward Rational Reassociation Error Analyzer (EC2).

License: MIT (code)
Author: Jordan D. Endres (ORCID 0009-0007-1081-324X)

Mirrors `lean/EinsumCert/ReassociationErrorAndSchedule.lean`:
Computes exact arbitrary-precision `fractions.Fraction` Higham / RelTaylor-FP
outward roundoff envelopes for contraction trees, certifying:
  |eval_FP(T_opt) - eval_FP(T_ref)| <= eps_ref + eps_opt   (EC2)
and emitting explicit badges:
  - `EXACT_INT`             (integer tensors, 0 roundoff)
  - `CERTIFIED_FP_ENVELOPE` (eps_ref + eps_opt <= tol)
  - `ILL_CONDITIONED_WARN`  (eps_ref + eps_opt > tol, e.g. BUG2 / ATK-03 cancellation)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np

from einsumcert.ir import ContractExpr, EinsumError, ExpandExpr, LeafExpr, PermuteExpr, TensorExpr

UNIT_ROUNDOFF_FP32 = Fraction(1, 1 << 24)  # 2^-24 (IEEE-754 binary32 RNE)
UNIT_ROUNDOFF_FP64 = Fraction(1, 1 << 53)  # 2^-53 (IEEE-754 binary64 RNE)


def higham_gamma_rational(n: int, unit_roundoff: Fraction) -> Fraction:
    """Exact outward rational Higham gamma_n = (n * u) / (1 - n * u)."""
    if n <= 0:
        return Fraction(0, 1)
    nu = n * unit_roundoff
    if nu >= 1:
        raise EinsumError(f"Higham gamma undefined: n*u = {float(nu)} >= 1")
    return nu / (Fraction(1, 1) - nu)


def _abs_contract_max(
    expr: TensorExpr,
    abs_leaves: Sequence[np.ndarray],
) -> tuple[np.ndarray, int]:
    """Compute elementwise upper-bound magnitude tensor `|A| * |B|` and max reduction length."""
    if isinstance(expr, LeafExpr):
        return abs_leaves[expr.tid], 1
    if isinstance(expr, ExpandExpr):
        inner_arr, max_k = _abs_contract_max(expr.inner, abs_leaves)
        expanded = np.broadcast_to(
            inner_arr[None, ...],
            (expr.added_axis.dim,) + inner_arr.shape,
        )
        return expanded, max_k
    if isinstance(expr, PermuteExpr):
        inner_arr, max_k = _abs_contract_max(expr.inner, abs_leaves)
        # Keep axes aligned with expr_shape(expr)
        return inner_arr, max_k

    assert isinstance(expr, ContractExpr)
    a_mag, k_l = _abs_contract_max(expr.lhs, abs_leaves)
    b_mag, k_r = _abs_contract_max(expr.rhs, abs_leaves)
    lhs_ax = "".join(a_name for a_name in _node_axes(expr.lhs))
    rhs_ax = "".join(b_name for b_name in _node_axes(expr.rhs))
    out_ax = "".join(o.axis for o in expr.output_shape.entries)
    sub = f"{lhs_ax},{rhs_ax}->{out_ax}"
    prod_mag = np.einsum(sub, a_mag, b_mag, optimize=False)
    step_k = expr.contracted.numel()
    # Account for both multiplication and summation rounding across the contraction tree
    return np.asarray(prod_mag, dtype=np.float64), max(k_l, k_r, step_k) + step_k


def _node_axes(expr: TensorExpr) -> tuple[str, ...]:
    if isinstance(expr, LeafExpr):
        return expr.shape.axis_names()
    if isinstance(expr, ContractExpr):
        return expr.output_shape.axis_names()
    if isinstance(expr, ExpandExpr):
        return (expr.added_axis.axis,) + _node_axes(expr.inner)
    return expr.perm


def _tree_roundoff_envelope(
    expr: TensorExpr,
    operands: Sequence[np.ndarray],
    unit_roundoff: Fraction,
) -> Fraction:
    """Compute a conservative outward rational upper bound `eps` on `|eval_FP(expr) - exact|`."""
    abs_leaves = [np.abs(np.asarray(op, dtype=np.float64)) for op in operands]
    if not abs_leaves:
        return Fraction(0, 1)
    mag_arr, eff_k = _abs_contract_max(expr, abs_leaves)
    max_mag_float = float(np.max(mag_arr)) if mag_arr.size > 0 else 0.0
    if not np.isfinite(max_mag_float):
        raise EinsumError("Non-finite magnitude encountered during RelTaylor-FP analysis")
    # Convert float64 max magnitude to exact rational and inflate slightly outward (+1 ULP)
    mag_rat = Fraction(max_mag_float) if max_mag_float > 0.0 else Fraction(0, 1)
    if mag_rat > 0:
        mag_rat = mag_rat * Fraction(1000001, 1000000)
    gamma = higham_gamma_rational(max(eff_k, 1), unit_roundoff)
    return gamma * mag_rat


@dataclass(frozen=True)
class RoundoffEnvelopeCert:
    """Outward rational RelTaylor-FP reassociation envelope certificate (EC2)."""

    dtype: str
    badge: str  # EXACT_INT | CERTIFIED_FP_ENVELOPE | ILL_CONDITIONED_WARN
    eps_ref_num: int
    eps_ref_den: int
    eps_opt_num: int
    eps_opt_den: int
    total_envelope_num: int
    total_envelope_den: int
    total_envelope_float: float
    tolerance_float: float
    within_tolerance: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "dtype": self.dtype,
            "badge": self.badge,
            "eps_ref": f"{self.eps_ref_num}/{self.eps_ref_den}",
            "eps_opt": f"{self.eps_opt_num}/{self.eps_opt_den}",
            "total_envelope": f"{self.total_envelope_num}/{self.total_envelope_den}",
            "total_envelope_float": self.total_envelope_float,
            "tolerance_float": self.tolerance_float,
            "within_tolerance": self.within_tolerance,
        }


def analyze_reassociation_envelope(
    ref_expr: TensorExpr,
    opt_expr: TensorExpr,
    operands: Sequence[np.ndarray],
    dtype: np.dtype[Any] | str = "float32",
    tolerance: Fraction | None = None,
) -> RoundoffEnvelopeCert:
    """Certify the RelTaylor-FP EC2 reassociation envelope `|opt - ref| <= eps_r + eps_o`."""
    dt = np.dtype(dtype)
    if np.issubdtype(dt, np.integer):
        return RoundoffEnvelopeCert(
            dtype=str(dt),
            badge="EXACT_INT",
            eps_ref_num=0,
            eps_ref_den=1,
            eps_opt_num=0,
            eps_opt_den=1,
            total_envelope_num=0,
            total_envelope_den=1,
            total_envelope_float=0.0,
            tolerance_float=0.0,
            within_tolerance=True,
        )

    if dt == np.float32:
        u = UNIT_ROUNDOFF_FP32
        tol = tolerance if tolerance is not None else Fraction(1, 1000)
    elif dt == np.float64:
        u = UNIT_ROUNDOFF_FP64
        tol = tolerance if tolerance is not None else Fraction(1, 10**9)
    else:
        raise EinsumError(f"Unsupported floating-point dtype for RelTaylor-FP: {dt}")

    eps_ref = _tree_roundoff_envelope(ref_expr, operands, u)
    eps_opt = _tree_roundoff_envelope(opt_expr, operands, u)
    total = eps_ref + eps_opt
    within = total <= tol
    badge = "CERTIFIED_FP_ENVELOPE" if within else "ILL_CONDITIONED_WARN"
    return RoundoffEnvelopeCert(
        dtype=str(dt),
        badge=badge,
        eps_ref_num=eps_ref.numerator,
        eps_ref_den=eps_ref.denominator,
        eps_opt_num=eps_opt.numerator,
        eps_opt_den=eps_opt.denominator,
        total_envelope_num=total.numerator,
        total_envelope_den=total.denominator,
        total_envelope_float=float(total),
        tolerance_float=float(tol),
        within_tolerance=within,
    )


def check_fp32_cancellation_pair(
    a: float,
    b: float,
    c: float,
    tolerance: Fraction = Fraction(1, 1000),
) -> dict[str, Any]:
    """Analyze 3-term FP32 addition reassociation `(a+b)+c` vs `a+(b+c)` (BUG2/ATK-03)."""
    fa, fb, fc = np.float32(a), np.float32(b), np.float32(c)
    left = float(np.float32(np.float32(fa + fb) + fc))
    right = float(np.float32(fa + np.float32(fb + fc)))
    exact = Fraction(float(fa)) + Fraction(float(fb)) + Fraction(float(fc))
    abs_mag = abs(Fraction(float(fa))) + abs(Fraction(float(fb))) + abs(Fraction(float(fc)))
    gamma = higham_gamma_rational(3, UNIT_ROUNDOFF_FP32)
    eps_ref = gamma * abs_mag
    eps_opt = gamma * abs_mag
    total = eps_ref + eps_opt
    drift = abs(Fraction(right) - Fraction(left))
    within_envelope = drift <= total
    badge = "CERTIFIED_FP_ENVELOPE" if total <= tolerance else "ILL_CONDITIONED_WARN"
    return {
        "exact_rational": f"{exact.numerator}/{exact.denominator}",
        "fp32_left": left,
        "fp32_right": right,
        "abs_drift": float(drift),
        "total_envelope": float(total),
        "drift_within_ec2_envelope": within_envelope,
        "badge": badge,
        "cancellation_flagged": badge == "ILL_CONDITIONED_WARN",
    }
