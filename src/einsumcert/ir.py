"""EinsumCert v1.0.0 — Named-Tensor IR, Shape Consistency & Tamper-Evident ContractionCert.

License: MIT (code)
Author: Jordan D. Endres (ORCID 0009-0007-1081-324X)

Mirrors `lean/EinsumCert/NamedTensorIR.lean` directly: finite named-axis shape
maps, `Leaf`/`Contract`/`Expand`/`Permute` AST, fail-closed shape consistency
checking (`ATK-02`), illegal expand-axis collapse rejection (`ATK-11`), exact
FLOP cost accounting, and SHA-256 tamper-evident `ContractionCert`.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any


class EinsumError(ValueError):
    """Base fail-closed error raised by EinsumCert compiler and verifiers."""


class ShapeMismatchError(EinsumError):
    """Raised when a shared named axis has conflicting extents (ATK-02)."""


class ExpandCollapseError(EinsumError):
    """Raised on illegal collapse of a non-unit broadcasted expand axis (ATK-11)."""


class InvalidRewriteError(EinsumError):
    """Raised on unsound or forged e-graph rewrite steps (ATK-01, ATK-10)."""


class LayoutViolationError(EinsumError):
    """Raised on aliased, out-of-bounds, or non-power-of-2 swizzled layouts (ATK-04..06)."""


class ScheduleViolationError(EinsumError):
    """Raised when an emitted GPU schedule violates KernelGuard WF1-WF5 (ATK-09)."""


class CertificateTamperError(EinsumError):
    """Raised when a golden-vector file or ContractionCert digest fails SHA-256 (ATK-12)."""


@dataclass(frozen=True)
class AxisDim:
    """Single named axis and its strictly positive extent."""

    axis: str
    dim: int

    def __post_init__(self) -> None:
        if not self.axis or len(self.axis) != 1 or not self.axis.isalpha():
            raise EinsumError(f"Invalid named axis identifier: {self.axis!r}")
        if self.dim <= 0:
            raise EinsumError(f"Axis {self.axis!r} must have positive extent, got {self.dim}")


@dataclass(frozen=True)
class ShapeMap:
    """Ordered finite map from named axes to strictly positive extents."""

    entries: tuple[AxisDim, ...]

    @classmethod
    def from_axes_and_shape(cls, axes: str, shape: Sequence[int]) -> ShapeMap:
        if len(axes) != len(shape):
            raise EinsumError(
                f"Subscript rank mismatch: axes {axes!r} (len={len(axes)}) vs shape {tuple(shape)}"
            )
        seen: dict[str, int] = {}
        items: list[AxisDim] = []
        for ax, dim in zip(axes, shape, strict=True):
            d_int = int(dim)
            if d_int <= 0:
                raise EinsumError(f"Non-positive extent {d_int} on axis {ax!r}")
            if ax in seen:
                if seen[ax] != d_int:
                    raise ShapeMismatchError(
                        f"Repeated axis {ax!r} in single operand has inconsistent extents "
                        f"{seen[ax]} != {d_int}"
                    )
            else:
                seen[ax] = d_int
                items.append(AxisDim(ax, d_int))
        return cls(tuple(items))

    def lookup(self, axis: str) -> int | None:
        for ad in self.entries:
            if ad.axis == axis:
                return ad.dim
        return None

    def axis_names(self) -> tuple[str, ...]:
        return tuple(ad.axis for ad in self.entries)

    def axis_set(self) -> frozenset[str]:
        return frozenset(ad.axis for ad in self.entries)

    def dims(self) -> tuple[int, ...]:
        return tuple(ad.dim for ad in self.entries)

    def numel(self) -> int:
        return math.prod(ad.dim for ad in self.entries) if self.entries else 1

    def check_consistent(self, other: ShapeMap) -> None:
        """Fail-closed check matching Lean `ShapeMap.Consistent` (ATK-02)."""
        for ad in self.entries:
            d2 = other.lookup(ad.axis)
            if d2 is not None and d2 != ad.dim:
                raise ShapeMismatchError(
                    f"Shared axis {ad.axis!r} extent mismatch: {ad.dim} != {d2}"
                )

    def union(self, other: ShapeMap) -> ShapeMap:
        self.check_consistent(other)
        seen = self.axis_set()
        merged = list(self.entries)
        for ad in other.entries:
            if ad.axis not in seen:
                merged.append(ad)
        return ShapeMap(tuple(merged))

    def remove_axes(self, contracted: ShapeMap) -> ShapeMap:
        cset = contracted.axis_set()
        return ShapeMap(tuple(ad for ad in self.entries if ad.axis not in cset))


@dataclass(frozen=True)
class LeafExpr:
    tid: int
    axes: str
    shape: ShapeMap


@dataclass(frozen=True)
class ContractExpr:
    lhs: TensorExpr
    rhs: TensorExpr
    contracted: ShapeMap
    output_shape: ShapeMap


@dataclass(frozen=True)
class ExpandExpr:
    inner: TensorExpr
    added_axis: AxisDim

    def __post_init__(self) -> None:
        if self.added_axis.axis in expr_shape(self.inner).axis_set():
            raise ExpandCollapseError(
                f"Cannot expand along existing axis {self.added_axis.axis!r}"
            )


@dataclass(frozen=True)
class PermuteExpr:
    inner: TensorExpr
    perm: tuple[str, ...]

    def __post_init__(self) -> None:
        inner_axes = expr_shape(self.inner).axis_set()
        if set(self.perm) != inner_axes or len(self.perm) != len(inner_axes):
            raise EinsumError(
                f"Invalid permutation {self.perm!r} for axes {sorted(inner_axes)!r}"
            )


TensorExpr = LeafExpr | ContractExpr | ExpandExpr | PermuteExpr


def expr_shape(expr: TensorExpr) -> ShapeMap:
    """Compute syntactic output `ShapeMap` of a `TensorExpr`."""
    if isinstance(expr, LeafExpr):
        return expr.shape
    if isinstance(expr, ContractExpr):
        return expr.output_shape
    if isinstance(expr, ExpandExpr):
        return ShapeMap((expr.added_axis,) + expr_shape(expr.inner).entries)
    # PermuteExpr
    inner_map = expr_shape(expr.inner)
    entries = []
    for ax in expr.perm:
        d = inner_map.lookup(ax)
        if d is None:
            raise EinsumError(f"Missing axis {ax!r} in permutation")
        entries.append(AxisDim(ax, d))
    return ShapeMap(tuple(entries))


def collapse_expand_axis(expr: ExpandExpr) -> TensorExpr:
    """Safely drop an `expand` axis ONLY if its extent is 1; fail closed otherwise (ATK-11)."""
    if expr.added_axis.dim != 1:
        raise ExpandCollapseError(
            f"Illegal expand-axis collapse on axis {expr.added_axis.axis!r} "
            f"with non-unit extent {expr.added_axis.dim} != 1 (ATK-11)"
        )
    return expr.inner


def make_contract(lhs: TensorExpr, rhs: TensorExpr, contracted: ShapeMap) -> ContractExpr:
    """Construct a shape-checked binary contraction node."""
    s_lhs = expr_shape(lhs)
    s_rhs = expr_shape(rhs)
    s_lhs.check_consistent(s_rhs)
    union_s = s_lhs.union(s_rhs)
    for ad in contracted.entries:
        d_u = union_s.lookup(ad.axis)
        if d_u is None:
            raise EinsumError(f"Contracted axis {ad.axis!r} absent from operands")
        if d_u != ad.dim:
            raise ShapeMismatchError(
                f"Contracted axis {ad.axis!r} extent mismatch: {ad.dim} != {d_u}"
            )
    out_s = union_s.remove_axes(contracted)
    return ContractExpr(lhs=lhs, rhs=rhs, contracted=contracted, output_shape=out_s)


def contraction_flops(out_shape: ShapeMap, contracted: ShapeMap) -> int:
    """Exact binary contraction FLOP count `2 * |Out| * |Contracted|` matching Lean."""
    return 2 * out_shape.numel() * contracted.numel()


def expr_flop_cost(expr: TensorExpr) -> int:
    """Recursive contraction-tree FLOP cost matching Lean `exprFlopCost`."""
    if isinstance(expr, LeafExpr):
        return 0
    if isinstance(expr, ContractExpr):
        return (
            expr_flop_cost(expr.lhs)
            + expr_flop_cost(expr.rhs)
            + contraction_flops(expr.output_shape, expr.contracted)
        )
    if isinstance(expr, (ExpandExpr, PermuteExpr)):
        return expr_flop_cost(expr.inner)
    raise EinsumError(f"Unknown TensorExpr node: {type(expr)!r}")


@dataclass(frozen=True)
class ParsedEinsum:
    """Validated named-tensor einsum specification."""

    subscripts: str
    input_subscripts: tuple[str, ...]
    output_subscripts: str
    axis_dims: dict[str, int]
    operand_shapes: tuple[tuple[int, ...], ...]
    output_shape: tuple[int, ...]
    leaves: tuple[LeafExpr, ...]

    def to_left_associated_expr(self) -> TensorExpr:
        """Build the canonical left-associated binary contraction tree."""
        if not self.leaves:
            raise EinsumError("Cannot build contraction tree from 0 operands")
        if len(self.leaves) == 1:
            return self.leaves[0]

        out_set = set(self.output_subscripts)
        curr: TensorExpr = self.leaves[0]
        for idx in range(1, len(self.leaves)):
            nxt = self.leaves[idx]
            remaining_axes: set[str] = set(out_set)
            for rem in self.leaves[idx + 1 :]:
                remaining_axes.update(rem.shape.axis_set())
            curr_axes = expr_shape(curr).axis_set()
            nxt_axes = nxt.shape.axis_set()
            contract_names = sorted((curr_axes | nxt_axes) - remaining_axes)
            c_map = ShapeMap(tuple(AxisDim(a, self.axis_dims[a]) for a in contract_names))
            curr = make_contract(curr, nxt, c_map)
        return curr


def parse_einsum_subscripts(
    subscripts: str,
    shapes: Sequence[tuple[int, ...]],
) -> ParsedEinsum:
    """Parse and validate an einsum subscript string against concrete tensor shapes."""
    cleaned = subscripts.replace(" ", "")
    if not cleaned:
        raise EinsumError("Empty einsum subscripts string")
    if "..." in cleaned:
        raise EinsumError("Ellipsis broadcasting is not supported in NamedTensorIR v1.0")

    if "->" in cleaned:
        parts = cleaned.split("->")
        if len(parts) != 2:
            raise EinsumError(f"Malformed '->' in subscripts: {subscripts!r}")
        lhs_str, out_str = parts
    else:
        lhs_str = cleaned
        # Standard NumPy implicit output: axes occurring exactly once, sorted alphabetically
        counts: dict[str, int] = {}
        for ch in lhs_str.replace(",", ""):
            counts[ch] = counts.get(ch, 0) + 1
        out_str = "".join(sorted(ch for ch, cnt in counts.items() if cnt == 1))

    in_subs = tuple(lhs_str.split(","))
    if len(in_subs) != len(shapes):
        raise EinsumError(
            f"Operand count mismatch: subscripts specify {len(in_subs)} operands, "
            f"got {len(shapes)} shapes"
        )

    if len(set(out_str)) != len(out_str):
        raise EinsumError(f"Duplicate axis in output subscripts: {out_str!r}")
    for ch in out_str:
        if not ch.isalpha():
            raise EinsumError(f"Invalid output axis character: {ch!r}")

    global_dims: dict[str, int] = {}
    leaves: list[LeafExpr] = []
    norm_shapes: list[tuple[int, ...]] = []
    for tid, (ax_str, shp) in enumerate(zip(in_subs, shapes, strict=True)):
        shp_t = tuple(int(d) for d in shp)
        smap = ShapeMap.from_axes_and_shape(ax_str, shp_t)
        for ad in smap.entries:
            prev = global_dims.get(ad.axis)
            if prev is not None and prev != ad.dim:
                raise ShapeMismatchError(
                    f"Shared axis {ad.axis!r} mismatch between operands: {prev} != {ad.dim}"
                )
            global_dims[ad.axis] = ad.dim
        leaves.append(LeafExpr(tid=tid, axes=ax_str, shape=smap))
        norm_shapes.append(shp_t)

    for ch in out_str:
        if ch not in global_dims:
            raise EinsumError(f"Output axis {ch!r} does not appear in any input operand")

    out_shape = tuple(global_dims[ch] for ch in out_str)
    canonical_sub = f"{','.join(in_subs)}->{out_str}"
    return ParsedEinsum(
        subscripts=canonical_sub,
        input_subscripts=in_subs,
        output_subscripts=out_str,
        axis_dims=global_dims,
        operand_shapes=tuple(norm_shapes),
        output_shape=out_shape,
        leaves=tuple(leaves),
    )


@dataclass
class ContractionCert:
    """Tamper-evident proof-carrying certificate emitted with every compiled contraction."""

    subscripts: str
    operand_shapes: list[list[int]]
    output_shape: list[int]
    original_flops: int
    optimized_flops: int
    contraction_order: list[tuple[int, int]]
    rewrite_trace: list[dict[str, Any]]
    trace_verified: bool
    layout_cert: dict[str, Any]
    roundoff_cert: dict[str, Any]
    backend: str
    cuda_schedule_cert: dict[str, Any] | None = None
    digest_sha256: str = field(default="")

    def payload_dict(self) -> dict[str, Any]:
        return {
            "schema": "einsumcert.contraction_cert.v1",
            "subscripts": self.subscripts,
            "operand_shapes": self.operand_shapes,
            "output_shape": self.output_shape,
            "original_flops": self.original_flops,
            "optimized_flops": self.optimized_flops,
            "contraction_order": [list(pair) for pair in self.contraction_order],
            "rewrite_trace": self.rewrite_trace,
            "trace_verified": self.trace_verified,
            "layout_cert": self.layout_cert,
            "roundoff_cert": self.roundoff_cert,
            "backend": self.backend,
            "cuda_schedule_cert": self.cuda_schedule_cert,
        }

    def compute_digest(self) -> str:
        raw = json.dumps(self.payload_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def seal(self) -> ContractionCert:
        self.digest_sha256 = self.compute_digest()
        return self

    def verify_digest(self) -> None:
        """Fail-closed SHA-256 verification of the certificate payload (ATK-12)."""
        expected = self.compute_digest()
        if not self.digest_sha256 or self.digest_sha256 != expected:
            raise CertificateTamperError(
                f"ContractionCert SHA-256 tamper detected: "
                f"stored={self.digest_sha256!r} != computed={expected!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        d = self.payload_dict()
        d["digest_sha256"] = self.digest_sha256
        return d
