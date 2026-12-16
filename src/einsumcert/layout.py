"""EinsumCert v1.0.0 — Constraint-Based Hierarchical Tiled & XOR-Swizzled Layout Solver.

License: MIT (code)
Author: Jordan D. Endres (ORCID 0009-0007-1081-324X)

Mirrors `lean/EinsumCert/LayoutAlgebra.lean`:
- Solves and verifies alias-free, in-bounds hierarchical 2D tiled layouts (`EC3a`)
- Rejects under-sized tile strides (`BUG3` / `ATK-04`) and OOB buffers (`ATK-06`)
- Verifies power-of-2 shared-memory XOR bank-swizzle bijections (`EC3b`) and
  rejects non-power-of-2 bank counts (`ATK-05`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from einsumcert.ir import LayoutViolationError


def ceil_div(a: int, b: int) -> int:
    if b <= 0:
        raise LayoutViolationError(f"ceil_div requires positive divisor, got {b}")
    return (a + b - 1) // b


@dataclass(frozen=True)
class TiledLayoutSpec:
    """Hierarchical 2D tiled layout matching Lean `TiledLayout`."""

    rows: int
    cols: int
    tile_r: int
    tile_c: int
    stride_row: int
    stride_col: int
    buf_len: int

    def addr(self, i: int, j: int) -> int:
        return (
            (i // self.tile_r) * self.stride_row
            + (j // self.tile_c) * self.stride_col
            + (i % self.tile_r) * self.tile_c
            + (j % self.tile_c)
        )

    def max_addr(self) -> int:
        if self.rows <= 0 or self.cols <= 0:
            return 0
        return (
            ((self.rows - 1) // self.tile_r) * self.stride_row
            + ((self.cols - 1) // self.tile_c) * self.stride_col
            + (self.tile_r - 1) * self.tile_c
            + (self.tile_c - 1)
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["max_addr"] = self.max_addr()
        return d


def solve_tiled_layout(
    rows: int,
    cols: int,
    tile_r: int = 4,
    tile_c: int = 4,
) -> TiledLayoutSpec:
    """Constraint-based minimal alias-free & in-bounds tiled layout solver."""
    if rows < 0 or cols < 0 or tile_r <= 0 or tile_c <= 0:
        raise LayoutViolationError(
            f"Invalid layout dimensions: rows={rows}, cols={cols}, "
            f"tile_r={tile_r}, tile_c={tile_c}"
        )
    stride_col = tile_r * tile_c
    tile_cols = ceil_div(cols, tile_c) if cols > 0 else 0
    tile_rows = ceil_div(rows, tile_r) if rows > 0 else 0
    stride_row = tile_cols * stride_col
    buf_len = tile_rows * stride_row
    spec = TiledLayoutSpec(
        rows=rows,
        cols=cols,
        tile_r=tile_r,
        tile_c=tile_c,
        stride_row=stride_row,
        stride_col=stride_col,
        buf_len=buf_len,
    )
    verify_tiled_layout(spec)
    return spec


def verify_tiled_layout(spec: TiledLayoutSpec, exhaustive_limit: int = 4096) -> dict[str, Any]:
    """Fail-closed verification of Lean `TiledLayout.Valid` (catches BUG3/ATK-04 & ATK-06)."""
    if spec.rows < 0 or spec.cols < 0:
        raise LayoutViolationError(f"Negative matrix dimensions: ({spec.rows}, {spec.cols})")
    if spec.tile_r <= 0 or spec.tile_c <= 0:
        raise LayoutViolationError(f"Non-positive tile sizes: ({spec.tile_r}, {spec.tile_c})")

    min_s1 = spec.tile_r * spec.tile_c
    if spec.stride_col < min_s1:
        raise LayoutViolationError(
            f"BUG3/ATK-04 blocked: stride_col={spec.stride_col} < tile_r*tile_c={min_s1} "
            f"(causes intra-tile stride overlap aliasing)"
        )

    tile_cols = ceil_div(spec.cols, spec.tile_c) if spec.cols > 0 else 0
    min_s0 = tile_cols * spec.stride_col
    if spec.stride_row < min_s0:
        raise LayoutViolationError(
            f"BUG3/ATK-04 blocked: stride_row={spec.stride_row} < "
            f"ceil(cols/tile_c)*stride_col={min_s0} (causes row-tile aliasing)"
        )

    m_addr = spec.max_addr()
    if spec.rows > 0 and spec.cols > 0 and m_addr >= spec.buf_len:
        raise LayoutViolationError(
            f"ATK-06 blocked: tiled layout out of bounds (max_addr={m_addr} >= "
            f"buf_len={spec.buf_len})"
        )

    exhaustive_checked = False
    if spec.rows * spec.cols <= exhaustive_limit:
        seen: dict[int, tuple[int, int]] = {}
        for i in range(spec.rows):
            for j in range(spec.cols):
                a = spec.addr(i, j)
                if a >= spec.buf_len:
                    raise LayoutViolationError(
                        f"ATK-06 blocked: addr({i},{j})={a} >= buf_len={spec.buf_len}"
                    )
                if a in seen:
                    raise LayoutViolationError(
                        f"BUG3/ATK-04 blocked: layout alias {seen[a]} and ({i},{j}) -> {a}"
                    )
                seen[a] = (i, j)
        exhaustive_checked = True

    return {
        **spec.to_dict(),
        "valid": True,
        "injective": True,
        "in_bounds": True,
        "exhaustive_checked": exhaustive_checked,
    }


@dataclass(frozen=True)
class XorSwizzleSpec:
    """Power-of-2 shared-memory XOR bank-swizzle descriptor (`EC3b`)."""

    bits: int
    banks: int

    def swizzle(self, r: int, c: int) -> tuple[int, int]:
        if not (0 <= r < self.banks and 0 <= c < self.banks):
            raise LayoutViolationError(
                f"XOR swizzle coordinate ({r}, {c}) out of [0, {self.banks})"
            )
        return (r, c ^ r)


def verify_xor_swizzle(banks: int) -> dict[str, Any]:
    """Fail-closed power-of-2 XOR swizzle bijection verifier (blocks ATK-05)."""
    if banks <= 0 or (banks & (banks - 1)) != 0:
        raise LayoutViolationError(
            f"ATK-05 blocked: XOR bank-swizzle requires power-of-2 banks, got {banks}"
        )
    bits = banks.bit_length() - 1
    spec = XorSwizzleSpec(bits=bits, banks=banks)
    # Verify involutivity and column bank distinctness on small bank counts (<= 64)
    if banks <= 64:
        for r in range(banks):
            seen_cols: set[int] = set()
            for c in range(banks):
                sr, sc = spec.swizzle(r, c)
                ir, ic = spec.swizzle(sr, sc)
                if (ir, ic) != (r, c):
                    raise LayoutViolationError("XOR swizzle involution failed")
                seen_cols.add(sc)
            if len(seen_cols) != banks:
                raise LayoutViolationError("XOR swizzle row bijection failed")
    return {
        "bits": bits,
        "banks": banks,
        "power_of_2": True,
        "involutive": True,
        "bijective": True,
    }
