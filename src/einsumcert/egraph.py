"""EinsumCert v1.0.0 — Proof-Producing Contraction-Tree E-Graph Saturator & Witness Verifier.

License: MIT (code)
Author: Jordan D. Endres (ORCID 0009-0007-1081-324X)

Implements equality saturation over named-tensor binary contraction trees with
explicit witnessed rewrite traces (`comm`, `assocL2R`, `assocR2L`, `permuteElim`,
`expandContractComm`), an independent fail-closed trace checker (`ATK-10`), and
strict BUG1 invalid shared-axis factorization rejection (`ATK-01`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from einsumcert.ir import (
    AxisDim,
    ContractExpr,
    ExpandExpr,
    InvalidRewriteError,
    LeafExpr,
    ParsedEinsum,
    PermuteExpr,
    ShapeMap,
    TensorExpr,
    expr_flop_cost,
    expr_shape,
    make_contract,
)


@dataclass(frozen=True)
class RewriteWitnessStep:
    """One verifiable algebraic rewrite step in an e-graph derivation trace."""

    rule: str  # comm | assocL2R | assocR2L | permuteElim | expandContractComm | cong*
    src_repr: str
    dst_repr: str
    side_conditions: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule": self.rule,
            "src_repr": self.src_repr,
            "dst_repr": self.dst_repr,
            "side_conditions": self.side_conditions,
        }


def expr_repr(expr: TensorExpr) -> str:
    """Canonical deterministic structural representation of a `TensorExpr`."""
    if isinstance(expr, LeafExpr):
        return f"T{expr.tid}({expr.axes})"
    if isinstance(expr, ContractExpr):
        c_str = "".join(ad.axis for ad in expr.contracted.entries)
        return f"C[{c_str}]({expr_repr(expr.lhs)},{expr_repr(expr.rhs)})"
    if isinstance(expr, ExpandExpr):
        return f"E[{expr.added_axis.axis}:{expr.added_axis.dim}]({expr_repr(expr.inner)})"
    return f"P[{''.join(expr.perm)}]({expr_repr(expr.inner)})"


def check_hadamard_factorization_guard(
    lhs_axes: frozenset[str],
    rhs_axes: frozenset[str],
    output_axes: frozenset[str],
    proposed_factored_axis: str,
) -> None:
    """Fail-closed BUG1 / ATK-01 guard: reject factoring a shared live or Hadamard axis."""
    if proposed_factored_axis in lhs_axes and proposed_factored_axis in rhs_axes:
        raise InvalidRewriteError(
            f"BUG1/ATK-01 blocked: cannot factor shared axis {proposed_factored_axis!r} "
            f"appearing in both operands (lhs={sorted(lhs_axes)}, rhs={sorted(rhs_axes)}, "
            f"out={sorted(output_axes)})"
        )


def _apply_checked_rule(
    rule: str,
    src: TensorExpr,
    dst: TensorExpr,
) -> RewriteWitnessStep:
    """Independently check a single rewrite step against Lean `ValidStep` rules (ATK-10)."""
    if rule == "comm":
        if (
            isinstance(src, ContractExpr)
            and isinstance(dst, ContractExpr)
            and src.lhs == dst.rhs
            and src.rhs == dst.lhs
            and src.contracted == dst.contracted
        ):
            return RewriteWitnessStep(
                rule="comm",
                src_repr=expr_repr(src),
                dst_repr=expr_repr(dst),
                side_conditions={"contracted": list(src.contracted.axis_names())},
            )
        raise InvalidRewriteError(
            f"ATK-10 blocked: forged `comm` step {expr_repr(src)} -> {expr_repr(dst)}"
        )

    if rule == "assocL2R":
        if (
            isinstance(src, ContractExpr)
            and isinstance(src.lhs, ContractExpr)
            and isinstance(dst, ContractExpr)
            and isinstance(dst.rhs, ContractExpr)
        ):
            e1, e2, e3 = src.lhs.lhs, src.lhs.rhs, src.rhs
            c1, c2 = src.lhs.contracted, src.contracted
            if (
                dst.lhs == e1
                and dst.rhs.lhs == e2
                and dst.rhs.rhs == e3
                and dst.contracted == c1
                and dst.rhs.contracted == c2
            ):
                c1_set = c1.axis_set()
                c2_set = c2.axis_set()
                e1_set = expr_shape(e1).axis_set()
                e3_set = expr_shape(e3).axis_set()
                if (c1_set & c2_set) or (c2_set & e1_set) or (c1_set & e3_set):
                    raise InvalidRewriteError(
                        "ATK-10/BUG1 blocked: assocL2R independence side conditions violated"
                    )
                return RewriteWitnessStep(
                    rule="assocL2R",
                    src_repr=expr_repr(src),
                    dst_repr=expr_repr(dst),
                    side_conditions={
                        "c1": sorted(c1_set),
                        "c2": sorted(c2_set),
                        "disjoint_c1_c2": True,
                        "e1_indep_c2": True,
                        "e3_indep_c1": True,
                    },
                )
        raise InvalidRewriteError(
            f"ATK-10 blocked: forged `assocL2R` step {expr_repr(src)} -> {expr_repr(dst)}"
        )

    if rule == "assocR2L":
        if (
            isinstance(src, ContractExpr)
            and isinstance(src.rhs, ContractExpr)
            and isinstance(dst, ContractExpr)
            and isinstance(dst.lhs, ContractExpr)
        ):
            e1, e2, e3 = src.lhs, src.rhs.lhs, src.rhs.rhs
            c1, c2 = src.contracted, src.rhs.contracted
            if (
                dst.lhs.lhs == e1
                and dst.lhs.rhs == e2
                and dst.rhs == e3
                and dst.lhs.contracted == c1
                and dst.contracted == c2
            ):
                c1_set = c1.axis_set()
                c2_set = c2.axis_set()
                e1_set = expr_shape(e1).axis_set()
                e3_set = expr_shape(e3).axis_set()
                if (c1_set & c2_set) or (c2_set & e1_set) or (c1_set & e3_set):
                    raise InvalidRewriteError(
                        "ATK-10/BUG1 blocked: assocR2L independence side conditions violated"
                    )
                return RewriteWitnessStep(
                    rule="assocR2L",
                    src_repr=expr_repr(src),
                    dst_repr=expr_repr(dst),
                    side_conditions={
                        "c1": sorted(c1_set),
                        "c2": sorted(c2_set),
                        "disjoint_c1_c2": True,
                        "e1_indep_c2": True,
                        "e3_indep_c1": True,
                    },
                )
        raise InvalidRewriteError(
            f"ATK-10 blocked: forged `assocR2L` step {expr_repr(src)} -> {expr_repr(dst)}"
        )

    if rule == "permuteElim":
        if isinstance(src, PermuteExpr) and src.inner == dst:
            return RewriteWitnessStep(
                rule="permuteElim",
                src_repr=expr_repr(src),
                dst_repr=expr_repr(dst),
                side_conditions={"perm": list(src.perm)},
            )
        raise InvalidRewriteError(
            f"ATK-10 blocked: forged `permuteElim` step {expr_repr(src)} -> {expr_repr(dst)}"
        )

    if rule == "expandContractComm":
        if (
            isinstance(src, ContractExpr)
            and isinstance(src.lhs, ExpandExpr)
            and isinstance(dst, ExpandExpr)
            and isinstance(dst.inner, ContractExpr)
            and src.lhs.inner == dst.inner.lhs
            and src.rhs == dst.inner.rhs
            and src.contracted == dst.inner.contracted
            and src.lhs.added_axis == dst.added_axis
            and src.lhs.added_axis.axis not in src.contracted.axis_set()
        ):
            return RewriteWitnessStep(
                rule="expandContractComm",
                src_repr=expr_repr(src),
                dst_repr=expr_repr(dst),
                side_conditions={"added_axis": src.lhs.added_axis.axis},
            )
        raise InvalidRewriteError(
            f"ATK-10 blocked: forged `expandContractComm` step "
            f"{expr_repr(src)} -> {expr_repr(dst)}"
        )

    if rule.startswith("congLeft(") and rule.endswith(")"):
        inner_rule = rule[len("congLeft(") : -1]
        if (
            isinstance(src, ContractExpr)
            and isinstance(dst, ContractExpr)
            and src.rhs == dst.rhs
            and src.contracted == dst.contracted
        ):
            inner_w = _apply_checked_rule(inner_rule, src.lhs, dst.lhs)
            return RewriteWitnessStep(
                rule=rule,
                src_repr=expr_repr(src),
                dst_repr=expr_repr(dst),
                side_conditions={"inner": inner_w.to_dict()},
            )
        raise InvalidRewriteError(f"ATK-10 blocked: forged `{rule}` step")

    if rule.startswith("congRight(") and rule.endswith(")"):
        inner_rule = rule[len("congRight(") : -1]
        if (
            isinstance(src, ContractExpr)
            and isinstance(dst, ContractExpr)
            and src.lhs == dst.lhs
            and src.contracted == dst.contracted
        ):
            inner_w = _apply_checked_rule(inner_rule, src.rhs, dst.rhs)
            return RewriteWitnessStep(
                rule=rule,
                src_repr=expr_repr(src),
                dst_repr=expr_repr(dst),
                side_conditions={"inner": inner_w.to_dict()},
            )
        raise InvalidRewriteError(f"ATK-10 blocked: forged `{rule}` step")

    raise InvalidRewriteError(f"ATK-10 blocked: unknown rewrite rule {rule!r}")


def verify_rewrite_trace(
    src: TensorExpr,
    dst: TensorExpr,
    steps: list[tuple[str, TensorExpr, TensorExpr]],
) -> list[RewriteWitnessStep]:
    """Fail-closed multi-step e-graph witness trace verifier (mirrors `ValidTrace`)."""
    witnesses: list[RewriteWitnessStep] = []
    curr = src
    for rule, step_src, step_dst in steps:
        if step_src != curr:
            raise InvalidRewriteError(
                f"ATK-10 blocked: trace discontinuity {expr_repr(curr)} != {expr_repr(step_src)}"
            )
        witnesses.append(_apply_checked_rule(rule, step_src, step_dst))
        curr = step_dst
    if curr != dst:
        raise InvalidRewriteError(
            f"ATK-10 blocked: trace endpoint {expr_repr(curr)} != target {expr_repr(dst)}"
        )
    return witnesses


def _single_step_neighbors(expr: TensorExpr) -> list[tuple[str, TensorExpr]]:
    """Enumerate all provably sound 1-step e-graph rewrites of `expr`."""
    out: list[tuple[str, TensorExpr]] = []

    if isinstance(expr, PermuteExpr):
        out.append(("permuteElim", expr.inner))

    if isinstance(expr, ContractExpr):
        # 1. Commutativity
        out.append(("comm", make_contract(expr.rhs, expr.lhs, expr.contracted)))

        # 2. Left-to-right associativity: ((A*B)*C) -> (A*(B*C))
        if isinstance(expr.lhs, ContractExpr):
            e1, e2, e3 = expr.lhs.lhs, expr.lhs.rhs, expr.rhs
            c1, c2 = expr.lhs.contracted, expr.contracted
            c1_set, c2_set = c1.axis_set(), c2.axis_set()
            e1_set, e3_set = expr_shape(e1).axis_set(), expr_shape(e3).axis_set()
            if not (c1_set & c2_set) and not (c2_set & e1_set) and not (c1_set & e3_set):
                rhs_new = make_contract(e2, e3, c2)
                dst = make_contract(e1, rhs_new, c1)
                out.append(("assocL2R", dst))

        # 3. Right-to-left associativity: (A*(B*C)) -> ((A*B)*C)
        if isinstance(expr.rhs, ContractExpr):
            e1, e2, e3 = expr.lhs, expr.rhs.lhs, expr.rhs.rhs
            c1, c2 = expr.contracted, expr.rhs.contracted
            c1_set, c2_set = c1.axis_set(), c2.axis_set()
            e1_set, e3_set = expr_shape(e1).axis_set(), expr_shape(e3).axis_set()
            if not (c1_set & c2_set) and not (c2_set & e1_set) and not (c1_set & e3_set):
                lhs_new = make_contract(e1, e2, c1)
                dst = make_contract(lhs_new, e3, c2)
                out.append(("assocR2L", dst))

        # 4. Expand commute across disjoint contraction
        if isinstance(expr.lhs, ExpandExpr):
            ad = expr.lhs.added_axis
            if ad.axis not in expr.contracted.axis_set():
                inner_c = make_contract(expr.lhs.inner, expr.rhs, expr.contracted)
                out.append(("expandContractComm", ExpandExpr(inner_c, ad)))

        # 5. Congruence on left & right children
        for sub_rule, sub_lhs in _single_step_neighbors(expr.lhs):
            out.append((f"congLeft({sub_rule})", make_contract(sub_lhs, expr.rhs, expr.contracted)))
        for sub_rule, sub_rhs in _single_step_neighbors(expr.rhs):
            out.append(
                (f"congRight({sub_rule})", make_contract(expr.lhs, sub_rhs, expr.contracted))
            )

    return out


@dataclass(frozen=True)
class EGraphSaturationResult:
    """Result of proof-producing contraction-tree e-graph saturation."""

    original_expr: TensorExpr
    optimal_expr: TensorExpr
    original_flops: int
    optimized_flops: int
    explored_egraph_nodes: int
    raw_steps: tuple[tuple[str, TensorExpr, TensorExpr], ...]
    witness_trace: tuple[RewriteWitnessStep, ...]
    contraction_order: tuple[tuple[int, int], ...]


def extract_contraction_order(expr: TensorExpr, num_leaves: int) -> tuple[tuple[int, int], ...]:
    """Convert a binary `TensorExpr` into an `opt_einsum`-style pairwise contraction path."""
    active_ids: list[int] = list(range(num_leaves))
    pairs: list[tuple[int, int]] = []

    def _postorder(node: TensorExpr) -> int:
        if isinstance(node, LeafExpr):
            return node.tid
        if isinstance(node, (ExpandExpr, PermuteExpr)):
            return _postorder(node.inner)
        # ContractExpr
        left_id = _postorder(node.lhs)
        right_id = _postorder(node.rhs)
        i_pos = active_ids.index(left_id)
        j_pos = active_ids.index(right_id)
        lo, hi = (i_pos, j_pos) if i_pos < j_pos else (j_pos, i_pos)
        pairs.append((lo, hi))
        active_ids.pop(hi)
        active_ids.pop(lo)
        new_id = max(active_ids, default=num_leaves) + 1
        active_ids.append(new_id)
        return new_id

    _postorder(expr)
    return tuple(pairs)


def saturate_contraction_egraph(
    parsed: ParsedEinsum,
    max_nodes: int = 512,
) -> EGraphSaturationResult:
    """Run bounded equality saturation from the left-associated tree and extract min-FLOP plan.

    Every edge explored in the e-graph is a verified Lean-sound rewrite rule, so
    BFS shortest-path reconstruction yields a kernel-checkable witness trace
    from `original_expr` to `optimal_expr`.
    """
    start = parsed.to_left_associated_expr()
    start_cost = expr_flop_cost(start)

    # BFS e-graph exploration storing parent pointers for exact witness-trace extraction
    parent: dict[TensorExpr, tuple[TensorExpr, str] | None] = {start: None}
    costs: dict[TensorExpr, int] = {start: start_cost}
    frontier: list[TensorExpr] = [start]
    head = 0

    best_expr = start
    best_cost = start_cost

    while head < len(frontier) and len(parent) < max_nodes:
        curr = frontier[head]
        head += 1
        for rule, nxt in _single_step_neighbors(curr):
            if nxt in parent:
                continue
            parent[nxt] = (curr, rule)
            c = expr_flop_cost(nxt)
            costs[nxt] = c
            if c < best_cost:
                best_cost = c
                best_expr = nxt
            if len(parent) < max_nodes:
                frontier.append(nxt)

    # Reconstruct exact rewrite trace from start -> best_expr
    rev_steps: list[tuple[str, TensorExpr, TensorExpr]] = []
    node = best_expr
    while True:
        p = parent[node]
        if p is None:
            break
        prev, rule = p
        rev_steps.append((rule, prev, node))
        node = prev
    rev_steps.reverse()

    # Independently verify the emitted witness trace fail-closed
    witnesses = verify_rewrite_trace(start, best_expr, rev_steps)
    order = extract_contraction_order(best_expr, len(parsed.leaves))

    return EGraphSaturationResult(
        original_expr=start,
        optimal_expr=best_expr,
        original_flops=start_cost,
        optimized_flops=best_cost,
        explored_egraph_nodes=len(parent),
        raw_steps=tuple(rev_steps),
        witness_trace=tuple(witnesses),
        contraction_order=order,
    )


def build_greedy_plan(parsed: ParsedEinsum) -> tuple[TensorExpr, int]:
    """`opt_einsum`-style greedy pairwise contraction baseline (for Cohort B comparison)."""
    if len(parsed.leaves) == 1:
        return parsed.leaves[0], 0
    out_set = set(parsed.output_subscripts)
    pool: list[TensorExpr] = list(parsed.leaves)
    while len(pool) > 1:
        best_pair: tuple[int, int] | None = None
        best_node: ContractExpr | None = None
        best_score: tuple[int, int] | None = None
        for i in range(len(pool)):
            for j in range(i + 1, len(pool)):
                rem_axes: set[str] = set(out_set)
                for k, other in enumerate(pool):
                    if k != i and k != j:
                        rem_axes.update(expr_shape(other).axis_set())
                a_i = expr_shape(pool[i]).axis_set()
                a_j = expr_shape(pool[j]).axis_set()
                c_names = sorted((a_i | a_j) - rem_axes)
                c_map = ShapeMap(tuple(AxisDim(a, parsed.axis_dims[a]) for a in c_names))
                cand = make_contract(pool[i], pool[j], c_map)
                out_size = cand.output_shape.numel()
                step_flops = 2 * out_size * c_map.numel()
                score = (out_size - max(expr_shape(pool[i]).numel(), expr_shape(pool[j]).numel()),
                         step_flops)
                if best_score is None or score < best_score:
                    best_score = score
                    best_pair = (i, j)
                    best_node = cand
        assert best_pair is not None and best_node is not None
        i_idx, j_idx = best_pair
        pool.pop(j_idx)
        pool.pop(i_idx)
        pool.append(best_node)
    root = pool[0]
    return root, expr_flop_cost(root)
