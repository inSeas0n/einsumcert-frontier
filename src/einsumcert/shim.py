"""EinsumCert v1.0.0 — 1-Line Drop-In `einsum()` & `contract_expression()` Shim.

License: MIT (code)
Author: Jordan D. Endres (ORCID 0009-0007-1081-324X)

Beats the Law 5A1 standalone Betamax trap via a drop-in API compatible with
`numpy.einsum`, `opt_einsum.contract_expression`, and optional `torch.Tensor`
inputs (detected lazily without importing torch or initializing CUDA).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from einsumcert.codegen_avx512 import (
    batched_gemm_avx512_f32,
    batched_gemm_ref_f32,
    gemm_avx512_f32,
    gemm_ref_f32,
    gemm_ref_i64,
    gemv_masked_avx512_f32,
    gemv_ref_f32,
)
from einsumcert.codegen_cuda import emit_sm89_tiled_gemm_cu, verify_sm89_kernel_wf
from einsumcert.egraph import EGraphSaturationResult, saturate_contraction_egraph
from einsumcert.ir import (
    ContractExpr,
    ContractionCert,
    EinsumError,
    ExpandExpr,
    LeafExpr,
    ParsedEinsum,
    PermuteExpr,
    TensorExpr,
    parse_einsum_subscripts,
)
from einsumcert.layout import solve_tiled_layout, verify_tiled_layout, verify_xor_swizzle
from einsumcert.roundoff import analyze_reassociation_envelope


def _is_torch_tensor(obj: Any) -> bool:
    return type(obj).__module__.startswith("torch")


def _to_numpy_operand(obj: Any) -> tuple[np.ndarray, bool, Any]:
    """Convert numpy/array-like or optional torch.Tensor to numpy without importing torch."""
    if _is_torch_tensor(obj):
        arr = obj.detach().cpu().numpy()
        return np.asarray(arr), True, obj
    return np.asarray(obj), False, None


def _wrap_output_like_torch(arr: np.ndarray, template: Any) -> Any:
    return template.new_tensor(arr)


def _eval_binary_lowered(
    a_arr: np.ndarray,
    a_axes: tuple[str, ...],
    b_arr: np.ndarray,
    b_axes: tuple[str, ...],
    out_axes: tuple[str, ...],
    backend: str,
) -> np.ndarray:
    """Lower a general binary contraction to GEMM / Batched-GEMM / masked GEMV."""
    out_set = set(out_axes)
    a_set = set(a_axes)
    b_set = set(b_axes)

    # First sum any unary-only axes dropped before binary multiply
    a_drop = [i for i, ax in enumerate(a_axes) if ax not in b_set and ax not in out_set]
    if a_drop:
        a_arr = np.sum(a_arr, axis=tuple(a_drop))
        a_axes = tuple(ax for i, ax in enumerate(a_axes) if i not in a_drop)
        a_set = set(a_axes)

    b_drop = [i for i, ax in enumerate(b_axes) if ax not in a_set and ax not in out_set]
    if b_drop:
        b_arr = np.sum(b_arr, axis=tuple(b_drop))
        b_axes = tuple(ax for i, ax in enumerate(b_axes) if i not in b_drop)
        b_set = set(b_axes)

    batch_axes = tuple(ax for ax in out_axes if ax in a_set and ax in b_set)
    free_a = tuple(ax for ax in out_axes if ax in a_set and ax not in b_set)
    free_b = tuple(ax for ax in out_axes if ax in b_set and ax not in a_set)
    contract_axes = tuple(ax for ax in a_axes if ax in b_set and ax not in out_set)

    # Transpose A -> (batch, free_a, contract)
    perm_a = [a_axes.index(ax) for ax in (*batch_axes, *free_a, *contract_axes)]
    if perm_a != list(range(len(a_axes))):
        a_arr = np.transpose(a_arr, perm_a)

    # Transpose B -> (batch, contract, free_b)
    perm_b = [b_axes.index(ax) for ax in (*batch_axes, *contract_axes, *free_b)]
    if perm_b != list(range(len(b_axes))):
        b_arr = np.transpose(b_arr, perm_b)

    dim_map: dict[str, int] = {}
    for ax, d in zip((*batch_axes, *free_a, *contract_axes), a_arr.shape, strict=True):
        dim_map[ax] = int(d)
    for ax, d in zip((*batch_axes, *contract_axes, *free_b), b_arr.shape, strict=True):
        dim_map[ax] = int(d)

    b_sz = int(np.prod([dim_map[ax] for ax in batch_axes])) if batch_axes else 1
    m_sz = int(np.prod([dim_map[ax] for ax in free_a])) if free_a else 1
    n_sz = int(np.prod([dim_map[ax] for ax in free_b])) if free_b else 1
    k_sz = int(np.prod([dim_map[ax] for ax in contract_axes])) if contract_axes else 1

    if backend == "numpy":
        sub = f"{''.join(a_axes)},{''.join(b_axes)}->{''.join(out_axes)}"
        return np.asarray(np.einsum(sub, a_arr, b_arr, optimize=False))

    use_i64 = backend == "c11_ref_i64"
    if use_i64:
        a_3d = np.ascontiguousarray(a_arr.reshape(b_sz, m_sz, k_sz), dtype=np.int64)
        b_3d = np.ascontiguousarray(b_arr.reshape(b_sz, k_sz, n_sz), dtype=np.int64)
        c_3d = np.empty((b_sz, m_sz, n_sz), dtype=np.int64)
        for bi in range(b_sz):
            c_3d[bi] = gemm_ref_i64(a_3d[bi], b_3d[bi])
    elif backend == "c11_ref":
        if b_sz == 1 and n_sz == 1 and m_sz >= 1 and k_sz >= 1 and not free_b:
            a_2d = np.ascontiguousarray(a_arr.reshape(m_sz, k_sz), dtype=np.float32)
            b_1d = np.ascontiguousarray(b_arr.reshape(k_sz), dtype=np.float32)
            c_3d = gemv_ref_f32(a_2d, b_1d).reshape(1, m_sz, 1)
        elif b_sz == 1:
            a_2d = np.ascontiguousarray(a_arr.reshape(m_sz, k_sz), dtype=np.float32)
            b_2d = np.ascontiguousarray(b_arr.reshape(k_sz, n_sz), dtype=np.float32)
            c_3d = gemm_ref_f32(a_2d, b_2d).reshape(1, m_sz, n_sz)
        else:
            a_3d = np.ascontiguousarray(a_arr.reshape(b_sz, m_sz, k_sz), dtype=np.float32)
            b_3d = np.ascontiguousarray(b_arr.reshape(b_sz, k_sz, n_sz), dtype=np.float32)
            c_3d = batched_gemm_ref_f32(a_3d, b_3d)
    elif backend == "avx512":
        if b_sz == 1 and n_sz == 1 and m_sz >= 1 and k_sz >= 1 and not free_b:
            a_2d = np.ascontiguousarray(a_arr.reshape(m_sz, k_sz), dtype=np.float32)
            b_1d = np.ascontiguousarray(b_arr.reshape(k_sz), dtype=np.float32)
            c_3d = gemv_masked_avx512_f32(a_2d, b_1d).reshape(1, m_sz, 1)
        elif b_sz == 1:
            a_2d = np.ascontiguousarray(a_arr.reshape(m_sz, k_sz), dtype=np.float32)
            b_2d = np.ascontiguousarray(b_arr.reshape(k_sz, n_sz), dtype=np.float32)
            c_3d = gemm_avx512_f32(a_2d, b_2d).reshape(1, m_sz, n_sz)
        else:
            a_3d = np.ascontiguousarray(a_arr.reshape(b_sz, m_sz, k_sz), dtype=np.float32)
            b_3d = np.ascontiguousarray(b_arr.reshape(b_sz, k_sz, n_sz), dtype=np.float32)
            c_3d = batched_gemm_avx512_f32(a_3d, b_3d)
    else:
        raise EinsumError(f"Unknown EinsumCert execution backend: {backend!r}")

    cur_axes = (*batch_axes, *free_a, *free_b)
    cur_shape = tuple(dim_map[ax] for ax in cur_axes)
    res = c_3d.reshape(cur_shape)
    if cur_axes != out_axes:
        perm_out = [cur_axes.index(ax) for ax in out_axes]
        res = np.transpose(res, perm_out)
    return np.ascontiguousarray(res) if res.ndim > 0 else res


def _eval_tensor_expr(
    expr: TensorExpr,
    operands: Sequence[np.ndarray],
    backend: str,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Execute a verified `TensorExpr` bottom-up on the chosen backend."""
    if isinstance(expr, LeafExpr):
        arr = operands[expr.tid]
        # Handle diagonal/trace within a single leaf operand if repeated axis labels exist
        if len(expr.axes) != len(expr.shape.entries):
            unique_ax = "".join(expr.shape.axis_names())
            arr = np.asarray(np.einsum(f"{expr.axes}->{unique_ax}", arr, optimize=False))
        return arr, expr.shape.axis_names()
    if isinstance(expr, ExpandExpr):
        inner_arr, inner_axes = _eval_tensor_expr(expr.inner, operands, backend)
        out_arr = np.broadcast_to(
            inner_arr[None, ...],
            (expr.added_axis.dim,) + inner_arr.shape,
        )
        return np.ascontiguousarray(out_arr), (expr.added_axis.axis,) + inner_axes
    if isinstance(expr, PermuteExpr):
        inner_arr, inner_axes = _eval_tensor_expr(expr.inner, operands, backend)
        perm = [inner_axes.index(ax) for ax in expr.perm]
        return np.ascontiguousarray(np.transpose(inner_arr, perm)), expr.perm

    assert isinstance(expr, ContractExpr)
    l_arr, l_axes = _eval_tensor_expr(expr.lhs, operands, backend)
    r_arr, r_axes = _eval_tensor_expr(expr.rhs, operands, backend)
    out_axes = expr.output_shape.axis_names()
    res = _eval_binary_lowered(l_arr, l_axes, r_arr, r_axes, out_axes, backend=backend)
    return res, out_axes


def _primary_layout_dims(parsed: ParsedEinsum) -> tuple[int, int]:
    """Select representative 2D tileable (rows, cols) for layout certification."""
    if len(parsed.output_shape) >= 2:
        return int(parsed.output_shape[-2]), int(parsed.output_shape[-1])
    if len(parsed.output_shape) == 1:
        return int(parsed.output_shape[0]), max(parsed.axis_dims.values())
    if parsed.operand_shapes and len(parsed.operand_shapes[0]) >= 2:
        return int(parsed.operand_shapes[0][-2]), int(parsed.operand_shapes[0][-1])
    if parsed.operand_shapes and len(parsed.operand_shapes[0]) == 1:
        return 1, int(parsed.operand_shapes[0][0])
    return 1, 1


class ContractExpression:
    """Reusable compiled `opt_einsum`-compatible proof-carrying contraction plan."""

    def __init__(
        self,
        subscripts: str,
        *shapes: tuple[int, ...],
        backend: str = "avx512",
        emit_cuda_cert: bool = False,
    ) -> None:
        self.parsed: ParsedEinsum = parse_einsum_subscripts(subscripts, shapes)
        self.egraph_result: EGraphSaturationResult = saturate_contraction_egraph(self.parsed)
        self.backend = backend
        rows, cols = _primary_layout_dims(self.parsed)
        self.layout_spec = solve_tiled_layout(rows=rows, cols=cols, tile_r=4, tile_c=4)
        self.layout_cert: dict[str, Any] = {
            "tiled_layout": verify_tiled_layout(self.layout_spec),
            "xor_swizzle": verify_xor_swizzle(8),
        }
        self.cuda_schedule_cert: dict[str, Any] | None = None
        if emit_cuda_cert:
            k_dim = max(self.parsed.axis_dims.values(), default=16)
            cu_src, cu_cert = emit_sm89_tiled_gemm_cu(
                kernel_name="einsumcert_sm89_plan",
                M=rows,
                N=cols,
                K=k_dim,
                tile=16,
            )
            verify_sm89_kernel_wf(cu_src, cu_cert)
            self.cuda_schedule_cert = cu_cert.to_dict()

    def __call__(
        self,
        *operands: Any,
        backend: str | None = None,
        return_cert: bool = False,
    ) -> Any:
        if len(operands) != len(self.parsed.operand_shapes):
            raise EinsumError(
                f"Expected {len(self.parsed.operand_shapes)} operands, got {len(operands)}"
            )
        np_ops: list[np.ndarray] = []
        any_torch = False
        torch_template: Any = None
        for op, expected_shape in zip(operands, self.parsed.operand_shapes, strict=True):
            arr, is_t, tmpl = _to_numpy_operand(op)
            if tuple(arr.shape) != expected_shape:
                raise EinsumError(
                    f"Operand shape {tuple(arr.shape)} != compiled shape {expected_shape}"
                )
            np_ops.append(arr)
            if is_t and not any_torch:
                any_torch = True
                torch_template = tmpl

        chosen_backend = backend or self.backend
        res, res_axes = _eval_tensor_expr(
            self.egraph_result.optimal_expr, np_ops, backend=chosen_backend
        )
        target_axes = tuple(self.parsed.output_subscripts)
        if res_axes != target_axes:
            perm = [res_axes.index(ax) for ax in target_axes]
            res = np.ascontiguousarray(np.transpose(res, perm))

        final_out: Any = _wrap_output_like_torch(res, torch_template) if any_torch else res
        if not return_cert:
            return final_out

        # Compute RelTaylor-FP outward rational envelope & seal ContractionCert
        in_dtype = np.result_type(*(op.dtype for op in np_ops))
        if chosen_backend in ("avx512", "c11_ref") and np.issubdtype(in_dtype, np.floating):
            env_dtype: Any = np.float32
        else:
            env_dtype = in_dtype
        roundoff = analyze_reassociation_envelope(
            self.egraph_result.original_expr,
            self.egraph_result.optimal_expr,
            np_ops,
            dtype=env_dtype,
        )
        cert = ContractionCert(
            subscripts=self.parsed.subscripts,
            operand_shapes=[list(s) for s in self.parsed.operand_shapes],
            output_shape=list(self.parsed.output_shape),
            original_flops=self.egraph_result.original_flops,
            optimized_flops=self.egraph_result.optimized_flops,
            contraction_order=list(self.egraph_result.contraction_order),
            rewrite_trace=[w.to_dict() for w in self.egraph_result.witness_trace],
            trace_verified=True,
            layout_cert=self.layout_cert,
            roundoff_cert=roundoff.to_dict(),
            backend=chosen_backend,
            cuda_schedule_cert=self.cuda_schedule_cert,
        ).seal()
        return final_out, cert


def contract_expression(
    subscripts: str,
    *shapes: tuple[int, ...],
    backend: str = "avx512",
    emit_cuda_cert: bool = False,
) -> ContractExpression:
    """Drop-in `opt_einsum.contract_expression` replacement with proof-carrying certs."""
    return ContractExpression(
        subscripts,
        *shapes,
        backend=backend,
        emit_cuda_cert=emit_cuda_cert,
    )


def einsum(
    subscripts: str,
    *operands: Any,
    backend: str = "avx512",
    return_cert: bool = False,
    emit_cuda_cert: bool = False,
) -> Any:
    """1-line drop-in `numpy.einsum` replacement with e-graph + AVX-512F + RelTaylor-FP certs."""
    shapes = tuple(tuple(int(d) for d in np.asarray(op).shape) for op in operands)
    expr = ContractExpression(
        subscripts,
        *shapes,
        backend=backend,
        emit_cuda_cert=emit_cuda_cert,
    )
    return expr(*operands, backend=backend, return_cert=return_cert)
