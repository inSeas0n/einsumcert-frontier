"""EinsumCert v1.0.0 — Cohort B: Quiescent Ryzen 7 9800X3D AVX-512F Benchmarks (0 B GPU).

License: MIT (code)
Author: Jordan D. Endres (ORCID 0009-0007-1081-324X)

Benchmarks EinsumCert (e-graph optimal plan + zero-FMA AVX-512F DLL) against:
  1. `numpy.einsum(..., optimize=False)` (unoptimized left-to-right baseline)
  2. `numpy.einsum(..., optimize="greedy")` (greedy chain baseline)
  3. `opt_einsum`-style greedy pairwise planner (`build_greedy_plan` + NumPy)
  4. EinsumCert C11 scalar zero-FMA reference (`backend="c11_ref"`)

Uses median of R interleaved sweeps with warmup (strictly CPU-only, 0 B GPU).
"""

from __future__ import annotations

import math
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from einsumcert.codegen_avx512 import cpu_supports_avx512f
from einsumcert.egraph import build_greedy_plan
from einsumcert.ir import parse_einsum_subscripts
from einsumcert.shim import _eval_tensor_expr, contract_expression


@dataclass(frozen=True)
class BenchCase:
    bench_id: str
    name: str
    subscripts: str
    shapes: tuple[tuple[int, ...], ...]
    repeats: int = 9


COHORT_B_CASES: tuple[BenchCase, ...] = (
    BenchCase(
        bench_id="B01",
        name="4-Tensor Bottleneck Chain (128x128x128x16x128)",
        subscripts="ij,jk,kl,lm->im",
        shapes=((128, 128), (128, 128), (128, 16), (16, 128)),
        repeats=9,
    ),
    BenchCase(
        bench_id="B02",
        name="3-Tensor Bottleneck Chain (64x64x64x8)",
        subscripts="ij,jk,kl->il",
        shapes=((64, 64), (64, 64), (64, 8)),
        repeats=9,
    ),
    BenchCase(
        bench_id="B03",
        name="Multi-Head Attention Scores (4x8x64x64)",
        subscripts="bhqd,bhkd->bhqk",
        shapes=((4, 8, 64, 64), (4, 8, 64, 64)),
        repeats=9,
    ),
    BenchCase(
        bench_id="B04",
        name="Non-Multiple Tail GEMM (96x120x77)",
        subscripts="ik,kj->ij",
        shapes=((96, 120), (120, 77)),
        repeats=11,
    ),
    BenchCase(
        bench_id="B05",
        name="Tensor-Network 3-Way Bilinear (64x96x96x16)",
        subscripts="ai,ij,jb->ab",
        shapes=((64, 96), (96, 96), (96, 16)),
        repeats=9,
    ),
    BenchCase(
        bench_id="B06",
        name="Batched Non-Multiple Tail (16x48x120x13)",
        subscripts="bik,bkj->bij",
        shapes=((16, 48, 120), (16, 120, 13)),
        repeats=11,
    ),
)


def _time_interleaved(
    fns: dict[str, Callable[[], Any]],
    repeats: int,
    warmup: int = 2,
) -> dict[str, float]:
    """Run warmup + interleaved sweeps and return median latency in milliseconds."""
    keys = list(fns.keys())
    for _ in range(warmup):
        for k in keys:
            fns[k]()

    samples: dict[str, list[float]] = {k: [] for k in keys}
    for r in range(repeats):
        order = keys if (r % 2 == 0) else list(reversed(keys))
        for k in order:
            t0 = time.perf_counter_ns()
            fns[k]()
            t1 = time.perf_counter_ns()
            samples[k].append((t1 - t0) / 1e6)
    return {k: statistics.median(v) for k, v in samples.items()}


def run_cohort_b() -> dict[str, Any]:
    """Run all Cohort B quiescent CPU benchmarks (strictly 0 B GPU)."""
    rng = np.random.default_rng(20261216)
    avx512_hw = cpu_supports_avx512f()
    results: list[dict[str, Any]] = []

    for bc in COHORT_B_CASES:
        # Small clean FP32 values in [-2, 2] to avoid overflow while testing real FP32 arithmetic
        ops = [
            rng.uniform(-1.5, 1.5, size=shp).astype(np.float32)
            for shp in bc.shapes
        ]
        parsed = parse_einsum_subscripts(bc.subscripts, bc.shapes)
        greedy_expr, greedy_flops = build_greedy_plan(parsed)

        expr_avx = contract_expression(bc.subscripts, *bc.shapes, backend="avx512")
        expr_c11 = contract_expression(bc.subscripts, *bc.shapes, backend="c11_ref")

        # Correctness & 0.0-ULP C11-vs-AVX512F raw bit parity check before timing
        out_avx, cert = expr_avx(*ops, return_cert=True)
        cert.verify_digest()
        out_c11 = expr_c11(*ops)
        out_np_greedy = np.einsum(bc.subscripts, *ops, optimize="greedy")

        c11_bits = np.ascontiguousarray(out_c11, dtype=np.float32).view(np.uint32)
        avx_bits = np.ascontiguousarray(out_avx, dtype=np.float32).view(np.uint32)
        zero_ulp_c11_vs_avx = bool(np.array_equal(c11_bits, avx_bits))
        max_abs_vs_np = float(np.max(np.abs(out_avx.astype(np.float64) - out_np_greedy)))

        def _run_np_unopt(sub: str = bc.subscripts, a: list[np.ndarray] = ops) -> np.ndarray:
            return np.asarray(np.einsum(sub, *a, optimize=False))

        def _run_np_greedy(sub: str = bc.subscripts, a: list[np.ndarray] = ops) -> np.ndarray:
            return np.asarray(np.einsum(sub, *a, optimize="greedy"))

        def _run_opt_style(
            g_expr: Any = greedy_expr,
            a: list[np.ndarray] = ops,
            target_ax: tuple[str, ...] = tuple(parsed.output_subscripts),
        ) -> np.ndarray:
            res, res_ax = _eval_tensor_expr(g_expr, a, backend="numpy")
            if res_ax != target_ax:
                perm = [res_ax.index(ax) for ax in target_ax]
                res = np.transpose(res, perm)
            return res

        def _run_c11(fn: Any = expr_c11, a: list[np.ndarray] = ops) -> np.ndarray:
            return np.asarray(fn(*a))

        def _run_avx(fn: Any = expr_avx, a: list[np.ndarray] = ops) -> np.ndarray:
            return np.asarray(fn(*a))

        # Only time unoptimized np.einsum when total nested loop count <= 25M iterations
        unopt_iters = math.prod(parsed.axis_dims.values())
        fns: dict[str, Callable[[], Any]] = {
            "numpy_greedy": _run_np_greedy,
            "opt_einsum_style": _run_opt_style,
            "c11_ref": _run_c11,
            "einsumcert_avx512": _run_avx,
        }
        if unopt_iters <= 25_000_000:
            fns["numpy_unopt"] = _run_np_unopt

        med_ms = _time_interleaved(fns, repeats=bc.repeats, warmup=2)
        avx_ms = max(med_ms["einsumcert_avx512"], 1e-6)
        opt_flops = cert.optimized_flops
        avx_gflops = (opt_flops / (avx_ms * 1e-3)) / 1e9
        c11_gflops = (opt_flops / (max(med_ms["c11_ref"], 1e-6) * 1e-3)) / 1e9

        row: dict[str, Any] = {
            "bench_id": bc.bench_id,
            "name": bc.name,
            "subscripts": bc.subscripts,
            "shapes": [list(s) for s in bc.shapes],
            "original_flops": cert.original_flops,
            "greedy_flops": greedy_flops,
            "optimized_flops": opt_flops,
            "flop_reduction_ratio": round(cert.original_flops / max(opt_flops, 1), 3),
            "median_ms": {k: round(v, 4) for k, v in med_ms.items()},
            "avx512_gflops": round(avx_gflops, 3),
            "c11_ref_gflops": round(c11_gflops, 3),
            "speedup_vs_c11_ref": round(med_ms["c11_ref"] / avx_ms, 3),
            "speedup_vs_numpy_greedy": round(med_ms["numpy_greedy"] / avx_ms, 3),
            "speedup_vs_opt_einsum_style": round(med_ms["opt_einsum_style"] / avx_ms, 3),
            "speedup_vs_numpy_unopt": (
                round(med_ms["numpy_unopt"] / avx_ms, 3) if "numpy_unopt" in med_ms else None
            ),
            "zero_ulp_c11_vs_avx512_parity": zero_ulp_c11_vs_avx,
            "max_abs_diff_vs_numpy_greedy": max_abs_vs_np,
            "roundoff_badge": cert.roundoff_cert["badge"],
        }
        results.append(row)

    all_parity = all(r["zero_ulp_c11_vs_avx512_parity"] for r in results)
    return {
        "schema": "einsumcert.cohort_b_avx512_bench.v1",
        "cpu_avx512f_active": avx512_hw,
        "gpu_vram_bytes": 0,
        "all_zero_ulp_parity": all_parity,
        "benchmarks": results,
    }


def main() -> int:
    report = run_cohort_b()
    print(f"Cohort B AVX-512F Benchmarks (hw_avx512f={report['cpu_avx512f_active']}, 0 B GPU):")
    for r in report["benchmarks"]:
        print(
            f"  {r['bench_id']} {r['name']:46s} | "
            f"AVX={r['median_ms']['einsumcert_avx512']:7.3f}ms ({r['avx512_gflops']:6.2f} GF/s) | "
            f"vs C11={r['speedup_vs_c11_ref']:5.2f}x | "
            f"vs np_greedy={r['speedup_vs_numpy_greedy']:5.2f}x | "
            f"vs np_unopt={str(r['speedup_vs_numpy_unopt']):>6s}x | "
            f"0-ULP={r['zero_ulp_c11_vs_avx512_parity']}"
        )
    return 0 if report["all_zero_ulp_parity"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
