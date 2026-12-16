"""EinsumCert v1.0.0 — Static Zero-Header sm_89 CUDA Emitter & KernelGuard WF1-WF5 Verifier.

License: MIT (code)
Author: Jordan D. Endres (ORCID 0009-0007-1081-324X)

Wall W5 Compliance:
- Strictly static emission & verification (ZERO CUDA driver calls, ZERO GPU launches, 0 B VRAM).
- Emits zero-`#include` NVRTC 13.0-ready `sm_89` kernels using power-of-2 XOR-swizzled
  shared-memory tiles and explicit RAW + WAR `__syncthreads()` barriers.
- Statically certifies `KernelGuard` `WF1`-`WF5` DRF invariants (blocking `BUG5` / `ATK-09`).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from einsumcert.ir import ScheduleViolationError
from einsumcert.layout import ceil_div, verify_xor_swizzle

SM89_MAX_SHARED_BYTES = 49152  # 48 KiB default static shared memory limit on sm_89


@dataclass(frozen=True)
class KernelGuardScheduleCert:
    """Static KernelGuard WF1-WF5 schedule certificate matching Lean `TileStageSchedule`."""

    kernel_name: str
    arch: str
    M: int
    N: int
    K: int
    tile_m: int
    tile_n: int
    tile_k: int
    num_tiles: int
    block_threads: int
    shared_bytes: int
    max_shared_bytes: int
    xor_swizzle_bits: int
    divergent_return_before_sync: bool
    stages: list[dict[str, int]]
    wf1_geometry: bool
    wf2_shared_budget: bool
    wf3_uniform_barriers: bool
    wf4_raw_barrier_drf: bool
    wf5_war_barrier_drf: bool
    zero_header_nvrtc: bool
    gpu_launched: bool
    source_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def emit_sm89_tiled_gemm_cu(
    kernel_name: str,
    M: int,
    N: int,
    K: int,
    tile: int = 16,
    omit_war_barrier_for_redteam: bool = False,
) -> tuple[str, KernelGuardScheduleCert]:
    """Statically emit a zero-header NVRTC-ready sm_89 tiled GEMM kernel + WF1-WF5 cert.

    `omit_war_barrier_for_redteam=True` is strictly for Cohort C ATK-09 red-team testing
    and is immediately rejected by `verify_sm89_kernel_wf(...)`.
    """
    if tile not in (8, 16, 32):
        raise ScheduleViolationError(f"Tile size must be power-of-2 in {{8,16,32}}, got {tile}")
    swizzle_info = verify_xor_swizzle(tile)
    bits = int(swizzle_info["bits"])
    num_tiles = max(ceil_div(K, tile), 1)
    block_threads = tile * tile
    # Two float32 shared tiles sA[tile][tile] + sB[tile][tile]
    shared_bytes = 2 * tile * tile * 4

    war_line = (
        "        /* RED-TEAM BUG5: omitted post-compute WAR __syncthreads() */"
        if omit_war_barrier_for_redteam
        else "        __syncthreads(); /* KERNELGUARD_BARRIER_WAR */"
    )

    cu_source = f"""/*
 * EinsumCert v1.0.0 — Static Zero-Header NVRTC 13.0 sm_89 Tiled Contraction Kernel
 * Kernel: {kernel_name} | Shape: M={M}, N={N}, K={K} | Tile: {tile}x{tile} (XOR swizzle {bits}-bit)
 * Static KernelGuard WF1-WF5 DRF certified (ZERO Phase-1 GPU launches, 0 B VRAM).
 */

extern "C" __global__ void {kernel_name}(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M,
    int N,
    int K) {{
    __shared__ float sA[{tile}][{tile}];
    __shared__ float sB[{tile}][{tile}];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * {tile} + ty;
    const int col = blockIdx.x * {tile} + tx;
    const int swz_col = tx ^ ty; /* EC3b: {bits}-bit XOR bank-conflict-free swizzle */

    float acc = 0.0f;
    const int num_tiles = (K + {tile} - 1) / {tile};

    for (int t = 0; t < num_tiles; ++t) {{
        const int a_col = t * {tile} + tx;
        const int b_row = t * {tile} + ty;

        /* Predicated loads: zero thread-divergent early return before barriers (WF3) */
        sA[ty][swz_col] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
        sB[ty][swz_col] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;

        __syncthreads(); /* KERNELGUARD_BARRIER_RAW */

        for (int k = 0; k < {tile}; ++k) {{
            float av = sA[ty][k ^ ty];
            float bv = sB[k][tx ^ k];
            /* Explicit zero-FMA IEEE-754 binary32 RNE multiply + add */
            float prod = __fmul_rn(av, bv);
            acc = __fadd_rn(acc, prod);
        }}

{war_line}
    }}

    if (row < M && col < N) {{
        C[row * N + col] = acc;
    }}
}}
"""
    stages: list[dict[str, int]] = []
    for k_tile in range(num_tiles):
        if omit_war_barrier_for_redteam:
            # Missing post-compute WAR barrier allows tile k+1 reload to race with tile k compute
            stages.append(
                {
                    "tile": k_tile,
                    "t_load": 0 if k_tile == 0 else 2 * k_tile,
                    "t_barrier_raw": 2 * k_tile + 1,
                    "t_compute": 2 * k_tile + 2,
                    "t_barrier_war": 2 * k_tile + 2,  # missing barrier!
                }
            )
        else:
            stages.append(
                {
                    "tile": k_tile,
                    "t_load": 4 * k_tile,
                    "t_barrier_raw": 4 * k_tile + 1,
                    "t_compute": 4 * k_tile + 2,
                    "t_barrier_war": 4 * k_tile + 3,
                }
            )

    src_hash = hashlib.sha256(cu_source.encode("utf-8")).hexdigest()
    cert = KernelGuardScheduleCert(
        kernel_name=kernel_name,
        arch="sm_89",
        M=M,
        N=N,
        K=K,
        tile_m=tile,
        tile_n=tile,
        tile_k=tile,
        num_tiles=num_tiles,
        block_threads=block_threads,
        shared_bytes=shared_bytes,
        max_shared_bytes=SM89_MAX_SHARED_BYTES,
        xor_swizzle_bits=bits,
        divergent_return_before_sync=False,
        stages=stages,
        wf1_geometry=(0 < block_threads <= 1024 and block_threads % 32 == 0 and num_tiles > 0),
        wf2_shared_budget=(shared_bytes <= SM89_MAX_SHARED_BYTES),
        wf3_uniform_barriers=True,
        wf4_raw_barrier_drf=True,
        wf5_war_barrier_drf=(not omit_war_barrier_for_redteam),
        zero_header_nvrtc=True,
        gpu_launched=False,
        source_sha256=src_hash,
    )
    return cu_source, cert


def _extract_outer_tile_loop(stripped_src: str) -> str | None:
    """Extract the full brace-balanced outer `for (int t = ...)` tile-reuse loop body."""
    m = re.search(r"for\s*\(\s*int\s+t\s*=", stripped_src)
    if m is None:
        return None
    brace_start = stripped_src.find("{", m.end())
    if brace_start < 0:
        return None
    depth = 0
    for idx in range(brace_start, len(stripped_src)):
        ch = stripped_src[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return stripped_src[m.start() : idx + 1]
    return None


def verify_sm89_kernel_wf(cu_source: str, cert: KernelGuardScheduleCert) -> dict[str, Any]:
    """Fail-closed static KernelGuard WF1-WF5 + zero-header NVRTC verifier (blocks ATK-09)."""
    if cert.gpu_launched:
        raise ScheduleViolationError("Wall W5 violated: Phase-1 CUDA cert must have 0 GPU launches")

    # Zero-header NVRTC 13.0 check
    if re.search(r"^\s*#\s*include\b", cu_source, flags=re.MULTILINE):
        raise ScheduleViolationError(
            "Wall W5 violated: emitted sm_89 kernel must be zero-header (#include forbidden)"
        )

    # Source digest integrity check
    actual_hash = hashlib.sha256(cu_source.encode("utf-8")).hexdigest()
    if actual_hash != cert.source_sha256:
        raise ScheduleViolationError("Kernel source SHA-256 mismatch against schedule cert")

    # WF1: Warp-aligned launch geometry
    if not (
        0 < cert.block_threads <= 1024
        and cert.block_threads % 32 == 0
        and cert.num_tiles > 0
    ):
        raise ScheduleViolationError(
            f"WF1 failed: invalid launch geometry threads={cert.block_threads}, "
            f"num_tiles={cert.num_tiles}"
        )

    # WF2: sm_89 shared-memory capacity
    if cert.shared_bytes > cert.max_shared_bytes:
        raise ScheduleViolationError(
            f"WF2 failed: shared_bytes={cert.shared_bytes} > max={cert.max_shared_bytes}"
        )

    # Strip C/C++ comments so comments cannot forge barriers or false-trip WF3
    stripped_src = re.sub(r"/\*.*?\*/", "", cu_source, flags=re.DOTALL)
    stripped_src = re.sub(r"//[^\n]*", "", stripped_src)

    # WF3: Uniform barrier convergence — no `return` statement inside tile loop before barriers
    loop_body = _extract_outer_tile_loop(stripped_src)
    if loop_body is None:
        raise ScheduleViolationError("WF3 failed: missing tiled reduction loop in CUDA kernel")
    if cert.divergent_return_before_sync or re.search(r"\breturn\b", loop_body):
        raise ScheduleViolationError("WF3 failed: divergent early return before __syncthreads()")

    # WF4 + WF5 source-level barrier count check inside shared-tile reuse loop
    sync_positions = [m.start() for m in re.finditer(r"__syncthreads\s*\(\s*\)\s*;", loop_body)]
    if len(sync_positions) < 2:
        raise ScheduleViolationError(
            f"BUG5/ATK-09 blocked (WF4/WF5): expected >= 2 __syncthreads() barriers "
            f"(RAW + WAR) in shared-tile reuse loop, found {len(sync_positions)}"
        )

    # WF4: Per-tile RAW happens-before
    for st in cert.stages:
        if not (st["t_load"] < st["t_barrier_raw"] < st["t_compute"]):
            raise ScheduleViolationError(
                f"WF4 failed on tile {st['tile']}: RAW ordering violated ({st})"
            )

    # WF5: Cross-tile WAR happens-before
    for idx in range(len(cert.stages) - 1):
        cur = cert.stages[idx]
        nxt = cert.stages[idx + 1]
        if not (cur["t_compute"] < cur["t_barrier_war"] < nxt["t_load"]):
            raise ScheduleViolationError(
                f"BUG5/ATK-09 blocked (WF5): WAR barrier race between tile {idx} "
                f"(t_compute={cur['t_compute']}, t_barrier_war={cur['t_barrier_war']}) "
                f"and tile {idx + 1} (t_load={nxt['t_load']})"
            )

    return {
        "kernel_name": cert.kernel_name,
        "arch": cert.arch,
        "wf1_wf5_passed": True,
        "sync_barriers_in_loop": len(sync_positions),
        "zero_header_nvrtc": True,
        "gpu_launched": False,
        "source_sha256": cert.source_sha256,
    }


def write_static_sm89_bundle(
    out_dir: Path,
    kernel_name: str,
    M: int,
    N: int,
    K: int,
    tile: int = 16,
) -> dict[str, Any]:
    """Emit, verify, and persist static `.cu` + `_cert.json` files (0 B GPU)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cu_src, cert = emit_sm89_tiled_gemm_cu(kernel_name=kernel_name, M=M, N=N, K=K, tile=tile)
    verdict = verify_sm89_kernel_wf(cu_src, cert)
    cu_path = out_dir / f"{kernel_name}.cu"
    cert_path = out_dir / f"{kernel_name}_cert.json"
    cu_path.write_text(cu_src, encoding="utf-8", newline="\n")
    cert_path.write_text(
        json.dumps(cert.to_dict(), indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return {
        "cu_path": str(cu_path),
        "cert_path": str(cert_path),
        "verdict": verdict,
        "cert": cert.to_dict(),
    }
