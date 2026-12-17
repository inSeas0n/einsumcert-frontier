"""EinsumCert v1.0.0 — ctypes Bridge & MSVC VS 2022 Builder for Zero-FMA AVX-512F DLL.

License: MIT (code)
Author: Jordan D. Endres (ORCID 0009-0007-1081-324X)

Loads `artifacts/build/einsumcert_kernels.dll` once and caches the `ctypes.CDLL`
handle at module scope (avoiding Windows `Path.resolve()` hot-path overhead).
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from einsumcert.ir import EinsumError, LayoutViolationError
from einsumcert.layout import TiledLayoutSpec

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_DLL_PATH = _REPO_ROOT / "artifacts" / "build" / "einsumcert_kernels.dll"
_DEFAULT_SRC_PATH = _REPO_ROOT / "csrc" / "einsumcert_kernels.cpp"
_DEFAULT_VCVARS = Path(
    r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools"
    r"\VC\Auxiliary\Build\vcvars64.bat"
)

_CACHED_LIB: ctypes.CDLL | None = None
_CACHED_PATH: str | None = None


def default_dll_path() -> Path:
    env_override = os.environ.get("EINSUMCERT_DLL_PATH")
    if env_override:
        return Path(env_override)
    return _DEFAULT_DLL_PATH


def build_avx512_dll(
    src_path: Path | None = None,
    out_dll: Path | None = None,
    vcvars_bat: Path | None = None,
) -> Path:
    """Compile `csrc/einsumcert_kernels.cpp` into `einsumcert_kernels.dll` (MSVC or g++)."""
    src = src_path or _DEFAULT_SRC_PATH
    dll = out_dll or default_dll_path()
    dll.parent.mkdir(parents=True, exist_ok=True)
    if os.name != "nt":
        compiler = shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            raise EinsumError("No C++20 compiler found (g++/clang++)")
        proc = subprocess.run(
            [
                compiler,
                "-O2",
                "-std=c++20",
                "-ffp-contract=off",
                "-shared",
                "-fPIC",
                str(src),
                "-o",
                str(dll),
            ],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if proc.returncode != 0:
            raise EinsumError(
                f"POSIX C++20 build failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
            )
        return dll
    vcvars = vcvars_bat or _DEFAULT_VCVARS
    if not vcvars.exists():
        raise EinsumError(f"VS 2022 BuildTools vcvars64.bat not found at {vcvars}")
    obj = dll.with_suffix(".obj")

    # Emit a temporary .bat so Windows cmd /c never strips outer quotes around Program Files (x86)
    bat_lines = [
        "@echo off",
        f'call "{vcvars}" >nul',
        (
            f'cl /nologo /O2 /arch:AVX512 /fp:precise /std:c++20 /LD /W3 '
            f'/Fo:"{obj}" "{src}" /Fe:"{dll}"'
        ),
    ]
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".bat", delete=False, encoding="ascii"
    ) as tf:
        tf.write("\r\n".join(bat_lines) + "\r\n")
        bat_path = Path(tf.name)
    try:
        proc = subprocess.run(
            ["cmd", "/c", str(bat_path)],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if proc.returncode != 0:
            raise EinsumError(
                f"MSVC AVX-512F build failed (rc={proc.returncode}):\n"
                f"{proc.stdout}\n{proc.stderr}"
            )
    finally:
        bat_path.unlink(missing_ok=True)
    return dll


def _configure_signatures(lib: ctypes.CDLL) -> None:
    c_i32 = ctypes.c_int32
    c_i64 = ctypes.c_int64
    c_u32 = ctypes.c_uint32
    c_f32 = ctypes.c_float
    c_vp = ctypes.c_void_p

    lib.ec_cpu_supports_avx512f.argtypes = []
    lib.ec_cpu_supports_avx512f.restype = c_i32

    lib.ec_gemm_ref_i64.argtypes = [c_vp, c_vp, c_vp, c_i64, c_i64, c_i64]
    lib.ec_gemm_ref_i64.restype = c_i32

    lib.ec_gemm_ref_f32.argtypes = [c_vp, c_vp, c_vp, c_i64, c_i64, c_i64]
    lib.ec_gemm_ref_f32.restype = c_i32

    lib.ec_gemm_avx512_f32.argtypes = [c_vp, c_vp, c_vp, c_i64, c_i64, c_i64]
    lib.ec_gemm_avx512_f32.restype = c_i32

    lib.ec_batched_gemm_ref_f32.argtypes = [c_vp, c_vp, c_vp, c_i64, c_i64, c_i64, c_i64]
    lib.ec_batched_gemm_ref_f32.restype = c_i32

    lib.ec_batched_gemm_avx512_f32.argtypes = [c_vp, c_vp, c_vp, c_i64, c_i64, c_i64, c_i64]
    lib.ec_batched_gemm_avx512_f32.restype = c_i32

    lib.ec_gemv_ref_f32.argtypes = [c_vp, c_vp, c_vp, c_i64, c_i64]
    lib.ec_gemv_ref_f32.restype = c_i32

    lib.ec_gemv_masked_avx512_f32.argtypes = [c_vp, c_vp, c_vp, c_i64, c_i64]
    lib.ec_gemv_masked_avx512_f32.restype = c_i32

    lib.ec_tiled_layout_pack_f32.argtypes = [
        c_vp, c_vp, c_i64, c_i64, c_i64, c_i64, c_i64, c_i64, c_i64
    ]
    lib.ec_tiled_layout_pack_f32.restype = c_i32

    lib.ec_tiled_layout_unpack_f32.argtypes = [
        c_vp, c_vp, c_i64, c_i64, c_i64, c_i64, c_i64, c_i64, c_i64
    ]
    lib.ec_tiled_layout_unpack_f32.restype = c_i32

    lib.ec_xor_swizzle_u32.argtypes = [
        c_u32, c_u32, c_u32, ctypes.POINTER(c_u32), ctypes.POINTER(c_u32)
    ]
    lib.ec_xor_swizzle_u32.restype = c_i32

    lib.ec_fma_drift_probe_u32.argtypes = [
        c_f32, c_f32, c_f32, ctypes.POINTER(c_u32), ctypes.POINTER(c_u32)
    ]
    lib.ec_fma_drift_probe_u32.restype = None


def load_native_lib(dll_path: Path | None = None) -> ctypes.CDLL:
    """Return cached native DLL handle without repeating Path.resolve() on hot calls."""
    global _CACHED_LIB, _CACHED_PATH
    if dll_path is None and _CACHED_LIB is not None:
        return _CACHED_LIB

    target = dll_path or default_dll_path()
    target_str = str(target)
    if _CACHED_LIB is not None and target_str == _CACHED_PATH:
        return _CACHED_LIB

    if not target.exists():
        raise EinsumError(
            f"Compiled native DLL not found at {target}. Run build_avx512_dll() first."
        )
    lib = ctypes.CDLL(target_str)
    _configure_signatures(lib)
    _CACHED_LIB = lib
    _CACHED_PATH = target_str
    return lib


def cpu_supports_avx512f() -> bool:
    return bool(load_native_lib().ec_cpu_supports_avx512f())


def gemm_ref_i64(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_c = np.ascontiguousarray(a, dtype=np.int64)
    b_c = np.ascontiguousarray(b, dtype=np.int64)
    if a_c.ndim != 2 or b_c.ndim != 2 or a_c.shape[1] != b_c.shape[0]:
        raise EinsumError(f"Invalid int64 GEMM shapes: {a_c.shape} x {b_c.shape}")
    m, k = a_c.shape
    n = b_c.shape[1]
    out = np.empty((m, n), dtype=np.int64)
    rc = load_native_lib().ec_gemm_ref_i64(
        a_c.ctypes.data, b_c.ctypes.data, out.ctypes.data, m, n, k
    )
    if rc != 0:
        raise EinsumError(f"ec_gemm_ref_i64 failed with rc={rc}")
    return out


def gemm_ref_f32(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_c = np.ascontiguousarray(a, dtype=np.float32)
    b_c = np.ascontiguousarray(b, dtype=np.float32)
    if a_c.ndim != 2 or b_c.ndim != 2 or a_c.shape[1] != b_c.shape[0]:
        raise EinsumError(f"Invalid f32 GEMM shapes: {a_c.shape} x {b_c.shape}")
    m, k = a_c.shape
    n = b_c.shape[1]
    out = np.empty((m, n), dtype=np.float32)
    rc = load_native_lib().ec_gemm_ref_f32(
        a_c.ctypes.data, b_c.ctypes.data, out.ctypes.data, m, n, k
    )
    if rc != 0:
        raise EinsumError(f"ec_gemm_ref_f32 failed with rc={rc}")
    return out


def gemm_avx512_f32(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_c = np.ascontiguousarray(a, dtype=np.float32)
    b_c = np.ascontiguousarray(b, dtype=np.float32)
    if a_c.ndim != 2 or b_c.ndim != 2 or a_c.shape[1] != b_c.shape[0]:
        raise EinsumError(f"Invalid AVX-512F GEMM shapes: {a_c.shape} x {b_c.shape}")
    m, k = a_c.shape
    n = b_c.shape[1]
    out = np.empty((m, n), dtype=np.float32)
    rc = load_native_lib().ec_gemm_avx512_f32(
        a_c.ctypes.data, b_c.ctypes.data, out.ctypes.data, m, n, k
    )
    if rc != 0:
        raise EinsumError(f"ec_gemm_avx512_f32 failed with rc={rc}")
    return out


def batched_gemm_ref_f32(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_c = np.ascontiguousarray(a, dtype=np.float32)
    b_c = np.ascontiguousarray(b, dtype=np.float32)
    if (
        a_c.ndim != 3
        or b_c.ndim != 3
        or a_c.shape[0] != b_c.shape[0]
        or a_c.shape[2] != b_c.shape[1]
    ):
        raise EinsumError(f"Invalid batched GEMM shapes: {a_c.shape} x {b_c.shape}")
    batch, m, k = a_c.shape
    n = b_c.shape[2]
    out = np.empty((batch, m, n), dtype=np.float32)
    rc = load_native_lib().ec_batched_gemm_ref_f32(
        a_c.ctypes.data, b_c.ctypes.data, out.ctypes.data, batch, m, n, k
    )
    if rc != 0:
        raise EinsumError(f"ec_batched_gemm_ref_f32 failed with rc={rc}")
    return out


def batched_gemm_avx512_f32(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_c = np.ascontiguousarray(a, dtype=np.float32)
    b_c = np.ascontiguousarray(b, dtype=np.float32)
    if (
        a_c.ndim != 3
        or b_c.ndim != 3
        or a_c.shape[0] != b_c.shape[0]
        or a_c.shape[2] != b_c.shape[1]
    ):
        raise EinsumError(f"Invalid batched AVX-512F GEMM shapes: {a_c.shape} x {b_c.shape}")
    batch, m, k = a_c.shape
    n = b_c.shape[2]
    out = np.empty((batch, m, n), dtype=np.float32)
    rc = load_native_lib().ec_batched_gemm_avx512_f32(
        a_c.ctypes.data, b_c.ctypes.data, out.ctypes.data, batch, m, n, k
    )
    if rc != 0:
        raise EinsumError(f"ec_batched_gemm_avx512_f32 failed with rc={rc}")
    return out


def gemv_ref_f32(a: np.ndarray, x: np.ndarray) -> np.ndarray:
    a_c = np.ascontiguousarray(a, dtype=np.float32)
    x_c = np.ascontiguousarray(x, dtype=np.float32)
    if a_c.ndim != 2 or x_c.ndim != 1 or a_c.shape[1] != x_c.shape[0]:
        raise EinsumError(f"Invalid GEMV shapes: {a_c.shape} x {x_c.shape}")
    m, k = a_c.shape
    out = np.empty((m,), dtype=np.float32)
    rc = load_native_lib().ec_gemv_ref_f32(a_c.ctypes.data, x_c.ctypes.data, out.ctypes.data, m, k)
    if rc != 0:
        raise EinsumError(f"ec_gemv_ref_f32 failed with rc={rc}")
    return out


def gemv_masked_avx512_f32(a: np.ndarray, x: np.ndarray) -> np.ndarray:
    a_c = np.ascontiguousarray(a, dtype=np.float32)
    x_c = np.ascontiguousarray(x, dtype=np.float32)
    if a_c.ndim != 2 or x_c.ndim != 1 or a_c.shape[1] != x_c.shape[0]:
        raise EinsumError(f"Invalid masked AVX-512F GEMV shapes: {a_c.shape} x {x_c.shape}")
    m, k = a_c.shape
    out = np.empty((m,), dtype=np.float32)
    rc = load_native_lib().ec_gemv_masked_avx512_f32(
        a_c.ctypes.data, x_c.ctypes.data, out.ctypes.data, m, k
    )
    if rc != 0:
        raise EinsumError(f"ec_gemv_masked_avx512_f32 failed with rc={rc}")
    return out


def tiled_layout_pack_f32(src: np.ndarray, spec: TiledLayoutSpec) -> np.ndarray:
    s_c = np.ascontiguousarray(src, dtype=np.float32)
    if s_c.shape != (spec.rows, spec.cols):
        raise LayoutViolationError(
            f"Source shape {s_c.shape} != layout ({spec.rows}, {spec.cols})"
        )
    dst = np.empty((spec.buf_len,), dtype=np.float32)
    rc = load_native_lib().ec_tiled_layout_pack_f32(
        s_c.ctypes.data,
        dst.ctypes.data,
        spec.rows,
        spec.cols,
        spec.tile_r,
        spec.tile_c,
        spec.stride_row,
        spec.stride_col,
        spec.buf_len,
    )
    if rc != 0:
        raise LayoutViolationError(f"Native ec_tiled_layout_pack_f32 rejected layout (rc={rc})")
    return dst


def tiled_layout_unpack_f32(buf: np.ndarray, spec: TiledLayoutSpec) -> np.ndarray:
    b_c = np.ascontiguousarray(buf, dtype=np.float32)
    if b_c.ndim != 1 or b_c.shape[0] < spec.buf_len:
        raise LayoutViolationError(
            f"Buffer length {b_c.shape} insufficient for buf_len={spec.buf_len}"
        )
    dst = np.empty((spec.rows, spec.cols), dtype=np.float32)
    rc = load_native_lib().ec_tiled_layout_unpack_f32(
        b_c.ctypes.data,
        dst.ctypes.data,
        spec.rows,
        spec.cols,
        spec.tile_r,
        spec.tile_c,
        spec.stride_row,
        spec.stride_col,
        spec.buf_len,
    )
    if rc != 0:
        raise LayoutViolationError(f"Native ec_tiled_layout_unpack_f32 rejected layout (rc={rc})")
    return dst


def xor_swizzle_u32(bits: int, r: int, c: int) -> tuple[int, int]:
    out_r = ctypes.c_uint32(0)
    out_c = ctypes.c_uint32(0)
    rc = load_native_lib().ec_xor_swizzle_u32(
        bits, r, c, ctypes.byref(out_r), ctypes.byref(out_c)
    )
    if rc != 0:
        raise LayoutViolationError(
            f"Native ec_xor_swizzle_u32 rejected (bits={bits}, r={r}, c={c})"
        )
    return int(out_r.value), int(out_c.value)


def fma_drift_probe_u32(a: float, b: float, c: float) -> dict[str, Any]:
    """Compare raw IEEE-754 uint32 bits of zero-FMA (`a*b + c`) vs hardware `fmaf(a,b,c)`."""
    u_no_fma = ctypes.c_uint32(0)
    u_fma = ctypes.c_uint32(0)
    load_native_lib().ec_fma_drift_probe_u32(
        float(a), float(b), float(c), ctypes.byref(u_no_fma), ctypes.byref(u_fma)
    )
    return {
        "zero_fma_bits": int(u_no_fma.value),
        "fma_bits": int(u_fma.value),
        "drift_detected": int(u_no_fma.value) != int(u_fma.value),
    }
