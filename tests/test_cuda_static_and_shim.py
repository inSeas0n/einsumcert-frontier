"""Tests for static zero-header sm_89 KernelGuard WF1-WF5 emitter and drop-in shim."""

from __future__ import annotations

import numpy as np
import pytest

from einsumcert.codegen_cuda import emit_sm89_tiled_gemm_cu, verify_sm89_kernel_wf
from einsumcert.ir import ScheduleViolationError
from einsumcert.shim import contract_expression, einsum


def test_static_sm89_kernel_wf1_wf5_pass_and_zero_gpu() -> None:
    cu_src, cert = emit_sm89_tiled_gemm_cu("test_sm89_gemm", M=64, N=64, K=64, tile=16)
    assert "#include" not in cu_src
    assert cert.gpu_launched is False
    verdict = verify_sm89_kernel_wf(cu_src, cert)
    assert verdict["wf1_wf5_passed"] is True
    assert verdict["sync_barriers_in_loop"] == 2
    assert verdict["gpu_launched"] is False


def test_static_sm89_rejects_missing_war_barrier_and_include() -> None:
    bad_cu, bad_cert = emit_sm89_tiled_gemm_cu(
        "bad_sm89", M=64, N=64, K=64, tile=16, omit_war_barrier_for_redteam=True
    )
    with pytest.raises(ScheduleViolationError):
        verify_sm89_kernel_wf(bad_cu, bad_cert)

    cu_src, cert = emit_sm89_tiled_gemm_cu("hdr_test", M=32, N=32, K=32, tile=16)
    with pytest.raises(ScheduleViolationError):
        verify_sm89_kernel_wf("#include <cuda_fp16.h>\n" + cu_src, cert)


def test_drop_in_shim_and_contract_expression() -> None:
    rng = np.random.default_rng(123)
    a = rng.uniform(-1.0, 1.0, size=(6, 10)).astype(np.float32)
    b = rng.uniform(-1.0, 1.0, size=(10, 8)).astype(np.float32)
    c = rng.uniform(-1.0, 1.0, size=(8, 3)).astype(np.float32)

    expr = contract_expression(
        "ij,jk,kl->il", a.shape, b.shape, c.shape, backend="avx512", emit_cuda_cert=True
    )
    out, cert = expr(a, b, c, return_cert=True)
    cert.verify_digest()
    assert cert.cuda_schedule_cert is not None
    assert cert.cuda_schedule_cert["gpu_launched"] is False
    expected = np.einsum("ij,jk,kl->il", a, b, c, optimize="greedy")
    assert np.allclose(out, expected, atol=1e-4)

    # 1-line einsum() drop-in
    direct = einsum("ij,jk->ik", a, b, backend="avx512")
    assert np.allclose(direct, a @ b, atol=1e-4)
