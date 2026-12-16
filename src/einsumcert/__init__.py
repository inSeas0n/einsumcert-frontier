"""EinsumCert v1.0.0 — Proof-Carrying E-Graph Einsum & Tensor-Layout Compiler.

License: MIT (code), CC0-1.0 (formal proofs & golden vectors)
Author: Jordan D. Endres (ORCID 0009-0007-1081-324X)
"""

from einsumcert.codegen_avx512 import (
    batched_gemm_avx512_f32,
    batched_gemm_ref_f32,
    build_avx512_dll,
    cpu_supports_avx512f,
    fma_drift_probe_u32,
    gemm_avx512_f32,
    gemm_ref_f32,
    gemm_ref_i64,
    gemv_masked_avx512_f32,
    gemv_ref_f32,
)
from einsumcert.codegen_cuda import (
    KernelGuardScheduleCert,
    emit_sm89_tiled_gemm_cu,
    verify_sm89_kernel_wf,
    write_static_sm89_bundle,
)
from einsumcert.egraph import (
    EGraphSaturationResult,
    RewriteWitnessStep,
    build_greedy_plan,
    check_hadamard_factorization_guard,
    saturate_contraction_egraph,
    verify_rewrite_trace,
)
from einsumcert.ir import (
    AxisDim,
    CertificateTamperError,
    ContractExpr,
    ContractionCert,
    EinsumError,
    ExpandCollapseError,
    ExpandExpr,
    InvalidRewriteError,
    LayoutViolationError,
    LeafExpr,
    ParsedEinsum,
    PermuteExpr,
    ScheduleViolationError,
    ShapeMap,
    ShapeMismatchError,
    TensorExpr,
    collapse_expand_axis,
    expr_flop_cost,
    parse_einsum_subscripts,
)
from einsumcert.layout import (
    TiledLayoutSpec,
    XorSwizzleSpec,
    solve_tiled_layout,
    verify_tiled_layout,
    verify_xor_swizzle,
)
from einsumcert.roundoff import (
    RoundoffEnvelopeCert,
    analyze_reassociation_envelope,
    check_fp32_cancellation_pair,
    higham_gamma_rational,
)
from einsumcert.shim import ContractExpression, contract_expression, einsum
from einsumcert.verify import verify_all_golden_vectors, verify_golden_sha256

__version__ = "1.0.0"

__all__ = [
    "AxisDim",
    "CertificateTamperError",
    "ContractExpr",
    "ContractExpression",
    "ContractionCert",
    "EGraphSaturationResult",
    "EinsumError",
    "ExpandCollapseError",
    "ExpandExpr",
    "InvalidRewriteError",
    "KernelGuardScheduleCert",
    "LayoutViolationError",
    "LeafExpr",
    "ParsedEinsum",
    "PermuteExpr",
    "RewriteWitnessStep",
    "RoundoffEnvelopeCert",
    "ScheduleViolationError",
    "ShapeMap",
    "ShapeMismatchError",
    "TensorExpr",
    "TiledLayoutSpec",
    "XorSwizzleSpec",
    "__version__",
    "analyze_reassociation_envelope",
    "batched_gemm_avx512_f32",
    "batched_gemm_ref_f32",
    "build_avx512_dll",
    "build_greedy_plan",
    "check_fp32_cancellation_pair",
    "check_hadamard_factorization_guard",
    "collapse_expand_axis",
    "contract_expression",
    "cpu_supports_avx512f",
    "einsum",
    "emit_sm89_tiled_gemm_cu",
    "expr_flop_cost",
    "fma_drift_probe_u32",
    "gemm_avx512_f32",
    "gemm_ref_f32",
    "gemm_ref_i64",
    "gemv_masked_avx512_f32",
    "gemv_ref_f32",
    "higham_gamma_rational",
    "parse_einsum_subscripts",
    "saturate_contraction_egraph",
    "solve_tiled_layout",
    "verify_all_golden_vectors",
    "verify_golden_sha256",
    "verify_rewrite_trace",
    "verify_sm89_kernel_wf",
    "verify_tiled_layout",
    "verify_xor_swizzle",
    "write_static_sm89_bundle",
]
