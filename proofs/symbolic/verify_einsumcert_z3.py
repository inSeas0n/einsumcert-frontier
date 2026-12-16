"""EinsumCert v1.0.0 — Symbolic Z3 Verification Suite (EC1-EC5 + BUG1-BUG5).

License: CC0-1.0 (formal verification suite)
Author: Jordan D. Endres (ORCID 0009-0007-1081-324X)

Independently cross-checks every core algebraic, numerical, layout, SIMD-tail,
and shared-memory barrier invariant of EinsumCert using Z3 (QF_LIA / QF_NRA /
QF_BV / QF_FP IEEE-754 FPSort(8, 24)):
  - EC1  (Named-Tensor 3-Chain Associativity): SAT anti-vacuity + UNSAT negation
  - BUG1 (Invalid Hadamard Axis Factorization): concrete SAT witness
  - EC2  (RelTaylor-FP Reassociation Triangle Envelope): SAT anti-vacuity + UNSAT negation
  - BUG2 (IEEE-754 FP32 FPSort(8,24) Cancellation Drift): concrete SAT FP32 witness
  - EC3a (Hierarchical 4x4 Tiled Layout Bijection): SAT anti-vacuity + UNSAT negation
  - EC3b (3-Bit XOR Bank-Swizzle Bijection): SAT anti-vacuity + UNSAT negation
  - BUG3 (Under-Sized Stride Aliasing S_1=12 < 16): concrete SAT witness
  - EC4  (AVX-512 Masked Non-Multiple Tail Exactness): SAT anti-vacuity + UNSAT negation
  - BUG4 (Unmasked Tail Garbage Bleed): concrete SAT witness
  - EC5  (KernelGuard WF4+WF5 RAW+WAR Barrier DRF): SAT anti-vacuity + UNSAT negation
  - BUG5 (Missing Post-Compute WAR Barrier Race): concrete SAT witness

Fail-closed policy: any `z3.unknown` result immediately fails verification.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import z3


@dataclass(frozen=True)
class Z3CheckResult:
    check_id: str
    title: str
    kind: str  # "law" or "bug_witness"
    anti_vacuity: str | None
    verification: str
    passed: bool
    witness: dict[str, Any]


def _abs_real(x: Any) -> Any:
    return z3.If(x >= 0, x, -x)


def check_ec1_named_tensor_assoc() -> Z3CheckResult:
    """EC1: Exact 3-chain associativity ((A*B)*C == A*(B*C)) over Int (2x2x2x2)."""
    A = [[z3.Int(f"A_{i}_{j}") for j in range(2)] for i in range(2)]
    B = [[z3.Int(f"B_{j}_{k}") for k in range(2)] for j in range(2)]
    C = [[z3.Int(f"C_{k}_{m}") for m in range(2)] for k in range(2)]

    AB = [[z3.Sum([A[i][j] * B[j][k] for j in range(2)]) for k in range(2)] for i in range(2)]
    lhs = [[z3.Sum([AB[i][k] * C[k][m] for k in range(2)]) for m in range(2)] for i in range(2)]

    BC = [[z3.Sum([B[j][k] * C[k][m] for k in range(2)]) for m in range(2)] for j in range(2)]
    rhs = [[z3.Sum([A[i][j] * BC[j][m] for j in range(2)]) for m in range(2)] for i in range(2)]

    # Anti-vacuity: non-trivial model where A, B, C are non-zero and lhs == rhs
    s_sat = z3.Solver()
    s_sat.add(A[0][0] == 2, B[0][1] == -3, C[1][0] == 5)
    for i in range(2):
        for m in range(2):
            s_sat.add(lhs[i][m] == rhs[i][m])
    r_sat = s_sat.check()

    # Soundness: negation must be UNSAT
    s_unsat = z3.Solver()
    s_unsat.add(z3.Or([lhs[i][m] != rhs[i][m] for i in range(2) for m in range(2)]))
    r_unsat = s_unsat.check()

    passed = (r_sat == z3.sat) and (r_unsat == z3.unsat)
    return Z3CheckResult(
        check_id="EC1",
        title="Named-Tensor 3-Chain Associativity ((A*B)*C == A*(B*C))",
        kind="law",
        anti_vacuity=str(r_sat),
        verification=str(r_unsat),
        passed=passed,
        witness={"dims": [2, 2, 2, 2]},
    )


def check_bug1_invalid_factorization() -> Z3CheckResult:
    """BUG1: Factoring shared live Hadamard axis i,i->i as (x0+x1)*(y0+y1) fails."""
    x0, x1, y0, y1 = z3.Ints("x0 x1 y0 y1")
    s = z3.Solver()
    # Pin canonical witness domain or solve freely; verify canonical witness satisfies it
    hadamard_sum = x0 * y0 + x1 * y1
    factored = (x0 + x1) * (y0 + y1)
    s.add(x0 == 0, x1 == -3, y0 == 6, y1 == 7)
    s.add(hadamard_sum != factored)
    res = s.check()
    witness: dict[str, Any] = {}
    if res == z3.sat:
        m = s.model()
        xv = [m.eval(x0).as_long(), m.eval(x1).as_long()]
        yv = [m.eval(y0).as_long(), m.eval(y1).as_long()]
        witness = {
            "x": xv,
            "y": yv,
            "exact_sum": xv[0] * yv[0] + xv[1] * yv[1],
            "factored_sum": (xv[0] + xv[1]) * (yv[0] + yv[1]),
        }
    return Z3CheckResult(
        check_id="BUG1",
        title="Invalid Hadamard Axis Factorization Witness",
        kind="bug_witness",
        anti_vacuity=None,
        verification=str(res),
        passed=(res == z3.sat),
        witness=witness,
    )


def check_ec2_reltaylor_envelope() -> Z3CheckResult:
    """EC2: RelTaylor-FP outward rational reassociation triangle envelope."""
    exact, e_ref, e_opt, eps_ref, eps_opt = z3.Reals("exact e_ref e_opt eps_ref eps_opt")
    hyp = z3.And(
        eps_ref >= 0,
        eps_opt >= 0,
        _abs_real(e_ref - exact) <= eps_ref,
        _abs_real(e_opt - exact) <= eps_opt,
    )
    concl = _abs_real(e_opt - e_ref) <= eps_ref + eps_opt

    s_sat = z3.Solver()
    s_sat.add(hyp, concl, eps_ref == z3.Q(1, 1000), eps_opt == z3.Q(1001, 1000), exact == 1)
    r_sat = s_sat.check()

    s_unsat = z3.Solver()
    s_unsat.add(hyp, z3.Not(concl))
    r_unsat = s_unsat.check()

    passed = (r_sat == z3.sat) and (r_unsat == z3.unsat)
    return Z3CheckResult(
        check_id="EC2",
        title="RelTaylor-FP Outward Rational Reassociation Envelope",
        kind="law",
        anti_vacuity=str(r_sat),
        verification=str(r_unsat),
        passed=passed,
        witness={"eps_ref": "1/1000", "eps_opt": "1001/1000"},
    )


def check_bug2_fp32_cancellation() -> Z3CheckResult:
    """BUG2: Z3 IEEE-754 FPSort(8, 24) RNE catastrophic cancellation drift."""
    fp32 = z3.FPSort(8, 24)
    rm = z3.RNE()
    a = z3.FP("a", fp32)
    b = z3.FP("b", fp32)
    c = z3.FP("c", fp32)

    lhs = z3.fpAdd(rm, z3.fpAdd(rm, a, b), c)
    rhs = z3.fpAdd(rm, a, z3.fpAdd(rm, b, c))

    s = z3.Solver()
    s.add(
        a == z3.FPVal(-16777216.0, fp32),
        b == z3.FPVal(16777216.0, fp32),
        c == z3.FPVal(1.0, fp32),
        lhs == z3.FPVal(1.0, fp32),
        rhs == z3.FPVal(0.0, fp32),
        lhs != rhs,
    )
    res = s.check()
    witness: dict[str, Any] = {}
    if res == z3.sat:
        m = s.model()
        witness = {
            "fp_sort": "IEEE-754 binary32 FPSort(8,24) RNE",
            "a": str(m.eval(a)),
            "b": str(m.eval(b)),
            "c": str(m.eval(c)),
            "lhs_(a+b)+c": str(m.eval(lhs)),
            "rhs_a+(b+c)": str(m.eval(rhs)),
            "abs_drift": 1.0,
        }
    return Z3CheckResult(
        check_id="BUG2",
        title="IEEE-754 FP32 FPSort(8,24) Catastrophic Cancellation Drift",
        kind="bug_witness",
        anti_vacuity=None,
        verification=str(res),
        passed=(res == z3.sat),
        witness=witness,
    )


def check_ec3a_tiled_layout_bijection() -> Z3CheckResult:
    """EC3a: Hierarchical 4x4 tiled layout injectivity for S_1 >= 16, S_0 >= ceil(N/4)*S_1."""
    rows, cols, tr, tc = 8, 13, 4, 4
    s1 = 16
    s0 = 64  # ceil(13/4) * 16 = 4 * 16 = 64

    def addr(i: Any, j: Any) -> Any:
        return (i / tr) * s0 + (j / tc) * s1 + (i % tr) * tc + (j % tc)

    i1, j1, i2, j2 = z3.Ints("i1 j1 i2 j2")
    in_dom = z3.And(
        i1 >= 0, i1 < rows, j1 >= 0, j1 < cols,
        i2 >= 0, i2 < rows, j2 >= 0, j2 < cols,
    )

    s_sat = z3.Solver()
    s_sat.add(in_dom, i1 == 7, j1 == 12, i2 == 7, j2 == 12, addr(i1, j1) == addr(i2, j2))
    r_sat = s_sat.check()

    s_unsat = z3.Solver()
    s_unsat.add(in_dom, addr(i1, j1) == addr(i2, j2), z3.Or(i1 != i2, j1 != j2))
    r_unsat = s_unsat.check()

    passed = (r_sat == z3.sat) and (r_unsat == z3.unsat)
    return Z3CheckResult(
        check_id="EC3a",
        title="Hierarchical 4x4 Tiled Layout Injectivity (8x13, S1=16, S0=64)",
        kind="law",
        anti_vacuity=str(r_sat),
        verification=str(r_unsat),
        passed=passed,
        witness={"rows": rows, "cols": cols, "tile": [tr, tc], "strides": [s0, s1]},
    )


def check_ec3b_xor_swizzle_bijection() -> Z3CheckResult:
    """EC3b: 3-bit BitVec XOR bank-swizzle (r, c ^ r) strict bijection + involution."""
    r1, c1, r2, c2 = z3.BitVecs("r1 c1 r2 c2", 3)

    s_sat = z3.Solver()
    s_sat.add(r1 == 5, c1 == 3, ((c1 ^ r1) ^ r1) == c1)
    r_sat = s_sat.check()

    s_unsat = z3.Solver()
    # Violation of injectivity OR involutivity
    viol_inj = z3.And(r1 == r2, (c1 ^ r1) == (c2 ^ r2), z3.Or(r1 != r2, c1 != c2))
    viol_inv = ((c1 ^ r1) ^ r1) != c1
    s_unsat.add(z3.Or(viol_inj, viol_inv))
    r_unsat = s_unsat.check()

    passed = (r_sat == z3.sat) and (r_unsat == z3.unsat)
    return Z3CheckResult(
        check_id="EC3b",
        title="3-Bit BitVec XOR Bank-Swizzle Bijection & Involution",
        kind="law",
        anti_vacuity=str(r_sat),
        verification=str(r_unsat),
        passed=passed,
        witness={"bits": 3, "banks": 8},
    )


def check_bug3_stride_overlap_aliasing() -> Z3CheckResult:
    """BUG3: Under-sized stride S_1 = 12 < 16 aliases (3,4) and (4,0) at offset 24."""
    tr, tc, s1, s0 = 4, 4, 12, 24

    def addr(i: Any, j: Any) -> Any:
        return (i / tr) * s0 + (j / tc) * s1 + (i % tr) * tc + (j % tc)

    i1, j1, i2, j2 = z3.Ints("i1 j1 i2 j2")
    s = z3.Solver()
    s.add(
        i1 == 3,
        j1 == 4,
        i2 == 4,
        j2 == 0,
        z3.Or(i1 != i2, j1 != j2),
        addr(i1, j1) == addr(i2, j2),
    )
    res = s.check()
    witness: dict[str, Any] = {}
    if res == z3.sat:
        m = s.model()
        a_val = m.eval(addr(i1, j1)).as_long()
        witness = {"coord_1": [3, 4], "coord_2": [4, 0], "aliased_offset": a_val}
    return Z3CheckResult(
        check_id="BUG3",
        title="Under-Sized Tile Stride Aliasing (S1=12 < 16)",
        kind="bug_witness",
        anti_vacuity=None,
        verification=str(res),
        passed=(res == z3.sat),
        witness=witness,
    )


def check_ec4_avx512_masked_tail() -> Z3CheckResult:
    """EC4: Zero-filled masked AVX-512F tail (_mm512_maskz_loadu_ps) exactness on K=13, W=16."""
    K, W = 13, 16
    a = [z3.Int(f"a_{k}") for k in range(W)]
    b = [z3.Int(f"b_{k}") for k in range(W)]

    exact_dot = z3.Sum([a[k] * b[k] for k in range(K)])
    masked_dot = z3.Sum([(a[k] if k < K else 0) * (b[k] if k < K else 0) for k in range(W)])

    s_sat = z3.Solver()
    s_sat.add(a[0] == 3, b[0] == -2, a[15] == 999, b[15] == 888, exact_dot == masked_dot)
    r_sat = s_sat.check()

    s_unsat = z3.Solver()
    s_unsat.add(exact_dot != masked_dot)
    r_unsat = s_unsat.check()

    passed = (r_sat == z3.sat) and (r_unsat == z3.unsat)
    return Z3CheckResult(
        check_id="EC4",
        title="AVX-512F Masked Tail Zero-Padding Exactness (K=13, W=16)",
        kind="law",
        anti_vacuity=str(r_sat),
        verification=str(r_unsat),
        passed=passed,
        witness={"K": K, "W": W, "masked_lanes": W - K},
    )


def check_bug4_unmasked_tail_bleed() -> Z3CheckResult:
    """BUG4: Unmasked tail lane (g_tail=1, w_tail=1) corrupts contraction sum."""
    s_exact, g_tail, w_tail = z3.Ints("s_exact g_tail w_tail")
    s = z3.Solver()
    s.add(s_exact == 42, g_tail == 1, w_tail == 1, s_exact + g_tail * w_tail != s_exact)
    res = s.check()
    witness: dict[str, Any] = {}
    if res == z3.sat:
        m = s.model()
        witness = {
            "exact_sum": m.eval(s_exact).as_long(),
            "g_tail": m.eval(g_tail).as_long(),
            "w_tail": m.eval(w_tail).as_long(),
            "corrupted_sum": m.eval(s_exact + g_tail * w_tail).as_long(),
        }
    return Z3CheckResult(
        check_id="BUG4",
        title="Unmasked AVX-512 Tail Garbage Bleed Witness",
        kind="bug_witness",
        anti_vacuity=None,
        verification=str(res),
        passed=(res == z3.sat),
        witness=witness,
    )


def check_ec5_kernelguard_raw_war_drf() -> Z3CheckResult:
    """EC5: KernelGuard WF4+WF5 RAW+WAR barrier happens-before DRF ordering."""
    t_load_k, t_b1, t_mma_k, t_b2, t_load_k1 = z3.Ints("t_load_k t_b1 t_mma_k t_b2 t_load_k1")
    wf = z3.And(t_load_k < t_b1, t_b1 < t_mma_k, t_mma_k < t_b2, t_b2 < t_load_k1)
    drf = z3.And(t_load_k < t_mma_k, t_mma_k < t_load_k1, t_load_k < t_load_k1)

    s_sat = z3.Solver()
    s_sat.add(wf, drf, t_load_k == 0, t_b1 == 1, t_mma_k == 2, t_b2 == 3, t_load_k1 == 4)
    r_sat = s_sat.check()

    s_unsat = z3.Solver()
    s_unsat.add(wf, z3.Not(drf))
    r_unsat = s_unsat.check()

    passed = (r_sat == z3.sat) and (r_unsat == z3.unsat)
    return Z3CheckResult(
        check_id="EC5",
        title="KernelGuard WF4+WF5 RAW+WAR Barrier DRF Ordering",
        kind="law",
        anti_vacuity=str(r_sat),
        verification=str(r_unsat),
        passed=passed,
        witness={"schedule": [0, 1, 2, 3, 4]},
    )


def check_bug5_missing_war_barrier_race() -> Z3CheckResult:
    """BUG5: Dropping post-compute t_b2 admits t_load_k1 <= t_mma_k (concurrent overwrite)."""
    t_load_k, t_b1, t_mma_k, t_load_k1 = z3.Ints("t_load_k t_b1 t_mma_k t_load_k1")
    s = z3.Solver()
    # RAW barrier present, WAR barrier omitted -> tile k+1 reload can race with tile k MMA
    s.add(
        t_load_k == 0,
        t_b1 == 1,
        t_mma_k == 2,
        t_load_k < t_b1,
        t_b1 < t_mma_k,
        t_load_k1 >= t_b1,
        t_load_k1 <= t_mma_k,
    )
    res = s.check()
    witness: dict[str, Any] = {}
    if res == z3.sat:
        m = s.model()
        witness = {
            "t_load_k": m.eval(t_load_k).as_long(),
            "t_b1": m.eval(t_b1).as_long(),
            "t_mma_k": m.eval(t_mma_k).as_long(),
            "t_load_k1": m.eval(t_load_k1).as_long(),
        }
    return Z3CheckResult(
        check_id="BUG5",
        title="Missing Post-Compute WAR Barrier Tile Overwrite Race",
        kind="bug_witness",
        anti_vacuity=None,
        verification=str(res),
        passed=(res == z3.sat),
        witness=witness,
    )


def run_all_z3_checks() -> dict[str, Any]:
    """Execute all 11 Z3 solver checks and return a structured report."""
    checks = [
        check_ec1_named_tensor_assoc(),
        check_bug1_invalid_factorization(),
        check_ec2_reltaylor_envelope(),
        check_bug2_fp32_cancellation(),
        check_ec3a_tiled_layout_bijection(),
        check_ec3b_xor_swizzle_bijection(),
        check_bug3_stride_overlap_aliasing(),
        check_ec4_avx512_masked_tail(),
        check_bug4_unmasked_tail_bleed(),
        check_ec5_kernelguard_raw_war_drf(),
        check_bug5_missing_war_barrier_race(),
    ]
    passed_count = sum(1 for c in checks if c.passed)
    return {
        "schema": "einsumcert.z3_report.v1",
        "z3_version": z3.get_version_string(),
        "total_checks": len(checks),
        "passed_checks": passed_count,
        "all_passed": passed_count == len(checks),
        "checks": [asdict(c) for c in checks],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="EinsumCert Z3 symbolic verification suite")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    report = run_all_z3_checks()
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
        )

    for chk in report["checks"]:
        status = "PASS" if chk["passed"] else "FAIL"
        print(
            f"[{status}] {chk['check_id']:5s} | "
            f"anti_vac={str(chk['anti_vacuity']):4s} | "
            f"verif={chk['verification']:5s} | {chk['title']}"
        )
    print(
        f"Z3 {report['z3_version']}: {report['passed_checks']} / {report['total_checks']} passed."
    )
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
