"""Tests for the Z3 symbolic verification suite (EC1-EC5 + BUG1-BUG5 incl. FP32)."""

from __future__ import annotations

from proofs.symbolic.verify_einsumcert_z3 import run_all_z3_checks


def test_z3_ec1_to_ec5_and_bug1_to_bug5() -> None:
    report = run_all_z3_checks()
    assert report["total_checks"] == 11
    assert report["passed_checks"] == 11
    assert report["all_passed"] is True

    by_id = {c["check_id"]: c for c in report["checks"]}
    for law_id in ("EC1", "EC2", "EC3a", "EC3b", "EC4", "EC5"):
        assert by_id[law_id]["anti_vacuity"] == "sat"
        assert by_id[law_id]["verification"] == "unsat"
    for bug_id in ("BUG1", "BUG2", "BUG3", "BUG4", "BUG5"):
        assert by_id[bug_id]["verification"] == "sat"
    assert by_id["BUG2"]["witness"]["abs_drift"] == 1.0
    assert by_id["BUG3"]["witness"]["aliased_offset"] == 24
