"""Tests for Cohort A (12/12 golden parity) and Cohort C (12/12 red-team attacks)."""

from __future__ import annotations

from bench.cohort_a_golden_parity import run_cohort_a
from bench.cohort_c_redteam_12atk import run_cohort_c


def test_cohort_a_all_passed() -> None:
    res = run_cohort_a()
    assert res["all_passed"] is True
    assert res["passed_contractions"] == 12
    assert len(res["static_sm89_bundles"]) == 2
    assert all(b["wf1_wf5_passed"] and not b["gpu_launched"] for b in res["static_sm89_bundles"])


def test_cohort_c_all_12_attacks_blocked() -> None:
    res = run_cohort_c()
    assert res["total_attacks"] == 12
    assert res["blocked_attacks"] == 12
    assert res["all_blocked"] is True
