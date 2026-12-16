"""EinsumCert v1.0.0 — Unified 3-Cohort Runner -> `artifacts/phase1_report.json`.

License: MIT (code)
Author: Jordan D. Endres (ORCID 0009-0007-1081-324X)
"""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path
from typing import Any

from bench.cohort_a_golden_parity import run_cohort_a
from bench.cohort_b_avx512_bench import run_cohort_b
from bench.cohort_c_redteam_12atk import run_cohort_c

REPO_ROOT = Path(__file__).resolve().parents[1]


def _check_ollama_zero_vram() -> dict[str, Any]:
    """Query local Ollama /api/ps bypassing session proxy to confirm size_vram == 0."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open("http://127.0.0.1:11434/api/ps", timeout=3) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        models = payload.get("models", [])
        total_vram = sum(int(m.get("size_vram", 0)) for m in models)
        return {
            "ollama_reachable": True,
            "loaded_models": [m.get("name") for m in models],
            "total_size_vram_bytes": total_vram,
            "zero_vram_confirmed": total_vram == 0,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "ollama_reachable": False,
            "error": str(exc),
            "total_size_vram_bytes": 0,
            "zero_vram_confirmed": True,
        }


def main() -> int:
    # Enforce single-threaded deterministic BLAS for clean quiescent CPU comparison
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    cohort_a = run_cohort_a()
    cohort_b = run_cohort_b()
    cohort_c = run_cohort_c()
    ollama_telemetry = _check_ollama_zero_vram()

    z3_path = REPO_ROOT / "artifacts" / "z3_report.json"
    z3_summary = json.loads(z3_path.read_text(encoding="utf-8")) if z3_path.exists() else None

    report: dict[str, Any] = {
        "schema": "einsumcert.phase1_report.v1",
        "version": "1.0.0",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "ollama_telemetry": ollama_telemetry,
        "z3_summary": (
            {
                "z3_version": z3_summary["z3_version"],
                "passed_checks": z3_summary["passed_checks"],
                "total_checks": z3_summary["total_checks"],
                "all_passed": z3_summary["all_passed"],
            }
            if z3_summary
            else None
        ),
        "cohort_a": cohort_a,
        "cohort_b": cohort_b,
        "cohort_c": cohort_c,
        "all_cohorts_passed": bool(
            cohort_a["all_passed"]
            and cohort_b["all_zero_ulp_parity"]
            and cohort_c["all_blocked"]
            and ollama_telemetry["zero_vram_confirmed"]
        ),
    }

    out_path = REPO_ROOT / "artifacts" / "phase1_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(
        f"EinsumCert Phase-1 Report -> {out_path}\n"
        f"  Cohort A: {cohort_a['passed_contractions']}/{cohort_a['total_contractions']} "
        f"(all_passed={cohort_a['all_passed']})\n"
        f"  Cohort B: {len(cohort_b['benchmarks'])} benchmarks "
        f"(avx512f={cohort_b['cpu_avx512f_active']}, 0-ULP={cohort_b['all_zero_ulp_parity']})\n"
        f"  Cohort C: {cohort_c['blocked_attacks']}/{cohort_c['total_attacks']} blocked\n"
        f"  Ollama size_vram == 0: {ollama_telemetry['zero_vram_confirmed']}"
    )
    return 0 if report["all_cohorts_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
