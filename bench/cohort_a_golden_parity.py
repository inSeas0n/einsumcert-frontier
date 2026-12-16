"""EinsumCert v1.0.0 — Cohort A: 12-Case 3-Way Lean <-> C11/AVX-512F <-> Python Golden Parity.

License: MIT (code)
Author: Jordan D. Endres (ORCID 0009-0007-1081-324X)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from einsumcert.codegen_cuda import write_static_sm89_bundle
from einsumcert.verify import verify_all_golden_vectors

REPO_ROOT = Path(__file__).resolve().parents[1]


def run_cohort_a() -> dict[str, Any]:
    """Run Cohort A 3-way golden parity + emit verified static zero-header sm_89 bundles."""
    parity = verify_all_golden_vectors()

    # Emit 2 static zero-header sm_89 CUDA kernels + KernelGuard WF1-WF5 certs (0 GPU launches)
    sm89_dir = REPO_ROOT / "artifacts" / "emitted_sm89"
    emitted_bundles = [
        write_static_sm89_bundle(
            sm89_dir, kernel_name="einsumcert_gemm_128x128x128", M=128, N=128, K=128, tile=16
        ),
        write_static_sm89_bundle(
            sm89_dir, kernel_name="einsumcert_tail_96x77x120", M=96, N=77, K=120, tile=16
        ),
    ]

    return {
        **parity,
        "static_sm89_bundles": [
            {
                "kernel_name": b["verdict"]["kernel_name"],
                "wf1_wf5_passed": b["verdict"]["wf1_wf5_passed"],
                "zero_header_nvrtc": b["verdict"]["zero_header_nvrtc"],
                "gpu_launched": b["verdict"]["gpu_launched"],
                "source_sha256": b["verdict"]["source_sha256"],
            }
            for b in emitted_bundles
        ],
    }


def main() -> int:
    report = run_cohort_a()
    print(
        f"Cohort A Golden Parity: {report['passed_contractions']}/{report['total_contractions']} "
        f"contractions | layout={report['tiled_layout_8x13_parity']} | "
        f"xor={report['xor_swizzle_3bit_parity']} | "
        f"k120_tail={report['avx512_masked_tail_k120_parity']} | "
        f"kg_sm89={report['kernelguard_sm89_schedule_parity']} | "
        f"reltaylor_bug2={report['reltaylor_bug2_envelope_parity']}"
    )
    print(json.dumps(report["static_sm89_bundles"], indent=2))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
