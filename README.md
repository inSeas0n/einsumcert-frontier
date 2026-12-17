<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg">
    <img alt="einsumcert-frontier — Verified Results Overview" src="assets/hero-light.svg" width="100%">
  </picture>
</p>

<!-- fleet:constellation:start -->
> **[@inSeas0n Research Constellation](https://github.com/inSeas0n)** · [Pillar II · Silicon & ML](https://jordanendres.com/systems) · `Neural & Tensor Compilers` · Related: [`codeccert-frontier`](https://github.com/inSeas0n/codeccert-frontier) · [`dred-egglog`](https://github.com/inSeas0n/dred-egglog) · [`kernelguard-frontier`](https://github.com/inSeas0n/kernelguard-frontier) · [`certflow-frontier`](https://github.com/inSeas0n/certflow-frontier) · [Agent Index](llms.txt) · [Full Catalog](https://github.com/inSeas0n/inSeas0n/blob/main/docs/CATALOG.md)
<!-- fleet:constellation:end -->

> **Preprint (7 pp, CC-BY-4.0):** [Monograph & BibTeX](https://jordanendres.com/papers/einsumcert-frontier) · [Preprint PDF](https://jordanendres.com/papers/einsumcert-frontier.pdf) · TeX in [`paper/`](paper/main.tex)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25314299.svg)](https://doi.org/10.5281/zenodo.25314299)

# EinsumCert v1.0.0 — Proof-Carrying E-Graph Einsum & Tensor-Layout Compiler

**EinsumCert** is a proof-carrying e-graph einsum and tensor-layout compiler unifying **Pure-`Init` Lean `4.37.0` mechanized semantics**, **witnessed contraction-tree equality saturation**, **bijective hierarchical tiled & XOR-swizzled layouts**, **`RelTaylor-FP` outward rational floating-point reassociation envelopes**, **zero-FMA C++20/AVX-512F masked-tail micro-kernels**, **static zero-header `sm_89` CUDA + `KernelGuard` `WF1`–`WF5` DRF schedule emission**, and a **1-line drop-in `einsumcert.einsum(...)` / `contract_expression(...)` shim** (`numpy`, `opt_einsum`-compatible, optional `torch`).

## Verified Phase-1 Receipts (`0 B` GPU)

| Verification Layer | Result | Scope & Artifacts |
| :--- | :---: | :--- |
| **Pure-`Init` Lean `4.37.0` Tower** | **55 / 55** theorems | 5 modules, `0` Mathlib, `0` `sorryAx`, `0` `Classical.choice`, `0` `native_decide` ([VerifyAxioms.lean](lean/VerifyAxioms.lean)) |
| **Failing Lean Negative Controls** | **10 / 10** (`rc = 1`) | Kernel elaboration rejections for `BUG1`–`BUG5` & shape/bounds/trace faults (`lean/neg/neg_01..10.lean`) |
| **Z3 `5.5.0` Symbolic Suite** | **11 / 11** passed | `EC1`–`EC5` (`SAT` anti-vacuity + `UNSAT` negation) + `BUG1`–`BUG5` incl. IEEE-754 `FPSort(8, 24)` (`proofs/symbolic/verify_einsumcert_z3.py`) |
| **Cohort A — 3-Way Golden Parity** | **12 / 12** passed | `Lean 4.37.0 (EmitGoldenVectors.lean) <-> C11 Ref <-> AVX-512F DLL <-> Python Shim` (`artifacts/golden_vectors.json` + `.sha256`) |
| **Cohort B — Quiescent 9800X3D AVX-512F** | **6 / 6** `0.0-ULP` | Up to **69.03 GFLOP/s** zero-FMA (`8.23x` vs C11 ref, `7.05x` vs `opt_einsum`-style, `137.46x` vs `np.einsum(optimize=False)`) |
| **Cohort C — Adversarial Red-Team** | **12 / 12** blocked | `ATK-01..ATK-12` fail-closed across IR, FP32 cancellation, stride/XOR/OOB layouts, tails, FMA drift, WAR races & SHA-256 tamper |
| **Static `sm_89` `KernelGuard` `WF1`–`WF5`** | **2 / 2** bundles | Zero-`#include` NVRTC 13.0 kernels with RAW+WAR `__syncthreads()` certs (`artifacts/emitted_sm89/`, `0` GPU launches) |

## Quick Start (Drop-In Shim)

```python
import numpy as np
import einsumcert

A = np.random.default_rng(0).uniform(-1.0, 1.0, (64, 96)).astype(np.float32)
B = np.random.default_rng(1).uniform(-1.0, 1.0, (96, 96)).astype(np.float32)
C = np.random.default_rng(2).uniform(-1.0, 1.0, (96, 16)).astype(np.float32)

# 1-line drop-in replacement for numpy.einsum with SHA-256 sealed ContractionCert
out, cert = einsumcert.einsum("ai,ij,jb->ab", A, B, C, backend="avx512", return_cert=True)
cert.verify_digest()
print(cert.original_flops, "->", cert.optimized_flops, cert.roundoff_cert["badge"])

# Reusable opt_einsum-style precompiled contraction plan
plan = einsumcert.contract_expression("ai,ij,jb->ab", A.shape, B.shape, C.shape)
out2 = plan(A, B, C)
```

## Cohort B Benchmarks (Ryzen 7 9800X3D, `1T`, Zero-FMA `/fp:precise`, `0 B` GPU)

| ID | Workload | FLOP Drop | AVX-512F GFLOP/s | vs C11 Ref | vs `opt_einsum`-style | vs `np.einsum` (unopt) | C11 ↔ AVX `0.0-ULP` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `B01` | 4-Tensor Chain (`128x128x128x16x128`) | `3.33x` | `30.19` | `4.13x` | `2.21x` | — | `PASS` |
| `B02` | 3-Tensor Chain (`64x64x64x8`) | `4.50x` | `3.79` | `1.24x` | `1.23x` | `50.34x` | `PASS` |
| `B03` | MHA Scores (`4x8x64x64`) | `1.00x` | `42.79` | `4.82x` | `2.54x` | `2.33x` | `PASS` |
| `B04` | Tail GEMM (`96x120x77`) | `1.00x` | `69.03` | `8.23x` | `3.52x` | `3.06x` | `PASS` |
| `B05` | 3-Way Bilinear (`64x96x96x16`) | `2.80x` | `8.50` | `2.03x` | `1.23x` | `137.46x` | `PASS` |
| `B06` | Batched Tail (`16x48x120x13`) | `1.00x` | `39.48` | `5.14x` | `7.05x` | `6.86x` | `PASS` |

*(Honest baseline note: on single-op dense GEMM/MHA `B03`/`B04`/`B06`, `numpy.einsum(..., optimize="greedy")` delegates to hardware-FMA OpenBLAS SGEMM; EinsumCert deliberately disables FMA contraction under `/fp:precise` + `#pragma fp_contract(off)` to guarantee `0.0-ULP` raw IEEE-754 `uint32` parity across C11 and AVX-512F while beating `numpy.einsum(optimize="greedy")` on multi-tensor chain `B01` via precompiled e-graph planning.)*

## Reproduce All Checks Locally

```powershell
$env:CUDA_VISIBLE_DEVICES='-1'
$env:PYTHONUTF8='1'

# 1. Pure-Init Lean 4.37.0 tower + axiom audit + golden vectors + 10/10 neg controls (sequential)
lake -d lean build EinsumCert
lake -d lean env lean -D warningAsError=true -D warn.sorry=true lean/VerifyAxioms.lean

# 2. Z3 symbolic verification (EC1-EC5 + BUG1-BUG5 incl. IEEE-754 FP32)
uv run python proofs/symbolic/verify_einsumcert_z3.py

# 3. Compile zero-FMA AVX-512F DLL (Windows VS 2022 BuildTools)
cmd /c '"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul && cl /nologo /O2 /arch:AVX512 /fp:precise /std:c++20 /LD /W3 /Fo:artifacts\build\einsumcert_kernels.obj csrc\einsumcert_kernels.cpp /Fe:artifacts\build\einsumcert_kernels.dll'

# 4. Run Cohorts A, B, C & full pytest + ruff + ty verification
uv run python -m bench.run_all_cohorts
uv run pytest -v
uv run ruff check .
uv run ty check
```

## Licensing, Provenance & Authorship

- **Author:** Jordan D. Endres (Independent Researcher · ORCID [`0009-0007-1081-324X`](https://orcid.org/0009-0007-1081-324X) · [`jordanendres.com`](https://jordanendres.com))
- **Licenses:** Code (`src/`, `csrc/`, `bench/`, `tests/`) under **MIT** ([LICENSE](LICENSE)); Lean `4.37.0` proofs, Z3 suites, certificates, and golden vectors (`lean/`, `proofs/`, `artifacts/`) under **CC0-1.0** ([LICENSE-DATA-CC0](LICENSE-DATA-CC0)).
- **AI Assistance:** Developed with assistance from **Gemini 4 Neon xHigh**, with every theorem kernel-checked by Lean `4.37.0`, cross-checked by Z3 `5.5.0`, and differentially verified against compiled C++20/AVX-512F binaries and automated test suites.
- **Affiliation Disclaimer:** This work is independent research by Jordan D. Endres and is not affiliated with, endorsed by, sponsored by, or officially connected to Google LLC, Google DeepMind, or Alphabet Inc. Any references to Gemini or Google products denote third-party tools used or evaluated; all trademarks belong to their respective owners.
