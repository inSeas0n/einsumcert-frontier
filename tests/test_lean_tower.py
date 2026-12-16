"""Sequential Pure-Init Lean 4.37.0 proof tower, axiom audit & 10/10 negative control tests."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
LEAN_DIR = REPO_ROOT / "lean"


def _find_lake() -> str:
    found = shutil.which("lake")
    if found:
        return found
    elan_lake = Path.home() / ".elan" / "bin" / "lake.exe"
    if elan_lake.exists():
        return str(elan_lake)
    elan_lake_posix = Path.home() / ".elan" / "bin" / "lake"
    if elan_lake_posix.exists():
        return str(elan_lake_posix)
    raise RuntimeError("`lake` executable not found on PATH or in ~/.elan/bin")


def test_lean_lexical_hygiene() -> None:
    """Confirm 0 Mathlib, 0 sorry, 0 native_decide, 0 bv_decide, 0 grind in core tower."""
    toolchain = (LEAN_DIR / "lean-toolchain").read_text(encoding="utf-8").strip()
    assert toolchain == "leanprover/lean4:v4.37.0"

    lakefile = (LEAN_DIR / "lakefile.toml").read_text(encoding="utf-8")
    assert "mathlib" not in lakefile.lower()

    forbidden = re.compile(r"\b(sorry|admit|native_decide|bv_decide|grind)\b")
    lean_files = sorted((LEAN_DIR / "EinsumCert").glob("*.lean"))
    assert len(lean_files) == 5
    for lf in lean_files:
        text = lf.read_text(encoding="utf-8")
        # Strip block and line comments before lexical scan
        clean = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
        clean = re.sub(r"--[^\n]*", "", clean)
        assert forbidden.search(clean) is None, f"Forbidden token in {lf.name}"


def test_lean_tower_sequential_build_axioms_and_neg_controls() -> None:
    """Run lake build -> VerifyAxioms.lean -> 10/10 neg controls strictly sequentially."""
    lake = _find_lake()

    # 1. Build 5-module Pure-Init library
    build_proc = subprocess.run(
        [lake, "-d", str(LEAN_DIR), "build", "EinsumCert"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert build_proc.returncode == 0, (
        f"lake build failed:\n{build_proc.stdout}\n{build_proc.stderr}"
    )

    # 2. Audit all public axioms
    ax_proc = subprocess.run(
        [
            lake,
            "-d",
            str(LEAN_DIR),
            "env",
            "lean",
            "-D",
            "warningAsError=true",
            "-D",
            "warn.sorry=true",
            str(LEAN_DIR / "VerifyAxioms.lean"),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    combined_ax = ax_proc.stdout + "\n" + ax_proc.stderr
    assert ax_proc.returncode == 0, f"VerifyAxioms failed:\n{combined_ax}"
    for bad in ("sorryAx", "Classical.choice", "Lean.ofReduceBool", "Lean.trustCompiler"):
        assert bad not in combined_ax, f"Forbidden axiom {bad} found:\n{combined_ax}"
    thm_lines = [ln for ln in combined_ax.splitlines() if ln.startswith("'EinsumCert.")]
    assert len(thm_lines) == 55

    # 3. All 10 negative controls must fail strictly with rc == 1
    neg_files = sorted((LEAN_DIR / "neg").glob("neg_*.lean"))
    assert len(neg_files) == 10
    for nf in neg_files:
        neg_proc = subprocess.run(
            [
                lake,
                "-d",
                str(LEAN_DIR),
                "env",
                "lean",
                "-D",
                "warningAsError=true",
                "-D",
                "warn.sorry=true",
                str(nf),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        assert neg_proc.returncode == 1, (
            f"Negative control {nf.name} unexpectedly exited rc={neg_proc.returncode}"
        )
        assert "error:" in (neg_proc.stdout + neg_proc.stderr)
