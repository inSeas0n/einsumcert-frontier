"""Pytest fixtures and strictly 0-B-GPU single-threaded BLAS environment locks."""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HIPPO_TELEMETRY"] = "0"
os.environ["CONNECTOME_DISABLE_LEDGER"] = "1"
os.environ["PYTHONUTF8"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
