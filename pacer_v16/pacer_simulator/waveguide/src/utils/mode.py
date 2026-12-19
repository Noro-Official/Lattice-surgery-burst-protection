"""
Authenticity/strict mode utilities and thread pinning helpers.

Policy
- WG_AUTHENTIC=1 (env) or explicit --strict flag should enable strict mode.
- In strict mode, no silent defaults: required config keys must be present and schema validation must run.
- Also pin BLAS/OpenMP threads to 1 and record env into parquet metadata.
"""

from __future__ import annotations

import os
from typing import Dict


def apply_require_authentic_env() -> None:
    """Set authenticity env guard and disable any WG_*_STUB toggles."""

    os.environ["WG_REQUIRE_AUTHENTIC"] = "1"
    for key in list(os.environ.keys()):
        if key.startswith("WG_") and key.endswith("_STUB"):
            os.environ[key] = "0"


def is_strict() -> bool:
    v = os.environ.get("WG_AUTHENTIC", "0").strip().lower()
    return v in ("1", "true", "yes", "on")


def enable_strict_env() -> None:
    os.environ["WG_AUTHENTIC"] = "1"


def ensure_threads_pinned() -> Dict[str, str]:
    """Pin common BLAS/OpenMP env vars to 1 if unset; return snapshot of thread env."""
    env = os.environ
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env.setdefault(k, "1")
    return {
        "OMP_NUM_THREADS": env.get("OMP_NUM_THREADS", ""),
        "OPENBLAS_NUM_THREADS": env.get("OPENBLAS_NUM_THREADS", ""),
        "MKL_NUM_THREADS": env.get("MKL_NUM_THREADS", ""),
        "NUMEXPR_NUM_THREADS": env.get("NUMEXPR_NUM_THREADS", ""),
    }


def thread_env_snapshot() -> Dict[str, str]:
    env = os.environ
    return {
        "OMP_NUM_THREADS": env.get("OMP_NUM_THREADS", ""),
        "OPENBLAS_NUM_THREADS": env.get("OPENBLAS_NUM_THREADS", ""),
        "MKL_NUM_THREADS": env.get("MKL_NUM_THREADS", ""),
        "NUMEXPR_NUM_THREADS": env.get("NUMEXPR_NUM_THREADS", ""),
    }


def assert_threads_one() -> None:
    env = thread_env_snapshot()
    bad = []
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        v = str(env.get(k, ""))
        if v not in ("1", ""):
            bad.append(f"{k}={v}")
    if bad:
        raise RuntimeError("Numerics thread policy violated (expect 1): " + ", ".join(bad))
