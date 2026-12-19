# src/utils/__init__.py
"""Utilities: paths, io, contracts, logging, parallel, seed, timers, units.

Purpose
- Shared infrastructure for the project. Keep modules import-light and side-effect free.
"""

from __future__ import annotations

import importlib
from typing import Dict, Tuple

__all__ = [
    # io
    "write_parquet",
    "read_parquet",
    "write_json",
    "validate_schema",
    # authenticity
    "prepare_metadata",
    "scan_artifacts",
    "authenticity_stamp",
    # contracts
    "check_gap_bound",
    "check_eig_vs_transient",
    "check_units",
    "check_tolerance_spread",
    # paths
    "resolve_paths",
    "new_run_id",
    # logging
    "log",
    # parallel
    "map_chunks",
    "physical_cores",
    # seed
    "derive_seed",
    # timers
    "time_block",
    "now_utc",
    # units
    "khz",
    "mhz",
    "us",
    "assert_hz",
    "assert_prob01",
]

# --- Lazy attribute loader to keep imports light --------------------------------

# Mapping: exported name → (module, attribute)
_EXPORTS: Dict[str, Tuple[str, str]] = {
    # io
    "write_parquet": (".io", "write_parquet"),
    "read_parquet": (".io", "read_parquet"),
    "write_json": (".io", "write_json"),
    "validate_schema": (".io", "validate_schema"),
    # authenticity (new API; keep legacy stamp for compatibility)
    "prepare_metadata": (".authentic", "prepare_metadata"),
    "scan_artifacts": (".authentic", "scan_artifacts"),
    "authenticity_stamp": (".authenticity", "authenticity_stamp"),
    # contracts
    "check_gap_bound": (".contracts", "check_gap_bound"),
    "check_eig_vs_transient": (".contracts", "check_eig_vs_transient"),
    "check_units": (".contracts", "check_units"),
    "check_tolerance_spread": (".contracts", "check_tolerance_spread"),
    # paths
    "resolve_paths": (".paths", "resolve_paths"),
    "new_run_id": (".paths", "new_run_id"),
    # logging
    "log": (".logging", "log"),
    # parallel
    "map_chunks": (".parallel", "map_chunks"),
    "physical_cores": (".parallel", "physical_cores"),
    # seed
    "derive_seed": (".seed", "derive_seed"),
    # timers
    "time_block": (".timers", "time_block"),
    "now_utc": (".timers", "now_utc"),
    # units
    "khz": (".units", "khz"),
    "mhz": (".units", "mhz"),
    "us": (".units", "us"),
    "assert_hz": (".units", "assert_hz"),
    "assert_prob01": (".units", "assert_prob01"),
}


def __getattr__(name: str):
    """Dynamically import and return the requested utility symbol."""
    try:
        mod_name, attr = _EXPORTS[name]
    except KeyError as e:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from e
    module = importlib.import_module(mod_name, package=__name__)
    return getattr(module, attr)


def __dir__():
    return sorted(set(globals().keys()) | set(__all__))
