"""Lightweight provenance tagging."""

from __future__ import annotations

import os
import socket
import subprocess
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass
class Provenance:
    run_id: str
    code_sha: str
    env_tag: str
    host: str
    pid: int
    timestamp_utc: str


def _get_git_sha() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode().strip()
    except Exception:
        return "unknown"


def current_provenance(env_tag: str) -> Provenance:
    run_prefix = os.environ.get("WG_RUN_PREFIX", "WG")
    run_id = os.environ.get("WG_RUN_ID") or f"{run_prefix}-{uuid.uuid4().hex[:10]}"
    code_sha = os.environ.get("WG_CODE_SHA") or _get_git_sha()
    host = socket.gethostname()
    pid = os.getpid()
    ts = datetime.now(timezone.utc).isoformat()
    return Provenance(run_id=run_id, code_sha=code_sha, env_tag=env_tag, host=host, pid=pid, timestamp_utc=ts)


# Compatibility shims for existing CLI imports
def ensure_tracker(*args, **kwargs) -> None:  # type: ignore
    return None


def register_config_path(*args, **kwargs) -> None:  # type: ignore
    return None


def register_rng_seed(*args, **kwargs) -> None:  # type: ignore
    return None


def register_artifact(*args, **kwargs) -> None:  # type: ignore
    return None
