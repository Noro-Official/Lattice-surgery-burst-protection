"""
Timers and timestamps

Purpose
- Provide a lightweight scoped timer context manager and a wallclock helper.

Public API
- time_block(name) -> context manager
- now_utc() -> ISO-8601 string
"""

from __future__ import annotations

import contextlib
import sys
import time
from datetime import datetime, timezone
from typing import Any, Iterator


@contextlib.contextmanager
def time_block(name: str) -> Iterator[float]:
    """Context manager that yields start time and logs elapsed on exit to stderr.

    Example:
        with time_block("compute"):
            ...
    """
    t0 = time.perf_counter()
    try:
        yield t0
    finally:
        dt = time.perf_counter() - t0
        print(f"TIMER name={name} elapsed_s={dt:.6f}", file=sys.stderr)


def now_utc() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()
