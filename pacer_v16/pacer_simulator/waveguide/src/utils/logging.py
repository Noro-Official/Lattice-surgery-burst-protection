"""
Structured logging (JSON lines)

Purpose
- Emit structured logs with timestamps and module/context tags to stderr and optional log file.

Public API
- log(event, **fields) -> None
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

from .timers import now_utc


def log(event: str, **fields: Any) -> None:
    """Emit a structured JSON-line log for the given event and fields.

    Respects WG_LOG_FILE env var: if set, appends logs there in addition to stderr.
    """
    rec = {"ts": now_utc(), "event": event}
    rec.update(fields)
    line = json.dumps(rec, separators=(",", ":"), ensure_ascii=False)
    print(line, file=sys.stderr)
    path = os.environ.get("WG_LOG_FILE")
    if path:
        try:
            with open(path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception as exc:
            sys.stderr.write(f"[log] Failed to append to {path!r}: {exc!r}\n")
