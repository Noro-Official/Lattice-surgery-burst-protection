"""Git metadata helpers."""

from __future__ import annotations

import re
import subprocess


_SHA_PATTERN = re.compile(r"^[0-9a-f]{7,40}$")


def current_git_sha(default: str = "00000000") -> str:
    """Return the current repository HEAD SHA, falling back to *default* on failure."""
    try:
        sha = subprocess.check_output([
            "git",
            "rev-parse",
            "HEAD",
        ], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return default

    if not sha:
        return default

    sha = sha.lower()
    if _SHA_PATTERN.match(sha):
        return sha
    return default


__all__ = ["current_git_sha"]
