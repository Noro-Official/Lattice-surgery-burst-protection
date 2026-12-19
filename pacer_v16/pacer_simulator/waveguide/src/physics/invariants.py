"""Unit invariants and sanitizers for physics modules."""

from __future__ import annotations

import math
from typing import Mapping, MutableMapping

import numpy as np

HZ_MAX_SANITY = 2e10  # 20 GHz upper guard (Hz); above this likely rad/s


def ensure_hz(name: str, value: float | None) -> float | None:
    """Return ``value`` coerced to Hz if it appears to be provided in rad/s.

    Parameters
    ----------
    name:
        Metadata key for debugging/logging context.
    value:
        Numeric value that may be in Hz or rad/s (2π larger than expected).

    Returns
    -------
    float | None
        The sanitized value in Hz, or ``None`` if the input is ``None``.
    """
    if value is None:
        return None
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val):
        return None
    if abs(val) > HZ_MAX_SANITY:
        return val / (2.0 * math.pi)
    return val


def sanitize_rates(payload: Mapping[str, float | None]) -> dict[str, float | None]:
    """Return a copy of *payload* with all numeric entries coerced to Hz."""

    sanitized: dict[str, float | None] = {}
    for key, value in payload.items():
        sanitized[key] = ensure_hz(key, value)
    return sanitized


def sanitize_rate_array(values: np.ndarray | None) -> np.ndarray | None:
    """Return ndarray coerced to Hz assuming rad/s inputs when magnitudes are large."""

    if values is None:
        return None
    arr = np.asarray(values, dtype=float)
    if not np.any(np.isfinite(arr)):
        return arr
    mask = np.abs(arr) > HZ_MAX_SANITY
    if np.any(mask):
        arr = arr.copy()
        arr[mask] = arr[mask] / (2.0 * math.pi)
    return arr


__all__ = ["ensure_hz", "sanitize_rates", "sanitize_rate_array", "HZ_MAX_SANITY"]
