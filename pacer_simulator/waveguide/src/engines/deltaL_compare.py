"""Gap-shift helpers for ΔL regression guards."""
from __future__ import annotations

import math


def deltaL_shift_khz(delta_before_hz: float, delta_after_hz: float) -> float:
    """Return the absolute ΔL shift in kilohertz.

    Parameters
    ----------
    delta_before_hz:
        Baseline Liouvillian gap in Hz.
    delta_after_hz:
        Measured Liouvillian gap after a perturbation (Hz).

    The helper keeps the Hz discipline of the codebase and converts the result
    to kilohertz.  Inputs must be finite scalars; NaNs/Infs raise ``ValueError``.
    """

    before = float(delta_before_hz)
    after = float(delta_after_hz)
    if not math.isfinite(before) or not math.isfinite(after):
        raise ValueError("deltaL_shift_khz expects finite Hz inputs")
    return abs(after - before) / 1e3


__all__ = ["deltaL_shift_khz"]

