"""State-preparation helpers for directional emitter nodes."""

from __future__ import annotations

import math
from typing import Literal, Sequence, Tuple

import math

try:  # Optional numpy dependency
    import numpy as _np  # type: ignore
except ModuleNotFoundError:  # pragma: no cover - exercised in lite envs
    _np = None


def bell_state_phase(phi_rad: float) -> Sequence[complex]:
    """Return ``(|eg> + e^{iφ} |ge>)/√2`` in the single-excitation basis."""

    phi = float(phi_rad)
    amp = 1.0 / math.sqrt(2.0)
    phase = complex(math.cos(phi), math.sin(phi))
    state: Tuple[complex, complex] = (amp, amp * phase)
    if _np is not None:
        return _np.asarray(state, dtype=_np.complex128)
    return state


def phi_for_direction(kd_rad: float, direction: Literal["left", "right"]) -> float:
    """Ideal preparation phase that nulls emission in the opposite direction."""

    kd = float(kd_rad)
    if direction.lower() == "right":
        return math.pi + kd
    if direction.lower() == "left":
        return math.pi - kd
    raise ValueError("direction must be 'left' or 'right'")


__all__ = ["bell_state_phase", "phi_for_direction"]
