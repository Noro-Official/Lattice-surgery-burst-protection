"""Units helpers (SI) and Hz discipline policy for Waveguide.

Purpose
- Enforce SI units and provide convenience converters for common human inputs.
- Harden "Hz everywhere" policy with conversions and validators used by CLIs/tests.

Public API
- khz(x) -> hz, mhz(x) -> hz
- us(x) -> s, ms(x) -> s
- assert_hz(x) -> float
- assert_prob01(p) -> float
- assert_hz_rates(config) -> None
- to_hz(rad_per_s) -> hz
- ensure_hz(*rates) -> tuple[float, ...]
- HzPolicy.check_columns(seq[str]) -> tuple[bool, seq[str]]
- assert_gap_floor_units(**vals_hz) -> None

Contracts
- All public functions accept/return Hz/s/rad; validators reject invalid values.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Tuple, Union

import numpy as np  # type: ignore

Number = Union[int, float, np.number]

RATE_SUFFIX = "_hz"
TIME_SUFFIX = "_s"


def khz(x: float) -> float:
    """Return ``x`` kilohertz in Hz."""

    return float(x) * 1e3


def mhz(x: float) -> float:
    """Return ``x`` megahertz in Hz."""

    return float(x) * 1e6


def us(x: float) -> float:
    """Return ``x`` microseconds in seconds."""

    return float(x) * 1e-6


def ms(x: float) -> float:
    """Return ``x`` milliseconds in seconds."""

    return float(x) * 1e-3


def to_hz(rad_per_s: Number) -> float:
    """Convert angular frequency (rad/s) to Hz (cycles/s)."""

    val = float(rad_per_s) / (2.0 * math.pi)
    if not math.isfinite(val):
        raise ValueError("to_hz: non-finite input")
    return val


def ensure_hz(*rates: Number) -> Tuple[float, ...]:
    """Ensure rates are finite Hz; raises on NaN/Inf/negative by policy."""

    out = []
    for rate in rates:
        val = float(rate)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"ensure_hz: invalid rate {rate!r}")
        out.append(val)
    return tuple(out)


def assert_hz(x: float) -> float:
    """Validate that ``x`` is a finite non-negative frequency in Hz and return it."""

    xv = float(x)
    if not (xv >= 0 and xv < 1e16):  # generous upper bound
        raise ValueError(f"Frequency not in valid Hz range: {x}")
    return xv


def assert_prob01(p: float) -> float:
    """Validate probability in [0,1] and return it."""

    pv = float(p)
    if not (0.0 <= pv <= 1.0):
        raise ValueError(f"Probability not in [0,1]: {p}")
    return pv


def logical_error_rate_hz(
    p_L: Number | None,
    *,
    cycles: Number | None,
    tau_cyc_s: Number | None,
    clip: float = 1e-15,
) -> float | None:
    """Return Gamma_L in Hz from per-experiment p_L over N cycles."""

    if p_L is None or cycles is None or tau_cyc_s is None:
        return None
    p_val = float(p_L)
    n_cycles = float(cycles)
    tau = float(tau_cyc_s)
    if not math.isfinite(p_val) or not math.isfinite(n_cycles) or not math.isfinite(tau):
        return None
    if n_cycles <= 0.0 or tau <= 0.0:
        return None
    p_val = min(1.0, max(0.0, p_val))
    return -math.log(max(clip, 1.0 - p_val)) / (n_cycles * tau)


_ANGULAR_TOKENS = (
    "_rad_s",
    "_radps",
    "_rad-per-s",
    "_rad_per_s",
    "_radpersec",
    "_radper_s",
    "_omega_rad",
)


def assert_hz_rates(config: Any, *, context: str = "config") -> None:
    """Raise ValueError if *config* mixes Hz with angular frequency notations."""

    def _walk(obj: Any, path: str) -> None:
        if isinstance(obj, Mapping):
            for key, val in obj.items():
                key_str = str(key)
                key_l = key_str.lower()
                path_next = f"{path}.{key_str}" if path else key_str
                for token in _ANGULAR_TOKENS:
                    if token in key_l:
                        raise ValueError(
                            f"{context}: angular-rate key '{path_next}' detected; expected Hz-only inputs."
                        )
                _walk(val, path_next)
        elif isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray)):
            for idx, item in enumerate(obj):
                _walk(item, f"{path}[{idx}]" if path else f"[{idx}]")
        elif isinstance(obj, str):
            low = obj.lower()
            if "rad/s" in low or "rad s" in low or "rad-sec" in low:
                raise ValueError(f"{context}: string '{obj}' at '{path}' indicates angular units; expected Hz.")
        # numeric scalars are fine

    _walk(config, "")


@dataclass(frozen=True)
class HzPolicy:
    rate_suffix: str = RATE_SUFFIX
    time_suffix: str = TIME_SUFFIX
    allow_zero: bool = True

    def check_columns(self, columns: Sequence[str]) -> Tuple[bool, Sequence[str]]:
        """Check column names follow suffix policy; return (ok, offenders)."""

        offenders = []
        for column in columns:
            lowered = column.lower()
            if "hz" in lowered and not column.endswith(self.rate_suffix):
                offenders.append(column)
            if lowered.endswith("_s") and not column.endswith(self.time_suffix):
                offenders.append(column)
        return len(offenders) == 0, offenders


def assert_gap_floor_units(**vals_hz: Number) -> None:
    """Typical guard for gap floor fields, e.g., deltaL_best_hz, kappa2_floor_hz."""

    for key, value in vals_hz.items():
        if not key.endswith(RATE_SUFFIX):
            raise AssertionError(f"{key} must end with '{RATE_SUFFIX}'")
        val = float(value)
        if not math.isfinite(val) or val < 0.0:
            raise AssertionError(f"{key} must be finite and >= 0 Hz (got {value!r})")


__all__ = [
    "Number",
    "RATE_SUFFIX",
    "TIME_SUFFIX",
    "khz",
    "mhz",
    "us",
    "ms",
    "to_hz",
    "ensure_hz",
    "assert_hz",
    "assert_prob01",
    "logical_error_rate_hz",
    "assert_hz_rates",
    "HzPolicy",
    "assert_gap_floor_units",
]
