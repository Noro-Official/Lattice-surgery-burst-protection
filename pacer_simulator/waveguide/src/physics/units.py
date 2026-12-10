"""Physics-facing unit helpers enforcing Hz-only policy for gap formulas.

This module complements ``utils.units`` by providing:
- Explicit Hz↔rad/s conversions.
- A decorator to guard functions that should only receive ``*_hz`` parameters.
- A helper to assert linear 2π scaling for gap-floor formulas (Lemma 4 style).
"""

from __future__ import annotations

import inspect
import math
from functools import wraps
from typing import Any, Callable, Iterable, Mapping

from ..utils.units import assert_hz

_TWO_PI = 2.0 * math.pi


def hz_to_rad_s(freq_hz: float) -> float:
    """Convert Hz → rad/s."""

    return float(assert_hz(freq_hz)) * _TWO_PI


def rad_s_to_hz(omega: float) -> float:
    """Convert rad/s → Hz."""

    return float(omega) / _TWO_PI


def hz_only(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Decorator that asserts arguments with ``_hz`` suffix are finite and non-negative."""

    sig = inspect.signature(fn)

    @wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        bound = sig.bind_partial(*args, **kwargs)
        bound.apply_defaults()
        for name, value in bound.arguments.items():
            if name.endswith("_hz"):
                assert_hz(float(value))
        return fn(*args, **kwargs)

    return wrapper


def assert_two_pi_scaling(
    func: Callable[..., float],
    args_hz: Iterable[float],
    *,
    atol: float = 1e-12,
    rtol: float = 1e-9,
) -> None:
    """Assert ``func(2π·x) = 2π·func(x)`` for the provided positional arguments."""

    base_args = list(args_hz)
    scaled_args = [hz_to_rad_s(a) for a in base_args]
    base = float(func(*base_args))
    scaled = float(func(*scaled_args))
    expected = base * _TWO_PI
    if not math.isfinite(base) or not math.isfinite(scaled):
        raise AssertionError("Scaling check received non-finite values")
    if not math.isclose(scaled, expected, abs_tol=atol, rel_tol=rtol):
        raise AssertionError(f"2π scaling failed: got {scaled}, expected {expected}")


__all__ = ["hz_to_rad_s", "rad_s_to_hz", "hz_only", "assert_two_pi_scaling"]
