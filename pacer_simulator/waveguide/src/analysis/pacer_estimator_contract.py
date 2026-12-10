"""Pure Gate-B estimator-contract helpers.

This sidecar is intentionally not imported by the current Gate-A runner.  It
freezes the metadata and variance semantics that must be integrated into the
production estimator after the live receipt is sealed.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable


MEASURED = "measured"
ZERO_FAILURE_UPPER_LIMIT = "zero_failure_upper_limit"
UNRESOLVED = "unresolved"


@dataclass(frozen=True)
class Resolution:
    """Resolution metadata for one fixed-budget logical cell.

    ``resolved`` is deliberately false for a zero-failure cell: that cell has
    a valid upper limit but is censored for promotion unless the protocol
    explicitly permits censoring.
    """

    failures: int
    shots: int
    min_failures: int
    state: str
    resolved: bool
    zero_failure: bool
    zero_failure_upper_block_rate: float | None


def _integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    return value


def classify_fixed_budget_cell(
    failures: int,
    shots: int,
    min_failures: int,
    *,
    confidence: float = 0.95,
) -> Resolution:
    """Classify a cell sampled to a predeclared fixed shot budget.

    The helper never decides to sample another batch.  It records whether the
    observed failures meet the predeclared resolution target, whether the cell
    is a zero-failure upper limit, or whether it is otherwise unresolved.
    """

    failures = _integer(failures, "failures")
    shots = _integer(shots, "shots")
    min_failures = _integer(min_failures, "min_failures")
    if failures < 0:
        raise ValueError("failures must be non-negative")
    if shots <= 0:
        raise ValueError("shots must be positive")
    if failures > shots:
        raise ValueError("failures cannot exceed shots")
    if min_failures <= 0:
        raise ValueError("min_failures must be positive")
    if not math.isfinite(confidence) or not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between zero and one")

    if failures == 0:
        # Exact one-sided binomial upper limit for zero observed failures.
        alpha = 1.0 - float(confidence)
        upper = 1.0 - alpha ** (1.0 / shots)
        return Resolution(
            failures=failures,
            shots=shots,
            min_failures=min_failures,
            state=ZERO_FAILURE_UPPER_LIMIT,
            resolved=False,
            zero_failure=True,
            zero_failure_upper_block_rate=float(upper),
        )
    if failures >= min_failures:
        return Resolution(
            failures=failures,
            shots=shots,
            min_failures=min_failures,
            state=MEASURED,
            resolved=True,
            zero_failure=False,
            zero_failure_upper_block_rate=None,
        )
    return Resolution(
        failures=failures,
        shots=shots,
        min_failures=min_failures,
        state=UNRESOLVED,
        resolved=False,
        zero_failure=False,
        zero_failure_upper_block_rate=None,
    )


def shared_background_variance(cycles: Iterable[float], background_se: float) -> float:
    """Return the variance contribution of one shared background estimate.

    If a basis uses the same estimated background rate in every bin, the
    covariance term is ``(sum_k n_k * se_background)^2``.  It must not be
    replaced by a sum of independent per-bin squares.
    """

    if not math.isfinite(background_se) or background_se < 0.0:
        raise ValueError("background_se must be a finite non-negative number")
    total_cycles = 0.0
    for cycles_value in cycles:
        if not math.isfinite(cycles_value) or cycles_value < 0.0:
            raise ValueError("cycles must contain finite non-negative numbers")
        total_cycles += float(cycles_value)
    return float((total_cycles * float(background_se)) ** 2)


def fixed_budget_batches(max_shots: int, batch_shots: int) -> tuple[int, ...]:
    """Return the complete predeclared batch schedule for fixed sampling.

    The schedule always sums to ``max_shots``; observed failures never shorten
    it.  This is the contract reference for replacing adaptive stopping in the
    production bridge.
    """

    max_shots = _integer(max_shots, "max_shots")
    batch_shots = _integer(batch_shots, "batch_shots")
    if max_shots <= 0 or batch_shots <= 0:
        raise ValueError("max_shots and batch_shots must be positive")
    full, remainder = divmod(max_shots, batch_shots)
    batches = (batch_shots,) * full
    return batches if remainder == 0 else batches + (remainder,)


__all__ = [
    "MEASURED",
    "ZERO_FAILURE_UPPER_LIMIT",
    "UNRESOLVED",
    "Resolution",
    "classify_fixed_budget_cell",
    "shared_background_variance",
    "fixed_budget_batches",
]
