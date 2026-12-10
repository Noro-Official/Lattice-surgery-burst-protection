"""Bounded logical first-failure risk and paired uncertainty helpers.

The estimand in the PACER Gate-D protocol is first logical failure over a
declared cycle horizon.  A measured per-cycle logical rate ``q`` therefore
contributes survival ``(1-q)**cycles``.  This is intentionally not final
readout-parity probability, which has a different accumulation rule.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np


def _finite_nonnegative(value: float, name: str) -> float:
    value = float(value)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return value


def _cycle_count(value: int | float, name: str) -> float:
    count = _finite_nonnegative(value, name)
    if not count.is_integer():
        raise ValueError(f"{name} must be an integer cycle count")
    return count


def bounded_basis_risk(
    cells: Sequence[Mapping[str, Any]],
    total_cycles: int | float,
    background_rate: float,
    background_se: float = 0.0,
) -> dict[str, float | int]:
    """Compute ``R=1-survival`` and delta-method sampling variance.

    Sampled bins use their fixed-budget per-cycle logical estimates.  All
    omitted cycles use the single shared background estimate.  The background
    contribution is one covariance term, ``(dR/dq_bg * se_bg)**2``.
    """

    horizon = _cycle_count(total_cycles, "total_cycles")
    if horizon <= 0:
        raise ValueError("total_cycles must be positive")
    bg = float(background_rate)
    bg_se = _finite_nonnegative(background_se, "background_se")
    if not math.isfinite(bg) or not 0.0 <= bg < 1.0:
        raise ValueError("background_rate must lie in [0, 1)")

    sampled_cycles = 0.0
    log_survival = 0.0
    seen_bins: set[int] = set()
    for cell in cells:
        cycles = _cycle_count(cell["cycles"], "cell cycles")
        rate = float(cell["fixed_per_round"])
        se = _finite_nonnegative(cell["fixed_per_round_se"], "cell standard error")
        if not math.isfinite(rate) or not 0.0 <= rate < 1.0:
            raise ValueError("cell rate must lie in [0, 1)")
        if cell.get("bin") is not None:
            bin_id = int(cell["bin"])
            if bin_id in seen_bins:
                raise ValueError(f"duplicate sampled bin {bin_id}")
            seen_bins.add(bin_id)
        sampled_cycles += cycles
        log_survival += cycles * math.log1p(-rate)

    tolerance = max(1e-9, 1e-12 * horizon)
    if sampled_cycles > horizon + tolerance:
        raise ValueError("sampled cycles exceed the declared horizon")
    omitted_cycles = max(float(horizon) - sampled_cycles, 0.0)
    log_survival += omitted_cycles * math.log1p(-bg)
    survival = math.exp(log_survival)
    risk = min(max(-math.expm1(log_survival), 0.0), 1.0)

    cell_variance = 0.0
    for cell in cells:
        cycles = float(cell["cycles"])
        rate = float(cell["fixed_per_round"])
        se = float(cell["fixed_per_round_se"])
        derivative = survival * cycles / (1.0 - rate)
        cell_variance += (derivative * se) ** 2

    background_gradient = survival * omitted_cycles / (1.0 - bg)
    background_variance = (background_gradient * bg_se) ** 2
    return {
        "risk": float(risk),
        "standard_error": float(math.sqrt(cell_variance + background_variance)),
        "cell_variance": float(cell_variance),
        "background_gradient": float(background_gradient),
        "background_variance": float(background_variance),
        "sampled_cycles": int(round(sampled_cycles)),
        "omitted_cycles": int(round(omitted_cycles)),
    }


def event_endpoints(
    cells_by_basis: Mapping[str, Sequence[Mapping[str, Any]]],
    total_cycles: int | float,
    background_by_basis: Mapping[str, Mapping[str, float]],
    truncation_bound: float = 0.0,
) -> dict[str, Any]:
    """Return bounded X/Z risks and the per-event conservative maximum.

    ``truncation_bound`` is a union bound on the probability of at least one
    omitted physical Pauli fault over the declared horizon.  It is added to
    each background-filled basis risk and capped at one.
    """

    omitted_fault_bound = _finite_nonnegative(truncation_bound, "truncation_bound")
    rows: dict[str, Any] = {}
    for basis in ("X", "Z"):
        if basis not in cells_by_basis or basis not in background_by_basis:
            raise ValueError(f"missing {basis} basis inputs")
        bg = background_by_basis[basis]
        rows[basis] = bounded_basis_risk(
            cells_by_basis[basis], total_cycles,
            float(bg["per_round"]), float(bg.get("per_round_se", 0.0)),
        )
        rows[basis]["modeled_risk"] = rows[basis]["risk"]
        rows[basis]["truncation_bound"] = omitted_fault_bound
        rows[basis]["risk"] = min(1.0, float(rows[basis]["risk"]) + omitted_fault_bound)
    selected_basis = max(("X", "Z"), key=lambda basis: (rows[basis]["risk"], basis))
    selected = rows[selected_basis]
    return {
        "basis": rows,
        "R_b": float(selected["risk"]),
        "selected_basis": selected_basis,
        "R_b_cell_variance": float(selected["cell_variance"]),
        "R_b_background_gradient_by_basis": {
            "X": float(rows["X"]["background_gradient"] if selected_basis == "X" else 0.0),
            "Z": float(rows["Z"]["background_gradient"] if selected_basis == "Z" else 0.0),
        },
    }


def bootstrap_paired_difference(
    value_a: Sequence[float],
    value_b: Sequence[float],
    cell_variance_a: Sequence[float],
    cell_variance_b: Sequence[float],
    background_gradient_a: Mapping[str, Sequence[float]],
    background_gradient_b: Mapping[str, Sequence[float]],
    background_se: Mapping[str, float],
    *,
    draws: int,
    seed: int,
    level: float = 0.95,
) -> list[float]:
    """Paired event bootstrap plus shared-background uncertainty.

    Finite-shot cell variation is present in the observed event estimates and
    is included once by the event bootstrap. Cell variances are validated and
    retained for provenance but not added a second time. Each basis background
    receives one shared normal perturbation per replicate.
    """

    a = np.asarray(value_a, dtype=float)
    b = np.asarray(value_b, dtype=float)
    va = np.asarray(cell_variance_a, dtype=float)
    vb = np.asarray(cell_variance_b, dtype=float)
    n = len(a)
    if n == 0 or any(len(x) != n for x in (b, va, vb)):
        raise ValueError("paired values and variances must have the same positive length")
    if draws <= 0 or not 0.0 < level < 1.0:
        raise ValueError("draws must be positive and level must lie in (0, 1)")
    if not all(np.all(np.isfinite(x)) for x in (a, b, va, vb)) or np.any(va < 0) or np.any(vb < 0):
        raise ValueError("values must be finite and variances finite non-negative")
    bases = tuple(background_se)
    ga: dict[str, np.ndarray] = {}
    gb: dict[str, np.ndarray] = {}
    for basis in bases:
        ga[basis] = np.asarray(background_gradient_a[basis], dtype=float)
        gb[basis] = np.asarray(background_gradient_b[basis], dtype=float)
        se = float(background_se[basis])
        if len(ga[basis]) != n or len(gb[basis]) != n:
            raise ValueError(f"background gradients for {basis} must match paired event count")
        if not np.all(np.isfinite(ga[basis])) or not np.all(np.isfinite(gb[basis])):
            raise ValueError("background gradients must be finite")
        if not math.isfinite(se) or se < 0:
            raise ValueError("background standard errors must be finite and non-negative")

    rng = np.random.default_rng(int(seed))
    out = np.empty(int(draws), dtype=float)
    chunk = max(1, min(128, 1_000_000 // n))
    write = 0
    while write < draws:
        count = min(chunk, draws - write)
        indices = rng.integers(0, n, size=(count, n))
        diffs = a - b
        means = np.mean(diffs[indices], axis=1)
        for basis in bases:
            grad_diff = ga[basis] - gb[basis]
            mean_gradient = np.mean(grad_diff[indices], axis=1)
            means += rng.normal(size=count) * mean_gradient * float(background_se[basis])
        out[write : write + count] = means
        write += count
    alpha = (1.0 - level) / 2.0
    lo, hi = np.quantile(out, [alpha, 1.0 - alpha])
    return [float(lo), float(hi)]


def bootstrap_bounded_endpoint(
    values_a: Mapping[str, Sequence[float]],
    variances_a: Mapping[str, Sequence[float]],
    gradients_a: Mapping[str, Sequence[float]],
    background_se: Mapping[str, float],
    *,
    values_b: Mapping[str, Sequence[float]] | None = None,
    variances_b: Mapping[str, Sequence[float]] | None = None,
    gradients_b: Mapping[str, Sequence[float]] | None = None,
    draws: int,
    seed: int,
    level: float = 0.95,
) -> list[float]:
    """Bootstrap mean per-event ``max(R_X, R_Z)`` with shared backgrounds.

    Supplying B returns the paired contrast ``mean(R_b,A-R_b,B)``.  Event
    resampling is paired, so observed fixed-shot cell estimates and any
    common-random-number covariance enter once through the paired event
    vector. Per-cell variances are validated and retained in the ledger but
    are not added a second time. One common background perturbation per basis
    is shared across every resampled event and both arms. Its normal draw is
    a delta-method approximation; unresolved cells remain blockers.
    """

    bases = ("X", "Z")
    arrays_a = {basis: np.asarray(values_a[basis], dtype=float) for basis in bases}
    variances_a_array = {basis: np.asarray(variances_a[basis], dtype=float) for basis in bases}
    gradients_a_array = {basis: np.asarray(gradients_a[basis], dtype=float) for basis in bases}
    n = len(arrays_a["X"])
    if n <= 0 or any(len(arrays_a[basis]) != n for basis in bases):
        raise ValueError("both basis arrays must have the same positive event count")
    for basis in bases:
        if len(variances_a_array[basis]) != n or len(gradients_a_array[basis]) != n:
            raise ValueError(f"A arrays for {basis} must match event count")
        if (
            not np.all(np.isfinite(arrays_a[basis]))
            or not np.all(np.isfinite(variances_a_array[basis]))
            or np.any(variances_a_array[basis] < 0)
            or not np.all(np.isfinite(gradients_a_array[basis]))
        ):
            raise ValueError("A endpoint values and uncertainty arrays must be finite")
    paired = values_b is not None
    if paired and (variances_b is None or gradients_b is None):
        raise ValueError("B variances and gradients are required with B endpoint values")
    arrays_b: dict[str, np.ndarray] = {}
    variances_b_array: dict[str, np.ndarray] = {}
    gradients_b_array: dict[str, np.ndarray] = {}
    if paired:
        assert values_b is not None and variances_b is not None and gradients_b is not None
        for basis in bases:
            arrays_b[basis] = np.asarray(values_b[basis], dtype=float)
            variances_b_array[basis] = np.asarray(variances_b[basis], dtype=float)
            gradients_b_array[basis] = np.asarray(gradients_b[basis], dtype=float)
            if any(len(row) != n for row in (arrays_b[basis], variances_b_array[basis], gradients_b_array[basis])):
                raise ValueError(f"B arrays for {basis} must match event count")
            if (
                not np.all(np.isfinite(arrays_b[basis]))
                or not np.all(np.isfinite(variances_b_array[basis]))
                or np.any(variances_b_array[basis] < 0)
                or not np.all(np.isfinite(gradients_b_array[basis]))
            ):
                raise ValueError("B endpoint values and uncertainty arrays must be finite")
    if draws <= 0 or not 0.0 < level < 1.0:
        raise ValueError("draws must be positive and level must lie in (0, 1)")
    for basis in bases:
        se = float(background_se[basis])
        if not math.isfinite(se) or se < 0.0:
            raise ValueError(f"background standard error for {basis} is invalid")

    rng = np.random.default_rng(int(seed))
    out = np.empty(int(draws), dtype=float)
    chunk = max(1, min(64, 500_000 // n))
    write = 0
    while write < draws:
        count = min(chunk, draws - write)
        indices = rng.integers(0, n, size=(count, n))
        common_bg_z = {basis: rng.normal(size=(count, 1)) for basis in bases}
        sampled_a: dict[str, np.ndarray] = {}
        sampled_b: dict[str, np.ndarray] = {}
        for basis in bases:
            sampled_a[basis] = arrays_a[basis][indices].copy()
            sampled_a[basis] += (
                common_bg_z[basis]
                * gradients_a_array[basis][indices]
                * float(background_se[basis])
            )
            sampled_a[basis] = np.clip(sampled_a[basis], 0.0, 1.0)
            if paired:
                sampled_b[basis] = arrays_b[basis][indices].copy()
                sampled_b[basis] += (
                    common_bg_z[basis]
                    * gradients_b_array[basis][indices]
                    * float(background_se[basis])
                )
                sampled_b[basis] = np.clip(sampled_b[basis], 0.0, 1.0)
        endpoint_a = np.mean(np.maximum(sampled_a["X"], sampled_a["Z"]), axis=1)
        if paired:
            endpoint_b = np.mean(np.maximum(sampled_b["X"], sampled_b["Z"]), axis=1)
            out[write : write + count] = endpoint_a - endpoint_b
        else:
            out[write : write + count] = endpoint_a
        write += count
    alpha = (1.0 - level) / 2.0
    lower, upper = np.quantile(out, [alpha, 1.0 - alpha])
    if not paired:
        lower, upper = max(0.0, float(lower)), min(1.0, float(upper))
    else:
        lower, upper = max(-1.0, float(lower)), min(1.0, float(upper))
    return [float(lower), float(upper)]


__all__ = [
    "bounded_basis_risk",
    "event_endpoints",
    "bootstrap_paired_difference",
    "bootstrap_bounded_endpoint",
]
