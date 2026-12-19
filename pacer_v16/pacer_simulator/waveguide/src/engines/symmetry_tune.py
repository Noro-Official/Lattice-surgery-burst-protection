"""Simple derivative-free tuner for symmetry guard enforcement."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Mapping, Sequence

import numpy as np

from ..physics.nonhermitian import spectral_report


@dataclass(slots=True)
class TuneResult:
    """Result of the symmetry tuning loop."""

    x_opt: np.ndarray
    objective_opt: float
    history: List[Mapping[str, float]]
    diagnostics: Mapping[str, float]
    converged: bool
    iterations: int


def _clip(x: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    return np.minimum(np.maximum(x, lower), upper)


def tune_symmetry(
    x0: Sequence[float],
    build_M_with_knobs: Callable[[np.ndarray], np.ndarray],
    objective: Callable[[np.ndarray, spectral_report], tuple[float, Mapping[str, float]] | float],
    bounds: Sequence[tuple[float, float]],
    *,
    max_iters: int = 200,
    step_scale: float = 0.2,
    tol: float = 1e-3,
) -> TuneResult:
    """Pattern-search tuner minimizing ``objective`` subject to bounds."""

    x = np.asarray(x0, dtype=float)
    lower = np.asarray([b[0] for b in bounds], dtype=float)
    upper = np.asarray([b[1] for b in bounds], dtype=float)
    if x.shape != lower.shape:
        raise ValueError("x0 dimensionality mismatch with bounds")
    x = _clip(x, lower, upper)
    span = np.maximum(upper - lower, np.full_like(lower, 1.0))
    step = step_scale * span

    history: List[Mapping[str, float]] = []
    iterations = 0
    converged = False

    def evaluate(candidate: np.ndarray) -> tuple[float, Mapping[str, float]]:
        M = build_M_with_knobs(candidate)
        report = spectral_report(M)
        out = objective(candidate, report)
        if isinstance(out, tuple):
            value, diag = out
        else:
            value, diag = float(out), {}
        diag = {
            "objective": float(value),
            "K_max": float(np.max(report.K)),
            "delta_eig_hz": float(report.delta_eig),
            "delta_sym_hz": float(report.sigma_min),
            **{str(k): float(v) for k, v in diag.items()},
        }
        return float(value), diag

    best_val, best_diag = evaluate(x)
    history.append({"iteration": 0, **best_diag, **{f"x{i}": float(val) for i, val in enumerate(x)}})

    for iterations in range(1, max_iters + 1):
        improved = False
        for axis in range(x.size):
            for direction in (-1.0, 1.0):
                candidate = x.copy()
                candidate[axis] += direction * step[axis]
                candidate = _clip(candidate, lower, upper)
                val, diag = evaluate(candidate)
                history.append(
                    {
                        "iteration": iterations,
                        "axis": axis,
                        "direction": direction,
                        **diag,
                        **{f"x{i}": float(val) for i, val in enumerate(candidate)},
                    }
                )
                if val + 1e-12 < best_val:
                    x = candidate
                    best_val = val
                    best_diag = diag
                    improved = True
                    break
            if improved:
                break
        if not improved:
            step *= 0.5
            if np.all(step < tol * np.maximum(np.abs(x), 1.0)):
                converged = True
                break
        else:
            continue
    return TuneResult(
        x_opt=x,
        objective_opt=best_val,
        history=history,
        diagnostics=best_diag,
        converged=converged,
        iterations=iterations,
    )


__all__ = ["TuneResult", "tune_symmetry"]
