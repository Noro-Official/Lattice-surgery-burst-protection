"""Gap floor heuristics shared across experiments and contracts.

Authenticity Policy
-------------------
Gap floor calculations use geometry-dependent prefactors that may be:
1. Provided explicitly in config (calibration_source="config")
2. Inferred from geometry type with hardcoded defaults (calibration_source="heuristic")

When using heuristics, results should be flagged as requiring validation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Tuple

import math


GeometryLike = Mapping[str, Any] | str | None


# Default prefactors - document origin and validation status
_DEFAULT_PREFACTORS = {
    "dirichlet": {
        "ladder": 2.0,
        "ribbon": 2.0,
        "chain": 1.0,  # graded chains / open boundary conditions
        "default": 1.0,
    },
    "drain": 1.0,
}

# Calibration metadata for tracking authenticity
_CALIBRATION_DEFAULTS = {
    "source": "heuristic",
    "validated": False,
    "reference": "waveguide-please default prefactors",
    "version": "1.0",
}


@dataclass
class GapFloorResult:
    """Gap floor calculation result with calibration diagnostics."""
    floor_hz: float
    dirichlet_component_hz: float
    drain_component_hz: float
    calibration_source: str
    prefactors_used: dict[str, float]
    validated: bool
    warnings: list[str]


def _normalize_geometry(geometry: GeometryLike) -> dict[str, Any]:
    if geometry is None:
        return {}
    if isinstance(geometry, str):
        return {"type": geometry}
    if isinstance(geometry, Mapping):
        return dict(geometry)
    raise TypeError(f"Unsupported geometry spec: {type(geometry)!r}")


def _dirichlet_prefactor(geometry: dict[str, Any]) -> Tuple[float, str]:
    """Return (prefactor, source) where source is 'config' or 'heuristic'."""
    for key in ("dirichlet_prefactor", "alpha", "prefactor"):
        if key in geometry and geometry[key] is not None:
            value = float(geometry[key])
            if math.isnan(value):
                continue
            return max(0.0, value), "config"
    geom_type = str(geometry.get("type", "")).strip().lower()
    if geom_type in {"ladder", "ribbon"}:
        return _DEFAULT_PREFACTORS["dirichlet"]["ladder"], "heuristic"
    # Default for graded chains / open boundary conditions
    return _DEFAULT_PREFACTORS["dirichlet"]["default"], "heuristic"


def _drain_prefactor(geometry: dict[str, Any]) -> Tuple[float, str]:
    """Return (drain_prefactor, source) where source is 'config' or 'heuristic'."""
    if "drain_prefactor" in geometry and geometry["drain_prefactor"] is not None:
        value = float(geometry["drain_prefactor"])
        if not math.isnan(value):
            return max(0.0, value), "config"
    return _DEFAULT_PREFACTORS["drain"], "heuristic"


def _kappa_internal(geometry: dict[str, Any]) -> float:
    candidates = (
        "kappa_internal_hz",
        "kappa_internal",
        "kappa_loss_hz",
        "kappa_loss",
        "kappa_hz",
        "kappa",
    )
    for key in candidates:
        if key in geometry and geometry[key] is not None:
            value = float(geometry[key])
            if math.isnan(value):
                continue
            return max(0.0, value)
    losses = geometry.get("losses")
    if isinstance(losses, Mapping):
        return _kappa_internal(dict(losses))
    return 0.0


def dirichlet_floor_component(
    n_rings: int,
    j_min_hz: float,
    geometry: GeometryLike = None,
) -> float:
    if n_rings < 1 or j_min_hz <= 0.0:
        return 0.0
    geom = _normalize_geometry(geometry)
    pref, _ = _dirichlet_prefactor(geom)
    n_int = int(n_rings)
    small_n_factor = float(n_int) / float(n_int + 1) if n_int <= 3 else 1.0
    return max(0.0, pref * small_n_factor * float(j_min_hz) / float((n_rings + 1) ** 2))


def drain_floor_component(
    n_rings: int,
    kappa2_hz: float,
    j_min_hz: float,
    geometry: GeometryLike = None,
) -> float:
    if n_rings < 1 or kappa2_hz <= 0.0:
        return 0.0
    geom = _normalize_geometry(geometry)
    kin = _kappa_internal(geom)
    sin_sq = math.sin(math.pi / float(n_rings + 1)) ** 2
    boundary_weight = None
    if isinstance(geom, Mapping):
        weight_val = geom.get("boundary_weight", geom.get("drain_weight"))
        if weight_val is not None:
            try:
                boundary_weight = float(weight_val)
            except (TypeError, ValueError):
                boundary_weight = None
    if boundary_weight is not None and math.isfinite(boundary_weight) and boundary_weight >= 0.0:
        sin_sq = min(1.0, max(0.0, boundary_weight))
    if j_min_hz <= 0.0:
        return 0.0
    drain_pref, _ = _drain_prefactor(geom)
    edge_factor = 0.5 if int(n_rings) <= 4 else 1.0
    pref = 1.0 / (1.0 + kin / max(1e-30, float(j_min_hz)))
    return max(0.0, drain_pref * edge_factor * float(kappa2_hz) * sin_sq * pref)


def dirichlet_plus_drain_floor(
    n_rings: int,
    kappa2_hz: float,
    j_min_hz: float,
    geometry: GeometryLike = None,
) -> float:
    """Return the combined Dirichlet + drain floor (Hz).

    Implements Δ_floor ≳ min[ α·J_min/(N+1)^2, (κ2/(1+κ/J_min))·sin²(π/(N+1)) ], where α captures
    geometry-dependent Dirichlet prefactors.  All inputs are interpreted in Hz.
    """

    floor_dirichlet = dirichlet_floor_component(n_rings, j_min_hz, geometry)
    floor_drain = drain_floor_component(n_rings, kappa2_hz, j_min_hz, geometry)
    return float(max(0.0, min(floor_dirichlet, floor_drain)))


def dirichlet_plus_drain_floor_with_diagnostics(
    n_rings: int,
    kappa2_hz: float,
    j_min_hz: float,
    geometry: GeometryLike = None,
) -> GapFloorResult:
    """Return the combined Dirichlet + drain floor with full calibration diagnostics.

    This function tracks whether prefactors came from explicit config or heuristic
    defaults, enabling authenticity tracking in downstream pipelines.

    Returns
    -------
    GapFloorResult
        Dataclass containing floor value, components, calibration source,
        prefactors used, validation status, and any warnings.
    """
    geom = _normalize_geometry(geometry)
    warnings: list[str] = []

    # Get prefactors with source tracking
    dirichlet_pref, dirichlet_source = _dirichlet_prefactor(geom)
    drain_pref, drain_source = _drain_prefactor(geom)

    # Compute components
    if n_rings < 1 or j_min_hz <= 0.0:
        floor_dirichlet = 0.0
        if n_rings < 1:
            warnings.append("n_rings < 1: Dirichlet component zeroed")
        if j_min_hz <= 0.0:
            warnings.append("j_min_hz <= 0: Dirichlet component zeroed")
    else:
        floor_dirichlet = max(0.0, dirichlet_pref * j_min_hz / float((n_rings + 1) ** 2))

    if n_rings < 1 or kappa2_hz <= 0.0 or j_min_hz <= 0.0:
        floor_drain = 0.0
        if kappa2_hz <= 0.0:
            warnings.append("kappa2_hz <= 0: drain component zeroed")
    else:
        kin = _kappa_internal(geom)
        sin_sq = math.sin(math.pi / float(n_rings + 1)) ** 2
        boundary_weight = None
        if isinstance(geom, Mapping):
            weight_val = geom.get("boundary_weight", geom.get("drain_weight"))
            if weight_val is not None:
                try:
                    boundary_weight = float(weight_val)
                except (TypeError, ValueError):
                    boundary_weight = None
        if boundary_weight is not None and math.isfinite(boundary_weight) and boundary_weight >= 0.0:
            sin_sq = min(1.0, max(0.0, boundary_weight))
        suppression = 1.0 / (1.0 + kin / max(1e-30, j_min_hz))
        floor_drain = max(0.0, drain_pref * kappa2_hz * sin_sq * suppression)

    floor_hz = max(0.0, min(floor_dirichlet, floor_drain))

    # Determine combined calibration source
    if dirichlet_source == "config" and drain_source == "config":
        calibration_source = "config"
        validated = True
    elif dirichlet_source == "config" or drain_source == "config":
        calibration_source = "mixed"
        validated = False
        warnings.append(
            f"Mixed calibration: dirichlet={dirichlet_source}, drain={drain_source}"
        )
    else:
        calibration_source = "heuristic"
        validated = False
        warnings.append("All prefactors from heuristic defaults; requires validation")

    return GapFloorResult(
        floor_hz=floor_hz,
        dirichlet_component_hz=floor_dirichlet,
        drain_component_hz=floor_drain,
        calibration_source=calibration_source,
        prefactors_used={
            "dirichlet": dirichlet_pref,
            "drain": drain_pref,
        },
        validated=validated,
        warnings=warnings,
    )


__all__ = [
    "dirichlet_plus_drain_floor",
    "dirichlet_plus_drain_floor_with_diagnostics",
    "dirichlet_floor_component",
    "drain_floor_component",
    "GapFloorResult",
]
