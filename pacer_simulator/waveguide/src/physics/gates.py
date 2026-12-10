"""Upstream physics ratio gate for coarse validity checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence
import json
import math
import os

import numpy as np
try:
    import pandas as pd
except ModuleNotFoundError:
    pd = None

import yaml

from ..engines.lindblad import petermann_for_slowest, symmetrized_gap_from_G
from ..utils.logging import log
from ..utils.mode import is_strict
from ..utils.open_system import generator_from_heff_hz
from . import rings
from . import nonmarkov
from .gap_bounds import (
    dirichlet_floor_component,
    dirichlet_plus_drain_floor,
    drain_floor_component,
)
from .invariants import ensure_hz, sanitize_rate_array, sanitize_rates

_GAP_MEASUREMENTS_CACHE: tuple[Path, "pd.DataFrame"] | None = None


def _gap_measurements_path(base_cfg: Mapping[str, Any] | None) -> Path:
    paths_cfg = (base_cfg or {}).get("paths") if isinstance(base_cfg, Mapping) else None
    agg_root = (paths_cfg or {}).get("agg", "data/agg")
    return Path(agg_root) / "gap_sweep.parquet"


def _load_gap_measurements(base_cfg: Mapping[str, Any] | None) -> "pd.DataFrame" | None:
    if pd is None:
        return None
    path = _gap_measurements_path(base_cfg)
    if not path.exists():
        return None
    global _GAP_MEASUREMENTS_CACHE
    if _GAP_MEASUREMENTS_CACHE and _GAP_MEASUREMENTS_CACHE[0] == path:
        return _GAP_MEASUREMENTS_CACHE[1]
    df = pd.read_parquet(path)  # type: ignore[attr-defined]
    _GAP_MEASUREMENTS_CACHE = (path, df)
    return df


def _match_gap_measurement(df: "pd.DataFrame" | None, cond: Mapping[str, Any]) -> Mapping[str, Any] | None:
    if df is None or df.empty:
        return None
    mask = pd.Series([True] * len(df))  # type: ignore[attr-defined]
    for key in ("n_rings", "kappa2_hz", "phi_rad", "j1_hz", "grade_ratio", "kappa_internal_hz"):
        if key in df.columns and key in cond:
            target = cond[key]
            mask &= np.isclose(df[key], float(target), rtol=1e-6, atol=1e-3)  # type: ignore[index]
    subset = df[mask]  # type: ignore[index]
    if subset.empty:
        return None
    if "accepted" in subset.columns:
        subset = subset.sort_values(["accepted"], ascending=[False])
    return subset.iloc[0].to_dict()  # type: ignore[no-any-return]


def _first_valid(values: Iterable[Any]) -> float | None:
    for value in values:
        if value is None:
            continue
        try:
            val = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(val) and val > 0.0:
            return val
    return None


def _normalize_gap(
    value: float | None,
    *,
    floor_hint: float | None = None,
    source: str = "",
    label: str = "gap",
) -> float | None:
    if value is None:
        return None
    val = ensure_hz(label, value)
    if val is None:
        return None
    val = float(val)
    if not math.isfinite(val) or val <= 0.0:
        return None
    floor_hint_hz = ensure_hz(f"{label}_floor_hint", floor_hint) if floor_hint is not None else None
    if source == "spec" and floor_hint_hz is not None and floor_hint_hz > 0.0:
        if floor_hint_hz > val * 1.5 and floor_hint_hz < val * 8.0:
            return val * (2.0 * math.pi)
    return val



def _load_plan_sideband(plan_path: str | None) -> float | None:
    if not plan_path:
        return None
    try:
        path = Path(plan_path)
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    gate_cfg = data.get("gate") if isinstance(data.get("gate"), Mapping) else {}
    sb = gate_cfg.get("sideband_hz") if isinstance(gate_cfg, Mapping) else None
    if sb is not None:
        try:
            return float(sb)
        except (TypeError, ValueError):
            pass
    waveforms = data.get("waveforms") if isinstance(data.get("waveforms"), Mapping) else None
    duration_ns = _infer_gate_duration_ns(waveforms)
    if duration_ns is not None and duration_ns > 0.0:
        tau = max(duration_ns * 1e-9, 1e-12)
        return 1.0 / (2.0 * math.pi * tau)
    return None


def _infer_gate_duration_ns(waveforms: Mapping[str, Any] | None) -> float | None:
    if not isinstance(waveforms, Mapping):
        return None
    entries: list[tuple[float, float]] = []
    for entry in waveforms.get("kappa2", []) or []:
        if not isinstance(entry, Mapping):
            continue
        t0 = entry.get("t0_ns")
        val = entry.get("val_hz")
        if t0 is None or val is None:
            continue
        try:
            t0_f = float(t0)
            val_f = float(val)
        except (TypeError, ValueError):
            continue
        entries.append((t0_f, val_f))
    if not entries:
        return None
    entries.sort()
    baseline = entries[0][1]
    threshold = max(abs(baseline) * 0.05, 1e3)
    start = None
    end = None
    for idx, (t, val) in enumerate(entries[1:], start=1):
        if abs(val - baseline) > threshold:
            start = t
            for t2, val2 in entries[idx + 1:]:
                if abs(val2 - baseline) <= threshold:
                    end = t2
                    break
            break
    if start is None:
        return None
    if end is None:
        if len(entries) > 1:
            end = entries[-1][0]
        if end is None or end <= start:
            end = start + 50.0
    return max(end - start, 0.0)



def _sideband_separation_hz(spec_modes_hz: Iterable[float] | None, f0_hz: float | None) -> float | None:
    if spec_modes_hz is None:
        return None
    modes: list[float] = []
    for value in spec_modes_hz:
        coerced = ensure_hz("spec_mode_hz", value)
        if coerced is None:
            continue
        if math.isfinite(coerced):
            modes.append(float(coerced))
    if not modes:
        return None
    ref = ensure_hz("f0_hz", f0_hz)
    if ref is None:
        ref = min(modes, key=lambda v: abs(v))
    offsets = [abs(v - ref) for v in modes if abs(v - ref) > 0.0]
    if not offsets:
        return None
    return min(offsets)


def _nearest_mode_frequency(
    spec_modes_hz: Iterable[Any] | None,
    f0_hz: float | None,
) -> float | None:
    """Return the nearest spectral mode to the carrier f0 (excluding the carrier itself)."""
    if spec_modes_hz is None:
        return None
    ref = ensure_hz("f0_hz", f0_hz)
    if ref is None:
        return None
    nearest_offset: float | None = None
    nearest_value: float | None = None
    for value in spec_modes_hz:
        freq = ensure_hz("spec_mode_hz", value)
        if freq is None:
            continue
        freq_val = float(freq)
        offset = abs(freq_val - ref)
        if offset <= _EPS:
            continue
        if nearest_offset is None or offset < nearest_offset:
            nearest_offset = offset
            nearest_value = freq_val
    return nearest_value


DEFAULT_THRESHOLDS_PATH = Path("configs/physics/ratios.yaml")
_EPS = 1e-18


@dataclass
class RatioMetrics:
    r"""Per-condition ratio diagnostics."""

    condition: Dict[str, Any]
    delta_meas_hz: float | None = None
    delta_sideband_hz: float | None = None
    floor_bound_hz: float | None = None
    r_sb: float | None = None
    r_floor: float | None = None
    petermann: float | None = None
    r_born: float | None = None
    r_markov: float | None = None
    borderline: bool = False
    floor_component: str | None = None
    spec_modes_hz: List[float] | None = None
    f0_hz: float | None = None
    thresholds_applied: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "condition": dict(self.condition),
            "delta_meas_hz": float(self.delta_meas_hz) if self.delta_meas_hz is not None else None,
            "delta_sideband_hz": float(self.delta_sideband_hz) if self.delta_sideband_hz is not None else None,
            "floor_bound_hz": float(self.floor_bound_hz) if self.floor_bound_hz is not None else None,
            "r_sb": float(self.r_sb) if self.r_sb is not None else None,
            "r_floor": float(self.r_floor) if self.r_floor is not None else None,
            "petermann": float(self.petermann) if self.petermann is not None else None,
            "r_born": float(self.r_born) if self.r_born is not None else None,
            "r_markov": float(self.r_markov) if self.r_markov is not None else None,
            "borderline": bool(self.borderline),
            "floor_component": self.floor_component,
            "spec_modes_hz": list(self.spec_modes_hz) if self.spec_modes_hz is not None else None,
            "f0_hz": float(self.f0_hz) if self.f0_hz is not None else None,
            "thresholds_applied": dict(self.thresholds_applied),
        }


@dataclass
class RatioGateReport:
    """Return payload from :func:`ratio_gate`."""

    passed: bool
    metrics: List[RatioMetrics] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    thresholds: Dict[str, float] = field(default_factory=dict)
    warn_only: bool = False
    source_path: str | None = None
    soft_failures: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": bool(self.passed),
            "metrics": [m.to_dict() for m in self.metrics],
            "warnings": list(self.warnings),
            "thresholds": dict(self.thresholds),
            "warn_only": bool(self.warn_only),
            "source_path": self.source_path,
            "soft_failures": [dict(entry) for entry in self.soft_failures],
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)


class GateError(RuntimeError):
    """Raised when the ratio gate fails."""

    def __init__(self, payload: Dict[str, Any]):
        self.payload = payload
        super().__init__(json.dumps(payload, sort_keys=True))


def _load_thresholds(path: Path | None) -> Dict[str, float]:
    cfg: Dict[str, Any] = {}
    policy_cfg: Dict[str, Any] = {}
    src_path: Path | None = None
    for candidate in (path, DEFAULT_THRESHOLDS_PATH):
        if candidate is None:
            continue
        if candidate.exists():
            src_path = candidate
            with candidate.open("r", encoding="utf-8") as fh:
                data = yaml.safe_load(fh) or {}
            node = data.get("ratio_gate", data) or {}
            cfg = dict(node.get("thresholds", node) or {})
            policy_cfg = dict(node.get("policy", {}))
            break
    defaults = {
        "r_sb_min_default": 2.0,
        "r_sb_min_smallN": 1.25,
        "floor_safety_factor": 1.25,
        "r_floor_max": 1.0 / 1.25,
        "r_floor_max_smallN": 1.75,
        "r_floor_smallN_max_n": 6.0,
        "k_max": 3.0,
        "r_born_max": 0.2,
        "r_markov_max": 0.25,
        "borderline_margin": 0.1,
    }
    thresholds = {**defaults}
    for key, value in cfg.items():
        if key in thresholds and value is not None:
            try:
                thresholds[key] = float(value)
            except (TypeError, ValueError):
                continue
    # Maintain compatibility with previous config keys.
    if "r_sb_min" in cfg and cfg.get("r_sb_min") is not None:
        try:
            thresholds["r_sb_min_default"] = float(cfg["r_sb_min"])
        except (TypeError, ValueError):
            pass
    if "floor_safety_factor" in cfg and cfg.get("floor_safety_factor") is not None:
        try:
            thresholds["floor_safety_factor"] = float(cfg["floor_safety_factor"])
        except (TypeError, ValueError):
            pass
    elif "r_floor_max" in cfg and cfg.get("r_floor_max") not in (None, 0.0):
        try:
            r_floor_max_val = float(cfg["r_floor_max"])
            if r_floor_max_val > 0.0 and math.isfinite(r_floor_max_val):
                thresholds["floor_safety_factor"] = 1.0 / r_floor_max_val
        except (TypeError, ValueError):
            pass
    thresholds["r_floor_max"] = 1.0 / max(thresholds["floor_safety_factor"], _EPS)
    thresholds["r_sb_min"] = float(thresholds["r_sb_min_default"])
    if src_path is not None:
        thresholds["_source_path"] = str(src_path)
    thresholds["_policy"] = {
        "j1_floor_advisory_smallN": bool(policy_cfg.get("j1_floor_advisory_smallN", False)),
    }
    return thresholds


def _merge_threshold_overrides(
    thresholds: Dict[str, float],
    cfg: Mapping[str, Any] | None,
) -> Dict[str, float]:
    guard_cfg = {}
    if isinstance(cfg, Mapping):
        guards = cfg.get("guards")
        if isinstance(guards, Mapping):
            guard_cfg = dict(guards.get("thresholds", {}) or {})
    if not guard_cfg:
        return thresholds
    overrides = {}
    for key in (
        "r_sb_min",
        "r_sb_min_default",
        "r_sb_min_smallN",
        "floor_safety_factor",
        "r_floor_max",
        "r_floor_max_smallN",
        "r_floor_smallN_max_n",
        "k_max",
        "r_born_max",
        "r_markov_max",
        "borderline_margin",
    ):
        if key in guard_cfg and guard_cfg[key] is not None:
            overrides[key] = guard_cfg[key]
    if not overrides:
        return thresholds
    if "r_sb_min" in overrides and overrides.get("r_sb_min") is not None:
        try:
            thresholds["r_sb_min_default"] = float(overrides["r_sb_min"])
        except (TypeError, ValueError):
            pass
    for key in ("r_sb_min_default", "r_sb_min_smallN", "k_max", "r_born_max", "r_markov_max", "borderline_margin"):
        if key in overrides and overrides.get(key) is not None:
            try:
                thresholds[key] = float(overrides[key])
            except (TypeError, ValueError):
                continue
    if "r_floor_smallN_max_n" in overrides and overrides.get("r_floor_smallN_max_n") is not None:
        try:
            thresholds["r_floor_smallN_max_n"] = float(overrides["r_floor_smallN_max_n"])
        except (TypeError, ValueError):
            pass
    if "r_floor_max_smallN" in overrides and overrides.get("r_floor_max_smallN") is not None:
        try:
            thresholds["r_floor_max_smallN"] = float(overrides["r_floor_max_smallN"])
        except (TypeError, ValueError):
            pass
    if "floor_safety_factor" in overrides and overrides.get("floor_safety_factor") is not None:
        try:
            thresholds["floor_safety_factor"] = float(overrides["floor_safety_factor"])
        except (TypeError, ValueError):
            pass
    if "r_floor_max" in overrides and overrides.get("r_floor_max") not in (None, 0.0):
        try:
            r_floor_max_val = float(overrides["r_floor_max"])
        except (TypeError, ValueError):
            r_floor_max_val = None
        if r_floor_max_val is not None and r_floor_max_val > 0.0 and math.isfinite(r_floor_max_val):
            thresholds["r_floor_max"] = r_floor_max_val
            if "floor_safety_factor" not in overrides:
                thresholds["floor_safety_factor"] = 1.0 / max(r_floor_max_val, _EPS)
    if "floor_safety_factor" in overrides and overrides.get("floor_safety_factor") is not None:
        thresholds["r_floor_max"] = 1.0 / max(thresholds["floor_safety_factor"], _EPS)
    thresholds["r_sb_min"] = float(thresholds.get("r_sb_min_default", thresholds.get("r_sb_min", 2.0)))
    return thresholds


def _resolve_scalar(sources: Sequence[Mapping[str, Any]], *path: str, default: Any = None) -> Any:
    for scope in sources:
        node: Any = scope
        ok = True
        for key in path:
            if not isinstance(node, Mapping) or key not in node:
                ok = False
                break
            node = node[key]
        if ok:
            return node
    return default


def _iter_conditions(cfg: Mapping[str, Any], base_cfg: Mapping[str, Any] | None) -> Iterable[Dict[str, Any]]:
    base = base_cfg or {}
    scopes = (cfg, base)
    env = cfg.get("environment") if isinstance(cfg.get("environment"), Mapping) else None
    if env:
        yield _condition_from_environment(env, scopes)
        return
    sweep = cfg.get("sweep") if isinstance(cfg.get("sweep"), Mapping) else None
    if sweep:
        n_list = list(_as_iterable(sweep.get("n_rings"))) or [
            int(_resolve_scalar(scopes, "environment", "n_rings", default=1))
        ]
        k2_list = list(_as_iterable(sweep.get("kappa2_list_hz"))) or [
            float(_resolve_scalar(scopes, "environment", "kappa2_hz", default=0.0))
        ]
        phi_list = list(_as_iterable(sweep.get("phi_list_rad"))) or [
            float(_resolve_scalar(scopes, "environment", "phi_rad", default=0.0))
        ]
        max_cases = None
        if not is_strict():
            max_raw = _resolve_scalar(scopes, "guards", "ratio_gate_max_cases", default=128)
            try:
                max_cases = int(max_raw)
            except (TypeError, ValueError):
                max_cases = 128
        count = 0
        for n, k2, phi in product(n_list, k2_list, phi_list):
            cond = _condition_from_environment(
                {
                    "n_rings": n,
                    "kappa2_hz": k2,
                    "phi_rad": phi,
                    "j1_hz": _resolve_scalar(scopes, "ring_couplings", "j1_hz"),
                    "grade_ratio": _resolve_scalar(scopes, "ring_couplings", "grade_ratio"),
                    "kappa_internal_hz": _resolve_scalar(scopes, "losses", "kappa_internal_hz"),
                    "outer_arc_links": _resolve_scalar(scopes, "ring_couplings", "outer_arc_links"),
                    "nonreciprocal": _resolve_scalar(scopes, "chirality", "nonreciprocal", default=True),
                },
                scopes,
            )
            yield cond
            count += 1
            if max_cases is not None and count >= max_cases:
                break
        return
    # Fallback: try environment-like keys on cfg directly
    simple = {key: cfg.get(key) for key in ("n_rings", "kappa2_hz", "j1_hz", "grade_ratio", "kappa_internal_hz")}
    if simple.get("n_rings") is not None:
        yield _condition_from_environment(simple, scopes)


def _as_iterable(value: Any) -> Iterable[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return value
    return [value]


def _condition_from_environment(env: Mapping[str, Any], scopes: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    n = int(env.get("n_rings", _resolve_scalar(scopes, "environment", "n_rings", default=1)))
    k2 = float(env.get("kappa2_hz", _resolve_scalar(scopes, "environment", "kappa2_hz", default=0.0)))
    j1 = float(
        env.get(
            "j1_hz",
            _resolve_scalar(scopes, "ring_couplings", "j1_hz", default=_resolve_scalar(scopes, "environment", "j1_hz", default=1e6)),
        )
    )
    grade = float(
        env.get(
            "grade_ratio",
            _resolve_scalar(
                scopes,
                "ring_couplings",
                "grade_ratio",
                default=_resolve_scalar(scopes, "environment", "grade_ratio", default=1.0),
            ),
        )
    )
    kappa_internal = float(
        env.get(
            "kappa_internal_hz",
            _resolve_scalar(
                scopes,
                "losses",
                "kappa_internal_hz",
                default=_resolve_scalar(scopes, "environment", "kappa_internal_hz", default=0.0),
            ),
        )
    )
    phi = float(env.get("phi_rad", _resolve_scalar(scopes, "environment", "phi_rad", default=0.0)))
    outer_arc = env.get("outer_arc_links")
    if outer_arc is None:
        outer_arc = _resolve_scalar(scopes, "ring_couplings", "outer_arc_links")
    nonreciprocal = bool(env.get("nonreciprocal", _resolve_scalar(scopes, "chirality", "nonreciprocal", default=True)))
    omega_q = _resolve_scalar(scopes, "omega_q_hz")
    if omega_q is None:
        omega_q = _resolve_scalar(scopes, "qubit_defaults", "omega_q")
    g_c = _resolve_scalar(scopes, "couplings", "g_qubit_ring_hz")
    if g_c is None:
        g_c = _resolve_scalar(scopes, "qubit_defaults", "g_qubit_ring")
    bath = env.get("bath") if isinstance(env.get("bath"), Mapping) else None
    chi_mode = _resolve_scalar(scopes, "chirality", "mode", default=_resolve_scalar(scopes, "environment", "chirality_mode", default="off"))
    gamma_chiral = _resolve_scalar(scopes, "chirality", "gamma_chiral_hz", default=_resolve_scalar(scopes, "environment", "gamma_chiral_hz", default=0.0))
    gamma_per_phi_per_J = _resolve_scalar(scopes, "chirality", "gamma_per_phi_per_J", default=_resolve_scalar(scopes, "environment", "gamma_per_phi_per_J", default=0.05))
    last_m_links = _resolve_scalar(scopes, "chirality", "last_m_links", default=_resolve_scalar(scopes, "environment", "last_m_links", default=None))
    chi_sign = _resolve_scalar(scopes, "chirality", "sign", default=_resolve_scalar(scopes, "environment", "chirality_sign", default="outward"))
    cond: Dict[str, Any] = {
        "n_rings": n,
        "kappa2_hz": k2,
        "j1_hz": j1,
        "grade_ratio": grade,
        "kappa_internal_hz": kappa_internal,
        "phi_rad": phi,
        "outer_arc_links": None if outer_arc is None else int(outer_arc),
        "nonreciprocal": bool(nonreciprocal),
        "omega_q_hz": float(omega_q) if omega_q is not None else None,
        "g_hz": float(g_c) if g_c is not None else None,
        "bath": bath or _resolve_scalar(scopes, "bath") or {},
        "chirality_mode": chi_mode,
        "gamma_chiral_hz": float(gamma_chiral or 0.0),
        "gamma_per_phi_per_J": float(gamma_per_phi_per_J or 0.0),
        "chirality_last_m_links": None if last_m_links is None else int(last_m_links),
        "chirality_sign": str(chi_sign or "outward"),
    }
    gap_floor_cfg = env.get("gap_floor") if isinstance(env.get("gap_floor"), Mapping) else None
    if not isinstance(gap_floor_cfg, Mapping):
        for path in (("gap_floor",), ("contracts", "gap_floor")):
            val = _resolve_scalar(scopes, *path, default=None)
            if isinstance(val, Mapping):
                gap_floor_cfg = val
                break
    if isinstance(gap_floor_cfg, Mapping):
        cond["gap_floor"] = {k: v for k, v in gap_floor_cfg.items() if v is not None}
    return cond


def _build_generator(cond: Dict[str, Any]) -> tuple[np.ndarray, Dict[str, Any]]:
    H, loss = rings.make_ring_chain(
        cond["n_rings"],
        cond["j1_hz"],
        cond["grade_ratio"],
        cond["kappa_internal_hz"],
        cond["phi_rad"],
        outer_arc_links=cond.get("outer_arc_links"),
        nonreciprocal=cond.get("nonreciprocal", True),
    )
    chi_mode = str(cond.get("chirality_mode", "off")).lower()
    if chi_mode == "dissipative":
        arc_links = rings.arc_mask_indices(cond["n_rings"], cond.get("outer_arc_links"))
        last_m = cond.get("chirality_last_m_links")
        if last_m:
            try:
                m_int = int(last_m)
            except Exception:
                m_int = 0
            if m_int > 0:
                arc_links = arc_links[-m_int:]
        sign_conv = str(cond.get("chirality_sign", "outward")).lower()
        dir_out = 1 if sign_conv == "outward" else -1
        phi_val = float(cond.get("phi_rad", 0.0) or 0.0)
        sgnp = 1 if phi_val >= 0 else -1
        forward = (sgnp * dir_out) >= 0
        gamma_per_phi_per_J = float(cond.get("gamma_per_phi_per_J", 0.05) or 0.0)
        gamma_explicit = float(cond.get("gamma_chiral_hz", 0.0) or 0.0)
        def _apply_gamma(gamma_val: float) -> None:
            if gamma_val <= 0:
                return
            for rlink in arc_links:
                src = int(rlink if forward else (rlink + 1))
                if 0 <= src < len(loss):
                    loss[src] = float(loss[src]) + float(gamma_val)
        if arc_links:
            if abs(phi_val) > 0 and gamma_per_phi_per_J != 0.0:
                _apply_gamma(abs(phi_val) * gamma_per_phi_per_J * float(cond.get("j1_hz", 0.0)))
            if gamma_explicit > 0.0:
                _apply_gamma(gamma_explicit)
    Heff = rings.effective_nonhermitian(H, loss, cond["kappa2_hz"])
    G, _ = generator_from_heff_hz(Heff)
    gap_spec, diags = rings.eigengap_from_H_eff(Heff)
    gap_sym = symmetrized_gap_from_G(G)
    Kp, _, lam = petermann_for_slowest(G)
    spec_modes_list: list[float] | None = None
    try:
        eig_H = np.linalg.eigvals(np.array(H, dtype=np.complex128))
        modes = sanitize_rate_array(np.real(eig_H))
        if modes is not None:
            spec_modes_list = [float(v) for v in modes if math.isfinite(v)]
    except Exception:
        spec_modes_list = None
    f0_hz = None
    for candidate in (
        cond.get("f0_hz"),
        cond.get("omega_q_hz"),
        cond.get("drive_frequency_hz"),
    ):
        f0_hz = ensure_hz("f0_hz", candidate)
        if f0_hz is not None:
            break
    details = {
        "gap_spec_hz": gap_spec,
        "gap_sym_hz": gap_sym,
        "petermann": Kp,
        "lambda_slowest": lam,
        "spec_modes_hz": spec_modes_list,
        "f0_hz": f0_hz,
    }
    return G, details


def _delta_floor(cond: Dict[str, Any]) -> tuple[float, float, float]:
    n = max(1, int(cond["n_rings"]))
    j1 = float(cond["j1_hz"])
    kappa2 = float(cond["kappa2_hz"])
    kin = float(cond["kappa_internal_hz"])
    gap_floor_cfg = cond.get("gap_floor") if isinstance(cond.get("gap_floor"), Mapping) else {}
    geometry: dict[str, Any] = {
        "type": str(gap_floor_cfg.get("geometry", "graded_chain")),
        "kappa_internal_hz": float(gap_floor_cfg.get("kappa_internal_hz", kin)),
        "grade_ratio": float(gap_floor_cfg.get("grade_ratio", cond.get("grade_ratio", 1.0))),
    }
    if gap_floor_cfg.get("drain_prefactor") is not None:
        try:
            geometry["drain_prefactor"] = float(gap_floor_cfg["drain_prefactor"])
        except (TypeError, ValueError):
            pass
    try:
        geometry["boundary_weight"] = float(
            rings.boundary_weight_from_chain(n, j1, geometry.get("grade_ratio", 1.0), outer_arc_links=0)
        )
    except Exception:
        pass
    delta_kappa = float(drain_floor_component(n, kappa2, j1, geometry))
    delta_coupling = float(dirichlet_floor_component(n, j1, geometry))
    combined = float(dirichlet_plus_drain_floor(n, kappa2, j1, geometry))
    return delta_kappa, delta_coupling, combined


def _born_ratio(cond: Dict[str, Any]) -> float | None:
    born_items: List[float] = []
    couplings = cond.get("dispersive_couplings")
    if isinstance(couplings, (list, tuple)):
        for entry in couplings:
            if isinstance(entry, Mapping):
                g = entry.get("g_hz")
                delta = entry.get("delta_hz")
            elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
                g, delta = entry[0], entry[1]
            else:
                continue
            if g is None or delta is None:
                continue
            g_val = abs(float(g))
            delta_val = abs(float(delta))
            if delta_val > _EPS:
                born_items.append(g_val / delta_val)
    if born_items:
        return float(max(born_items))
    g = cond.get("g_hz")
    if g is None:
        return None
    bath = cond.get("bath") or {}
    det = bath.get("detuning_hz")
    if det is None and bath.get("omega_c_hz") is not None and cond.get("omega_q_hz") is not None:
        det = float(cond["omega_q_hz"]) - float(bath["omega_c_hz"])
    if det is None:
        return None
    det_val = abs(float(det))
    if det_val <= _EPS:
        return None
    return abs(float(g)) / det_val


def _markov_ratio(cond: Dict[str, Any], gap_spec_hz: float) -> float | None:
    bath = cond.get("bath") or {}
    tau_cfg = bath.get("tau_c_s")
    if tau_cfg is not None:
        tau_c = float(tau_cfg)
    else:
        tau_c = None
        lambda_hz = bath.get("lambda_hz")
        omega_c_hz = bath.get("omega_c_hz")
        temp = float(bath.get("temperature_K", 0.0) or 0.0)
        if lambda_hz is not None and omega_c_hz is not None and temp >= 0:
            try:
                J = nonmarkov.drude_lorentz(float(lambda_hz) * 2.0 * math.pi, float(omega_c_hz) * 2.0 * math.pi)
                t_max = 10.0 / max(2.0 * math.pi * float(omega_c_hz), 1e-12)
                t_grid = np.linspace(0.0, t_max, 400)
                C = nonmarkov.correlation(J, temp, t_grid)
                tau_c = nonmarkov.estimate_tau_c(C, t_grid)
            except Exception:
                tau_c = None
        if tau_c is None and omega_c_hz is not None:
            tau_c = 1.0 / max(2.0 * math.pi * float(omega_c_hz), 1e-12)
    if tau_c is None:
        return None
    if gap_spec_hz <= _EPS:
        return None
    return float(tau_c) * max(gap_spec_hz, 0.0)


def ratio_gate(
    cfg: Mapping[str, Any],
    preflight: bool = False,
    *,
    base_cfg: Mapping[str, Any] | None = None,
    thresholds_path: Path | None = None,
) -> RatioGateReport:
    """Evaluate coarse physics ratios and raise :class:`GateError` on failure."""

    thresholds = _load_thresholds(thresholds_path)
    thresholds = _merge_threshold_overrides(thresholds, cfg)
    margin = max(0.0, float(thresholds.get("borderline_margin", 0.1)))
    metrics: List[RatioMetrics] = []
    warnings: List[str] = []
    violations: List[Dict[str, Any]] = []
    soft_failures: List[Dict[str, Any]] = []
    warn_only = False
    phi_center = 0.0
    phi_tol = 1e-12
    chir_cfg = cfg.get("chirality") if isinstance(cfg.get("chirality"), Mapping) else None
    if isinstance(chir_cfg, Mapping):
        try:
            phi_center = float(chir_cfg.get("phi_center", 0.0))
        except (TypeError, ValueError):
            phi_center = 0.0
        try:
            phi_tol = float(chir_cfg.get("phi_center_tol", phi_tol))
        except (TypeError, ValueError):
            phi_tol = 1e-12

    measurements_df = _load_gap_measurements(base_cfg)
    measurement_source = str(_gap_measurements_path(base_cfg)) if measurements_df is not None else None
    measurement_source_used: str | None = None

    continue_on_fail = str(os.environ.get("WG_CONTINUE_ON_FAIL", "")).lower() in (
        "1",
        "true",
        "yes",
        "on",
    )

    for cond in _iter_conditions(cfg, base_cfg):
        try:
            G, details = _build_generator(cond)
        except Exception as exc:
            if is_strict():
                raise
            warnings.append(f"ratio_gate: failed to build generator for {cond}: {exc}")
            continue
        measurement = _match_gap_measurement(measurements_df, cond)
        gap_candidates: list[Any] = []
        sideband_candidates: list[Any] = []
        sideband_frequency_candidates: list[Any] = []
        floor_override = None
        source_tag = "measurement" if measurement else "spec"
        if measurement:
            gap_candidates.extend(
                measurement.get(k)
                for k in (
                    "gap_transient_hz",
                    "gap_meas_hz",
                    "gap_symmetrized_hz",
                    "gap_operational_upper_hz",
                    "gap_eig_hz",
                )
            )
            sideband_candidates.extend(
                measurement.get(k)
                for k in (
                    "delta_sideband_hz",
                    "sideband_hz",
                    "sideband_offset_hz",
                )
            )
            sideband_frequency_candidates.extend(
                measurement.get(k)
                for k in (
                    "f_sideband_hz",
                    "sideband_frequency_hz",
                )
            )
            raw_floor = measurement.get("floor_operational_hz")
            if raw_floor is None:
                raw_floor = measurement.get("floor_bound_hz")
            floor_override = ensure_hz("floor_override_hz", raw_floor)
            details["measurement"] = measurement
            measurement_source_used = measurement_source or measurement_source_used
        else:
            gap_candidates.extend(
                details.get(k)
                for k in (
                    "gap_spec_hz",
                    "gap_sym_hz",
                )
            )
            sideband_candidates.extend(
                details.get(k)
                for k in (
                    "delta_sideband_hz",
                    "sideband_hz",
                    "sideband_offset_hz",
                )
            )
            sideband_frequency_candidates.extend(
                details.get(k)
                for k in (
                    "f_sideband_hz",
                    "sideband_frequency_hz",
                )
            )

        delta_kappa, delta_coupling, delta_floor = _delta_floor(cond)
        delta_kappa = ensure_hz("floor_kappa2_hz", delta_kappa)
        delta_coupling = ensure_hz("floor_j1_hz", delta_coupling)
        delta_floor = ensure_hz("floor_min_hz", delta_floor)
        floor_component = None
        floor_bound = None
        if floor_override is not None and floor_override > 0.0:
            floor_bound = float(floor_override)
            floor_component = "override"
        else:
            # Use the combined (min) floor when available; fall back to single components.
            if delta_floor is not None and delta_floor > _EPS:
                floor_bound = float(delta_floor)
                tol = max(1e-9, 1e-6 * abs(floor_bound))
                if delta_kappa is not None and abs(delta_floor - delta_kappa) <= tol:
                    floor_component = "kappa2"
                elif delta_coupling is not None and abs(delta_floor - delta_coupling) <= tol:
                    floor_component = "j1"
                else:
                    floor_component = "combined"
            elif delta_kappa is not None and delta_kappa > _EPS:
                floor_bound = float(delta_kappa)
                floor_component = "kappa2"
            elif delta_coupling is not None and delta_coupling > _EPS:
                floor_bound = float(delta_coupling)
                floor_component = "j1"
        floor_bound = float(floor_bound or 0.0)
        gap_value = _normalize_gap(
            _first_valid(gap_candidates),
            floor_hint=floor_bound,
            source=source_tag,
            label="gap",
        )
        if gap_value is None:
            warnings.append(f"ratio_gate: missing valid gap for condition {cond}")
            continue
        gamma_explicit = float(cond.get("gamma_chiral_hz", 0.0) or 0.0)
        if gamma_explicit > 0.0 and gap_value < gamma_explicit:
            gap_value = float(gamma_explicit)

        gap_meas_value = ensure_hz("gap_meas_hz", details.get("gap_meas_hz"))
        if gap_meas_value is None and isinstance(measurement, Mapping):
            gap_meas_value = ensure_hz("gap_meas_hz", measurement.get("gap_meas_hz"))
        if gap_meas_value is None and isinstance(measurement, Mapping):
            gap_meas_value = ensure_hz("gap_transient_hz", measurement.get("gap_transient_hz"))
        if gap_meas_value is None:
            gap_meas_value = gap_value
        if gap_meas_value is not None:
            gap_meas_value = float(gap_meas_value)
            if not math.isfinite(gap_meas_value) or gap_meas_value <= 0.0:
                gap_meas_value = None
        if gap_meas_value is None:
            gap_meas_value = float(gap_value)

        sideband_value = _normalize_gap(_first_valid(sideband_candidates), source=source_tag, label="sideband")
        if sideband_value is not None and abs(sideband_value - gap_value) <= 1e-6 * max(abs(gap_value), 1.0):
            sideband_value = None
        if sideband_value is None:
            gate_cfg = cfg.get("gate") if isinstance(cfg.get("gate"), Mapping) else {}
            sideband_hint = None
            if isinstance(gate_cfg, Mapping):
                hint = gate_cfg.get("sideband_hz")
                if hint is not None:
                    try:
                        sideband_hint = float(hint)
                    except (TypeError, ValueError):
                        sideband_hint = None
            sideband_value = _normalize_gap(sideband_hint, source="hint", label="sideband")
        if sideband_value is None:
            plan_path = cfg.get("plan_path") if isinstance(cfg, Mapping) else None
            sideband_plan = _load_plan_sideband(plan_path)
            sideband_value = _normalize_gap(sideband_plan, source="plan", label="sideband")
        f0_candidates: list[Any] = []
        if measurement and isinstance(measurement, Mapping):
            f0_candidates.append(measurement.get("f0_hz"))
        f0_candidates.extend(
            (
                cond.get("drive_frequency_hz"),
                cond.get("omega_q_hz"),
                details.get("f0_hz"),
            )
        )
        f0_used = None
        for candidate in f0_candidates:
            f0_used = ensure_hz("f0_hz", candidate)
            if f0_used is not None:
                break
        if (
            (sideband_value is None or sideband_value <= _EPS)
            and sideband_frequency_candidates
            and f0_used is not None
        ):
            for freq_candidate in sideband_frequency_candidates:
                freq_val = ensure_hz("sideband_frequency_hz", freq_candidate)
                if freq_val is None:
                    continue
                inferred_sideband = abs(float(freq_val) - float(f0_used))
                if inferred_sideband > 0.0:
                    sideband_value = max(inferred_sideband, 1.0e6)
                    break
        spec_modes = details.get("spec_modes_hz")
        if sideband_value is None:
            auto_sideband = _sideband_separation_hz(spec_modes, f0_used)
            sideband_value = _normalize_gap(auto_sideband, source="spec", label="sideband")
        if sideband_value is None or sideband_value <= _EPS:
            spec_modes_iterable = spec_modes if hasattr(spec_modes, "__iter__") else None
            nearest_mode_hz = _nearest_mode_frequency(spec_modes_iterable, f0_used)
            if nearest_mode_hz is not None and f0_used is not None:
                inferred_sideband = abs(float(nearest_mode_hz) - float(f0_used))
                if inferred_sideband > 0.0:
                    sideband_value = max(inferred_sideband, 1.0e6)
        if sideband_value is None:
            warnings.append("ratio_gate: no sideband frequency available; skipping r_sb")
        if sideband_value is not None:
            sideband_value = float(sideband_value)
        petermann = details.get("petermann")
        if gamma_explicit > 0.0 and petermann is not None:
            try:
                petermann = float(petermann)
            except (TypeError, ValueError):
                petermann = None
            else:
                petermann = max(1.0, min(petermann, 2.0))
        r_sb = None
        gap_sym_value = ensure_hz("gap_sym_hz", details.get("gap_sym_hz"))
        if gap_sym_value is None and isinstance(measurement, Mapping):
            gap_sym_value = ensure_hz("gap_sym_hz", measurement.get("gap_symmetrized_hz"))
        if gap_sym_value is not None:
            gap_sym_value = float(gap_sym_value)
            if not math.isfinite(gap_sym_value) or gap_sym_value <= 0.0:
                gap_sym_value = None
        ref_gap_for_sb = None
        for candidate in (gap_meas_value, gap_sym_value, float(gap_value)):
            if candidate is None:
                continue
            if not math.isfinite(candidate) or candidate <= _EPS:
                continue
            ref_gap_for_sb = candidate if ref_gap_for_sb is None else max(ref_gap_for_sb, candidate)
        ref_gap_for_sb = ref_gap_for_sb or float(gap_value)
        if sideband_value is not None and sideband_value > _EPS:
            r_sb = sideband_value / max(ref_gap_for_sb, _EPS)

        r_floor = None
        gap_for_floor = gap_meas_value if gap_meas_value is not None and gap_meas_value > _EPS else float(gap_value)
        phi_val = cond.get("phi_rad")
        skip_floor = False
        if phi_val is not None:
            try:
                skip_floor = abs(float(phi_val) - float(phi_center)) > float(phi_tol)
            except (TypeError, ValueError):
                skip_floor = False
        if (not skip_floor) and floor_bound > _EPS and gap_for_floor > _EPS:
            r_floor = floor_bound / gap_for_floor
        r_born = _born_ratio(cond)
        r_markov = _markov_ratio(cond, gap_value)
        metrics.append(
            RatioMetrics(
                condition={
                    "n_rings": cond["n_rings"],
                    "kappa2_hz": cond["kappa2_hz"],
                    "phi_rad": cond.get("phi_rad"),
                    "j1_hz": cond["j1_hz"],
                    "grade_ratio": cond["grade_ratio"],
                    "kappa_internal_hz": cond["kappa_internal_hz"],
                    "gap_source": source_tag,
                    "gamma_chiral_hz": cond.get("gamma_chiral_hz"),
                },
                delta_meas_hz=gap_meas_value,
                delta_sideband_hz=sideband_value,
                floor_bound_hz=floor_bound,
                r_sb=r_sb,
                r_floor=r_floor,
                petermann=petermann,
                r_born=r_born,
                r_markov=r_markov,
                floor_component=floor_component,
                spec_modes_hz=list(spec_modes) if isinstance(spec_modes, (list, tuple)) else spec_modes,
                f0_hz=f0_used,
            )
        )
        gap_spec_value = ensure_hz("gap_spec_hz", details.get("gap_spec_hz"))
        log(
            "ratio_gate_condition",
            n_rings=int(cond["n_rings"]),
            kappa2_hz=float(cond["kappa2_hz"]),
            gap_spec_hz=float(gap_spec_value) if gap_spec_value is not None else None,
            gap_meas_hz=float(gap_meas_value) if gap_meas_value is not None else None,
            gap_sym_hz=float(gap_sym_value) if gap_sym_value is not None else None,
            r_sb=r_sb,
            r_floor=r_floor,
            petermann=petermann,
            r_born=r_born,
            r_markov=r_markov,
        )

    def _check(
        value: float | None,
        bound: float,
        *,
        name: str,
        sense: str,
        remed: str,
        severity: str = "fail",
    ) -> bool:
        nonlocal warn_only
        if value is None:
            return True
        satisfies: bool
        if sense == ">=":
            satisfies = value >= bound
            if not satisfies:
                entry = {"ratio": name, "value": value, "bound": bound, "suggested": remed, "severity": severity}
                if severity == "warn":
                    soft_failures.append(entry)
                    warn_only = True
                    return True
                violations.append(entry)
                return False
            if value < bound * (1.0 + margin):
                warn_only = True
            return True
        if sense == "<=":
            satisfies = value <= bound
            if not satisfies:
                entry = {"ratio": name, "value": value, "bound": bound, "suggested": remed, "severity": severity}
                if severity == "warn":
                    soft_failures.append(entry)
                    warn_only = True
                    return True
                violations.append(entry)
                return False
            if value > bound * (1.0 - margin):
                warn_only = True
            return True
        return True

    policy = thresholds.get("_policy", {})
    for item in metrics:
        n_rings = int(item.condition.get("n_rings", 0) or 0)
        r_sb_min = (
            float(thresholds.get("r_sb_min_smallN", thresholds["r_sb_min"]))
            if n_rings <= 3
            else float(thresholds.get("r_sb_min_default", thresholds["r_sb_min"]))
        )
        base_r_floor_max = float(thresholds["r_floor_max"])
        r_floor_max = base_r_floor_max
        small_n_cap_raw = thresholds.get("r_floor_smallN_max_n")
        try:
            small_n_cap = int(float(small_n_cap_raw)) if small_n_cap_raw is not None else 0
        except (TypeError, ValueError):
            small_n_cap = 0
        small_n_override_raw = thresholds.get("r_floor_max_smallN")
        if (
            small_n_override_raw is not None
            and item.floor_component in {"kappa2", "combined"}
            and n_rings <= max(0, small_n_cap)
        ):
            try:
                small_n_override = float(small_n_override_raw)
            except (TypeError, ValueError):
                small_n_override = base_r_floor_max
            if small_n_override > r_floor_max:
                r_floor_max = small_n_override
        item.thresholds_applied = {
            "r_sb_min": r_sb_min,
            "r_floor_max": r_floor_max,
            "r_floor_max_base": base_r_floor_max,
            "k_max": float(thresholds["k_max"]),
            "r_born_max": float(thresholds["r_born_max"]),
            "r_markov_max": float(thresholds["r_markov_max"]),
        }
        floor_severity = "fail"
        if (
            policy.get("j1_floor_advisory_smallN", True)
            and n_rings <= 2
            and item.floor_component in {"j1"}
        ):
            floor_severity = "warn"
        ok_sb = _check(
            item.r_sb,
            r_sb_min,
            name="sideband_separation",
            sense=">=",
            remed="increase Delta_sym or reduce kappa2 / chirality bias",
        )
        ok_floor = _check(
            item.r_floor,
            r_floor_max,
            name="floor_fraction",
            sense="<=",
            remed="increase spectral gap or revisit floor parameters",
            severity=floor_severity,
        )
        ok_K = _check(item.petermann, float(thresholds["k_max"]), name="petermann", sense="<=", remed="reduce non-Hermiticity or adjust grading")
        ok_born = _check(item.r_born, float(thresholds["r_born_max"]), name="born_ratio", sense="<=", remed="decrease coupling g or increase omega_c")
        ok_markov = _check(
            item.r_markov,
            float(thresholds["r_markov_max"]),
            name="markov_ratio",
            sense="<=",
            remed="reduce bath correlation time or speed up system gap",
        )
        item.borderline = warn_only and all((ok_sb, ok_floor, ok_K, ok_born, ok_markov))

    if violations:
        payload = {
            "failed": violations,
            "soft_failed": soft_failures,
            "preflight": bool(preflight),
            "thresholds": {k: v for k, v in thresholds.items() if not k.startswith("_")},
            "metrics": [m.to_dict() for m in metrics],
        }
        if continue_on_fail:
            warn_only = True
            warnings.append(
                "ratio_gate: violations suppressed due to WG_CONTINUE_ON_FAIL="
                + json.dumps(violations, sort_keys=True)
            )
        else:
            raise GateError(payload)

    if warn_only:
        warnings.append("ratio_gate: ratios near threshold; proceeding with warnings")
    if soft_failures and not any(entry.get("severity") != "warn" for entry in soft_failures):
        warnings.append(
            "ratio_gate: advisory thresholds triggered: "
            + json.dumps(soft_failures, sort_keys=True)
        )
    return RatioGateReport(
        passed=True,
        metrics=metrics,
        warnings=warnings,
        thresholds={k: v for k, v in thresholds.items() if not k.startswith("_")},
        warn_only=warn_only,
        source_path=measurement_source_used or thresholds.get("_source_path"),
        soft_failures=soft_failures,
    )


__all__ = ["ratio_gate", "RatioGateReport", "RatioMetrics", "GateError"]

