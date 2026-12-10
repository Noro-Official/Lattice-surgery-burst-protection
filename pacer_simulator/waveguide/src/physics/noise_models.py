"""Stochastic helpers for logical-noise mixtures."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

import numpy as np

try:  # Optional heavy dependency in minimal environments
    import pandas as pd  # type: ignore
except Exception:  # pragma: no cover - pandas available in production env
    pd = None  # type: ignore

from ..data.schemas import FailEvent, NoiseMixture
from ..engines.qjmc import first_passage
from ..physics.rings import (
    effective_nonhermitian,
    eigengap_from_H_eff,
    make_ring_chain,
)


@dataclass(frozen=True)
class HazardProfile:
    """Hazard estimate together with component-wise contributions."""

    base_rate_hz: float
    bias_xyz: tuple[float, float, float]
    components: Mapping[str, float]


@dataclass(frozen=True)
class DeviceNoiseModel:
    cycle_time_s: float
    gap_hz: float
    filter_corner_hz: float
    residual_rate_hz: float
    burst_cross_section: float
    burst_duty_scale: float


@dataclass(frozen=True)
class FailureSynthesis:
    events: list[FailEvent]
    provenance: Mapping[str, object]


@dataclass(frozen=True)
class OpClassRates:
    """Per-axis hazard rates split by operation class."""

    idle_hz: Dict[str, float]
    cz_hz: Dict[str, float]
    meas_hz: Dict[str, float]
    tau_idle_s: float = 0.0
    tau_cz_s: float = 0.0
    tau_meas_s: float = 0.0

    def total_axis_rate(self, axis: str) -> float:
        axis = axis.upper()
        return float(
            self.idle_hz.get(axis, 0.0)
            + self.cz_hz.get(axis, 0.0)
            + self.meas_hz.get(axis, 0.0)
        )

    def as_mapping(self) -> Dict[str, Any]:
        payload = {
            "idle_hz": dict(self.idle_hz),
            "cz_hz": dict(self.cz_hz),
            "meas_hz": dict(self.meas_hz),
        }
        payload["tau_idle_s"] = float(self.tau_idle_s)
        payload["tau_cz_s"] = float(self.tau_cz_s)
        payload["tau_meas_s"] = float(self.tau_meas_s)
        return payload


class TelegraphProcess:
    """Two-state telegraph process driving per-round dephasing hazards."""

    def __init__(
        self,
        *,
        rate0_hz: float,
        rate1_hz: float,
        amp_rad: float,
        dt_s: float,
        rng: random.Random | None = None,
        initial_state: int = 0,
    ) -> None:
        self.r0 = max(float(rate0_hz), 0.0)
        self.r1 = max(float(rate1_hz), 0.0)
        self.amp = max(float(amp_rad), 0.0)
        self.dt = max(float(dt_s), 0.0)
        self.rng = rng if rng is not None else random.Random()
        self.state = 0 if initial_state <= 0 else 1

    def _switch_rate(self) -> float:
        return self.r0 if self.state == 0 else self.r1

    def _maybe_flip(self) -> None:
        lam = self._switch_rate()
        if lam <= 0.0 or self.dt <= 0.0:
            return
        p_flip = -math.expm1(-lam * self.dt)
        if self.rng.random() < p_flip:
            self.state ^= 1

    def transition_probability(self, old_state: int, new_state: int) -> float:
        """Return the discrete-time transition probability for one dwell.

        The transition is a two-state continuous-time Markov process sampled
        over ``dt``.  Exposing this probability lets the external-noise
        importance sampler accumulate an exact likelihood ratio for a tilted
        telegraph path.
        """
        old = 0 if int(old_state) <= 0 else 1
        new = 0 if int(new_state) <= 0 else 1
        rate = self.r0 if old == 0 else self.r1
        p_flip = -math.expm1(-rate * self.dt) if rate > 0.0 and self.dt > 0.0 else 0.0
        return float(p_flip if new != old else (1.0 - p_flip))

    def rates_for_state(self, state: int) -> Dict[str, float]:
        """Return the induced Z rate without advancing the process."""
        old_state = self.state
        try:
            self.state = 0 if int(state) <= 0 else 1
            # Reuse the exact dwell-to-dephasing expression in ``step`` while
            # preventing a second stochastic transition.
            if self.amp <= 0.0 or self.dt <= 0.0:
                return {"X": 0.0, "Y": 0.0, "Z": 0.0}
            nu = self.r0 + self.r1
            if nu <= 0.0:
                return {"X": 0.0, "Y": 0.0, "Z": 0.0}
            contrast = 4.0 * self.r0 * self.r1 / max(nu * nu, 1e-30)
            if contrast <= 0.0:
                return {"X": 0.0, "Y": 0.0, "Z": 0.0}
            x = nu * self.dt
            exp_term = math.exp(-x) if x < 50.0 else 0.0
            argument = x + exp_term - 1.0
            if argument <= 0.0:
                return {"X": 0.0, "Y": 0.0, "Z": 0.0}
            sigma2 = 2.0 * (self.amp ** 2) * contrast * argument
            if sigma2 <= 0.0:
                return {"X": 0.0, "Y": 0.0, "Z": 0.0}
            exponent = -0.5 * sigma2
            coherence = 0.0 if exponent < -700.0 else math.exp(exponent)
            coherence = min(max(coherence, 0.0), 1.0)
            if coherence <= 0.0:
                return {"X": 0.0, "Y": 0.0, "Z": float(-math.log(1e-18) / max(self.dt, 1e-18))}
            gamma_z = -0.5 * math.log(max(1e-18, coherence)) / max(self.dt, 1e-18)
            return {"X": 0.0, "Y": 0.0, "Z": float(max(0.0, gamma_z))}
        finally:
            self.state = old_state

    def step(self) -> Dict[str, float]:
        """Advance one cycle and return instantaneous hazard rates (Hz)."""
        self._maybe_flip()
        return self.rates_for_state(self.state)


def hz_to_probs(hz: Mapping[str, float], dt_s: float) -> tuple[float, float, float]:
    """Convert per-axis hazard rates to probabilities for a dwell of ``dt_s`` seconds."""

    def one_minus_exp(x: float) -> float:
        if x <= 0.0:
            return 0.0
        if x < 1e-8:
            return x - 0.5 * x * x + (x ** 3) / 6.0
        return 1.0 - math.exp(-x)

    def _conv(rate: float) -> float:
        r = max(float(rate), 0.0)
        if dt_s <= 0.0 or r <= 0.0:
            return 0.0
        prob = one_minus_exp(r * dt_s)
        return min(max(prob, 0.0), 1.0)

    return tuple(_conv(hz.get(axis, 0.0)) for axis in ("X", "Y", "Z"))


def probs_from_hz(hz: Mapping[str, float], dt_s: float) -> tuple[float, float, float]:
    """Compatibility wrapper for legacy callers."""

    return hz_to_probs(hz, dt_s)


_DEFAULT_RING = {
    "n_rings": 5,
    "j1_hz": 1.0e6,
    "grade_ratio": 0.7,
    "kappa_internal_hz": 5.0e3,
    "kappa2_hz": 2.0e5,
    "phi_rad": 0.0,
}


def _normalize_triplet(values: Iterable[float]) -> tuple[float, float, float]:
    arr = [float(v) for v in values]
    total = sum(arr)
    if total <= 0:
        return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    return (arr[0] / total, arr[1] / total, arr[2] / total)


@lru_cache(maxsize=1)
def _device_noise_model() -> DeviceNoiseModel:
    H, loss = make_ring_chain(
        int(_DEFAULT_RING["n_rings"]),
        float(_DEFAULT_RING["j1_hz"]),
        float(_DEFAULT_RING["grade_ratio"]),
        float(_DEFAULT_RING["kappa_internal_hz"]),
        phi_rad=float(_DEFAULT_RING.get("phi_rad", 0.0)),
    )
    Heff = effective_nonhermitian(H, loss, float(_DEFAULT_RING["kappa2_hz"]))
    gap_hz, _ = eigengap_from_H_eff(Heff)
    gap_hz = max(gap_hz, 1.0e3)
    return DeviceNoiseModel(
        cycle_time_s=200e-9,
        gap_hz=gap_hz,
        filter_corner_hz=max(gap_hz, 5.0e3),
        residual_rate_hz=5.0e-6,
        burst_cross_section=0.18,
        burst_duty_scale=1.0,
    )


def _phase_variance_to_rate(sigma2: float, cycle_time_s: float) -> float:
    if sigma2 <= 0.0 or cycle_time_s <= 0.0:
        return 0.0
    p_cycle = 0.5 * (-math.expm1(-0.5 * sigma2))
    p_cycle = min(max(p_cycle, 0.0), 0.95)
    if p_cycle <= 0.0:
        return 0.0
    safe = max(1e-9, 1.0 - p_cycle)
    return -math.log(safe) / cycle_time_s


def _time_filter(freq_hz: np.ndarray, cycle_time_s: float) -> np.ndarray:
    if cycle_time_s <= 0.0:
        return np.ones_like(freq_hz)
    x = np.pi * freq_hz * cycle_time_s
    filt = np.empty_like(freq_hz, dtype=float)
    zero = np.abs(freq_hz) < 1e-12
    filt[zero] = float(cycle_time_s)
    nonzero = ~zero
    filt[nonzero] = np.sin(x[nonzero]) / (np.pi * freq_hz[nonzero])
    return np.square(filt)


def _lorentzian_filter(freq_hz: np.ndarray, cutoff_hz: float) -> np.ndarray:
    cutoff = max(cutoff_hz, 1.0)
    return (cutoff * cutoff) / (freq_hz * freq_hz + cutoff * cutoff)


def _one_over_f_rate(mixture: NoiseMixture, cycle_time_s: float, model: DeviceNoiseModel) -> float:
    S0 = float(mixture.one_over_f.get("S0_rad2_per_Hz", 0.0))
    if S0 <= 0.0:
        return 0.0
    f_lo = max(float(mixture.one_over_f.get("f_lo_hz", 0.1)), 1.0e-6)
    f_hi = max(float(mixture.one_over_f.get("f_hi_hz", model.filter_corner_hz * 50.0)), f_lo * 1.05)
    grid = np.logspace(math.log10(f_lo), math.log10(f_hi), 4096)
    spectral = S0 / np.maximum(grid, 1.0e-9)
    transfer = _time_filter(grid, cycle_time_s) * _lorentzian_filter(grid, model.filter_corner_hz)
    sigma2 = float(np.trapezoid(spectral * transfer, grid))
    return _phase_variance_to_rate(sigma2, cycle_time_s)


def _telegraph_rate(mixture: NoiseMixture, cycle_time_s: float, model: DeviceNoiseModel) -> float:
    amp = float(mixture.telegraph.get("amp_rad", 0.0))
    rate0 = max(float(mixture.telegraph.get("rate0_hz", 0.0)), 0.0)
    rate1 = max(float(mixture.telegraph.get("rate1_hz", 0.0)), 0.0)
    if amp <= 0.0 or rate0 <= 0.0 or rate1 <= 0.0:
        return 0.0
    gamma = rate0 + rate1
    if gamma <= 0.0:
        return 0.0
    f_min = max(1.0e-3, min(rate0, rate1) * 1.0e-2)
    f_max = max(model.filter_corner_hz * 100.0, gamma * 20.0)
    grid = np.logspace(math.log10(f_min), math.log10(f_max), 4096)
    numerator = 4.0 * (amp ** 2) * rate0 * rate1
    denom = gamma * ((2.0 * np.pi * grid) ** 2 + gamma ** 2)
    spectral = numerator / np.maximum(denom, 1.0e-24)
    transfer = _time_filter(grid, cycle_time_s) * _lorentzian_filter(grid, model.filter_corner_hz)
    sigma2 = float(np.trapezoid(spectral * transfer, grid))
    return _phase_variance_to_rate(sigma2, cycle_time_s)


def _burst_rate(mixture: NoiseMixture, cycle_time_s: float, model: DeviceNoiseModel) -> float:
    rate = float(mixture.bursts.get("rate_per_s", 0.0))
    if rate <= 0.0:
        return 0.0
    mean_photons = max(float(mixture.bursts.get("mean_photons", 0.0)), 0.0)
    duration_s = max(float(mixture.bursts.get("duration_mu_s", 0.0)), 0.0) * 1.0e-6
    cross_section = model.burst_cross_section
    p_excitation = 1.0 - math.exp(-cross_section * mean_photons)
    if cycle_time_s > 0.0 and duration_s > 0.0:
        duty = min(1.0, duration_s / cycle_time_s)
    else:
        duty = 1.0
    return rate * p_excitation * duty * model.burst_duty_scale


def _axis_rates_from_profile(profile: HazardProfile) -> Dict[str, float]:
    axes = ("X", "Y", "Z")
    base = max(float(profile.base_rate_hz), 0.0)
    return {
        axis: base * float(profile.bias_xyz[idx]) for idx, axis in enumerate(axes)
    }


def _resolve_dwell_seconds(
    schedule_meta: Optional[Mapping[str, Any]],
    key: str,
) -> float:
    if not isinstance(schedule_meta, Mapping):
        return 0.0
    containers: list[Mapping[str, Any]] = []
    for candidate_key in ("dwell_times", "dwell", "durations", "segments"):
        candidate = schedule_meta.get(candidate_key)
        if isinstance(candidate, Mapping):
            containers.append(candidate)
    containers.append(schedule_meta)
    prefixes = ("", "tau_", "dt_", f"{key}_")
    suffix_scales = {
        "_s": 1.0,
        "_ms": 1e-3,
        "_us": 1e-6,
        "_ns": 1e-9,
    }
    for container in containers:
        for prefix in prefixes:
            bare = f"{prefix}{key}"
            if bare in container:
                value = float(container[bare])
                if value <= 0.0:
                    continue
                return value
            for suffix, scale in suffix_scales.items():
                candidate_key = f"{prefix}{key}{suffix}"
                if candidate_key in container:
                    value = float(container[candidate_key]) * scale
                    if value <= 0.0:
                        continue
                    return value
    return 0.0


def _extract_dwell_seconds(
    schedule_meta: Optional[Mapping[str, Any]],
    fallback_cycle_s: float,
) -> Dict[str, float]:
    dwell = {
        "idle": _resolve_dwell_seconds(schedule_meta, "idle"),
        "cz": _resolve_dwell_seconds(schedule_meta, "cz"),
        "meas": _resolve_dwell_seconds(schedule_meta, "meas"),
    }
    if sum(dwell.values()) <= 0.0:
        if fallback_cycle_s > 0.0:
            third = fallback_cycle_s / 3.0
            dwell = {"idle": third, "cz": third, "meas": third}
        else:
            dwell = {"idle": 1.0, "cz": 1.0, "meas": 1.0}
    return dwell


def _extract_class_scales(
    schedule_meta: Optional[Mapping[str, Any]],
) -> Dict[str, float]:
    if not isinstance(schedule_meta, Mapping):
        return {"idle": 1.0, "cz": 1.0, "meas": 1.0}
    raw = schedule_meta.get("opclass_scales") or schedule_meta.get("class_scales")
    scales: Dict[str, float] = {}
    if isinstance(raw, Mapping):
        scales = {str(k): float(v) for k, v in raw.items() if v is not None}
    for key in ("idle", "cz", "meas"):
        scales.setdefault(key, 1.0)
    return scales


def mixture_to_opclass_rates(
    mixture: NoiseMixture,
    schedule_meta: Optional[Mapping[str, Any]],
    *,
    cycle_time_s: float | None = None,
) -> OpClassRates:
    """Split hazard profile into per-operation-class rates."""

    model = _device_noise_model()
    cycle = float(cycle_time_s if cycle_time_s is not None else model.cycle_time_s)
    if cycle <= 0.0:
        cycle = model.cycle_time_s

    profile = mixture_to_hazard(mixture, cycle_time_s=cycle)
    base_axis = _axis_rates_from_profile(profile)

    dwell = _extract_dwell_seconds(schedule_meta, cycle)
    total_dwell = sum(dwell.values())
    if total_dwell <= 0.0:
        total_dwell = cycle if cycle > 0.0 else 1.0

    scales = _extract_class_scales(schedule_meta)
    style = "idle_gate_meas"
    if isinstance(schedule_meta, Mapping):
        style = str(schedule_meta.get("opclass_map", style)).lower() or style

    if style == "idle_equals_gate":
        shared = (scales.get("idle", 1.0) + scales.get("cz", 1.0)) / 2.0
        scales["idle"] = shared
        scales["cz"] = shared

    weighted = sum(scales[key] * dwell.get(key, 0.0) for key in ("idle", "cz", "meas"))
    if weighted <= 0.0:
        weighted = total_dwell
    renorm = total_dwell / max(weighted, 1e-18)

    idle_rates = {}
    cz_rates = {}
    meas_rates = {}
    for axis, axis_rate in base_axis.items():
        idle_rates[axis] = float(axis_rate * scales.get("idle", 1.0) * renorm)
        cz_rates[axis] = float(axis_rate * scales.get("cz", 1.0) * renorm)
        meas_rates[axis] = float(axis_rate * scales.get("meas", 1.0) * renorm)

    return OpClassRates(
        idle_hz=idle_rates,
        cz_hz=cz_rates,
        meas_hz=meas_rates,
        tau_idle_s=float(dwell.get("idle", 0.0)),
        tau_cz_s=float(dwell.get("cz", 0.0)),
        tau_meas_s=float(dwell.get("meas", 0.0)),
    )


def mixture_to_hazard(
    mixture: NoiseMixture,
    *,
    cycle_time_s: float | None = None,
) -> HazardProfile:
    """Map mixture parameters onto a calibrated hazard model."""

    model = _device_noise_model()
    cycle = float(cycle_time_s if cycle_time_s is not None else model.cycle_time_s)
    cycle = model.cycle_time_s if cycle <= 0.0 else cycle

    r_one = _one_over_f_rate(mixture, cycle, model)
    r_tel = _telegraph_rate(mixture, cycle, model)
    r_burst = _burst_rate(mixture, cycle, model)
    residual = model.residual_rate_hz

    components = {
        "one_over_f": r_one,
        "telegraph": r_tel,
        "bursts": r_burst,
        "residual": residual,
    }
    base_rate = sum(components.values())

    bias_vec = np.zeros(3, dtype=float)
    if r_one > 0.0:
        bias_vec += r_one * np.array(
            _normalize_triplet(
                (
                    mixture.one_over_f.get("bias_x", 0.15),
                    mixture.one_over_f.get("bias_y", 0.15),
                    mixture.one_over_f.get("bias_z", 0.70),
                )
            )
        )
    if r_tel > 0.0:
        bias_vec += r_tel * np.array(
            _normalize_triplet(
                (
                    mixture.telegraph.get("bias_x", 0.05),
                    mixture.telegraph.get("bias_y", 0.10),
                    mixture.telegraph.get("bias_z", 0.85),
                )
            )
        )
    if r_burst > 0.0:
        bias_vec += r_burst * np.array(
            _normalize_triplet(
                (
                    mixture.bursts.get("bias_x", 0.45),
                    mixture.bursts.get("bias_y", 0.45),
                    mixture.bursts.get("bias_z", 0.10),
                )
            )
        )
    if not np.any(bias_vec):
        bias_vec[:] = 1.0

    bias_xyz = tuple(_normalize_triplet(bias_vec))
    return HazardProfile(base_rate_hz=max(base_rate, 1e-12), bias_xyz=bias_xyz, components=components)


def _simulate_failures_qjmc(
    mixture: NoiseMixture,
    rng: random.Random,
    cycle_time_s: float,
    hazard: HazardProfile,
    backend: Mapping[str, object] | None,
) -> tuple[list[FailEvent], Mapping[str, object]]:
    sim = dict(_DEFAULT_RING)
    first_passage_cfg = dict((backend or {}).get("first_passage", {}))
    sim.update(first_passage_cfg)

    n_traj = int(max(0, mixture.total_runs))
    dt_s = float(first_passage_cfg.get("dt_s", 5.0e-6))
    t_max_s = float(first_passage_cfg.get("t_max_s", 2.0e-3))
    seed = backend.get("seed") if backend else None
    solver_opts = dict(first_passage_cfg.get("solver_options", {}))

    provenance_base = {
        "kind": "simulator",
        "first_passage": {
            "n_traj": n_traj,
            "dt_s": dt_s,
            "t_max_s": t_max_s,
            "seed": None if seed is None else int(seed),
            "solver_options": solver_opts,
        },
        "ring": {
            "n_rings": int(sim["n_rings"]),
            "j1_hz": float(sim["j1_hz"]),
            "grade_ratio": float(sim["grade_ratio"]),
            "kappa_internal_hz": float(sim["kappa_internal_hz"]),
            "kappa2_hz": float(sim["kappa2_hz"]),
            "phi_rad": float(sim.get("phi_rad", 0.0)),
        },
        "cycle_time_s": float(cycle_time_s),
        "hazard_rate_hz": float(hazard.base_rate_hz),
    }

    if n_traj == 0:
        return [], provenance_base

    outer_arc = first_passage_cfg.get("outer_arc_links")
    if outer_arc is not None:
        outer_arc = int(outer_arc)

    times, censored, _ = first_passage(
        n_rings=int(sim["n_rings"]),
        j1_hz=float(sim["j1_hz"]),
        grade_ratio=float(sim["grade_ratio"]),
        kappa_internal_hz=float(sim["kappa_internal_hz"]),
        kappa2_hz=float(sim["kappa2_hz"]),
        t_max_s=t_max_s,
        n_traj=n_traj,
        phi_rad=float(sim.get("phi_rad", 0.0)),
        dt_s=dt_s,
        seed=None if seed is None else int(seed),
        outer_arc_links=outer_arc,
        nonreciprocal=bool(first_passage_cfg.get("nonreciprocal", True)),
        solver_options=solver_opts,
    )

    events: list[FailEvent] = []
    bias_weights = list(hazard.bias_xyz)
    for run_id in range(n_traj):
        t_raw = float(times[run_id]) if run_id < len(times) else float("nan")
        cens = bool(censored[run_id]) if run_id < len(censored) else True
        if not math.isfinite(t_raw) or t_raw <= 0.0:
            observed = float(t_max_s)
            cens = True
        else:
            observed = min(t_raw, t_max_s)
        failed = not cens
        err_type = None
        if failed:
            err_type = rng.choices(["X", "Y", "Z"], weights=bias_weights)[0]
        events.append(
            FailEvent(
                t_s=float(observed),
                failed=failed,
                err_type=err_type,
                mixture_id=mixture.mixture_id,
                seed=run_id,
                run_id=run_id,
            )
        )

    return events, provenance_base


def _load_measured_failures(
    mixture: NoiseMixture,
    backend: Mapping[str, object],
) -> tuple[list[FailEvent], Mapping[str, object]]:
    path_str = backend.get("path")
    if not path_str:
        raise ValueError("measured backend requires 'path'")
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"measured failure log {path} not found")

    records: Sequence[Mapping[str, object]]
    if path.suffix.lower() == ".parquet" and pd is not None:
        df = pd.read_parquet(path)  # type: ignore[arg-type]
        records = df.to_dict(orient="records")
    else:
        text = path.read_text(encoding="utf-8")
        try:
            data = json.loads(text)
            if isinstance(data, dict) and "rows" in data:
                candidate = data["rows"]
            else:
                candidate = data
        except json.JSONDecodeError:
            candidate = [json.loads(line) for line in text.splitlines() if line.strip()]
        if not isinstance(candidate, Sequence):
            raise TypeError("measured failure payload must decode to a sequence of rows")
        records = [dict(row) for row in candidate]

    events: list[FailEvent] = []
    for idx, row in enumerate(records[: mixture.total_runs]):
        events.append(
            FailEvent(
                t_s=float(row.get("t_s", 0.0)),
                failed=bool(row.get("failed", False)),
                err_type=(row.get("err_type") if row.get("err_type") else None),
                mixture_id=mixture.mixture_id,
                seed=int(row.get("seed", idx)),
                run_id=int(row.get("run_id", idx)),
            )
        )

    provenance = {
        "kind": "measured",
        "path": str(path),
        "rows": len(records),
    }
    return events, provenance


def synthesize_failures(
    mixture: NoiseMixture,
    rng: random.Random,
    cycle_time_s: float,
) -> FailureSynthesis:
    """Generate failure observations for a registered mixture."""

    hazard = mixture_to_hazard(mixture, cycle_time_s=cycle_time_s)
    backend = mixture.backend or {}
    kind = str(backend.get("kind", "simulator")).lower()

    if kind == "measured":
        events, backend_meta = _load_measured_failures(mixture, backend)
    else:
        events, backend_meta = _simulate_failures_qjmc(
            mixture,
            rng,
            cycle_time_s,
            hazard,
            backend,
        )

    provenance = {
        "mixture_id": mixture.mixture_id,
        "hazard": {
            "base_rate_hz": float(hazard.base_rate_hz),
            "bias_xyz": [float(x) for x in hazard.bias_xyz],
            "components": {k: float(v) for k, v in hazard.components.items()},
        },
        "backend": dict(backend_meta),
    }
    return FailureSynthesis(events=events, provenance=provenance)


def hazard_to_ler(rate_hz: float, cycle_time_s: float) -> float:
    return 1.0 - math.exp(-rate_hz * cycle_time_s)


__all__ = [
    "FailureSynthesis",
    "HazardProfile",
    "hz_to_probs",
    "OpClassRates",
    "TelegraphProcess",
    "probs_from_hz",
    "hazard_to_ler",
    "mixture_to_hazard",
    "mixture_to_opclass_rates",
    "synthesize_failures",
]
