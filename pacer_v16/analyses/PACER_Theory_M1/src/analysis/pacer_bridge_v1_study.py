"""Exposure-optimised versus correctability-optimised passive design (Bridge V1).

Stages
------
``preflight``  decoder-free signal-budget gate on development events.
``pilot``      development QEC evaluation of every equal-area design; selects
               ``m_E = argmin E`` (decoder-blind exposure) and
               ``m_Q = argmin R_C`` per service; sizes the holdout.
``evaluate``   fresh holdout events for the frozen selections; primary endpoint
               ``Delta_C = R_C(m_E) - R_C(m_Q)`` with event-cluster inference and
               the objective-inversion witness ``E(m_Q) >= E(m_E)``.
``boundary``   sweeps operating conditions for the frozen selections until the
               advantage disappears (failure boundary / phase diagram).

The pilot-selection endpoint is bounded first-failure risk
``R_b = max(R_X, R_Z)`` over the declared cycle horizon. Background-subtracted
burst loss ``L = sum_k n_k (eps_k - eps_bg)`` remains a diagnostic only.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from typing import Any, Mapping, Sequence

import numpy as np

from ..physics.pacer_qp_bridge_v1 import (
    STRING_FIELDS,
    AbsorberDesign,
    BridgeParameters,
    ChipGeometry,
    Platform,
    channels_from_initial_density,
    integrated_phonon_delivery,
)
from ..utils.seed import derive_seed
from . import pacer_bridge_v1_qec as qec
from .pacer_bounded_risk import bounded_basis_risk

PROTOCOL_IDS = {
    "preflight": "PACER_BRIDGE_V1_SIGNAL_BUDGET_PREFLIGHT",
    "pilot": "PACER_BRIDGE_V1_DESIGN_PILOT",
    "evaluate": "PACER_BRIDGE_V1_HOLDOUT_EVALUATION",
    "boundary": "PACER_BRIDGE_V1_FAILURE_BOUNDARY",
    "mechanism": "PACER_BRIDGE_V1_MECHANISM",
}
SCHEMAS = {
    "preflight": "pacer_bridge_v1_preflight_result.schema.json",
    "pilot": "pacer_bridge_v1_pilot_result.schema.json",
    "evaluate": "pacer_bridge_v1_evaluation_result.schema.json",
    "boundary": "pacer_bridge_v1_boundary_result.schema.json",
    "mechanism": "pacer_bridge_v1_mechanism_result.schema.json",
}

# ---------------------------------------------------------------------------
# Designs and events
# ---------------------------------------------------------------------------


def _cell_centres(geometry: ChipGeometry) -> tuple[np.ndarray, np.ndarray]:
    n = geometry.n
    centres = (np.arange(n) + 0.5) * geometry.cell_mm
    return np.meshgrid(centres, centres)  # xx[j, i], yy[j, i]


def _top_cells(score: np.ndarray, count: int) -> np.ndarray:
    flat = score.reshape(-1)
    # Stable tie-break by index keeps masks deterministic.
    order = np.lexsort((np.arange(flat.size), -flat))
    mask = np.zeros(flat.size, dtype=bool)
    mask[order[: int(count)]] = True
    return mask.reshape(score.shape)


def build_designs(study: Mapping[str, Any], patch_half_span_mm: float) -> dict[str, AbsorberDesign]:
    geometry = ChipGeometry(float(study["chip_size_mm"]), float(study["cell_mm"]))
    size = geometry.size_mm
    centre = size / 2.0
    xx, yy = _cell_centres(geometry)
    target_cells = int(round(float(study["absorber_area_fraction"]) * geometry.n**2))
    cheb = np.maximum(np.abs(xx - centre), np.abs(yy - centre))
    edge = np.minimum.reduce([xx, yy, size - xx, size - yy])
    lattice = 1.8
    scores = {
        "uniform_lattice": -np.maximum(
            np.abs(((xx + lattice / 2) % lattice) - lattice / 2),
            np.abs(((yy + lattice / 2) % lattice) - lattice / 2),
        ),
        "patch_underlay": -cheb,
        "perimeter_ring": -edge,
        "stripes_x": -np.abs((yy % 3.2) - 1.6),
        "stripes_y": -np.abs((xx % 3.2) - 1.6),
        "patch_moat": -np.abs(cheb - (patch_half_span_mm + 1.0)),
        "center_cross": -np.minimum(np.abs(xx - centre), np.abs(yy - centre)),
        "corner_blocks": -np.minimum.reduce(
            [
                np.maximum(np.abs(xx - cx), np.abs(yy - cy))
                for cx in (0.0, size)
                for cy in (0.0, size)
            ]
        ),
        "patch_checker": (
            1.0e3
            * (((np.floor(xx / 1.2) + np.floor(yy / 1.2)) % 2) == 0)
            - cheb
        ),
    }
    designs = {"no_absorber": AbsorberDesign("no_absorber", np.zeros((geometry.n, geometry.n), bool))}
    for design_id in study["design_ids"]:
        designs[str(design_id)] = AbsorberDesign(
            str(design_id), _top_cells(scores[str(design_id)], target_cells)
        )
    return designs


def sample_events(study: Mapping[str, Any], *, seed: int, count: int, prefix: str) -> dict[str, Any]:
    rng = np.random.default_rng(int(seed))
    size = float(study["chip_size_mm"])
    low, high = (float(v) for v in study["energy_keV"])
    return {
        "event_ids": [f"{prefix}_{i:04d}" for i in range(int(count))],
        "position_mm": rng.uniform(0.0, size, size=(int(count), 2)),
        "energy_keV": np.exp(rng.uniform(math.log(low), math.log(high), size=int(count))),
    }


def cycle_bins(max_cycles: int) -> list[tuple[int, int]]:
    bins = [(0, 1)]
    start = 1
    while start < int(max_cycles):
        stop = min(2 * start, int(max_cycles))
        bins.append((start, stop))
        start = stop
    return bins


def _bin_sample_cycles(start: int, stop: int, samples: int = 48) -> np.ndarray:
    width = stop - start
    if width <= samples:
        return np.arange(start, stop, dtype=float)
    return start + (np.arange(samples) + 0.5) * (width / samples)


def params_from_record(record: Mapping[str, Any], overrides: Mapping[str, Any] | None = None) -> BridgeParameters:
    values = dict(record["calibrated_parameters"])
    values.update(overrides or {})
    return BridgeParameters(
        **{k: (str(v) if k in STRING_FIELDS else float(v)) for k, v in values.items()}
    )


# ---------------------------------------------------------------------------
# Per-event physics: binned channels and exposures for all designs
# ---------------------------------------------------------------------------


def event_bins(
    params: BridgeParameters,
    platform: Platform,
    x0: np.ndarray,
    n_data: int,
    bins: Sequence[tuple[int, int]],
) -> dict[str, Any]:
    """Bin-mean data/ancilla Pauli tables, per-round transport mass and exposure."""

    data_tables = []
    anc_tables = []
    mass = []
    exposure = 0.0
    samples = [_bin_sample_cycles(start, stop) for start, stop in bins]
    times = (np.concatenate(samples) + 0.5) * params.cycle_time_s
    channels = channels_from_initial_density(x0, times, params, platform)
    offset = 0
    for (start, stop), cycles in zip(bins, samples):
        part = slice(offset, offset + len(cycles))
        offset += len(cycles)
        data = np.mean(channels.pauli_data[part, :n_data, :], axis=0)
        anc = np.mean(channels.pauli_ancilla[part, n_data:, :], axis=0)
        data_tables.append(data)
        anc_tables.append(anc)
        mass.append(float(np.sum(data) + np.sum(anc)))
        exposure += (
            float(np.mean(np.sum(channels.x_qp[part], axis=1))) * (stop - start) * params.cycle_time_s
        )
    return {"data": data_tables, "ancilla": anc_tables, "mass": np.asarray(mass), "exposure": exposure}


def _delivery_by_design(
    params: BridgeParameters,
    geometry: ChipGeometry,
    designs: Mapping[str, AbsorberDesign],
    events: Mapping[str, Any],
    sites: np.ndarray,
) -> dict[str, np.ndarray]:
    return {
        design_id: integrated_phonon_delivery(
            geometry, params, design, events["position_mm"], sites,
            base_loss_hz=params.flipchip_loss_hz,
        )
        * events["energy_keV"][:, None]
        * params.generation_scale
        for design_id, design in designs.items()
    }


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

_WORKER_CACHE: dict[Any, Any] = {}


def _fixed_matcher(service: str, basis: str, distance: int, rounds: int, p_bg: float,
                   noise_model: str = "uniform") -> Any:
    key = ("matcher", service, basis, distance, rounds, p_bg, noise_model)
    if key not in _WORKER_CACHE:
        layout = _layout(distance)
        circuit = qec.noisy_snapshot(
            service=service, basis=basis, distance=distance, rounds=rounds, layout=layout,
            data_probabilities=None, ancilla_probabilities=None, background_probability=p_bg,
            noise_model=noise_model,
        )
        _WORKER_CACHE[key] = qec.matcher_for(circuit)
    return _WORKER_CACHE[key]


def _template(service: str, basis: str, distance: int, rounds: int, p_bg: float,
              noise_model: str = "uniform") -> Any:
    key = ("template", service, basis, distance, rounds, p_bg, noise_model)
    if key not in _WORKER_CACHE:
        _WORKER_CACHE[key] = qec.snapshot_template(
            service=service, basis=basis, distance=distance, rounds=rounds,
            layout=_layout(distance), background_probability=p_bg, noise_model=noise_model,
        )
    return _WORKER_CACHE[key]


def _split(service: str, basis: str, distance: int, rounds: int, p_bg: float,
           noise_model: str = "uniform") -> Any:
    """Pre-split template chunks, cached per worker (see qec.split_template)."""
    key = ("split", service, basis, distance, rounds, p_bg, noise_model)
    if key not in _WORKER_CACHE:
        _WORKER_CACHE[key] = qec.split_template(
            _template(service, basis, distance, rounds, p_bg, noise_model)
        )
    return _WORKER_CACHE[key]


def _layout(distance: int) -> qec.PatchLayout:
    key = ("layout", int(distance))
    if key not in _WORKER_CACHE:
        _WORKER_CACHE[key] = qec.patch_layout(int(distance))
    return _WORKER_CACHE[key]


def run_event_task(task: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate one (draw, platform, event) cell for every requested design."""

    started = time.perf_counter()
    params = BridgeParameters(**{k: (str(v) if k in STRING_FIELDS else float(v)) for k, v in task["params"].items()})
    platform = Platform(**task["platform"])
    distance = int(task["distance"])
    rounds = int(task["rounds"])
    p_bg = float(task["background_probability"])
    layout = _layout(distance)
    n_data = len(layout.data_ids)
    bins = [tuple(b) for b in task["bins"]]
    widths = np.asarray([stop - start for start, stop in bins], dtype=float)
    per_design = {}
    for design_id, x0 in task["x0_by_design"].items():
        per_design[design_id] = event_bins(params, platform, np.asarray(x0), n_data, bins)

    # A bin is sampled when any design's per-round transport mass reaches the
    # declared threshold (the union keeps design differences on a common bin
    # set).  Below it, Monte Carlo noise multiplied by thousands of cycles would
    # swamp the true excess, so the bin contributes zero and its coupling bound
    # cycles * mass is reported as truncation.
    threshold = float(task["sampling_mass_threshold"])
    needed = np.zeros(len(bins), dtype=bool)
    for row in per_design.values():
        needed |= row["mass"] >= threshold
    if task.get("qec", True) is False:
        needed[:] = False

    results: dict[str, Any] = {}
    for design_id, row in per_design.items():
        truncation = float(np.sum((widths * row["mass"])[~needed]))
        design_out = {
            "exposure_qp_s": row["exposure"],
            "total_cycles": int(widths.sum()),
            "transport_mass_by_bin": row["mass"].tolist(),
            "truncation_bound": truncation,
            "services": {},
        }
        for service in task["services"]:
            service_out = {}
            for basis in task["bases"]:
                fixed = _fixed_matcher(service, basis, distance, rounds, p_bg)
                template = _template(service, basis, distance, rounds, p_bg)
                cells = []
                for k in np.nonzero(needed)[0]:
                    circuit = qec.fill_template(template, layout, row["data"][k], row["ancilla"][k])
                    seed = derive_seed(
                        int(task["root_seed"]), task["stage"], task["draw_id"], platform.platform_id,
                        task["event_id"], design_id, service, basis, str(int(k)),
                    )
                    estimate = qec.estimate_logical(
                        circuit, fixed_matcher=fixed, rounds=rounds, seed=seed,
                        batch_shots=int(task["batch_shots"]), max_shots=int(task["max_shots"]),
                        min_failures=int(task["min_failures"]), informed=bool(task.get("informed", True)),
                        adaptive_stopping=False,
                    )
                    estimate["bin"] = int(k)
                    estimate["cycles"] = int(widths[k])
                    cells.append(estimate)
                service_out[basis] = cells
            design_out["services"][service] = service_out
        results[design_id] = design_out
    return {
        "draw_id": task["draw_id"],
        "platform_id": platform.platform_id,
        "event_id": task["event_id"],
        "overrides": task.get("overrides", {}),
        "evaluated_bins": np.nonzero(needed)[0].tolist(),
        "designs": results,
        "seconds": time.perf_counter() - started,
    }


# ---------------------------------------------------------------------------
# Aggregation helpers
# ---------------------------------------------------------------------------


def _background_rates(
    services: Sequence[str], bases: Sequence[str], distance: int, rounds: int, p_bg: float,
    *, root_seed: int, shots: int, min_failures: int,
) -> dict[str, dict[str, dict[str, Any]]]:
    out: dict[str, dict[str, dict[str, float]]] = {}
    layout = qec.patch_layout(distance)
    for service in services:
        out[service] = {}
        for basis in bases:
            circuit = qec.noisy_snapshot(
                service=service, basis=basis, distance=distance, rounds=rounds, layout=layout,
                data_probabilities=None, ancilla_probabilities=None, background_probability=p_bg,
            )
            matcher = qec.matcher_for(circuit)
            est = qec.estimate_logical(
                circuit, fixed_matcher=matcher, rounds=rounds,
                seed=derive_seed(root_seed, "background", service, basis, str(distance), str(p_bg)),
                batch_shots=65536, max_shots=int(shots), min_failures=int(min_failures),
                informed=False, adaptive_stopping=False,
            )
            out[service][basis] = {
                "per_round": est["fixed_per_round"],
                "per_round_se": est["fixed_per_round_se"],
                "shots": est["shots"],
                "failures": est["fixed_failures"],
                "resolution": est["fixed_resolution"],
            }
    return out


def burst_risk(
    design_row: Mapping[str, Any],
    service: str,
    background: Mapping[str, Mapping[str, Mapping[str, float]]],
    *,
    decoder: str = "fixed",
    tail_slope: Mapping[str, float] | None = None,
) -> tuple[float, float]:
    """Conservative bounded first-failure risk ``max(R_X, R_Z)`` and SE.

    With ``tail_slope`` (per basis), unsampled low-mass bins add the frozen
    linear-response per-cycle rate ``background + slope * mean_mass``.  The
    historical background-subtracted ``L`` remains a diagnostic and is not
    used by this endpoint.
    """

    basis_rows = {}
    for basis, cells in design_row["services"][service].items():
        bg = background[service][basis]
        bg_rate = float(bg["per_round"])
        horizon = design_row.get("total_cycles")
        if horizon is None:
            raise ValueError("design row is missing its declared total_cycles horizon")
        cells_for_risk = [
            {
                "bin": cell.get("bin"),
                "cycles": cell["cycles"],
                "fixed_per_round": cell[f"{decoder}_per_round"],
                "fixed_per_round_se": cell[f"{decoder}_per_round_se"],
            }
            for cell in cells
        ]
        if tail_slope is not None:
            sampled = sum(float(cell["cycles"]) for cell in cells)
            omitted = max(float(horizon) - sampled, 0.0)
            if omitted > 0:
                mean_mass = float(design_row["truncation_bound"]) / omitted
                bg_rate = min(max(bg_rate + max(float(tail_slope[basis]) * mean_mass, 0.0), 0.0), 0.999999)
        basis_rows[basis] = bounded_basis_risk(
            cells_for_risk,
            total_cycles=float(horizon),
            background_rate=bg_rate,
            background_se=float(bg.get("per_round_se", 0.0)),
        )
    selected = max(basis_rows.values(), key=lambda row: float(row["risk"]))
    return float(selected["risk"]), float(selected["standard_error"])


def _t_interval(values: Sequence[float], level: float = 0.95) -> tuple[float, float, float, float]:
    array = np.asarray(values, dtype=float)
    mean = float(np.mean(array))
    if array.size < 2:
        return mean, 0.0, mean, mean
    sd = float(np.std(array, ddof=1))
    from scipy.stats import t as student_t

    half = float(student_t.ppf(0.5 + level / 2.0, array.size - 1)) * sd / math.sqrt(array.size)
    return mean, sd, mean - half, mean + half


def _hash(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Common setup
# ---------------------------------------------------------------------------


def _selected_draws(config: Mapping[str, Any], calibration: Mapping[str, Any], stage: str) -> list[dict[str, Any]]:
    selection = config["design_study"]["draw_selection"][stage]
    rows = []
    versions = {v["version_id"]: v for v in calibration["versions"]}
    for entry in selection:
        version = versions[entry["version_id"]]
        records = {r["draw_id"]: r for r in version["records"]}
        eligible = [d for d in version["near_admissible_draw_ids"]]
        for draw_id in entry["draw_ids"]:
            if draw_id not in eligible:
                raise ValueError(f"{entry['version_id']}/{draw_id} is not near-admissible")
            rows.append(
                {
                    "draw_id": f"{entry['version_id']}:{draw_id}",
                    "version_id": entry["version_id"],
                    "role": entry["role"],
                    "record": records[draw_id],
                }
            )
    return rows


def _setup(config: Mapping[str, Any]) -> dict[str, Any]:
    study = config["design_study"]
    distance = int(study["distance"])
    layout = qec.patch_layout(distance)
    pitch = float(study["pitch_mm"])
    centre = float(study["chip_size_mm"]) / 2.0
    ids = layout.data_ids + layout.ancilla_ids
    sites = layout.positions_mm(ids, pitch_mm=pitch, center_mm=centre)
    half_span = float(np.max(np.abs(sites - centre)))
    designs = build_designs(study, half_span)
    geometry = ChipGeometry(float(study["chip_size_mm"]), float(study["cell_mm"]))
    platforms = {
        row["id"]: Platform(row["id"], float(row["gap_difference_hz"]), str(row["decoupling"]))
        for row in config["platforms"]
    }
    return {
        "study": study, "distance": distance, "layout": layout, "sites": sites,
        "half_span_mm": half_span, "designs": designs, "geometry": geometry, "platforms": platforms,
        "bins": cycle_bins(int(study["max_cycles"])),
    }


def _design_ledger(setup: Mapping[str, Any]) -> dict[str, Any]:
    geometry = setup["geometry"]
    ledger = {}
    for design_id, design in setup["designs"].items():
        mask = np.asarray(design.mask, dtype=bool)
        ledger[design_id] = {
            "area_mm2": design.area_mm2(geometry),
            "cells": int(np.count_nonzero(mask)),
            "mask_sha256": hashlib.sha256(np.packbits(mask).tobytes()).hexdigest(),
        }
    areas = {v["cells"] for k, v in ledger.items() if k != "no_absorber"}
    return {"designs": ledger, "equal_area": len(areas) == 1}


def _tasks(
    config: Mapping[str, Any],
    setup: Mapping[str, Any],
    draws: Sequence[Mapping[str, Any]],
    events: Mapping[str, Any],
    *,
    stage: str,
    design_ids: Sequence[str],
    platform_ids: Sequence[str],
    qec_enabled: bool,
    overrides: Mapping[str, Any] | None = None,
    distance: int | None = None,
    background_probability: float | None = None,
    energy_scale: float = 1.0,
) -> list[dict[str, Any]]:
    study = setup["study"]
    sampling = study["sampling"]
    d = int(distance or setup["distance"])
    if d != setup["distance"]:
        layout = qec.patch_layout(d)
        ids = layout.data_ids + layout.ancilla_ids
        centre = float(study["chip_size_mm"]) / 2.0
        sites = layout.positions_mm(ids, pitch_mm=float(study["pitch_mm"]), center_mm=centre)
    else:
        sites = setup["sites"]
    scaled_events = dict(events)
    scaled_events["energy_keV"] = np.asarray(events["energy_keV"]) * float(energy_scale)
    tasks = []
    for draw in draws:
        params = params_from_record(draw["record"], {k: v for k, v in (overrides or {}).items() if k in BridgeParameters.__dataclass_fields__})
        delivery = _delivery_by_design(
            params, setup["geometry"], {k: setup["designs"][k] for k in design_ids}, scaled_events, sites
        )
        for platform_id in platform_ids:
            platform = setup["platforms"][platform_id]
            for index, event_id in enumerate(events["event_ids"]):
                tasks.append(
                    {
                        "stage": stage,
                        "root_seed": int(study["root_seed"]),
                        "draw_id": draw["draw_id"],
                        "params": params.as_dict(),
                        "platform": {
                            "platform_id": platform.platform_id,
                            "gap_difference_hz": platform.gap_difference_hz,
                            "decoupling": platform.decoupling,
                        },
                        "event_id": event_id,
                        "x0_by_design": {k: delivery[k][index].tolist() for k in design_ids},
                        "distance": d,
                        "rounds": int(study["snapshot_rounds_factor"]) * d,
                        "background_probability": float(
                            background_probability if background_probability is not None else study["background_probability"]
                        ),
                        "bins": setup["bins"],
                        "services": list(study["services"]),
                        "bases": list(study["bases"]),
                        "sampling_mass_threshold": float(study["sampling_mass_threshold"]),
                        "batch_shots": int(sampling["batch_shots"]),
                        "max_shots": int(sampling["max_shots"]),
                        "min_failures": int(sampling["min_failures"]),
                        "informed": True,
                        "qec": qec_enabled,
                        "overrides": dict(overrides or {}),
                    }
                )
    return tasks


def _run(tasks: Sequence[Mapping[str, Any]], workers: int) -> list[dict[str, Any]]:
    if int(workers) > 1:
        with ProcessPoolExecutor(max_workers=int(workers)) as pool:
            return list(pool.map(run_event_task, tasks, chunksize=1))
    return [run_event_task(task) for task in tasks]


# ---------------------------------------------------------------------------
# Stage: signal-budget preflight (decoder-free)
# ---------------------------------------------------------------------------


def run_preflight(config: Mapping[str, Any], calibration: Mapping[str, Any], *, pilot: Any = None, workers: int = 1) -> dict[str, Any]:
    del pilot
    setup = _setup(config)
    study = setup["study"]
    draws = _selected_draws(config, calibration, "pilot")
    events = sample_events(study, seed=int(study["seeds"]["development"]), count=int(study["development_events"]), prefix="dev")
    design_ids = list(study["design_ids"])
    tasks = _tasks(config, setup, draws, events, stage="preflight", design_ids=design_ids,
                   platform_ids=list(setup["platforms"]), qec_enabled=False)
    results = _run(tasks, workers)
    gate = config["signal_budget_gate"]
    margin = float(gate["practical_margin_logical_failures"])
    widths = np.asarray([b - a for a, b in setup["bins"]], dtype=float)
    rows = []
    for draw in draws:
        for platform_id in setup["platforms"]:
            subset = [r for r in results if r["draw_id"] == draw["draw_id"] and r["platform_id"] == platform_id]
            ceilings = []
            burst_mass = []
            exposure_spread = []
            for result in subset:
                masses = {k: np.asarray(v["transport_mass_by_bin"]) for k, v in result["designs"].items()}
                burst_mass.append(float(np.median([np.sum(widths * m) for m in masses.values()])))
                # First-order design-effect ceiling: cycles times the per-round
                # transport mass difference between two designs.
                ceilings.append(
                    max(
                        float(np.sum(widths * np.abs(masses[a] - masses[b])))
                        for a in design_ids for b in design_ids if a < b
                    )
                )
                exposures = [v["exposure_qp_s"] for v in result["designs"].values()]
                exposure_spread.append(float((max(exposures) - min(exposures)) / max(np.mean(exposures), 1e-300)))
            median_ceiling = float(np.median(ceilings))
            rows.append(
                {
                    "draw_id": draw["draw_id"], "role": draw["role"], "platform_id": platform_id,
                    "median_transport_fault_mass_per_impact": float(np.median(burst_mass)),
                    "median_design_effect_ceiling": median_ceiling,
                    "median_relative_exposure_spread": float(np.median(exposure_spread)),
                    "eligible": bool(median_ceiling >= float(gate["safety_factor"]) * margin),
                }
            )
    eligible = sorted({row["platform_id"] for row in rows if row["eligible"] and row["role"] == "primary"})
    return {
        "schema_name": SCHEMAS["preflight"],
        "protocol_id": PROTOCOL_IDS["preflight"],
        "status": "signal_budget_preflight_complete",
        "claim_scope": "decoder-free design-effect ceilings on development events; no QEC sampling",
        "design_ledger": _design_ledger(setup),
        "patch": {"distance": setup["distance"], "half_span_mm": setup["half_span_mm"], "sites": len(setup["sites"])},
        "event_count": len(events["event_ids"]),
        "event_ids_sha256": _hash(events["event_ids"]),
        "gate": dict(gate),
        "rows": rows,
        "eligible_platforms": eligible,
        "decision": "proceed_to_pilot" if eligible else "close_family_no_measurable_design_effect",
        "claim_firewall": dict(config["claim_firewall"]),
    }


# ---------------------------------------------------------------------------
# Stage: development pilot and selection
# ---------------------------------------------------------------------------


def tail_slopes(
    results: Sequence[Mapping[str, Any]],
    background: Mapping[str, Any],
    services: Sequence[str],
    bases: Sequence[str],
    window: Sequence[float],
) -> dict[str, dict[str, float]]:
    """Pooled through-origin slope of excess per-round logical rate on transport mass.

    Uses sampled cells whose per-round mass lies in the declared low-mass window,
    where the response is expected to be approximately linear.
    """

    low, high = (float(v) for v in window)
    out: dict[str, dict[str, float]] = {}
    for service in services:
        out[service] = {}
        for basis in bases:
            eps_bg = float(background[service][basis]["per_round"])
            num = 0.0
            den = 0.0
            for result in results:
                for row in result["designs"].values():
                    masses = row["transport_mass_by_bin"]
                    for cell in row["services"][service][basis]:
                        m = float(masses[cell["bin"]])
                        if low <= m <= high:
                            num += m * (cell["fixed_per_round"] - eps_bg)
                            den += m * m
            out[service][basis] = float(num / den) if den > 0 else 0.0
    return out


def _summaries(
    results: Sequence[Mapping[str, Any]],
    background: Mapping[str, Any],
    services: Sequence[str],
    design_ids: Sequence[str],
    slopes: Mapping[str, Mapping[str, float]] | None = None,
) -> dict[str, Any]:
    by_event = {}
    for result in results:
        event_id = result["event_id"]
        if event_id in by_event:
            raise ValueError(f"duplicate event_id in summary input: {event_id}")
        by_event[event_id] = result
    table: dict[str, Any] = {
        "exposure": {},
        "risk": {s: {} for s in services},
        "risk_informed": {s: {} for s in services},
        "risk_with_tail": {s: {} for s in services},
        "risk_sampling_se": {s: {} for s in services},
    }
    for design_id in design_ids:
        table["exposure"][design_id] = [by_event[e]["designs"][design_id]["exposure_qp_s"] for e in sorted(by_event)]
        for service in services:
            rows = [by_event[e]["designs"][design_id] for e in sorted(by_event)]
            fixed_rows = [burst_risk(r, service, background) for r in rows]
            informed_rows = [burst_risk(r, service, background, decoder="informed") for r in rows]
            table["risk"][service][design_id] = [value for value, _ in fixed_rows]
            table["risk_sampling_se"][service][design_id] = [se for _, se in fixed_rows]
            table["risk_informed"][service][design_id] = [value for value, _ in informed_rows]
            if slopes is not None:
                table["risk_with_tail"][service][design_id] = [
                    burst_risk(r, service, background, tail_slope=slopes[service])[0] for r in rows
                ]
    table["event_ids"] = sorted(by_event)
    table["truncation_bound_max"] = float(max(r["designs"][d]["truncation_bound"] for r in results for d in design_ids))
    return table


def run_pilot(config: Mapping[str, Any], calibration: Mapping[str, Any], *, pilot: Any = None, workers: int = 1) -> dict[str, Any]:
    del pilot
    setup = _setup(config)
    study = setup["study"]
    draws = _selected_draws(config, calibration, "pilot")
    events = sample_events(study, seed=int(study["seeds"]["development"]), count=int(study["development_events"]), prefix="dev")
    design_ids = list(study["design_ids"])
    platform_ids = list(study["pilot_platforms"])
    started = time.perf_counter()
    rounds = int(study["snapshot_rounds_factor"]) * setup["distance"]
    background = _background_rates(study["services"], study["bases"], setup["distance"], rounds,
                                   float(study["background_probability"]), root_seed=int(study["root_seed"]),
                                   shots=int(study["sampling"]["background_shots"]),
                                   min_failures=int(study["sampling"]["min_failures"]))
    tasks = _tasks(config, setup, draws, events, stage="pilot", design_ids=design_ids, platform_ids=platform_ids, qec_enabled=True)
    results = _run(tasks, workers)
    power = study["power"]
    rows = []
    for draw in draws:
        for platform_id in platform_ids:
            subset = [r for r in results if r["draw_id"] == draw["draw_id"] and r["platform_id"] == platform_id]
            slopes = tail_slopes(subset, background, study["services"], study["bases"], study["tail_slope_mass_window"])
            table = _summaries(subset, background, study["services"], design_ids, slopes)
            mean_exposure = {d: float(np.mean(v)) for d, v in table["exposure"].items()}
            m_e = min(design_ids, key=lambda d: (mean_exposure[d], d))
            per_service = {}
            for service in study["services"]:
                mean_risk = {d: float(np.mean(v)) for d, v in table["risk"][service].items()}
                m_q = min(design_ids, key=lambda d: (mean_risk[d], d))
                diffs = np.asarray(table["risk"][service][m_e]) - np.asarray(table["risk"][service][m_q])
                mean, sd, low, high = _t_interval(diffs)
                reference = max(mean_risk[m_e], 1e-12)
                delta_target = float(power["relative_margin"]) * reference
                z = 1.959963984540054 + 0.8416212335729143
                required = int(math.ceil((z * sd / max(delta_target, 1e-12)) ** 2)) if sd > 0 else 2
                tail_risk = {d: float(np.mean(v)) for d, v in table["risk_with_tail"][service].items()}
                per_service[service] = {
                    "m_Q": m_q,
                    "m_Q_with_tail": min(design_ids, key=lambda d: (tail_risk[d], d)),
                    "mean_risk_with_tail_by_design": tail_risk,
                    "mean_risk_by_design": mean_risk,
                    "mean_risk_informed_by_design": {d: float(np.mean(v)) for d, v in table["risk_informed"][service].items()},
                    "risk_rank": sorted(design_ids, key=lambda d: mean_risk[d]),
                    "dev_delta_mean": mean, "dev_delta_event_sd": sd, "dev_delta_ci95": [low, high],
                    "selection_differs": bool(m_q != m_e),
                    "dev_inversion_witness": bool(mean_exposure[m_q] >= mean_exposure[m_e] and mean_risk[m_q] < mean_risk[m_e]),
                    "holdout_events_required_80pct_power": required,
                    "practical_delta_target": delta_target,
                }
            rows.append(
                {
                    "draw_id": draw["draw_id"], "role": draw["role"], "platform_id": platform_id,
                    "tail_slopes": slopes,
                    "m_E": m_e, "mean_exposure_by_design": mean_exposure,
                    "exposure_rank": sorted(design_ids, key=lambda d: mean_exposure[d]),
                    "services": per_service,
                    "truncation_bound_max": table["truncation_bound_max"],
                    "event_level": {"event_ids": table["event_ids"], "exposure": table["exposure"], "risk": table["risk"], "risk_informed": table["risk_informed"]},
                }
            )
    primary = [r for r in rows if r["role"] == "primary"]
    required = [
        s["holdout_events_required_80pct_power"]
        for r in primary for s in r["services"].values() if s["selection_differs"]
    ]
    cap = int(power["max_holdout_events"])
    allocation = int(min(max(required), cap)) if required else 0
    return {
        "schema_name": SCHEMAS["pilot"],
        "protocol_id": PROTOCOL_IDS["pilot"],
        "status": "development_pilot_complete",
        "claim_scope": (
            "model-conditional development selection under Bridge V1 near-admissible draws; "
            "hot-QP kinetics checks failed for every draw, so results are conditional sensitivity"
        ),
        "design_ledger": _design_ledger(setup),
        "event_ids_sha256": _hash(events["event_ids"]),
        "background_logical_rates": background,
        "rows": rows,
        "frozen_selection": {
            f"{r['draw_id']}|{r['platform_id']}": {
                "m_E": r["m_E"],
                "m_Q": {s: v["m_Q"] for s, v in r["services"].items()},
                "tail_slopes": r["tail_slopes"],
            }
            for r in rows
        },
        "holdout_allocation": {"events": allocation, "cap": cap, "required_by_primary_rows": required,
                               "capped": bool(required and max(required) > cap)},
        "compute_seconds": time.perf_counter() - started,
        "claim_firewall": dict(config["claim_firewall"]),
    }


# ---------------------------------------------------------------------------
# Stage: holdout evaluation
# ---------------------------------------------------------------------------


def _selection_key(
    selection: Mapping[str, Any],
    draw: Mapping[str, Any],
    draws: Sequence[Mapping[str, Any]],
    platform_id: str,
) -> str:
    """Frozen selection for a draw; prior-sensitivity draws reuse the primary selection."""

    own = f"{draw['draw_id']}|{platform_id}"
    if own in selection:
        return own
    if draw["role"] == "prior_sensitivity":
        primary = next(d for d in draws if d["role"] == "primary")
        fallback = f"{primary['draw_id']}|{platform_id}"
        if fallback in selection:
            return fallback
    raise ValueError(f"no frozen selection for {own}")


def _design_comparison(
    table: Mapping[str, Any],
    services: Sequence[str],
    design_ids: Sequence[str],
    frozen_m_e: str,
    frozen_m_q: Mapping[str, str],
    *,
    alpha: float,
    bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    """All-design comparison of exposure and logical-risk objectives on one event set.

    Reports the frozen and re-estimated argmins, the event-bootstrap probability
    that the frozen exposure choice is also the risk minimiser, the margin to the
    runner-up, and every design pair whose exposure and risk orderings are both
    resolved and opposite (objective inversion), using Bonferroni-corrected
    event-cluster t-intervals.
    """

    from scipy.stats import spearmanr

    ids = list(design_ids)
    exposure = {d: np.asarray(table["exposure"][d], dtype=float) for d in ids}
    mean_e = {d: float(np.mean(v)) for d, v in exposure.items()}
    n_events = len(next(iter(exposure.values())))
    pairs = [(a, b) for i, a in enumerate(ids) for b in ids[i + 1 :]]
    level = 1.0 - float(alpha) / max(len(pairs), 1)
    rng = np.random.default_rng(int(seed))
    resamples = rng.integers(0, n_events, size=(int(bootstrap), n_events))
    out: dict[str, Any] = {
        "exposure_argmin": min(ids, key=lambda d: (mean_e[d], d)),
        "frozen_m_E": frozen_m_e,
        "mean_exposure_by_design": mean_e,
        "services": {},
    }
    for service in services:
        for label in ("risk", "risk_with_tail", "risk_informed"):
            if not table.get(label, {}).get(service):
                continue
            risk = {d: np.asarray(table[label][service][d], dtype=float) for d in ids}
            mean_r = {d: float(np.mean(v)) for d, v in risk.items()}
            stack = np.stack([risk[d] for d in ids])
            boot_means = stack[:, resamples].mean(axis=2)
            argmin_index = np.argmin(boot_means, axis=0)
            frozen_index = ids.index(frozen_m_e)
            order = sorted(ids, key=lambda d: (mean_r[d], d))
            runner_up = order[1] if order[0] == frozen_m_e else order[0]
            margin = risk[runner_up] - risk[frozen_m_e]
            m_mean, _sd, m_low, m_high = _t_interval(margin)
            inversions = []
            for a, b in pairs:
                de = exposure[a] - exposure[b]
                dr = risk[a] - risk[b]
                e_mean, _s1, e_low, e_high = _t_interval(de, level)
                r_mean, _s2, r_low, r_high = _t_interval(dr, level)
                if (e_high < 0.0 and r_low > 0.0) or (e_low > 0.0 and r_high < 0.0):
                    inversions.append(
                        {
                            "design_a": a, "design_b": b,
                            "exposure_diff_mean": e_mean, "exposure_diff_ci": [e_low, e_high],
                            "risk_diff_mean": r_mean, "risk_diff_ci": [r_low, r_high],
                        }
                    )
            rho = float(spearmanr([mean_e[d] for d in ids], [mean_r[d] for d in ids]).correlation)
            out["services"].setdefault(service, {})[label] = {
                "frozen_m_Q": frozen_m_q.get(service),
                "risk_argmin": order[0],
                "risk_rank": order,
                "mean_risk_by_design": mean_r,
                "argmin_agrees_with_exposure": bool(order[0] == out["exposure_argmin"]),
                "bootstrap_probability_frozen_m_E_is_risk_argmin": float(np.mean(argmin_index == frozen_index)),
                "runner_up": runner_up,
                "runner_up_margin_mean": m_mean,
                "runner_up_margin_ci95": [m_low, m_high],
                "spearman_exposure_vs_risk_over_designs": rho,
                "resolved_objective_inversions": inversions,
                "pair_count": len(pairs),
                "pair_confidence_level": level,
            }
    return out


def run_evaluation(config: Mapping[str, Any], calibration: Mapping[str, Any], *, pilot: Mapping[str, Any] | None = None, workers: int = 1) -> dict[str, Any]:
    if pilot is None:
        raise ValueError("evaluation requires the frozen pilot receipt")
    setup = _setup(config)
    study = setup["study"]
    spec = study["holdout"]
    draws = _selected_draws(config, calibration, "evaluate")
    events = sample_events(study, seed=int(study["seeds"]["holdout"]), count=int(spec["events"]), prefix="holdout")
    if set(events["event_ids"]) & set(pilot["rows"][0]["event_level"]["event_ids"]):
        raise ValueError("holdout events overlap development events")
    selection = pilot["frozen_selection"]
    background = pilot["background_logical_rates"]
    design_ids = list(study["design_ids"])
    started = time.perf_counter()
    all_tasks = []
    keys = []
    for draw in draws:
        for platform_id in study["pilot_platforms"]:
            key = _selection_key(selection, draw, draws, platform_id)
            all_tasks.extend(
                _tasks(config, setup, [draw], events, stage="evaluate", design_ids=design_ids,
                       platform_ids=[platform_id], qec_enabled=True)
            )
            keys.append((draw, platform_id, key))
    results = _run(all_tasks, workers)
    rows = []
    for draw, platform_id, key in keys:
        subset = [r for r in results if r["draw_id"] == draw["draw_id"] and r["platform_id"] == platform_id]
        table = _summaries(subset, background, study["services"], design_ids, selection[key]["tail_slopes"])
        comparison = _design_comparison(
            table, study["services"], design_ids, selection[key]["m_E"], selection[key]["m_Q"],
            alpha=float(spec["alpha"]), bootstrap=int(spec["bootstrap"]),
            seed=derive_seed(int(study["root_seed"]), "holdout_bootstrap", draw["draw_id"], platform_id),
        )
        rows.append(
            {
                "draw_id": draw["draw_id"], "role": draw["role"], "platform_id": platform_id,
                "selection_source": key, "comparison": comparison,
                "truncation_bound_max": table["truncation_bound_max"],
                "event_level": {"event_ids": table["event_ids"], "exposure": table["exposure"], "risk": table["risk"], "risk_with_tail": table["risk_with_tail"], "risk_informed": table["risk_informed"]},
            }
        )
    inversions = [
        {"draw_id": r["draw_id"], "platform_id": r["platform_id"], "service": s, "estimator": label, **inv}
        for r in rows
        for s, by_label in r["comparison"]["services"].items()
        for label, v in by_label.items()
        for inv in v["resolved_objective_inversions"]
    ]
    disagreements = [
        {"draw_id": r["draw_id"], "platform_id": r["platform_id"], "service": s, "estimator": label,
         "exposure_argmin": r["comparison"]["exposure_argmin"], "risk_argmin": v["risk_argmin"]}
        for r in rows
        for s, by_label in r["comparison"]["services"].items()
        for label, v in by_label.items()
        if not v["argmin_agrees_with_exposure"]
    ]
    return {
        "schema_name": SCHEMAS["evaluate"],
        "protocol_id": PROTOCOL_IDS["evaluate"],
        "status": "holdout_evaluation_complete",
        "claim_scope": (
            "fresh-event all-design replication of the development result under Bridge V1 "
            "near-admissible draws; conditional sensitivity because hot-QP kinetics checks failed"
        ),
        "plan_change_disclosure": (
            "The pilot selected m_Q = m_E in every row, making the declared Delta holdout degenerate "
            "(power rule allocated 0 events). The holdout was re-specified after the pilot, before any "
            "holdout data, as an all-design replication with bootstrap argmin agreement and a "
            "Bonferroni-corrected pairwise objective-inversion search."
        ),
        "holdout_event_count": len(events["event_ids"]),
        "event_ids_sha256": _hash(events["event_ids"]),
        "rows": rows,
        "robust_advantage_findings": inversions,
        "argmin_disagreements": disagreements,
        "compute_seconds": time.perf_counter() - started,
        "claim_firewall": dict(config["claim_firewall"]),
    }


# ---------------------------------------------------------------------------
# Stage: failure boundary
# ---------------------------------------------------------------------------


def run_boundary(config: Mapping[str, Any], calibration: Mapping[str, Any], *, pilot: Mapping[str, Any] | None = None, workers: int = 1) -> dict[str, Any]:
    if pilot is None:
        raise ValueError("boundary sweep requires the frozen pilot receipt")
    setup = _setup(config)
    study = setup["study"]
    sweep = study["boundary"]
    draws = [d for d in _selected_draws(config, calibration, "evaluate") if d["role"] == "primary"][:1]
    events = sample_events(study, seed=int(study["seeds"]["boundary"]), count=int(sweep["events"]), prefix="boundary")
    selection = pilot["frozen_selection"]
    design_ids = list(sweep["design_ids"])
    started = time.perf_counter()
    rows = []
    for axis in sweep["axes"]:
        for value in axis["values"]:
            overrides: dict[str, Any] = {}
            distance = None
            p_bg = None
            energy_scale = 1.0
            name = axis["name"]
            if name == "background_probability":
                p_bg = float(value)
            elif name == "distance":
                distance = int(value)
            elif name == "energy_scale":
                energy_scale = float(value)
            elif name == "recombination_scale":
                overrides["recombination_hz"] = float(draws[0]["record"]["calibrated_parameters"]["recombination_hz"]) * float(value)
            elif name == "cycle_time_s":
                overrides["cycle_time_s"] = float(value)
            else:
                raise ValueError(f"unknown boundary axis {name}")
            d = int(distance or setup["distance"])
            rounds = int(study["snapshot_rounds_factor"]) * d
            bg_prob = float(p_bg if p_bg is not None else study["background_probability"])
            background = _background_rates(study["services"], study["bases"], d, rounds, bg_prob,
                                           root_seed=int(study["root_seed"]), shots=int(sweep["background_shots"]),
                                           min_failures=int(study["sampling"]["min_failures"]))
            tasks = []
            for platform_id in study["pilot_platforms"]:
                tasks.extend(
                    _tasks(config, setup, draws, events, stage=f"boundary_{name}_{value}", design_ids=design_ids,
                           platform_ids=[platform_id], qec_enabled=True, overrides=overrides,
                           distance=distance, background_probability=p_bg, energy_scale=energy_scale)
                )
            results = _run(tasks, workers)
            for platform_id in study["pilot_platforms"]:
                key = f"{draws[0]['draw_id']}|{platform_id}"
                subset = [r for r in results if r["platform_id"] == platform_id]
                table = _summaries(subset, background, study["services"], design_ids)
                comparison = _design_comparison(
                    table, study["services"], design_ids, selection[key]["m_E"], selection[key]["m_Q"],
                    alpha=float(sweep["alpha"]), bootstrap=int(sweep["bootstrap"]),
                    seed=derive_seed(int(study["root_seed"]), "boundary_bootstrap", name, str(value), platform_id),
                )
                rows.append({"axis": name, "value": value, "platform_id": platform_id,
                             "background_logical_rates": background, "comparison": comparison})
    return {
        "schema_name": SCHEMAS["boundary"],
        "protocol_id": PROTOCOL_IDS["boundary"],
        "status": "failure_boundary_sweep_complete",
        "claim_scope": (
            "one-at-a-time operating-condition sweep on fresh events, primary draw only: does the "
            "exposure-optimal design stop being the logical-risk-optimal design anywhere in the swept domain"
        ),
        "design_ids": design_ids,
        "event_count": len(events["event_ids"]),
        "event_ids_sha256": _hash(events["event_ids"]),
        "rows": rows,
        "compute_seconds": time.perf_counter() - started,
        "claim_firewall": dict(config["claim_firewall"]),
    }


# ---------------------------------------------------------------------------
# Stage: mechanism
# ---------------------------------------------------------------------------

ABLATIONS = {
    "full": {},
    "t1_only": {"tau_data_standard_s": 0.0, "tau_anc_standard_s": 0.0, "echo_residual_coefficient": 0.0},
    "phase_only": {"tunnelling_prefactor": 0.0},
}
EARLY_CYCLES = 64


def _bin_split_risk(
    design_row: Mapping[str, Any], service: str, background: Mapping[str, Any], early_cycles: int
) -> dict[str, float]:
    parts = {"early": 0.0, "late": 0.0, "X": 0.0, "Z": 0.0}
    for basis, cells in design_row["services"][service].items():
        eps_bg = float(background[service][basis]["per_round"])
        edges = cycle_bins(1 << 20)
        for cell in cells:
            start = edges[cell["bin"]][0]
            value = 0.5 * cell["cycles"] * (cell["fixed_per_round"] - eps_bg)
            parts["early" if start < early_cycles else "late"] += value
            parts[basis] += value
    return parts


def _footprint(x0: np.ndarray, sites: np.ndarray, centre: float) -> dict[str, float]:
    weights = np.maximum(np.asarray(x0, dtype=float), 0.0)
    total = float(np.sum(weights))
    if total <= 0.0:
        return {"patch_exposure": 0.0, "anisotropy": 0.0, "concentration": 0.0}
    rel = sites - centre
    mean = np.sum(weights[:, None] * rel, axis=0) / total
    cov = np.einsum("i,ij,ik->jk", weights, rel - mean, rel - mean) / total
    var_x, var_y = float(cov[0, 0]), float(cov[1, 1])
    return {
        "patch_exposure": total,
        "anisotropy": float((var_x - var_y) / max(var_x + var_y, 1e-300)),
        "concentration": float(np.max(weights) / (total / len(weights))),
    }


def run_mechanism(config: Mapping[str, Any], calibration: Mapping[str, Any], *, pilot: Mapping[str, Any] | None = None, workers: int = 1) -> dict[str, Any]:
    if pilot is None:
        raise ValueError("mechanism stage requires the frozen pilot receipt")
    setup = _setup(config)
    study = setup["study"]
    spec = study["mechanism"]
    draws = [d for d in _selected_draws(config, calibration, "evaluate") if d["role"] == "primary"][:1]
    events = sample_events(study, seed=int(study["seeds"]["mechanism"]), count=int(spec["events"]), prefix="mechanism")
    selection = pilot["frozen_selection"]
    background = pilot["background_logical_rates"]
    started = time.perf_counter()
    rows = []
    centre = float(study["chip_size_mm"]) / 2.0
    for platform_id in study["pilot_platforms"]:
        key = f"{draws[0]['draw_id']}|{platform_id}"
        pilot_row = next(r for r in pilot["rows"] if f"{r['draw_id']}|{r['platform_id']}" == key)
        comparators = {}
        for service in study["services"]:
            m_q = selection[key]["m_Q"][service]
            if m_q == selection[key]["m_E"]:
                # No gap to decompose: compare against the development runner-up.
                m_q = pilot_row["services"][service]["risk_rank"][1]
            comparators[service] = m_q
        chosen = sorted({selection[key]["m_E"], *comparators.values()})
        params = params_from_record(draws[0]["record"])
        delivery = _delivery_by_design(params, setup["geometry"], {k: setup["designs"][k] for k in study["design_ids"]}, events, setup["sites"])
        footprints = {
            design_id: {
                name: float(np.mean([_footprint(delivery[design_id][i], setup["sites"], centre)[name] for i in range(len(events["event_ids"]))]))
                for name in ("patch_exposure", "anisotropy", "concentration")
            }
            for design_id in study["design_ids"]
        }
        ablation_rows = {}
        for label, overrides in ABLATIONS.items():
            tasks = _tasks(config, setup, draws, events, stage=f"mechanism_{label}", design_ids=chosen,
                           platform_ids=[platform_id], qec_enabled=True, overrides=overrides)
            results = _run(tasks, workers)
            table = _summaries(results, background, study["services"], chosen)
            services = {}
            for service in study["services"]:
                m_e = selection[key]["m_E"]
                m_q = comparators[service]
                diff = np.asarray(table["risk"][service][m_e]) - np.asarray(table["risk"][service][m_q])
                mean, _sd, low, high = _t_interval(diff)
                split = {}
                if label == "full":
                    by_event = {r["event_id"]: r for r in results}
                    parts_e = [_bin_split_risk(by_event[e]["designs"][m_e], service, background, EARLY_CYCLES) for e in sorted(by_event)]
                    parts_q = [_bin_split_risk(by_event[e]["designs"][m_q], service, background, EARLY_CYCLES) for e in sorted(by_event)]
                    split = {
                        part: float(np.mean([a[part] - b[part] for a, b in zip(parts_e, parts_q)]))
                        for part in ("early", "late", "X", "Z")
                    }
                services[service] = {
                    "m_E": m_e, "m_Q": m_q, "delta_mean": mean, "delta_ci95": [low, high],
                    "mean_risk_m_E": float(np.mean(table["risk"][service][m_e])),
                    "mean_risk_m_Q": float(np.mean(table["risk"][service][m_q])),
                    "delta_split": split,
                }
            ablation_rows[label] = services
        rows.append({"platform_id": platform_id, "selection_source": key, "footprint_by_design": footprints, "ablations": ablation_rows})
    return {
        "schema_name": SCHEMAS["mechanism"],
        "protocol_id": PROTOCOL_IDS["mechanism"],
        "status": "mechanism_decomposition_complete",
        "claim_scope": "channel ablation, temporal/basis split and footprint descriptors comparing the frozen exposure choice with the frozen m_Q or, where identical, the development runner-up; fresh event family; primary draw only; explanatory, not confirmatory",
        "event_count": len(events["event_ids"]),
        "event_ids_sha256": _hash(events["event_ids"]),
        "early_cycles": EARLY_CYCLES,
        "rows": rows,
        "compute_seconds": time.perf_counter() - started,
        "claim_firewall": dict(config["claim_firewall"]),
    }


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


def _md_preflight(result: Mapping[str, Any]) -> str:
    lines = [
        "# PACER Bridge V1 signal-budget preflight", "", f"Status: **`{result['status']}`**", "",
        "Decoder-free check that the equal-area passive designs change the per-round transport "
        "fault distribution enough for a logical-risk difference to be resolvable. No QEC sampling.", "",
        f"- Equal absorber area across candidates: `{result['design_ledger']['equal_area']}`",
        f"- Development events: {result['event_count']}; patch distance {result['patch']['distance']}",
        f"- Gate: ceiling >= {result['gate']['safety_factor']} x {result['gate']['practical_margin_logical_failures']} logical failures per impact", "",
        "| Draw | Role | Platform | Transport faults / impact | Design-effect ceiling | Exposure spread | Eligible |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for row in result["rows"]:
        lines.append(
            f"| `{row['draw_id']}` | {row['role']} | `{row['platform_id']}` | {row['median_transport_fault_mass_per_impact']:.3g} | "
            f"{row['median_design_effect_ceiling']:.3g} | {row['median_relative_exposure_spread']:.1%} | {row['eligible']} |"
        )
    lines += ["", f"Decision: **`{result['decision']}`**", ""]
    return "\n".join(lines)


def _md_pilot(result: Mapping[str, Any]) -> str:
    lines = [
        "# PACER Bridge V1 development design pilot", "", f"Status: **`{result['status']}`**", "",
        result["claim_scope"], "",
        "Background logical error per round (fixed decoder): "
        + ", ".join(
            f"{s}/{b} {v['per_round']:.3g}" for s, row in result["background_logical_rates"].items() for b, v in row.items()
        ), "",
        "| Draw | Role | Platform | m_E | Service | m_Q | R(m_E) | R(m_Q) | dev Delta [95% CI] | Inversion witness (dev) | Holdout N for 80% power |",
        "|---|---|---|---|---|---|---:|---:|---|---|---:|",
    ]
    for row in result["rows"]:
        for service, s in row["services"].items():
            lines.append(
                f"| `{row['draw_id']}` | {row['role']} | `{row['platform_id']}` | `{row['m_E']}` | {service} | `{s['m_Q']}` | "
                f"{s['mean_risk_by_design'][row['m_E']]:.4g} | {s['mean_risk_by_design'][s['m_Q']]:.4g} | "
                f"{s['dev_delta_mean']:.3g} [{s['dev_delta_ci95'][0]:.3g}, {s['dev_delta_ci95'][1]:.3g}] | "
                f"{s['dev_inversion_witness']} | {s['holdout_events_required_80pct_power']} |"
            )
    alloc = result["holdout_allocation"]
    lines += ["", f"Holdout allocation: **{alloc['events']} events** (cap {alloc['cap']}, capped: {alloc['capped']}).", ""]
    return "\n".join(lines)


def _md_comparison_lines(prefix: str, comparison: Mapping[str, Any]) -> list[str]:
    lines = []
    for service, by_label in comparison["services"].items():
        for label, v in by_label.items():
            lines.append(
                f"{prefix} {service} | {label} | `{comparison['exposure_argmin']}` | `{v['risk_argmin']}` | "
                f"{v['bootstrap_probability_frozen_m_E_is_risk_argmin']:.2f} | `{v['runner_up']}` "
                f"{v['runner_up_margin_mean']:.3g} [{v['runner_up_margin_ci95'][0]:.3g}, {v['runner_up_margin_ci95'][1]:.3g}] | "
                f"{v['spearman_exposure_vs_risk_over_designs']:.2f} | {len(v['resolved_objective_inversions'])} |"
            )
    return lines


HEADER = (
    "| Service | Estimator | Exposure argmin | Risk argmin | P(frozen m_E is risk argmin) | "
    "Runner-up margin [95% CI] | Spearman(E,R) | Resolved inversions |"
)


def _md_evaluation(result: Mapping[str, Any]) -> str:
    lines = [
        "# PACER Bridge V1 holdout evaluation", "", f"Status: **`{result['status']}`**", "",
        result["claim_scope"], "", f"Plan change: {result['plan_change_disclosure']}", "",
        f"Holdout events: {result['holdout_event_count']}", "",
        "| Draw | Role | Platform " + HEADER[1:],
        "|---|---|---|---|---|---|---|---:|---|---:|---:|",
    ]
    for row in result["rows"]:
        lines += _md_comparison_lines(
            f"| `{row['draw_id']}` | {row['role']} | `{row['platform_id']}` |", row["comparison"]
        )
    lines += [
        "",
        f"Resolved objective inversions (any row): **{len(result['robust_advantage_findings'])}**; "
        f"argmin disagreements: **{len(result['argmin_disagreements'])}**",
        "",
    ]
    for item in result["robust_advantage_findings"]:
        lines.append(
            f"- `{item['draw_id']}` `{item['platform_id']}` {item['service']}/{item['estimator']}: "
            f"`{item['design_a']}` vs `{item['design_b']}` exposure diff {item['exposure_diff_mean']:.3g}, "
            f"risk diff {item['risk_diff_mean']:.3g}"
        )
    for item in result["argmin_disagreements"]:
        lines.append(
            f"- argmin disagreement `{item['draw_id']}` `{item['platform_id']}` {item['service']}/{item['estimator']}: "
            f"exposure `{item['exposure_argmin']}` vs risk `{item['risk_argmin']}`"
        )
    lines.append("")
    return "\n".join(lines)


def _md_boundary(result: Mapping[str, Any]) -> str:
    lines = [
        "# PACER Bridge V1 failure boundary", "", f"Status: **`{result['status']}`**", "",
        result["claim_scope"], "", f"Events per point: {result['event_count']}; designs: "
        + ", ".join(f"`{d}`" for d in result["design_ids"]), "",
        "| Axis | Value | Platform " + HEADER[1:],
        "|---|---|---|---|---|---|---|---:|---|---:|---:|",
    ]
    for row in result["rows"]:
        lines += _md_comparison_lines(
            f"| {row['axis']} | {row['value']} | `{row['platform_id']}` |", row["comparison"]
        )
    lines.append("")
    return "\n".join(lines)


def _md_mechanism(result: Mapping[str, Any]) -> str:
    lines = [
        "# PACER Bridge V1 mechanism decomposition", "", f"Status: **`{result['status']}`**", "",
        result["claim_scope"], "", f"Events: {result['event_count']}; early window: first {result['early_cycles']} cycles", "",
        "| Platform | Service | m_E | m_Q | Ablation | Delta [95% CI] | Early share | Late share | X-basis part | Z-basis part |",
        "|---|---|---|---|---|---|---:|---:|---:|---:|",
    ]
    for row in result["rows"]:
        for label, services in row["ablations"].items():
            for service, s in services.items():
                split = s["delta_split"]
                fmt = (lambda v: f"{v:.3g}") if split else (lambda v: "")
                lines.append(
                    f"| `{row['platform_id']}` | {service} | `{s['m_E']}` | `{s['m_Q']}` | {label} | {s['delta_mean']:.3g} "
                    f"[{s['delta_ci95'][0]:.3g}, {s['delta_ci95'][1]:.3g}] | {fmt(split.get('early', 0.0))} | {fmt(split.get('late', 0.0))} | "
                    f"{fmt(split.get('X', 0.0))} | {fmt(split.get('Z', 0.0))} |"
                )
    lines += ["", "## Patch footprint descriptors (mean over events)", "", "| Platform | Design | Patch exposure | Anisotropy (x-y) | Concentration |", "|---|---|---:|---:|---:|"]
    for row in result["rows"][:1]:
        for design, f in row["footprint_by_design"].items():
            lines.append(f"| all | `{design}` | {f['patch_exposure']:.3g} | {f['anisotropy']:.3f} | {f['concentration']:.2f} |")
    lines.append("")
    return "\n".join(lines)


MARKDOWN = {"preflight": _md_preflight, "pilot": _md_pilot, "evaluate": _md_evaluation, "boundary": _md_boundary, "mechanism": _md_mechanism}

__all__ = [
    "MARKDOWN",
    "PROTOCOL_IDS",
    "SCHEMAS",
    "build_designs",
    "burst_risk",
    "cycle_bins",
    "run_boundary",
    "run_mechanism",
    "run_evaluation",
    "run_event_task",
    "run_pilot",
    "run_preflight",
    "sample_events",
]
