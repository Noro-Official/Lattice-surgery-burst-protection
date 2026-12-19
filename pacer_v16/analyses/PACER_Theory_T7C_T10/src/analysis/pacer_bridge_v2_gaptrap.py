"""Gap/trap actuator screen: can passive hardware rotate the error mechanism?

The backside-absorber study closed because that actuator mostly changes *how
much* disturbance arrives.  Gap engineering and quasiparticle traps act on
different parts of the chain: the junction gap profile sets the tunnelling
thresholds (relaxation and excitation), while traps set the local
quasiparticle decay.  This stage asks, with the bridge only and no QEC,
whether any physically admissible pair of designs produces a large change in
the *normalised* Pauli and time structure at matched total disturbance.

Metrics, per design and averaged over a shared event ensemble:

* ``exposure``          integrated quasiparticle density at the patch sites;
* ``pauli_mass``        integrated total per-cycle error probability;
* ``mechanism vector``  the normalised ``(pX, pY, pZ)`` averaged over cells,
  weighted by their error probability, restricted to unsaturated cells where
  the mechanism is still distinguishable;
* ``S_pauli``           total-variation distance between mechanism vectors;
* ``S_spatial`` and ``S_temporal`` for the normalised marginals.

A pair is interesting when total disturbance is matched but ``S_pauli`` is
large: that is the configuration in which a logical-risk difference cannot be
explained by "less noise".
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

try:  # NumPy 2.x renamed trapz; keep PACER workers version-independent.
    _TRAPEZOID = np.trapezoid
except AttributeError:  # pragma: no cover - legacy NumPy
    _TRAPEZOID = np.trapz

from ..physics.pacer_qp_bridge_v1 import BridgeParameters, channels_from_site_design
from . import pacer_bridge_v1_study as study_mod

PROTOCOL_ID = "PACER_BRIDGE_V2_GAPTRAP_SCREEN"
SCHEMA = "pacer_bridge_v2_gaptrap_result.schema.json"


def site_patterns(count: int, fraction: float, pattern: str, coordinates: np.ndarray) -> np.ndarray:
    """Boolean mask selecting ``fraction`` of sites in a declared spatial pattern."""

    target = int(round(fraction * count))
    if target <= 0:
        return np.zeros(count, dtype=bool)
    if target >= count:
        return np.ones(count, dtype=bool)
    centre = coordinates.mean(axis=0)
    radius = np.linalg.norm(coordinates - centre, axis=1)
    if pattern == "uniform":
        score = (np.arange(count) * 2654435761 % 1000) / 1000.0  # deterministic scatter
    elif pattern == "checker":
        score = ((np.floor(coordinates[:, 0] / 0.9) + np.floor(coordinates[:, 1] / 0.9)) % 2).astype(float)
    elif pattern == "centre":
        score = -radius
    elif pattern == "edge":
        score = radius
    elif pattern == "half":
        score = -coordinates[:, 0]
    else:
        raise ValueError(f"unknown pattern {pattern!r}")
    order = np.argsort(-score, kind="stable")
    mask = np.zeros(count, dtype=bool)
    mask[order[:target]] = True
    return mask


def build_designs(spec: Mapping[str, Any], coordinates: np.ndarray) -> dict[str, dict[str, Any]]:
    count = len(coordinates)
    designs: dict[str, dict[str, Any]] = {}
    for pattern in spec["patterns"]:
        for fraction in spec["strong_gap_fractions"]:
            mask = site_patterns(count, float(fraction), str(pattern), coordinates)
            for multiplier in spec["trap_multipliers"]:
                if float(fraction) in (0.0, 1.0) and pattern != spec["patterns"][0]:
                    continue  # uniform coverage does not depend on the pattern
                name = f"{pattern}_g{int(round(100 * float(fraction))):03d}_t{float(multiplier):g}"
                designs[name] = {
                    "pattern": str(pattern),
                    "strong_gap_fraction": float(fraction),
                    "trap_multiplier": float(multiplier),
                    "strong_gap_mask": mask,
                }
    return designs


def _mechanism(channels: Any, saturation_cap: float) -> dict[str, np.ndarray]:
    pauli = np.asarray(channels.pauli_data, dtype=float)  # [time, site, 3]
    total = pauli.sum(axis=2)
    usable = total < saturation_cap
    weights = np.where(usable, total, 0.0)
    if weights.sum() <= 0.0:
        vector = np.full(3, 1.0 / 3.0)
    else:
        vector = (pauli * weights[:, :, None]).sum(axis=(0, 1))
        vector = vector / max(vector.sum(), 1e-300)
    spatial = total.sum(axis=0)
    temporal = total.sum(axis=1)
    return {
        "vector": vector,
        "spatial": spatial / max(spatial.sum(), 1e-300),
        "temporal": temporal / max(temporal.sum(), 1e-300),
        "saturated_fraction": float(1.0 - usable.mean()),
    }


def _tv(a: np.ndarray, b: np.ndarray) -> float:
    return float(0.5 * np.sum(np.abs(np.asarray(a) - np.asarray(b))))


def evaluate_designs(
    designs: Mapping[str, Mapping[str, Any]],
    params: BridgeParameters,
    x0_by_event: np.ndarray,
    times_s: np.ndarray,
    spec: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    weak = float(spec["weak_gap_hz"])
    strong = float(spec["strong_gap_hz"])
    cap = float(spec["saturation_cap"])
    out: dict[str, dict[str, Any]] = {}
    for name, design in designs.items():
        gaps = np.where(design["strong_gap_mask"], strong, weak)
        traps = np.full(gaps.shape, params.trapping_hz * float(design["trap_multiplier"]))
        exposures, masses, vectors, spatial, temporal, saturated = [], [], [], [], [], []
        for x0 in x0_by_event:
            channels = channels_from_site_design(
                x0, times_s, params, gap_difference_hz=gaps, trapping_hz=traps
            )
            exposures.append(float(_TRAPEZOID(np.sum(channels.x_qp, axis=1), times_s)))
            total = np.asarray(channels.pauli_data).sum(axis=2)
            masses.append(float(_TRAPEZOID(total.sum(axis=1), times_s)))
            mechanism = _mechanism(channels, cap)
            vectors.append(mechanism["vector"])
            spatial.append(mechanism["spatial"])
            temporal.append(mechanism["temporal"])
            saturated.append(mechanism["saturated_fraction"])
        out[name] = {
            **{k: v for k, v in design.items() if k != "strong_gap_mask"},
            "exposure": float(np.mean(exposures)),
            "pauli_mass": float(np.mean(masses)),
            "mechanism_vector": np.mean(np.stack(vectors), axis=0).tolist(),
            "spatial_profile": np.mean(np.stack(spatial), axis=0),
            "temporal_profile": np.mean(np.stack(temporal), axis=0),
            "saturated_fraction": float(np.mean(saturated)),
        }
    return out


def screen_pairs(rows: Mapping[str, Mapping[str, Any]], spec: Mapping[str, Any]) -> list[dict[str, Any]]:
    names = sorted(rows)
    exposure_tol = float(spec["exposure_match_tolerance"])
    mass_tol = float(spec["mass_match_tolerance"])
    pairs = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            ra, rb = rows[a], rows[b]
            d_exposure = abs(ra["exposure"] - rb["exposure"]) / max(0.5 * (ra["exposure"] + rb["exposure"]), 1e-300)
            d_mass = abs(ra["pauli_mass"] - rb["pauli_mass"]) / max(0.5 * (ra["pauli_mass"] + rb["pauli_mass"]), 1e-300)
            s_pauli = _tv(ra["mechanism_vector"], rb["mechanism_vector"])
            pairs.append(
                {
                    "pair": [a, b],
                    "relative_exposure_gap": float(d_exposure),
                    "relative_mass_gap": float(d_mass),
                    "S_pauli": float(s_pauli),
                    "S_spatial": _tv(ra["spatial_profile"], rb["spatial_profile"]),
                    "S_temporal": _tv(ra["temporal_profile"], rb["temporal_profile"]),
                    "exposure_matched": bool(d_exposure <= exposure_tol),
                    "mass_matched": bool(d_mass <= mass_tol),
                    "mechanism_vectors": [list(ra["mechanism_vector"]), list(rb["mechanism_vector"])],
                }
            )
    return pairs


def run_gaptrap(config: Mapping[str, Any], calibration: Mapping[str, Any]) -> dict[str, Any]:
    spec = config["design_study"]["gaptrap"]
    setup = study_mod._setup(config)
    study = setup["study"]
    record = None
    for version in calibration["versions"]:
        if version["version_id"] != spec["version_id"]:
            continue
        for row in version["records"]:
            if row["draw_id"] == spec["draw_id"]:
                record = row
    if record is None:
        raise ValueError(f"calibration record {spec['version_id']}:{spec['draw_id']} not found")
    params = study_mod.params_from_record(record)
    sites = setup["sites"]
    designs = build_designs(spec, sites)

    events = study_mod.sample_events(study, seed=int(spec["seed"]), count=int(spec["events"]), prefix="gaptrap")
    reference = {"no_absorber": setup["designs"]["no_absorber"]}
    delivery = study_mod._delivery_by_design(params, setup["geometry"], reference, events, sites)
    x0_by_event = delivery["no_absorber"]
    cycles = np.arange(1.0, float(spec["max_cycles"]), float(spec["cycle_stride"]))
    times = cycles * params.cycle_time_s

    rows = evaluate_designs(designs, params, x0_by_event, times, spec)
    pairs = screen_pairs(rows, spec)
    target = float(spec["mechanism_rotation_target"])
    spatial_target = float(spec["spatial_rotation_target"])
    both_matched = [p for p in pairs if p["exposure_matched"] and p["mass_matched"]]
    shortlist = sorted(
        [p for p in both_matched if p["S_pauli"] >= target], key=lambda p: -p["S_pauli"]
    )[: int(spec["shortlist_size"])]
    # Secondary category, added after the declared Pauli-rotation criterion
    # returned negative: pairs matched in both exposure and total error
    # probability that place that error in different parts of the patch.
    spatial_shortlist = sorted(
        [p for p in both_matched if p["S_spatial"] >= spatial_target], key=lambda p: -p["S_spatial"]
    )[: int(spec["shortlist_size"])]
    mass_only = sorted([p for p in pairs if p["mass_matched"]], key=lambda p: -p["S_pauli"])[:10]
    serialisable = {
        name: {k: (v if not isinstance(v, np.ndarray) else v.tolist()) for k, v in row.items()}
        for name, row in rows.items()
    }
    return {
        "schema_name": SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "status": "gaptrap_screen_complete",
        "claim_scope": (
            "bridge-only actuator screen over gap-engineering and quasiparticle-trap layouts; "
            "asks whether the normalised Pauli/time structure can be rotated at matched total "
            "disturbance. No QEC sampling, no decoder, no hardware claim"
        ),
        "frozen_draw": f"{spec['version_id']}:{spec['draw_id']}",
        "design_count": len(designs),
        "event_count": int(spec["events"]),
        "designs": serialisable,
        "pair_count": len(pairs),
        "exposure_and_mass_matched_pairs": len(both_matched),
        "max_S_pauli_any_pair": float(max((p["S_pauli"] for p in pairs), default=0.0)),
        "max_S_pauli_matched": float(max((p["S_pauli"] for p in both_matched), default=0.0)),
        "mechanism_rotation_target": target,
        "shortlist": shortlist,
        "spatial_shortlist": spatial_shortlist,
        "spatial_rotation_target": spatial_target,
        "max_S_spatial_matched": float(max((p["S_spatial"] for p in both_matched), default=0.0)),
        "max_S_temporal_matched": float(max((p["S_temporal"] for p in both_matched), default=0.0)),
        "post_hoc_disclosure": (
            "the spatial shortlist and its 0.50 target were added after the declared Pauli-rotation "
            "criterion returned negative; it is reported as a separate category and does not change "
            "the primary decision"
        ),
        "top_mass_matched_pairs": mass_only,
        "decision": (
            "actuator_has_independent_mechanism_control"
            if shortlist
            else "actuator_lacks_independent_pauli_rotation_control"
        ),
        "secondary_decision": (
            "actuator_has_independent_spatial_control"
            if spatial_shortlist
            else "actuator_lacks_independent_spatial_control"
        ),
        "claim_firewall": dict(config["claim_firewall"]),
    }


def markdown(result: Mapping[str, Any]) -> str:
    lines = [
        "# PACER Bridge V2 gap/trap actuator screen", "",
        f"Status: **`{result['status']}`**", "", result["claim_scope"], "",
        f"- Frozen draw `{result['frozen_draw']}`; {result['design_count']} designs; "
        f"{result['event_count']} events; {result['pair_count']} pairs",
        f"- Pairs matched in both exposure and total Pauli mass: {result['exposure_and_mass_matched_pairs']}",
        f"- Maximum mechanism rotation `S_pauli`: {result['max_S_pauli_any_pair']:.3f} over all pairs, "
        f"{result['max_S_pauli_matched']:.3f} among matched pairs (target {result['mechanism_rotation_target']:.2f})",
        "",
        "## Shortlist: matched total disturbance, rotated mechanism",
        "",
        "| Design A | Design B | S_pauli | S_temporal | S_spatial | Exposure gap | Mass gap | q(A) | q(B) |",
        "|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in result["shortlist"]:
        qa, qb = row["mechanism_vectors"]
        lines.append(
            f"| `{row['pair'][0]}` | `{row['pair'][1]}` | {row['S_pauli']:.3f} | {row['S_temporal']:.3f} | "
            f"{row['S_spatial']:.3f} | {row['relative_exposure_gap']:.2%} | {row['relative_mass_gap']:.2%} | "
            f"({qa[0]:.2f},{qa[1]:.2f},{qa[2]:.2f}) | ({qb[0]:.2f},{qb[1]:.2f},{qb[2]:.2f}) |"
        )
    if not result["shortlist"]:
        lines.append("| (none) | | | | | | | | |")
    lines += [
        "", f"Primary decision (Pauli rotation): **`{result['decision']}`**", "",
        f"Among matched pairs the maximum `S_spatial` is {result['max_S_spatial_matched']:.3f} and the "
        f"maximum `S_temporal` is {result['max_S_temporal_matched']:.3f}.", "",
        "## Secondary category: matched disturbance, different spatial structure", "",
        f"_{result['post_hoc_disclosure']}._", "",
        "| Design A | Design B | S_spatial | S_temporal | S_pauli | Exposure gap | Mass gap |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in result["spatial_shortlist"]:
        lines.append(
            f"| `{row['pair'][0]}` | `{row['pair'][1]}` | {row['S_spatial']:.3f} | {row['S_temporal']:.3f} | "
            f"{row['S_pauli']:.3f} | {row['relative_exposure_gap']:.2%} | {row['relative_mass_gap']:.2%} |"
        )
    if not result["spatial_shortlist"]:
        lines.append("| (none) | | | | | | |")
    lines += ["", f"Secondary decision (spatial structure): **`{result['secondary_decision']}`**", ""]
    return "\n".join(lines)


__all__ = ["PROTOCOL_ID", "SCHEMA", "build_designs", "evaluate_designs", "markdown", "run_gaptrap", "screen_pairs", "site_patterns"]
