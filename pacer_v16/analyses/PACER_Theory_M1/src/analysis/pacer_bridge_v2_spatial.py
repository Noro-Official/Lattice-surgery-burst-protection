"""Prospective spatial co-design test: frozen pair, frozen prediction, fresh events.

Two stages, run in this order:

``susceptibility``  builds the decoder vulnerability map from the code, decoder
                    and background only, projects the two frozen designs onto it
                    and records the *sign* of ``J(m_c) - J(m_e)``.  No candidate
                    QEC outcome is used.
``campaign``        runs the sealed paired-event QEC test of
                    ``Delta_spatial = R_C(centre) - R_C(edge)``.

Both designs see the same latent impacts and the same per-cell seeds, so the
paired event differences remove most of the shared Monte Carlo noise.
"""

from __future__ import annotations

import hashlib
import math
import time
from typing import Any, Mapping, Sequence

import numpy as np

try:  # NumPy 2.x renamed trapz; keep PACER workers version-independent.
    _TRAPEZOID = np.trapezoid
except AttributeError:  # pragma: no cover - legacy NumPy
    _TRAPEZOID = np.trapz

from ..physics.pacer_qp_bridge_v1 import BridgeParameters, channels_from_site_design
from ..utils.seed import derive_seed
from . import pacer_bridge_v1_qec as qec
from . import pacer_bridge_v1_study as study_mod
from . import pacer_bridge_v2_gaptrap as gaptrap
from . import pacer_bridge_v2_susceptibility as susc

PROTOCOL_IDS = {
    "susceptibility": "PACER_BRIDGE_V2_SUSCEPTIBILITY",
    "campaign": "PACER_BRIDGE_V2_SPATIAL_CAMPAIGN",
}
SCHEMAS = {
    "susceptibility": "pacer_bridge_v2_susceptibility_result.schema.json",
    "campaign": "pacer_bridge_v2_spatial_campaign_result.schema.json",
}


def _frozen_designs(config: Mapping[str, Any], setup: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    spec = config["design_study"]["spatial_campaign"]
    library = gaptrap.build_designs(config["design_study"]["gaptrap"], setup["sites"])
    return {name: library[name] for name in spec["pair"]}


def _params_for(config: Mapping[str, Any], calibration: Mapping[str, Any], spec: Mapping[str, Any]) -> BridgeParameters:
    """Frozen bridge parameters named by any stage spec."""

    for version in calibration["versions"]:
        if version["version_id"] != spec["version_id"]:
            continue
        for row in version["records"]:
            if row["draw_id"] == spec["draw_id"]:
                return study_mod.params_from_record(row)
    raise ValueError("frozen calibration draw not found")


def _params(config: Mapping[str, Any], calibration: Mapping[str, Any]) -> BridgeParameters:
    spec = config["design_study"]["spatial_campaign"]
    for version in calibration["versions"]:
        if version["version_id"] != spec["version_id"]:
            continue
        for row in version["records"]:
            if row["draw_id"] == spec["draw_id"]:
                return study_mod.params_from_record(row)
    raise ValueError("frozen calibration draw not found")


def _site_arrays(design: Mapping[str, Any], spec: Mapping[str, Any], params: BridgeParameters):
    gaps = np.where(design["strong_gap_mask"], float(spec["strong_gap_hz"]), float(spec["weak_gap_hz"]))
    traps = np.full(gaps.shape, params.trapping_hz * float(design["trap_multiplier"]))
    return gaps, traps


def _expected_counts(
    params: BridgeParameters, gaps: np.ndarray, traps: np.ndarray, x0: np.ndarray,
    times: np.ndarray, n_data: int,
) -> np.ndarray:
    """Expected per-site, per-Pauli error counts over the burst, shape ``[site, 3]``."""

    channels = channels_from_site_design(x0, times, params, gap_difference_hz=gaps, trapping_hz=traps)
    data = np.asarray(channels.pauli_data)
    anc = np.asarray(channels.pauli_ancilla)
    counts = np.concatenate([data[:, :n_data, :].sum(axis=0), anc[:, n_data:, :].sum(axis=0)], axis=0)
    return counts


def run_susceptibility(config: Mapping[str, Any], calibration: Mapping[str, Any], *, workers: int = 1) -> dict[str, Any]:
    setup = study_mod._setup(config)
    spec = config["design_study"]["spatial_campaign"]
    gspec = config["design_study"]["gaptrap"]
    params = _params(config, calibration)
    designs = _frozen_designs(config, setup)
    layout = qec.patch_layout(setup["distance"])
    n_data = len(layout.data_ids)

    smap = susc.build_average_map(config, workers=workers)

    events = study_mod.sample_events(
        config["design_study"], seed=int(spec["seed"]), count=int(spec["events"]), prefix="spatial"
    )
    delivery = study_mod._delivery_by_design(
        params, setup["geometry"], {"no_absorber": setup["designs"]["no_absorber"]}, events, setup["sites"]
    )["no_absorber"]
    cycles = np.arange(1.0, float(spec["max_cycles"]), float(spec["cycle_stride"]))
    times = cycles * params.cycle_time_s

    counts = {}
    for name, design in designs.items():
        gaps, traps = _site_arrays(design, gspec, params)
        stack = [
            _expected_counts(params, gaps, traps, x0, times, n_data) for x0 in delivery
        ]
        counts[name] = np.mean(np.stack(stack), axis=0)
    projection = susc.project(counts, smap["sites"], smap)
    names = list(designs)
    difference = projection[names[0]] - projection[names[1]]
    return {
        "schema_name": SCHEMAS["susceptibility"],
        "protocol_id": PROTOCOL_IDS["susceptibility"],
        "status": "susceptibility_map_and_prediction_complete",
        "claim_scope": (
            "decoder vulnerability map from code, decoder and background only, plus the projection "
            "of the two frozen designs onto it; no candidate QEC outcome is used and no design is "
            "selected here"
        ),
        "prereg": spec["prereg_document"],
        "frozen_pair": names,
        "map_summary": {
            "bases": smap["bases"], "sites": len(smap["sites"]),
            "single_cells": smap["single_cells"], "pair_cells": smap["pair_cells"],
            "baseline_failure_by_basis": {b: m["baseline_failure"] for b, m in smap["per_basis"].items()},
            "V_min": float(min(smap["V"].values())), "V_max": float(max(smap["V"].values())),
            "K_min": float(min(smap["K"].values())), "K_max": float(max(smap["K"].values())),
            "compute_seconds": smap["compute_seconds"],
        },
        "projection_J": projection,
        "J_difference_centre_minus_edge": float(difference),
        "predicted_sign": int(np.sign(difference)),
        "prediction_statement": (
            f"J({names[0]}) - J({names[1]}) = {difference:.4g}; the campaign is predicted to find "
            f"Delta_spatial {'positive' if difference > 0 else 'negative'} "
            f"(i.e. {names[0]} {'worse' if difference > 0 else 'better'})"
        ),
        "expected_counts_total": {k: float(v.sum()) for k, v in counts.items()},
        "susceptibility_map": {"V": smap["V"], "K": smap["K"], "sites": smap["sites"]},
        "claim_firewall": dict(config["claim_firewall"]),
    }


# ---------------------------------------------------------------------------
# Campaign
# ---------------------------------------------------------------------------


def _campaign_task(task: Mapping[str, Any]) -> dict[str, Any]:
    params = BridgeParameters(
        **{k: (str(v) if k in ("echo_model", "cooling_model", "excitation_threshold") else float(v))
           for k, v in task["params"].items()}
    )
    distance = int(task["distance"])
    rounds = int(task["rounds"])
    p_bg = float(task["background_probability"])
    noise_model = str(task.get("noise_model", "uniform"))
    # The informed decoder needs a fresh matching graph per cell (a DEM compile plus a
    # second decode pass, about 2.4x the per-cell cost).  Campaigns that only read the
    # fixed-decoder result opt out.
    want_informed = bool(task.get("informed", True))
    _p = task.get("pauli_permutation")
    perm = np.asarray(_p, dtype=int) if _p is not None else None
    # A permutation can only exchange Pauli channels.  The unbiased control needs pX and pZ
    # AVERAGED rather than swapped, so the general form is a 3x3 right-multiplication whose
    # COLUMNS SUM TO ONE: that conserves total error mass exactly while remixing structure.
    _m = task.get("pauli_mix")
    mix = np.asarray(_m, dtype=float) if _m is not None else None
    if mix is not None:
        if mix.shape != (3, 3):
            raise ValueError("pauli_mix must be 3x3, got %r" % (mix.shape,))
        col = mix.sum(axis=0)
        if not np.allclose(col, 1.0, atol=1e-12):
            raise ValueError("pauli_mix columns must sum to 1 (mass conservation), got %r" % (col,))
        if np.any(mix < 0):
            raise ValueError("pauli_mix must be non-negative")
        if perm is not None:
            raise ValueError("pass pauli_permutation or pauli_mix, not both")
    layout = study_mod._layout(distance)
    n_data = len(layout.data_ids)
    bins = [tuple(b) for b in task["bins"]]
    widths = np.asarray([stop - start for start, stop in bins], dtype=float)

    per_design = {}
    for name, entry in task["designs"].items():
        gaps = np.asarray(entry["gaps"], dtype=float)
        traps = np.asarray(entry["traps"], dtype=float)
        x0 = np.asarray(task["x0"], dtype=float)
        data_tables, anc_tables, mass, mass_envelope = [], [], [], []
        samples = [study_mod._bin_sample_cycles(start, stop) for start, stop in bins]
        times = (np.concatenate(samples) + 0.5) * params.cycle_time_s
        channels = channels_from_site_design(
            x0, times, params, gap_difference_hz=gaps, trapping_hz=traps
        )
        offset = 0
        for cycles in samples:
            part = slice(offset, offset + len(cycles))
            offset += len(cycles)
            data_block = np.asarray(channels.pauli_data)[part, :n_data, :]
            anc_block = np.asarray(channels.pauli_ancilla)[part, n_data:, :]
            data = np.mean(data_block, axis=0)
            anc = np.mean(anc_block, axis=0)
            # Optional Pauli relabelling of the burst channel.  Permuting the (pX, pY, pZ)
            # columns changes the channel's bias while leaving its TOTAL error mass exactly
            # unchanged, which makes it a controlled intervention on noise structure alone.
            if perm is not None:
                data = data[:, perm]
                anc = anc[:, perm]
            elif mix is not None:
                data = data @ mix.T
                anc = anc @ mix.T
            data_tables.append(data)
            anc_tables.append(anc)
            mass.append(float(np.sum(data) + np.sum(anc)))
            mass_envelope.append(float(np.max(
                np.sum(data_block, axis=(1, 2)) + np.sum(anc_block, axis=(1, 2))
            )))
        exposure = float(
            _TRAPEZOID(np.sum(np.asarray(channels.x_qp), axis=1), times)
        )
        per_design[name] = {
            "data": data_tables, "ancilla": anc_tables, "mass": np.asarray(mass),
            "mass_envelope": np.asarray(mass_envelope),
            "exposure": exposure,
        }

    threshold = float(task["sampling_mass_threshold"])
    # Bin selection.  The historical behaviour takes the UNION of bins over all designs in
    # the task, which makes a design's score depend on its companions: a well-protected
    # design sharing a task with poorly-protected ones is evaluated on bins where it has
    # no signal, and those bins contribute n_k * (noise) to L with large cycle weights n_k.
    # Because R = 1 - exp(-max(L, 0)) clips at zero, that symmetric noise becomes a
    # POSITIVE bias in R.  Measured: the same all-protected design scored R = 0.094 alone
    # and 0.444 beside an f=0.25 companion, with mean L going negative.
    # With per_design_bins, each design is scored only where it exceeds the threshold, and
    # its truncation_bound accounts for what was skipped.
    per_design_bins = bool(task.get("per_design_bins", False))
    union_needed = np.zeros(len(bins), dtype=bool)
    for row in per_design.values():
        union_needed |= row["mass"] >= threshold
    needed = union_needed

    results = {}
    for name, row in per_design.items():
        needed = (row["mass"] >= threshold) if per_design_bins else union_needed
        design_out = {"transport_mass_by_bin": row["mass"].tolist(),
                      "transport_mass_envelope_by_bin": row["mass_envelope"].tolist(),
                      "truncation_bound": float(np.sum((widths * row["mass_envelope"])[~needed])),
                      "total_cycles": int(widths.sum()),
                      "bins_evaluated": int(np.count_nonzero(needed)),
                      "exposure_qp_s": float(row["exposure"]),
                      "services": {}}
        for service in task["services"]:
            service_out = {}
            for basis in task["bases"]:
                fixed = study_mod._fixed_matcher(service, basis, distance, rounds, p_bg, noise_model)
                chunks, slots = study_mod._split(service, basis, distance, rounds, p_bg, noise_model)
                cells = []
                for k in np.nonzero(needed)[0]:
                    circuit = qec.fill_split(chunks, slots, layout, row["data"][k], row["ancilla"][k])
                    # Both designs share the seed for this event/bin so the paired
                    # difference removes common Monte Carlo noise.
                    seed = derive_seed(
                        int(task["root_seed"]), "spatial_campaign", task["event_id"],
                        service, basis, str(int(k)),
                    )
                    estimate = qec.estimate_logical(
                        circuit, fixed_matcher=fixed, rounds=rounds, seed=seed,
                        batch_shots=int(task["batch_shots"]), max_shots=int(task["max_shots"]),
                        min_failures=int(task["min_failures"]), informed=want_informed,
                        adaptive_stopping=False,
                    )
                    estimate["bin"] = int(k)
                    estimate["cycles"] = int(widths[k])
                    cells.append(estimate)
                service_out[basis] = cells
            design_out["services"][service] = service_out
        results[name] = design_out
    # Under per_design_bins each design is scored on its OWN bins, so a single top-level
    # bin list is not meaningful; the union is retained for backward compatibility but the
    # per-design counts in results[name]["bins_evaluated"] are the authoritative figure.
    return {"event_id": task["event_id"], "designs": results,
            "evaluated_bins": np.nonzero(union_needed)[0].tolist(),
            "evaluated_bins_are_union": True,
            "per_design_bins": per_design_bins}


def run_campaign(
    config: Mapping[str, Any], calibration: Mapping[str, Any], susceptibility: Mapping[str, Any],
    pilot: Mapping[str, Any], *, workers: int = 1,
) -> dict[str, Any]:
    setup = study_mod._setup(config)
    study = config["design_study"]
    spec = study["spatial_campaign"]
    gspec = study["gaptrap"]
    params = _params(config, calibration)
    designs = _frozen_designs(config, setup)
    names = list(designs)
    if names != list(spec["pair"]):
        raise ValueError("frozen pair order changed")

    events = study_mod.sample_events(
        study, seed=int(spec["campaign_seed"]), count=int(spec["campaign_events"]), prefix="campaign"
    )
    delivery = study_mod._delivery_by_design(
        params, setup["geometry"], {"no_absorber": setup["designs"]["no_absorber"]}, events, setup["sites"]
    )["no_absorber"]
    distance = int(study["distance"])
    rounds = int(study["snapshot_rounds_factor"]) * distance
    # Match the campaign to the horizon used by the frozen susceptibility prediction.
    bins = study_mod.cycle_bins(int(spec["max_cycles"]))
    design_arrays = {}
    for name, design in designs.items():
        gaps, traps = _site_arrays(design, gspec, params)
        design_arrays[name] = {"gaps": gaps.tolist(), "traps": traps.tolist()}

    tasks = [
        {
            "event_id": event_id, "x0": delivery[index].tolist(), "designs": design_arrays,
            "params": params.as_dict(), "distance": distance, "rounds": rounds,
            "background_probability": float(study["background_probability"]),
            "bins": bins, "services": list(study["services"]), "bases": list(study["bases"]),
            "sampling_mass_threshold": float(study["sampling_mass_threshold"]),
            # Per-design bin selection is part of the production estimator contract.
            # Omitting this key reintroduces the companion-dependent union-bin bias.
            "per_design_bins": True,
            "batch_shots": int(study["sampling"]["batch_shots"]),
            "max_shots": int(study["sampling"]["max_shots"]),
            "min_failures": int(study["sampling"]["min_failures"]),
            "root_seed": int(study["root_seed"]),
        }
        for index, event_id in enumerate(events["event_ids"])
    ]
    started = time.perf_counter()
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=int(workers)) as pool:
            results = list(pool.map(_campaign_task, tasks, chunksize=1))
    else:
        results = [_campaign_task(task) for task in tasks]

    background = pilot["background_logical_rates"]
    table = study_mod._summaries(results, background, study["services"], names)
    primary_service = str(spec["primary_service"])
    margin_fraction = float(spec["relative_margin"])
    attribution = float(spec["attribution_bound_relative"])
    predicted_sign = int(susceptibility["predicted_sign"])
    rows = {}
    for service in study["services"]:
        a = np.asarray(table["risk"][service][names[0]], dtype=float)
        b = np.asarray(table["risk"][service][names[1]], dtype=float)
        diff = a - b
        mean, sd, low, high = study_mod._t_interval(diff)
        scale = 0.5 * (float(np.mean(a)) + float(np.mean(b)))
        scale_valid = bool(np.isfinite(scale) and scale > 0.0)
        relative = mean / scale if scale_valid else 0.0
        margin = margin_fraction * scale if scale_valid else 0.0
        informed = np.asarray(table["risk_informed"][service][names[0]], dtype=float) - np.asarray(
            table["risk_informed"][service][names[1]], dtype=float
        )
        mean_i, _sd_i, low_i, high_i = study_mod._t_interval(informed)
        rows[service] = {
            "mean_risk_centre": float(np.mean(a)), "mean_risk_edge": float(np.mean(b)),
            "delta_mean": mean, "delta_event_sd": sd, "delta_ci95": [low, high],
            "relative_delta": float(relative),
            "practical_margin": margin,
            "risk_scale_valid": scale_valid,
            "excludes_zero": bool(low > 0.0 or high < 0.0),
            "excludes_margin": bool(low > margin or high < -margin),
            "exceeds_attribution_bound": bool(scale_valid and abs(relative) > attribution),
            "sign_matches_prediction": bool(np.sign(mean) == predicted_sign),
            "delta_informed_mean": mean_i, "delta_informed_ci95": [low_i, high_i],
        }
    primary = rows[primary_service]
    success = bool(
        primary["excludes_zero"] and primary["excludes_margin"]
        and primary["exceeds_attribution_bound"] and primary["sign_matches_prediction"]
    )
    if success:
        verdict = "spatial_codesign_effect_confirmed"
    elif primary["excludes_zero"] and not primary["sign_matches_prediction"]:
        verdict = "effect_resolved_but_sign_contradicts_prediction"
    elif not primary["excludes_zero"] and abs(primary["delta_ci95"][0]) < primary["practical_margin"] and abs(primary["delta_ci95"][1]) < primary["practical_margin"]:
        verdict = "no_spatial_effect_within_declared_margin"
    else:
        verdict = "inconclusive_at_declared_margin"
    return {
        "schema_name": SCHEMAS["campaign"],
        "protocol_id": PROTOCOL_IDS["campaign"],
        "status": "spatial_campaign_complete",
        "claim_scope": (
            "pre-registered paired-event test of whether passive gap/trap placement changes logical "
            "risk at identical fabrication budget and exposure; model-conditional on the frozen "
            "Bridge V2 draw; no hardware claim"
        ),
        "prereg": spec["prereg_document"],
        "frozen_pair": names,
        "predicted_sign": predicted_sign,
        "prediction_statement": susceptibility["prediction_statement"],
        "attribution_bound_relative": attribution,
        "event_count": len(events["event_ids"]),
        "event_ids_sha256": hashlib.sha256("|".join(events["event_ids"]).encode("utf-8")).hexdigest(),
        "primary_service": primary_service,
        "services": rows,
        "truncation_bound_max": table["truncation_bound_max"],
        "event_level": {"event_ids": table["event_ids"], "risk": table["risk"]},
        "verdict": verdict,
        "compute_seconds": time.perf_counter() - started,
        "claim_firewall": dict(config["claim_firewall"]),
    }


def markdown_susceptibility(result: Mapping[str, Any]) -> str:
    summary = result["map_summary"]
    lines = [
        "# PACER Bridge V2 decoder susceptibility and frozen prediction", "",
        f"Status: **`{result['status']}`**", "", result["claim_scope"], "",
        f"- Pre-registration: `{result['prereg']}`",
        f"- Map: bases {summary['bases']}, {summary['sites']} sites, "
        f"{summary['single_cells']} single-fault cells, {summary['pair_cells']} pair cells",
        f"- Single-site vulnerability `V` ranges {summary['V_min']:.4g} to {summary['V_max']:.4g}; "
        f"pair excess `K` ranges {summary['K_min']:.4g} to {summary['K_max']:.4g}",
        "",
        "| Design | J (projection onto frozen map) | expected error count |",
        "|---|---:|---:|",
    ]
    for name, value in result["projection_J"].items():
        lines.append(f"| `{name}` | {value:.6g} | {result['expected_counts_total'][name]:.4g} |")
    lines += [
        "", f"`J` difference (centre - edge): **{result['J_difference_centre_minus_edge']:.4g}**",
        "", f"**Frozen prediction:** {result['prediction_statement']}", "",
    ]
    return "\n".join(lines)


def markdown_campaign(result: Mapping[str, Any]) -> str:
    lines = [
        "# PACER Bridge V2 prospective spatial co-design campaign", "",
        f"Status: **`{result['status']}`**", "", result["claim_scope"], "",
        f"- Pre-registration: `{result['prereg']}`; pair `{result['frozen_pair'][0]}` vs "
        f"`{result['frozen_pair'][1]}`; {result['event_count']} fresh paired events",
        f"- Frozen prediction: {result['prediction_statement']}",
        f"- Attribution bound (max relative risk explainable by the 0.54% mass mismatch): "
        f"{result['attribution_bound_relative']:.3%}",
        "",
        "| Service | R(centre) | R(edge) | Delta [95% CI] | Relative | Margin | Excludes 0 | Excludes margin | Beats attribution | Sign matches |",
        "|---|---:|---:|---|---:|---:|---|---|---|---|",
    ]
    for service, row in result["services"].items():
        star = " (primary)" if service == result["primary_service"] else ""
        lines.append(
            f"| `{service}`{star} | {row['mean_risk_centre']:.4g} | {row['mean_risk_edge']:.4g} | "
            f"{row['delta_mean']:.3g} [{row['delta_ci95'][0]:.3g}, {row['delta_ci95'][1]:.3g}] | "
            f"{row['relative_delta']:.2%} | {row['practical_margin']:.3g} | {row['excludes_zero']} | "
            f"{row['excludes_margin']} | {row['exceeds_attribution_bound']} | {row['sign_matches_prediction']} |"
        )
    lines += ["", f"Verdict: **`{result['verdict']}`**", ""]
    return "\n".join(lines)


MARKDOWN = {"susceptibility": markdown_susceptibility, "campaign": markdown_campaign}

__all__ = ["MARKDOWN", "PROTOCOL_IDS", "SCHEMAS", "run_campaign", "run_susceptibility"]
