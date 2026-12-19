#!/usr/bin/env python3
"""M1 equal-duration mechanism-isolation campaign for PACER lattice surgery.

Workflow: --mode validate, --mode select, --mode outcomes, --mode analyze.
Validation and dose matching are completed and hash-bound before any logical
outcome sampling. Outcomes are checkpointed per impact and arm/basis so the
long run can resume without repeating finished trajectories.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r2_pipeline_closure as r2  # noqa: E402

grid = r2.grid
upstream = r2.upstream
fdc = r2.fdc
p = r2.p
cn, pc, ls, sx, fc, qec = fdc.cn, fdc.pc, fdc.ls, fdc.sx, fdc.fc, fdc.qec
from src.analysis import pacer_fast_runtime as fr  # noqa: E402
calc = fdc.calc

FREEZE_PATH = HERE / "M1_EQUAL_DURATION_FREEZE.json"
VALIDATION_PATH = HERE / "results" / "m1_equal_duration_validation.json"
SELECTION_PATH = HERE / "results" / "m1_equal_duration_selection.json"
ANALYSIS_PATH = HERE / "results" / "m1_equal_duration_analysis.json"
REPORT_PATH = HERE / "M1_EQUAL_DURATION_REPORT.md"
CACHE = HERE / "cache" / "m1_equal_duration"
BUILD_CACHE = CACHE / "models"
RESULTS = HERE / "results"
ARMS = ("A_standard", "B_hold_ZZ", "C_separate_wait", "D_post_memory")
BASE_CONTRAST = ("B_hold_ZZ", "C_separate_wait")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def source_paths() -> dict[str, Path]:
    return {
        "study_driver": Path(__file__).resolve(),
        "r2_driver": Path(r2.__file__).resolve(),
        "s20_grid_runner": Path(grid.__file__).resolve(),
        "finite_distance_runner": Path(fdc.__file__).resolve(),
        "p1core": Path(p.__file__).resolve(),
        "p1_calc": Path(calc.__file__).resolve(),
        "waveguide_cnot_surgery": Path(cn.__file__).resolve(),
        "waveguide_continuous": Path(pc.__file__).resolve(),
        "waveguide_lattice_surgery": Path(ls.__file__).resolve(),
        "waveguide_surgery_continuous": Path(sx.__file__).resolve(),
        "waveguide_fast_calibrated": Path(fc.__file__).resolve(),
        "waveguide_fast_runtime": Path(fr.__file__).resolve(),
        "waveguide_qec": Path(qec.__file__).resolve(),
        "waveguide_noise_model": Path(cn.__file__).resolve().with_name("pacer_xzzx_background.py"),
    }


def verify_contract() -> tuple[dict, dict]:
    freeze = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    r2.configure("plateau_bg1e3")
    r2_freeze, context = r2.verify()
    actual_sources = {name: sha256(path) for name, path in source_paths().items()}
    if actual_sources != freeze["source_hashes"]:
        raise RuntimeError("M1 source hashes differ from the frozen contract")
    if sha256(r2.FREEZE_PATH) != freeze["r2_dependency_freeze_sha256"]:
        raise RuntimeError("Pinned R2/December dependency freeze changed")
    expected_commit = freeze["waveguide_commit"]
    if expected_commit != r2_freeze["waveguide_commit"]:
        raise RuntimeError("Pinned Waveguide commit differs from M1 freeze")
    if freeze["source_archive_sha256"] != r2_freeze["source_archive_sha256"]:
        raise RuntimeError("Pinned PACER December source archive differs from M1 freeze")
    r2.apply_arm("plateau_bg1e3")
    upstream.MODEL_CACHE = BUILD_CACHE
    BUILD_CACHE.mkdir(parents=True, exist_ok=True)
    return freeze, context


def arm_schedule(distance: int, arm: str) -> dict[str, int]:
    d = int(distance)
    out = {"pre": d + 1, "zz": d, "gap": 0, "xx": d, "post": d}
    if arm == "B_hold_ZZ":
        out["zz"] += 50
    elif arm == "C_separate_wait":
        out["gap"] = 50
    elif arm == "D_post_memory":
        out["post"] += 50
    elif arm != "A_standard":
        raise ValueError(arm)
    return out


def phase_names(distance: int, arm: str) -> list[str]:
    s = arm_schedule(distance, arm)
    return cn.phases(distance, s["pre"], s["zz"], s["gap"], s["xx"], s["post"], keep="T")


def validate() -> dict:
    freeze, _ = verify_contract()
    records = []
    for d in freeze["operation"]["distances"]:
        d = int(d)
        for arm in ARMS:
            names = phase_names(d, arm)
            expected = d + 1 + d + d + d
            if arm != "A_standard":
                expected += 50
            if len(names) != expected:
                raise RuntimeError(f"duration mismatch at d={d}, arm={arm}: {len(names)} != {expected}")
            if names.count("zz") != arm_schedule(d, arm)["zz"]:
                raise RuntimeError("incorrect ZZ duration")
            if names.count("sep") != arm_schedule(d, arm)["pre"] + arm_schedule(d, arm)["gap"]:
                raise RuntimeError("incorrect separate-patch duration")
            # The common flow contract proves that every schedule is the same
            # logical CNOT, including the measurement-dependent Pauli frame.
            flow_cc = cn.cnot_circuit(d, "flow", names)
            flow_checks = {label: bool(flow_cc.circuit.has_flow(flow))
                           for label, flow in cn.flows(flow_cc).items()}
            if not all(flow_checks.values()):
                raise RuntimeError(f"logical CNOT flow failed at d={d}, arm={arm}: {flow_checks}")
            for basis in ("Z", "X"):
                cc = cn.cnot_circuit(d, basis, names, inputs=(0, 0))
                if cc.circuit.num_observables != 2:
                    raise RuntimeError(f"expected two logical outputs at d={d}, arm={arm}, basis={basis}")
                detectors, observables = cc.circuit.compile_detector_sampler().sample(
                    shots=int(freeze["validation"]["noiseless_shots"]), separate_observables=True
                )
                if np.any(detectors) or np.any(observables):
                    raise RuntimeError(f"noiseless detector/logical inconsistency at d={d}, arm={arm}, basis={basis}")
                records.append({
                    "distance": d, "arm": arm, "basis": basis,
                    "phase_rounds": len(names), "zz_rounds": int(names.count("zz")),
                    "separate_rounds": int(names.count("sep")), "xx_rounds": int(names.count("xx")),
                    "post_rounds": int(names.count("post")), "flow_checks": flow_checks,
                    "detectors": int(cc.circuit.num_detectors), "measurements": int(cc.circuit.num_measurements),
                    "noiseless_shots": int(freeze["validation"]["noiseless_shots"]),
                    "all_detectors_zero": True, "all_logical_observables_zero": True,
                })
        print(f"validation d={d}: all four schedules preserve the CNOT flow and noiseless detector parity", flush=True)
    output = {
        "study_id": freeze["study_id"], "freeze_sha256": sha256(FREEZE_PATH),
        "status": "passed_before_outcome_sampling", "all_distances": [int(v) for v in freeze["operation"]["distances"]],
        "all_arms": list(ARMS), "records": records,
        "source_hashes": freeze["source_hashes"],
    }
    atomic_json(VALIDATION_PATH, output)
    return output


def generate_selection(freeze: dict) -> dict:
    if any((RESULTS / f"m1_equal_duration_d{int(d)}.json").exists() for d in freeze["operation"]["distances"]):
        raise RuntimeError("M1 outcomes already exist; refusing to revise the selection")
    pools: dict[int, tuple[np.ndarray, np.ndarray, dict]] = {}
    logdose: dict[int, np.ndarray] = {}
    for d0 in freeze["operation"]["distances"]:
        d = int(d0)
        spec = freeze["candidate_banks"][str(d)]
        ev = {"distance": d, "event_banks": spec}
        xs, labels, meta = upstream.event_bank(ev)
        if len(xs) != int(freeze["selection"]["candidate_impacts_per_distance"]):
            raise RuntimeError(f"event pool size differs for d={d}")
        pools[d] = (xs, labels, meta)
        logdose[d] = np.log10(np.maximum(xs.max(axis=1), 1e-300))
    pooled = np.concatenate([v for v in logdose.values()])
    n = int(freeze["selection"]["selected_impacts_per_distance"])
    targets = np.quantile(pooled, (np.arange(n) + 0.5) / n)
    by_distance = {}
    selected_hashes = {}
    for d, (xs, labels, meta) in pools.items():
        free = np.ones(len(xs), dtype=bool)
        chosen: list[int] = []
        for target in targets:
            cand = np.flatnonzero(free)
            j = int(cand[np.argmin(np.abs(logdose[d][cand] - target))])
            free[j] = False
            chosen.append(j)
        chosen_a = np.asarray(chosen, dtype=int)
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(xs[chosen_a]).tobytes())
        h.update(np.ascontiguousarray(labels[chosen_a]).tobytes())
        selected_hashes[str(d)] = h.hexdigest()
        gaps = np.abs(logdose[d][chosen_a] - targets)
        by_distance[str(d)] = {
            "pool_sha256": meta["sha256"], "candidate_event_metadata": meta["banks"],
            "chosen_candidate_indices": chosen, "selected_impact_bank_sha256": h.hexdigest(),
            "max_abs_log10_peak_dose_gap": float(gaps.max()),
            "median_log10_peak_dose": float(np.median(logdose[d][chosen_a])),
            "selected_log10_peak_doses": logdose[d][chosen_a].tolist(),
        }
    output = {
        "study_id": freeze["study_id"], "freeze_sha256": sha256(FREEZE_PATH),
        "status": "dose_only_selection_frozen_before_outcomes",
        "selection_rule": freeze["selection"]["rule"],
        "target_log10_peak_dose": targets.tolist(), "selected_impact_bank_sha256": selected_hashes,
        "per_distance": by_distance,
    }
    atomic_json(SELECTION_PATH, output)
    return output


def verify_pre_sampling() -> tuple[dict, dict, np.ndarray, np.ndarray, dict]:
    freeze, _ = verify_contract()
    if not VALIDATION_PATH.is_file():
        raise RuntimeError("Run --mode validate before outcome sampling")
    validation = json.loads(VALIDATION_PATH.read_text(encoding="utf-8"))
    if validation.get("status") != "passed_before_outcome_sampling" or validation.get("freeze_sha256") != sha256(FREEZE_PATH):
        raise RuntimeError("M1 logical-equivalence validation is missing or mismatched")
    if not SELECTION_PATH.is_file():
        raise RuntimeError("Run --mode select before outcome sampling")
    selection_bytes = SELECTION_PATH.read_bytes()
    selection = json.loads(selection_bytes)
    if selection.get("freeze_sha256") != sha256(FREEZE_PATH):
        raise RuntimeError("M1 selection comes from a different freeze")
    return freeze, selection, np.asarray([], dtype=float), np.asarray([], dtype=np.int64), {
        "validation_sha256": sha256(VALIDATION_PATH),
        "selection_sha256": hashlib.sha256(selection_bytes).hexdigest(),
    }


_ORIGINAL_BUILD = fc.build


def cached_fast_build(P: dict, clean_template):
    BUILD_CACHE.mkdir(parents=True, exist_ok=True)
    s = P["sch"]
    path = BUILD_CACHE / (
        f"fast_{P['mode']}_d{P['d']}_pre{s['pre']}_zz{s['t_zz']}_xx{s['t_xx']}"
        f"_gap{s['gap']}_post{s['post']}_p{p.P_BG:g}.pkl"
    )
    if path.is_file():
        return pickle.loads(path.read_bytes())
    value = _ORIGINAL_BUILD(P, clean_template)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))
    tmp.replace(path)
    return value


fc.build = cached_fast_build


def prepare_model(distance: int, arm: str, basis: str) -> dict:
    d = int(distance)
    schedule = arm_schedule(d, arm)
    names = cn.phases(d, schedule["pre"], schedule["zz"], schedule["gap"], schedule["xx"], schedule["post"], keep="T")
    cc = cn.cnot_circuit(d, basis, names)
    template = cn.template_cnot(d, basis, names, p.P_BG)
    chunks, groups, rid = pc.split_rounds(template)
    if max(rid) != len(names):
        raise AssertionError("round slots do not end at final data measurement")
    background = cn.noisy_cnot(d, basis, names, p.P_BG)
    if (background.num_detectors, background.num_measurements) != (template.num_detectors, template.num_measurements):
        raise AssertionError("template and background circuits differ")
    fixed = ls.matcher_for(background)
    P = {
        "layout": cc.layout, "chunks": chunks, "groups": groups, "rid": rid,
        "R": len(names), "phases": names, "records": sx.record_map(template, cc.layout),
        "observables": cc.observables, "detector_phase": cc.detector_phase,
        "background": background, "fixed": fixed, "fmask": qec.observable_support_mask(fixed),
        "template": template, "mode": basis, "d": d,
        "sch": {"pre": schedule["pre"], "t_zz": schedule["zz"], "t_xx": schedule["xx"],
                "gap": schedule["gap"], "post": schedule["post"]},
    }
    clean = cn.template_cnot(d, basis, names, 0.0)
    C = fc.build(P, clean)
    gs = calc.graph_struct(C)
    lay = P["layout"]
    nd, na = len(lay.data_ids), len(lay.ancilla_ids)
    zeros = (np.zeros((P["R"] + 1, nd)), np.zeros((P["R"] + 1, nd)),
             np.zeros((P["R"] + 1, na)), np.zeros((P["R"] + 1, na)),
             np.zeros((P["R"] + 1, na)), np.zeros((P["R"] + 1, na)))
    p_bg_edges = fc.edge_probabilities(C, *zeros)
    lam0 = calc.logodds(p_bg_edges)
    d0_dist = [calc.parity_dist(gs, lam0, k) for k in range(gs["obs"].shape[0])]
    FT = fr.fill_tables(P, C)
    return {"P": P, "C": C, "FT": FT, "gs": gs, "lam0": lam0, "d0_dist": d0_dist}


def regenerate_selected_events(distance: int, freeze: dict, selection: dict) -> tuple[np.ndarray, np.ndarray]:
    d = int(distance)
    xs, labels, meta = upstream.event_bank({"distance": d, "event_banks": freeze["candidate_banks"][str(d)]})
    spec = selection["per_distance"][str(d)]
    if meta["sha256"] != spec["pool_sha256"]:
        raise RuntimeError(f"candidate pool hash mismatch at d={d}")
    idx = np.asarray(spec["chosen_candidate_indices"], dtype=int)
    chosen_xs, chosen_labels = xs[idx], labels[idx]
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(chosen_xs).tobytes())
    h.update(np.ascontiguousarray(chosen_labels).tobytes())
    if h.hexdigest() != spec["selected_impact_bank_sha256"]:
        raise RuntimeError(f"selected event bank hash mismatch at d={d}")
    return chosen_xs, chosen_labels


def outcome_distance(distance: int, freeze: dict, selection: dict, identities: dict) -> dict:
    d = int(distance)
    out_path = RESULTS / f"m1_equal_duration_d{d}.json"
    if out_path.exists():
        raise RuntimeError(f"{out_path.name} already exists; refusing to overwrite")
    xs, labels = regenerate_selected_events(d, freeze, selection)
    shots = int(freeze["logical_sampling"]["shots_per_impact_basis_arm"])
    checkpoint_path = CACHE / f"checkpoint_d{d}.json"
    identity = {
        "study_id": freeze["study_id"], "freeze_sha256": sha256(FREEZE_PATH),
        "selection_sha256": identities["selection_sha256"], "validation_sha256": identities["validation_sha256"],
        "selected_event_bank_sha256": selection["per_distance"][str(d)]["selected_impact_bank_sha256"],
        "distance": d, "shots_per_event_basis_action": shots,
        "source_hashes": freeze["source_hashes"],
    }
    state = {"identity": identity, "rows_by_arm_basis": {f"{arm}_{basis}": [] for arm in ARMS for basis in ("Z", "X")}}
    if checkpoint_path.is_file():
        state = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if state.get("identity") != identity:
            raise RuntimeError(f"checkpoint identity mismatch at d={d}")
    rows_by = state["rows_by_arm_basis"]
    n = len(xs)
    for arm in ARMS:
        for basis in ("Z", "X"):
            key = f"{arm}_{basis}"
            rows = rows_by.setdefault(key, [])
            if len(rows) > n:
                raise RuntimeError(f"too many checkpoint rows for {key}")
            if len(rows) == n:
                print(f"d={d} {key}: complete ({n}/{n})", flush=True)
                continue
            print(f"d={d} building {key} decoder/circuit model", flush=True)
            model = prepare_model(d, arm, basis)
            onset = int(arm_schedule(d, arm)["pre"]) - int(freeze["noise_model"]["onset_rounds_before_zz"])
            tau = int(freeze["noise_model"]["relaxation_decay_rounds"])
            q_phi = float(freeze["noise_model"]["q_phi"])
            for i in range(len(rows), n):
                ch = r2.plateau_event_channels(model, xs[i], onset, tau, q_phi)
                seed = p.task_seed(int(freeze["logical_sampling"]["trajectory_seed_base"]),
                                   freeze["study_id"], d, i, basis, arm)
                bins = p.run_trajectories(model["P"], model["C"], model["FT"], ch, shots, seed,
                                          decoders=("D0C",))["D0C"]
                rows.append({"event_index": i, "event_bank_seed": int(labels[i]),
                             "any_output_failures": int(np.asarray(bins)[1:].sum()),
                             "failure_bitmask_counts": [int(v) for v in bins], "shots": shots,
                             "trajectory_seed": int(seed)})
                state["rows_by_arm_basis"] = rows_by
                atomic_json(checkpoint_path, state)
                if (i + 1) % 8 == 0 or i + 1 == n:
                    print(f"d={d} {key}: {i + 1}/{n}", flush=True)
            del model
            gc.collect()
    all_records = []
    for i in range(n):
        rec: dict[str, Any] = {"event_index": i, "bank_seed": int(labels[i]), "arms": {}}
        for arm in ARMS:
            rec["arms"][arm] = {}
            for basis in ("Z", "X"):
                row = rows_by[f"{arm}_{basis}"][i]
                if row["event_index"] != i:
                    raise RuntimeError("arm/basis event ordering mismatch")
                rec["arms"][arm][basis] = row
        all_records.append(rec)
    output = {
        "study_id": freeze["study_id"], "distance": d,
        "status": "completed_fixed_initial_sample", "freeze_sha256": sha256(FREEZE_PATH),
        "selection_sha256": identities["selection_sha256"], "validation_sha256": identities["validation_sha256"],
        "event_bank_sha256": selection["per_distance"][str(d)]["selected_impact_bank_sha256"],
        "events": n, "shots_per_event_basis_arm": shots,
        "total_logical_trajectories": n * shots * len(ARMS) * 2,
        "decoder": freeze["logical_sampling"]["decoder"], "event_records": all_records,
        "source_hashes": freeze["source_hashes"],
    }
    atomic_json(out_path, output)
    print(f"wrote {out_path}", flush=True)
    return output


def aggregate(record: dict, arm: str, basis: str | None = None) -> tuple[int, int]:
    bases = (basis,) if basis else ("Z", "X")
    failures = sum(int(record["arms"][arm][b]["any_output_failures"]) for b in bases)
    shots = sum(int(record["arms"][arm][b]["shots"]) for b in bases)
    return failures, shots


def interval(values: np.ndarray, quantiles: tuple[float, float]) -> list[float] | None:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return None
    return [float(v) for v in np.quantile(finite, quantiles)]


def contrast(records: list[dict], numerator: str, denominator: str, draws: np.ndarray,
             basis: str | None, quantiles: tuple[float, float]) -> dict:
    num = np.asarray([aggregate(r, numerator, basis)[0] for r in records], dtype=np.int64)
    den = np.asarray([aggregate(r, denominator, basis)[0] for r in records], dtype=np.int64)
    num_shots = np.asarray([aggregate(r, numerator, basis)[1] for r in records], dtype=np.int64)
    den_shots = np.asarray([aggregate(r, denominator, basis)[1] for r in records], dtype=np.int64)
    total_num, total_den = int(num.sum()), int(den.sum())
    # All arms have the same exposure by construction, but form the risk ratio
    # from rates so a future valid amendment cannot silently change that.
    point = ((total_num / int(num_shots.sum())) / (total_den / int(den_shots.sum()))) if total_den else None
    num_boot = num[draws].sum(axis=1) / num_shots[draws].sum(axis=1)
    den_boot = den[draws].sum(axis=1) / den_shots[draws].sum(axis=1)
    valid = den_boot > 0
    ratios = np.divide(num_boot, den_boot, out=np.full(len(den_boot), np.nan), where=valid)
    ci = interval(ratios, quantiles)
    return {
        "numerator_arm": numerator, "denominator_arm": denominator,
        "basis": basis or "Z_and_X_equal_exposure_pool",
        "numerator_failures": total_num, "denominator_failures": total_den,
        "numerator_shots": int(num_shots.sum()), "denominator_shots": int(den_shots.sum()),
        "numerator_failure_rate": float(total_num / num_shots.sum()),
        "denominator_failure_rate": float(total_den / den_shots.sum()),
        "risk_ratio": point, "risk_ratio_percentile_interval": ci,
        "bootstrap_draws_requested": int(len(draws)),
        "bootstrap_draws_valid": int(np.sum(valid)),
        "bootstrap_draws_zero_denominator_dropped": int(np.sum(~valid)),
        "bootstrap_draws_with_zero_numerator": int(np.sum(num_boot == 0)),
    }


def analyze(freeze: dict) -> dict:
    bootstrap_n = int(freeze["analysis"]["whole_impact_bootstrap_replicates"])
    comparisons = []
    draws_by_distance: dict[int, np.ndarray] = {}
    for d0 in freeze["operation"]["distances"]:
        d = int(d0)
        path = RESULTS / f"m1_equal_duration_d{d}.json"
        if not path.is_file():
            raise RuntimeError(f"missing completed M1 result {path.name}")
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("freeze_sha256") != sha256(FREEZE_PATH) or result.get("status") != "completed_fixed_initial_sample":
            raise RuntimeError(f"M1 outcome identity/status mismatch in {path.name}")
        records = result["event_records"]
        if len(records) != int(freeze["selection"]["selected_impacts_per_distance"]):
            raise RuntimeError(f"event count mismatch in {path.name}")
        rng = np.random.default_rng(int(freeze["analysis"]["bootstrap_seed"]) + d)
        draws = rng.integers(0, len(records), size=(bootstrap_n, len(records)))
        draws_by_distance[d] = draws
        rates = {}
        for arm in ARMS:
            failures = sum(aggregate(rec, arm)[0] for rec in records)
            shots = sum(aggregate(rec, arm)[1] for rec in records)
            rates[arm] = {"failures": int(failures), "shots": int(shots), "failure_rate": failures / shots}
        primary = contrast(records, *BASE_CONTRAST, draws, None, (0.005, 0.995))
        primary["familywise_interval_level"] = 0.99
        primary["familywise_method"] = "Bonferroni across five distance-specific primary ratios; 99% percentile interval per distance (two-sided alpha 0.01)."
        lohi = primary["risk_ratio_percentile_interval"]
        if lohi is None:
            label = "UNRESOLVED_ZERO_DENOMINATOR"
        elif lohi[1] < 1:
            label = "MERGE_SPECIFIC_BENEFIT_SUPPORTED"
        elif lohi[0] > 1:
            label = "SEPARATE_WAIT_BETTER_SUPPORTED"
        else:
            label = "UNRESOLVED"
        secondary = {}
        for numerator, denominator in (("B_hold_ZZ", "A_standard"), ("C_separate_wait", "A_standard"),
                                       ("D_post_memory", "A_standard"), ("B_hold_ZZ", "D_post_memory")):
            key = f"{numerator}_over_{denominator}"
            secondary[key] = contrast(records, numerator, denominator, draws, None, (0.025, 0.975))
        by_basis = {b: contrast(records, *BASE_CONTRAST, draws, b, (0.025, 0.975)) for b in ("Z", "X")}
        b_arr = np.asarray([aggregate(rec, "B_hold_ZZ")[0] for rec in records], dtype=np.int64)
        c_arr = np.asarray([aggregate(rec, "C_separate_wait")[0] for rec in records], dtype=np.int64)
        help_n, harm_n, tie_n = int(np.sum(b_arr < c_arr)), int(np.sum(b_arr > c_arr)), int(np.sum(b_arr == c_arr))
        comparisons.append({
            "distance": d, "events": len(records), "arm_failure_rates": rates,
            "primary_R_mechanism_B_over_C": primary, "primary_decision": label,
            "secondary_ratios_descriptive_95pct": secondary,
            "primary_ratio_by_basis_descriptive_95pct": by_basis,
            "impact_observed_direction_B_vs_C": {
                "B_helped_vs_C": help_n, "B_harmed_vs_C": harm_n, "tied": tie_n,
                "fraction_B_helped_vs_C": help_n / len(records),
                "fraction_B_harmed_vs_C": harm_n / len(records),
            },
            "event_records": records,
        })

    # Descriptive held-out-distance trend: bootstrap whole impacts within each
    # independently sampled distance bank, preserving each event's paired arms.
    distances = np.asarray([int(v) for v in freeze["operation"]["distances"]], dtype=float)
    centered = distances - distances.mean()
    denominator = float(np.dot(centered, centered))
    point_ratios = [c["primary_R_mechanism_B_over_C"]["risk_ratio"] for c in comparisons]
    if len(point_ratios) != len(distances) or any(v is None or v <= 0 for v in point_ratios):
        point_slope = None
    else:
        point_logs = np.log(np.asarray(point_ratios, dtype=float))
        point_slope = float(np.dot(centered, point_logs - point_logs.mean()) / denominator)
    rng = np.random.default_rng(int(freeze["analysis"]["bootstrap_seed"]) + 1000)
    slope_draws = np.empty(bootstrap_n, dtype=float)
    valid_slopes = 0
    records_by_distance = {c["distance"]: c["event_records"] for c in comparisons}
    for b in range(bootstrap_n):
        log_ratios = []
        valid = True
        for d0 in freeze["operation"]["distances"]:
            d = int(d0)
            recs = records_by_distance[d]
            idx = rng.integers(0, len(recs), size=len(recs))
            bfail = cfail = 0
            for i in idx:
                bf, _ = aggregate(recs[int(i)], "B_hold_ZZ")
                cf, _ = aggregate(recs[int(i)], "C_separate_wait")
                bfail += bf
                cfail += cf
            if bfail <= 0 or cfail <= 0:
                valid = False
                break
            log_ratios.append(math.log(bfail / cfail))
        if valid:
            y = np.asarray(log_ratios, dtype=float)
            slope_draws[valid_slopes] = float(np.dot(centered, y - y.mean()) / denominator)
            valid_slopes += 1
    valid_slope_values = slope_draws[:valid_slopes]
    trend = {
        "distances": [int(v) for v in distances],
        "log_R_mechanism_slope_per_distance": point_slope,
        "whole_impact_bootstrap_replicates_requested": bootstrap_n,
        "whole_impact_bootstrap_replicates_valid": valid_slopes,
        "whole_impact_bootstrap_replicates_dropped_zero_arm": bootstrap_n - valid_slopes,
        "slope_95pct_percentile_interval": interval(valid_slope_values, (0.025, 0.975)),
        "fraction_valid_slopes_below_zero": float(np.mean(valid_slope_values < 0)) if valid_slopes else None,
        "interpretation": "Descriptive secondary trend only; the primary familywise decisions are the five distance-specific B/C ratios.",
    }
    return {
        "study_id": freeze["study_id"], "status": "completed_fixed_sample_analysis",
        "freeze_sha256": sha256(FREEZE_PATH), "selection_sha256": sha256(SELECTION_PATH),
        "validation_sha256": sha256(VALIDATION_PATH), "analysis": freeze["analysis"],
        "comparisons": comparisons, "distance_trend": trend,
        "limitations": [
            "The primary endpoint is the aggregate Z/X any-output logical failure risk ratio B_hold_ZZ / C_separate_wait at each distance.",
            "The five 99% intervals use Bonferroni familywise control at 5% across the primary distance-specific ratios.",
            "Impact-level B-help/harm counts are finite-shot observations, not latent impact-specific causal effects.",
            "No equivalence claim is planned; an interval containing unity is reported as unresolved.",
            "The fixed initial sample may be too sparse at the largest distances. Sparse outcomes are reported as inconclusive; no unplanned top-up is allowed under this freeze.",
            "Bootstrap resampling is at the impact level and does not separately add within-impact binomial uncertainty.",
        ],
        "source_hashes": freeze["source_hashes"],
    }


def write_report(output: dict) -> None:
    lines = [
        "# M1 — Equal-duration mechanism isolation",
        "",
        "## Frozen comparison",
        "",
        "Four schedules implement the same logical CNOT: A standard ZZ→XX; B extends ZZ by 50 rounds; C inserts 50 separate-patch memory rounds between ZZ and XX; D adds 50 post-gate memory rounds. B, C, and D each receive 50 extra rounds. The primary mechanism ratio is `P(B failure) / P(C failure)`.",
        "",
        "The circuits passed noiseless CNOT-flow and detector/logical parity checks before outcomes were sampled. Impacts are matched across distances using pooled quantiles of log10 peak delivered dose and reused across all four arms and both bases.",
        "",
        "## Results",
        "",
        "| d | Base A failures / shots | B failures | C failures | D failures | Primary B/C risk ratio [99% familywise CI] | Decision |",
        "|---:|---:|---:|---:|---:|---:|---|",
    ]
    for c in output["comparisons"]:
        a, b, cc, d = (c["arm_failure_rates"][name] for name in ARMS)
        p1 = c["primary_R_mechanism_B_over_C"]
        ci = p1["risk_ratio_percentile_interval"]
        ci_text = "unresolved" if ci is None else f"[{ci[0]:.4g}, {ci[1]:.4g}]"
        lines.append(f"| {c['distance']} | {a['failures']} / {a['shots']:,} | {b['failures']} | {cc['failures']} | {d['failures']} | {p1['risk_ratio'] if p1['risk_ratio'] is not None else 'undefined'} {ci_text} | {c['primary_decision']} |")
    tr = output["distance_trend"]
    tci = tr["slope_95pct_percentile_interval"]
    lines += ["", "## Distance and basis checks", ""]
    lines.append(f"Descriptive log(B/C) slope: `{tr['log_R_mechanism_slope_per_distance']}` per distance unit; 95% interval `{tci}`; valid whole-impact bootstrap draws {tr['whole_impact_bootstrap_replicates_valid']:,}/{tr['whole_impact_bootstrap_replicates_requested']:,}.")
    for c in output["comparisons"]:
        dirs = c["impact_observed_direction_B_vs_C"]
        lines.append(f"- d={c['distance']}: B observed fewer failures than C on {dirs['B_helped_vs_C']}/{c['events']} impacts; B had more on {dirs['B_harmed_vs_C']}/{c['events']}; ties {dirs['tied']}. Z and X basis ratios are in the result JSON.")
    lines += [
        "",
        "## Scope and reproducibility",
        "",
        "The M1 freeze fixes the waveform, background, decoder, impact banks, dose-matching algorithm, sample count, seeds, contrasts, and analysis. The initial sample is fixed at 10,000 trajectories per impact, basis, and arm. If data are too sparse at a distance, that result remains inconclusive under this freeze; a later precision top-up must use a separately frozen amendment or confirmation study.",
        "",
        "Original frozen outcomes are stored in `results/m1_equal_duration_d{9,11,13,15,17}.json`; source, freeze, selection, and validation hashes accompany each output. This report is created only after all five distance outcomes are complete.",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=("validate", "select", "outcomes", "analyze"))
    parser.add_argument("--distance", type=int, choices=(9, 11, 13, 15, 17))
    args = parser.parse_args()
    freeze, _ = verify_contract()
    if args.mode == "validate":
        out = validate()
        print(json.dumps({"status": out["status"], "records": len(out["records"]), "validation_sha256": sha256(VALIDATION_PATH)}, indent=2))
        return
    if args.mode == "select":
        if not VALIDATION_PATH.is_file():
            raise RuntimeError("Run --mode validate before impact selection")
        validation = json.loads(VALIDATION_PATH.read_text(encoding="utf-8"))
        if validation.get("status") != "passed_before_outcome_sampling":
            raise RuntimeError("M1 validation did not pass")
        out = generate_selection(freeze)
        print(json.dumps({"status": out["status"], "selection_sha256": sha256(SELECTION_PATH),
                          "distances": list(out["per_distance"])}, indent=2))
        return
    if args.mode == "outcomes":
        freeze, selection, _, _, identities = verify_pre_sampling()
        distances = [args.distance] if args.distance is not None else [int(d) for d in freeze["operation"]["distances"]]
        for d in distances:
            outcome_distance(d, freeze, selection, identities)
        return
    if args.distance is not None:
        raise SystemExit("--distance is only valid with --mode outcomes")
    verify_pre_sampling()
    output = analyze(freeze)
    atomic_json(ANALYSIS_PATH, output)
    write_report(output)
    print(f"wrote {ANALYSIS_PATH}")
    print(f"wrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
