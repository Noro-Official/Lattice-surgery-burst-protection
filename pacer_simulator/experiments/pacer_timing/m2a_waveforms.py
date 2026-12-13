#!/usr/bin/env python3
"""Frozen M2A waveform comparison. Preflight constructs event channels only; outcomes are a separate mode."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
P1_CANDIDATES = (HERE / "dependencies" / "pacer_p1", REPO_ROOT / "experiments" / "pacer_p1")
P1_HOME = next((p for p in P1_CANDIDATES if (p / "p1core.py").is_file()), P1_CANDIDATES[0])
WG_CANDIDATES = (REPO_ROOT, REPO_ROOT / "waveguide")
WG_HOME = next((p for p in WG_CANDIDATES if (p / "src" / "analysis" / "pacer_lattice_surgery.py").is_file()), REPO_ROOT)
WORKLOAD_CANDIDATES = (REPO_ROOT, REPO_ROOT / "simulation", WG_HOME)
WORKLOAD_HOME = next((p for p in WORKLOAD_CANDIDATES if (p / "scripts" / "pacer_cnot_workload.py").is_file()), REPO_ROOT)
P1_CALIBRATION = WG_HOME / "data" / "reports" / "pacer_bridge_v1_calibration_20260918" / "PACER_BRIDGE_V1_CALIBRATION.json"
if not (P1_HOME / "p1core.py").is_file() or not (P1_HOME / "config.json").is_file() or not WG_HOME.is_dir() or not (WORKLOAD_HOME / "scripts" / "pacer_cnot_workload.py").is_file():
    raise RuntimeError(f"Missing pinned inputs: PACER_P1_HOME={P1_HOME}, PACER_WAVEGUIDE_HOME={WG_HOME}, PACER_WORKLOAD_HOME={WORKLOAD_HOME}")
sys.path.insert(0, str(P1_HOME))
sys.path.insert(0, str(WG_HOME))
sys.path.insert(0, str(WORKLOAD_HOME))
sys.path.insert(0, str(HERE))

# Load the public checkout's pinned Waveguide modules before the legacy R2
# wrappers insert their original developer-machine paths at sys.path[0].
from src.analysis import (  # noqa: E402,F401
    pacer_bridge_v1_qec, pacer_cnot_surgery, pacer_continuous,
    pacer_fast_calibrated, pacer_fast_runtime, pacer_lattice_surgery,
    pacer_surgery_continuous, pacer_xzzx_background,
)
from scripts import pacer_cnot_workload  # noqa: E402,F401

import m1_equal_duration as m1  # noqa: E402

FREEZE_PATH = HERE / "M2A_WAVEFORMS_FREEZE.json"
W4_FREEZE_PATH = HERE / "M2A_W4_NATIVE_TRACE_METHODOLOGY_FREEZE.json"
PUBLIC_PREREG_LOCK_PATH = HERE / "M2A_PUBLIC_PREREG_LOCK.json"
ANALYSIS_PATH = HERE / "m2a_waveforms_analysis.py"
RESULTS = HERE / "results"
CACHE = HERE / "cache" / "m2a_waveforms"
EVENT_BANKS_PATH = RESULTS / "m2a_waveforms_event_banks.npz"
WAVEFORMS = (
    "W1_native",
    "W2_native",
    "W3_peak_matched_to_W1",
    "W3_integrated_channel_mass_matched_to_W1",
)
SCHEDULES = ("A_standard", "B_hold_ZZ", "C_separate_wait")
BASE_MASS = sum(math.exp(-k / 30.0) for k in range(100000))
F3 = lambda k: (1.0 - math.exp(-k / 5.0)) * math.exp(-k / 30.0)
F3_PEAK = max(F3(k) for k in range(100000))
F3_SUM = sum(F3(k) for k in range(100000))
ALPHA_PEAK = 1.0 / F3_PEAK
ALPHA_INTEGRAL = BASE_MASS / F3_SUM


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def canonical_x0_sha256(x0: np.ndarray, site_ids: np.ndarray) -> str:
    ids = np.asarray(site_ids, dtype=np.int64)
    x = np.asarray(x0, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != len(ids) or len(np.unique(ids)) != len(ids):
        raise RuntimeError("P1 x0/site identity shape mismatch")
    order = np.argsort(ids, kind="stable")
    return hashlib.sha256(np.ascontiguousarray(x[:, order]).tobytes()).hexdigest()


def canonical_site_set_sha256(site_ids: np.ndarray) -> str:
    ids = np.sort(np.asarray(site_ids, dtype=np.int64), kind="stable")
    return hashlib.sha256(np.ascontiguousarray(ids).tobytes()).hexdigest()


def event_bank_metadata(bank: dict, distance: int, seed: int) -> dict:
    """Fingerprint the complete frozen event bank used by preflight and every outcome shard."""
    d = int(distance)
    xs = np.asarray(bank["x0"], dtype=np.float64)
    xy = np.asarray(bank["xy"], dtype=np.float64)
    energy = np.asarray(bank["energy_keV"], dtype=np.float64)
    onset = np.asarray(bank["onset"], dtype=np.int64)
    site_ids = np.asarray(bank.get("site_ids", m1.p.cw.geometry(d)["layout"].site_ids), dtype=np.int64)
    return {
        "events": len(xs), "seed": int(seed), "x0_shape": list(xs.shape),
        "x0_canonical_site_id_order_sha256": canonical_x0_sha256(xs, site_ids),
        "site_id_order_sha256": hashlib.sha256(np.ascontiguousarray(site_ids).tobytes()).hexdigest(),
        "site_id_set_sha256": canonical_site_set_sha256(site_ids),
        "peak_dose_min": float(xs.max(axis=1).min()), "peak_dose_max": float(xs.max(axis=1).max()),
        "event_xy_sha256": hashlib.sha256(np.ascontiguousarray(xy).tobytes()).hexdigest(),
        "energy_keV_sha256": hashlib.sha256(np.ascontiguousarray(energy).tobytes()).hexdigest(),
        "onset_sha256": hashlib.sha256(np.ascontiguousarray(onset).tobytes()).hexdigest(),
        "footprint_scale": float(bank.get("footprint_scale", 1.0)),
    }


def save_event_bank_artifact(arrays: dict[str, np.ndarray]) -> str:
    """Write preflight's exact source arrays for outcome workers and bind them by byte hash."""
    EVENT_BANKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = EVENT_BANKS_PATH.with_name(EVENT_BANKS_PATH.name + ".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(EVENT_BANKS_PATH)
    return sha256(EVENT_BANKS_PATH)


def load_event_bank_artifact(pre: dict, distance: int) -> dict:
    """Load, rather than regenerate, the preflight's event arrays on every worker instance."""
    if not EVENT_BANKS_PATH.is_file():
        raise RuntimeError("the hash-bound preflight event-bank artifact is missing")
    expected_sha = pre.get("event_bank_artifact", {}).get("sha256")
    actual_sha = sha256(EVENT_BANKS_PATH)
    if not expected_sha or actual_sha != expected_sha:
        raise RuntimeError(f"preflight event-bank artifact hash mismatch: expected={expected_sha}, actual={actual_sha}")
    d = int(distance)
    with np.load(EVENT_BANKS_PATH, allow_pickle=False) as stored:
        return {name: np.array(stored[f"d{d}_{name}"], copy=True)
                for name in ("x0", "xy", "energy_keV", "onset", "site_ids")}


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def dependencies() -> dict:
    f = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    m1_sources = {name: sha256(path) for name, path in m1.source_paths().items()}
    p1_config = sha256(P1_HOME / "config.json")
    return {
        "m1_freeze_sha256": sha256(HERE / "M1_EQUAL_DURATION_FREEZE.json"),
        "m1_source_hashes": m1_sources,
        "p1_config_sha256": p1_config,
        "p1_calibration_receipt_sha256": sha256(P1_CALIBRATION),
        "pacer_cnot_workload_sha256": sha256(Path(pacer_cnot_workload.__file__).resolve()),
        "w4_methodology_freeze_sha256": sha256(W4_FREEZE_PATH),
        "analysis_driver_sha256": sha256(ANALYSIS_PATH),
        "runner_sha256": sha256(Path(__file__).resolve()),
        "w4_methodology_freeze_sha256": sha256(W4_FREEZE_PATH),
    }


def verify_contract() -> dict:
    freeze = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    dep = dependencies()
    for key in ("m1_freeze_sha256", "m1_source_hashes", "p1_config_sha256", "p1_calibration_receipt_sha256",
                "pacer_cnot_workload_sha256", "w4_methodology_freeze_sha256", "analysis_driver_sha256", "runner_sha256"):
        if freeze["dependencies"].get(key) != dep[key]:
            raise RuntimeError(f"M2A dependency mismatch for {key}: freeze={freeze['dependencies'].get(key)!r}, actual={dep[key]!r}")
    w4 = json.loads(W4_FREEZE_PATH.read_text(encoding="utf-8"))
    if w4.get("status") != "methodology_frozen_pre_implementation_and_outcomes":
        raise RuntimeError("M2A W4 methodology is not frozen")
    if w4.get("scope", {}).get("outcomes_allowed") is not False:
        raise RuntimeError("W4 methodology file unexpectedly authorizes W4 outcomes")
    return freeze


def set_local_caches() -> None:
    """Keep all preflight and M2A model caches outside M1 and the shared P1 package."""
    CACHE.mkdir(parents=True, exist_ok=True)
    m1.BUILD_CACHE = CACHE / "models"
    m1.CACHE = CACHE
    m1.RESULTS = RESULTS
    m1.p.CACHE = CACHE
    m1.p.P_BG = 1e-3
    m1.p._C.clear()
    m1.upstream.MODEL_CACHE = m1.BUILD_CACHE
    m1.grid.PREDICTION_PATH = RESULTS / "m2a_waveforms_prediction.json"
    m1.grid.OUTCOME_PATH = RESULTS / "m2a_waveforms_outcomes.json"
    m1.grid.CHECKPOINT_PATH = CACHE / "checkpoint.json"


def schedules(d: int) -> dict[str, dict[str, int]]:
    return {name: m1.arm_schedule(d, name) for name in SCHEDULES}


def onset_round(d: int, schedule: dict[str, int]) -> int:
    return int(schedule["pre"]) - 2


def phase_mass(ch: tuple, row: int) -> float:
    gd, qd, ga, qa, pr, e0, e1 = ch
    report = 0.5 * (np.asarray(e0[row]) + np.asarray(e1[row]))
    return float(np.asarray(gd[row] + qd[row]).sum() + np.asarray(ga[row] + qa[row]).sum()
                 + np.asarray(pr[row]).sum() + (float(report.mean()) if report.size else 0.0))


def waveform_channels(P: dict, x0: np.ndarray, onset: int, waveform: str, *, base_channels: tuple | None = None,
                      include_q_phi: bool = True) -> tuple:
    """Apply a frozen envelope to the pinned P1 channel row, then add the common independent phase tail."""
    weak = np.zeros(len(P["layout"].site_ids), dtype=bool)
    weak[len(P["layout"].data_ids):] = True
    from_zero = base_channels if base_channels is not None else m1.p.channels(P, np.asarray(x0, float), weak, 0)
    R = int(P["R"])
    rows = np.arange(R + 1)
    elapsed = rows - int(onset)
    active = elapsed >= 0
    k = np.maximum(elapsed, 0)
    if waveform == "W1_native":
        source_row, alpha = 10, 1.0
        envelope = np.exp(-k / 30.0)
    elif waveform == "W2_native":
        source_row, alpha = 0, 1.0
        envelope = np.exp(-k / 30.0)
    elif waveform == "W3_peak_matched_to_W1":
        source_row, alpha = 10, ALPHA_PEAK
        envelope = np.asarray([F3(int(v)) for v in k], dtype=float)
    elif waveform == "W3_integrated_channel_mass_matched_to_W1":
        source_row, alpha = 10, ALPHA_INTEGRAL
        envelope = np.asarray([F3(int(v)) for v in k], dtype=float)
    else:
        raise ValueError(f"Unknown waveform {waveform}")
    out = [np.zeros_like(a, dtype=float) for a in from_zero]
    for j, arr in enumerate(from_zero):
        shape = (int(active.sum()),) + (1,) * (arr.ndim - 1)
        out[j][active] = np.asarray(arr[source_row]) * (alpha * envelope[active].reshape(shape))

    # q_phi is identical in W1-W3 and is excluded from waveform matching.
    if not include_q_phi:
        return tuple(out)
    q_phi = 0.02
    x = np.asarray(x0, dtype=float)
    qsite = q_phi * np.sqrt(x / max(float(x.max()), 1e-300))[None, :] * np.exp(-k[:, None] / 1000.0)
    qsite[~active] = 0.0
    positions = {int(q): i for i, q in enumerate(P["layout"].site_ids)}
    data_ix = np.asarray([positions[int(q)] for q in P["layout"].data_ids], dtype=int)
    anc_ix = np.asarray([positions[int(q)] for q in P["layout"].ancilla_ids], dtype=int)
    out[1][active] = out[1][active] + qsite[active][:, data_ix] - 2.0 * out[1][active] * qsite[active][:, data_ix]
    out[3][active] = out[3][active] + qsite[active][:, anc_ix] - 2.0 * out[3][active] * qsite[active][:, anc_ix]
    return tuple(out)


def minimal_model(distance: int, schedule_name: str, basis: str) -> dict:
    sch = schedules(distance)[schedule_name]
    names = m1.phase_names(distance, schedule_name)
    cc = m1.cn.cnot_circuit(distance, basis, names)
    return {"d": int(distance), "R": len(names), "layout": cc.layout, "basis": basis,
            "schedule": schedule_name, "phases": names, "sch": sch, "circuit": cc.circuit}


def validate_circuits(freeze: dict) -> list[dict]:
    rows = []
    for d0 in freeze["operation"]["distances"]:
        d = int(d0)
        for schedule_name in SCHEDULES:
            names = m1.phase_names(d, schedule_name)
            expected = 4 * d + 1 + (50 if schedule_name != "A_standard" else 0)
            if len(names) != expected:
                raise RuntimeError(f"round count mismatch for d={d}, {schedule_name}: {len(names)} != {expected}")
            flow_cc = m1.cn.cnot_circuit(d, "flow", names)
            flow_checks = {label: bool(flow_cc.circuit.has_flow(flow))
                           for label, flow in m1.cn.flows(flow_cc).items()}
            if not all(flow_checks.values()):
                raise RuntimeError(f"CNOT logical flow failed for d={d}, {schedule_name}: {flow_checks}")
            for basis in ("Z", "X"):
                cc = m1.cn.cnot_circuit(d, basis, names, inputs=(0, 0))
                det, obs = cc.circuit.compile_detector_sampler().sample(
                    shots=64, separate_observables=True
                )
                if np.any(det) or np.any(obs):
                    raise RuntimeError(f"noiseless detector/logical parity failed for d={d}, {schedule_name}, {basis}")
                rows.append({"distance": d, "schedule": schedule_name, "basis": basis,
                             "rounds": len(names), "flow_checks": flow_checks,
                             "noiseless_shots": 64, "detectors_zero": True, "observables_zero": True})
    return rows


def preflight(freeze: dict) -> dict:
    set_local_caches()
    circuit_rows = validate_circuits(freeze)
    channel_rows = []
    bank_meta = {}
    bank_arrays = {}
    for d0 in freeze["operation"]["distances"]:
        d = int(d0)
        seed = int(freeze["events"]["seeds_by_distance"][str(d)])
        bank = m1.p.sample_events(d, int(freeze["events"]["fresh_impacts_per_distance"]), seed, (0, 0))
        xs = np.asarray(bank["x0"], dtype=float)
        if xs.shape[0] != 128 or not np.isfinite(xs).all() or (xs < 0).any():
            raise RuntimeError(f"invalid P1 event bank at d={d}: shape={xs.shape}")
        bank_meta[str(d)] = event_bank_metadata(bank, d, seed)
        bank_arrays[f"d{d}_x0"] = np.asarray(bank["x0"]).copy()
        bank_arrays[f"d{d}_xy"] = np.asarray(bank["xy"]).copy()
        bank_arrays[f"d{d}_energy_keV"] = np.asarray(bank["energy_keV"]).copy()
        bank_arrays[f"d{d}_onset"] = np.asarray(bank["onset"]).copy()
        bank_arrays[f"d{d}_site_ids"] = np.asarray(m1.p.cw.geometry(d)["layout"].site_ids, dtype=np.int64).copy()
        for schedule_name, sch in schedules(d).items():
            onset = onset_round(d, sch)
            P = minimal_model(d, schedule_name, "Z")
            p1_site_ids = np.asarray(m1.p.cw.geometry(d)["layout"].site_ids, dtype=np.int64)
            cnot_site_ids = np.asarray(P["layout"].site_ids, dtype=np.int64)
            if not np.array_equal(p1_site_ids, cnot_site_ids):
                raise RuntimeError(f"P1/CNOT site order mismatch at d={d}, {schedule_name}")
            weak = np.zeros(len(P["layout"].site_ids), dtype=bool)
            weak[len(P["layout"].data_ids):] = True
            summaries = {w: {"finite_window_channel_mass_min": float("inf"),
                             "finite_window_channel_mass_max": 0.0,
                             "peak_channel_mass_min": float("inf"),
                             "peak_channel_mass_max": 0.0} for w in WAVEFORMS}
            matching = {"W3_peak_to_W1_max_relative_error": 0.0,
                        "W3_finite_integral_to_W1_ratio_min": float("inf"),
                        "W3_finite_integral_to_W1_ratio_max": 0.0}
            finite_rows = int(P["R"] + 1 - onset)
            finite_w1_envelope = float(np.exp(-np.arange(finite_rows, dtype=float) / 30.0).sum())
            finite_w3_envelope = float(np.asarray([F3(k) for k in range(finite_rows)], dtype=float).sum())
            finite_envelope_ratio = ALPHA_INTEGRAL * finite_w3_envelope / finite_w1_envelope
            for i in range(len(xs)):
                base = m1.p.channels(P, xs[i], weak, 0)
                masses = {}
                for waveform in WAVEFORMS:
                    ch = waveform_channels(P, xs[i], onset, waveform, base_channels=base)
                    if any(not np.isfinite(a).all() or (a < -1e-12).any() or (a > 1.0 + 1e-12).any() for a in ch):
                        raise RuntimeError(f"nonfinite/out-of-range channel at d={d}, i={i}, {schedule_name}, {waveform}")
                    if any(np.any(np.abs(a[:onset]) > 0) for a in ch[:5]):
                        raise RuntimeError(f"burst channels before onset are nonzero at d={d}, i={i}, {schedule_name}, {waveform}")
                    # The phase channel is the only burst term at W3's zero-envelope onset row.
                    if waveform.startswith("W3_") and (np.any(ch[0][onset]) or np.any(ch[2][onset]) or np.any(ch[4][onset])
                                                         or np.any(ch[5][onset]) or np.any(ch[6][onset])):
                        raise RuntimeError("W3 onset should contain only the independent q_phi Z channel")
                    raw = waveform_channels(P, xs[i], onset, waveform, base_channels=base, include_q_phi=False)
                    finite_mass = float(sum(phase_mass(raw, r) for r in range(onset, len(raw[0]))))
                    peak_mass = float(max(phase_mass(raw, r) for r in range(onset, len(raw[0]))))
                    masses[waveform] = (finite_mass, peak_mass)
                    summaries[waveform]["finite_window_channel_mass_min"] = min(summaries[waveform]["finite_window_channel_mass_min"], finite_mass)
                    summaries[waveform]["finite_window_channel_mass_max"] = max(summaries[waveform]["finite_window_channel_mass_max"], finite_mass)
                    summaries[waveform]["peak_channel_mass_min"] = min(summaries[waveform]["peak_channel_mass_min"], peak_mass)
                    summaries[waveform]["peak_channel_mass_max"] = max(summaries[waveform]["peak_channel_mass_max"], peak_mass)
                w1_mass, w1_peak = masses["W1_native"]
                peak_rel = abs(masses["W3_peak_matched_to_W1"][1] / w1_peak - 1.0) if w1_peak else float("inf")
                int_ratio = masses["W3_integrated_channel_mass_matched_to_W1"][0] / w1_mass if w1_mass else float("inf")
                matching["W3_peak_to_W1_max_relative_error"] = max(matching["W3_peak_to_W1_max_relative_error"], peak_rel)
                matching["W3_finite_integral_to_W1_ratio_min"] = min(matching["W3_finite_integral_to_W1_ratio_min"], int_ratio)
                matching["W3_finite_integral_to_W1_ratio_max"] = max(matching["W3_finite_integral_to_W1_ratio_max"], int_ratio)
                if peak_rel > 1e-10 or not np.isfinite(int_ratio) or int_ratio <= 0:
                    raise RuntimeError(f"realized P1 channel matching/finite-window check failed at d={d}, event={i}, schedule={schedule_name}: {matching}")
            channel_rows.append({"distance": d, "schedule": schedule_name, "events_checked": len(xs),
                                 "finite_active_rounds": finite_rows, "alpha_integral_infinite_support": ALPHA_INTEGRAL,
                                 "finite_window_envelope_mass_ratio_W3_to_W1": finite_envelope_ratio,
                                 "channel_mass_excludes_q_phi": True, "summaries": summaries,
                                 "matching_max_relative_errors": matching,
                                 "all_event_channels_finite_in_unit_interval": True})
            if abs(ALPHA_PEAK * F3_PEAK - 1.0) > 1e-10 or abs(ALPHA_INTEGRAL * F3_SUM / BASE_MASS - 1.0) > 1e-10:
                raise RuntimeError("W3 infinite-support envelope normalizer failed")
    event_bank_sha = save_event_bank_artifact(bank_arrays)
    # Round-trip the compressed bytes before the artifact is offered to outcome workers.
    for d0 in freeze["operation"]["distances"]:
        d = int(d0)
        roundtrip = load_event_bank_artifact({"event_bank_artifact": {"sha256": event_bank_sha}}, d)
        reconstructed = event_bank_metadata(roundtrip, d, int(freeze["events"]["seeds_by_distance"][str(d)]))
        if reconstructed != bank_meta[str(d)]:
            mismatch = {k: {"preflight": bank_meta[str(d)][k], "roundtrip": reconstructed.get(k)}
                        for k in bank_meta[str(d)] if reconstructed.get(k) != bank_meta[str(d)][k]}
            raise RuntimeError(f"preflight event-bank artifact round-trip mismatch at d={d}: {mismatch}")
    result = {
        "study_id": freeze["study_id"], "freeze_sha256": sha256(FREEZE_PATH),
        "w4_methodology_freeze_sha256": sha256(W4_FREEZE_PATH),
        "status": "passed_source_channel_and_noiseless_circuit_preflight_no_logical_outcomes",
        "outcomes_sampled": False,
        "dependencies": dependencies(),
        "normalizers": {"alpha_peak": ALPHA_PEAK, "alpha_integral_infinite_envelope_reference": ALPHA_INTEGRAL,
                        "sum_W1_infinite_envelope_reference": BASE_MASS, "sum_W3_infinite_envelope_reference": F3_SUM},
        "event_bank_artifact": {"filename": EVENT_BANKS_PATH.name, "sha256": event_bank_sha,
                                "format": "compressed NPZ; exact preflight P1 x0, xy, energy_keV, and onset arrays"},
        "event_banks": bank_meta, "circuit_checks": circuit_rows, "channel_checks": channel_rows,
        "M1_paths_touched": [], "M2A_cache_root": str(CACHE),
    }
    atomic_json(RESULTS / "m2a_waveforms_preflight.json", result)
    return result


def preflight_for_outcomes() -> tuple[dict, Path]:
    path = RESULTS / "m2a_waveforms_preflight.json"
    if not path.is_file():
        raise RuntimeError("outcomes are locked until --mode preflight passes")
    pre = json.loads(path.read_text(encoding="utf-8"))
    if (pre.get("freeze_sha256") != sha256(FREEZE_PATH)
            or pre.get("w4_methodology_freeze_sha256") != sha256(W4_FREEZE_PATH)
            or pre.get("dependencies") != dependencies()):
        raise RuntimeError("preflight is bound to different M2A/W4 freezes or source dependencies")
    if pre.get("status") != "passed_source_channel_and_noiseless_circuit_preflight_no_logical_outcomes":
        raise RuntimeError("M2A preflight has not passed")
    if not EVENT_BANKS_PATH.is_file() or pre.get("event_bank_artifact", {}).get("sha256") != sha256(EVENT_BANKS_PATH):
        raise RuntimeError("M2A preflight event-bank artifact is missing or does not match its recorded hash")
    return pre, path


def verify_public_preregistration(freeze: dict) -> dict:
    if not PUBLIC_PREREG_LOCK_PATH.is_file():
        raise RuntimeError("outcomes are locked until the public prereg-hashes commit is recorded in M2A_PUBLIC_PREREG_LOCK.json")
    lock = json.loads(PUBLIC_PREREG_LOCK_PATH.read_text(encoding="utf-8"))
    repo_root = REPO_ROOT.parent
    workflow_path = repo_root / ".github" / "workflows" / "pacer-m2a-waveforms.yml"
    if not workflow_path.is_file():
        raise RuntimeError(f"public M2A workflow is missing: {workflow_path}")
    expected = {"freeze_sha256": sha256(FREEZE_PATH), "runner_sha256": sha256(Path(__file__).resolve()),
                "analysis_driver_sha256": sha256(ANALYSIS_PATH),
                "w4_methodology_freeze_sha256": sha256(W4_FREEZE_PATH),
                "workflow_sha256": sha256(workflow_path), "dependencies": dependencies()}
    if (lock.get("study_id") != freeze["study_id"]
            or lock.get("status") != "public_preregistration_verified_before_outcomes"
            or lock.get("prereg_hashes_branch") != "prereg-hashes"
            or not lock.get("prereg_hashes_commit")
            or lock.get("hashes") != expected):
        raise RuntimeError("public preregistration lock does not match this frozen M2A/W4 source state")
    commit = str(lock["prereg_hashes_commit"])
    try:
        prereg_text = subprocess.run(["git", "show", f"{commit}:prereg/PUBLIC_HASHES.md"], cwd=HERE,
                                     check=True, capture_output=True, text=True, encoding="utf-8").stdout
        ancestor = subprocess.run(["git", "merge-base", "--is-ancestor", commit, "refs/remotes/origin/prereg-hashes"],
                                  cwd=HERE, check=False, capture_output=True)
        prereg_time = int(subprocess.run(["git", "show", "-s", "--format=%ct", commit], cwd=HERE,
                                         check=True, capture_output=True, text=True).stdout.strip())
        campaign_time = int(subprocess.run(["git", "show", "-s", "--format=%ct", "HEAD"], cwd=HERE,
                                           check=True, capture_output=True, text=True).stdout.strip())
    except (subprocess.CalledProcessError, ValueError) as exc:
        raise RuntimeError(f"cannot verify the public preregistration commit {commit}") from exc
    if ancestor.returncode != 0 or prereg_time >= campaign_time:
        raise RuntimeError("the prereg-hashes commit is absent from the fetched public branch or is not earlier than the campaign source commit")
    required_entries = {
        "pacer_simulator/experiments/pacer_timing/M2A_WAVEFORMS_FREEZE.json": expected["freeze_sha256"],
        "pacer_simulator/experiments/pacer_timing/M2A_W4_NATIVE_TRACE_METHODOLOGY_FREEZE.json": expected["w4_methodology_freeze_sha256"],
        "pacer_simulator/experiments/pacer_timing/m2a_waveforms.py": expected["runner_sha256"],
        "pacer_simulator/experiments/pacer_timing/m2a_waveforms_analysis.py": expected["analysis_driver_sha256"],
        ".github/workflows/pacer-m2a-waveforms.yml": expected["workflow_sha256"],
    }
    recorded = {parts[1]: parts[0].lower() for line in prereg_text.splitlines()
                if len(parts := line.strip().split()) >= 2 and len(parts[0]) == 64}
    if any(recorded.get(path) != digest for path, digest in required_entries.items()):
        raise RuntimeError("the referenced public prereg-hashes commit does not contain every exact M2A/W4 file hash")
    return lock


def outcome_shard(distance: int, schedule_name: str, basis: str, start: int, stop: int, freeze: dict) -> dict:
    """Sample a deterministic event range for one schedule and basis; all waveforms share one built decoder."""
    set_local_caches()
    d, start, stop = int(distance), int(start), int(stop)
    if schedule_name not in SCHEDULES or basis not in ("Z", "X"):
        raise ValueError("invalid schedule or basis shard")
    verify_public_preregistration(freeze)
    pre, preflight_path = preflight_for_outcomes()
    lock = verify_public_preregistration(freeze)
    seed = int(freeze["events"]["seeds_by_distance"][str(d)])
    bank = load_event_bank_artifact(pre, d)
    xs = np.asarray(bank["x0"], dtype=float)
    bank_meta = pre["event_banks"][str(d)]
    p1_site_ids = np.asarray(m1.p.cw.geometry(d)["layout"].site_ids, dtype=np.int64)
    actual_bank = event_bank_metadata(bank, d, seed)
    if actual_bank != bank_meta:
        mismatch = {k: {"preflight": bank_meta.get(k), "loaded_artifact": actual_bank.get(k)}
                    for k in set(bank_meta) | set(actual_bank) if bank_meta.get(k) != actual_bank.get(k)}
        raise RuntimeError(f"loaded M2A event bank differs from the hash-bound preflight at d={d}: {mismatch}")
    frozen_site_ids = np.asarray(bank["site_ids"], dtype=np.int64)
    if not np.array_equal(np.sort(frozen_site_ids), np.sort(p1_site_ids)):
        raise RuntimeError(f"preflight P1 site-ID set differs from this worker at d={d}")
    if not np.array_equal(frozen_site_ids, p1_site_ids):
        frozen_positions = {int(site_id): i for i, site_id in enumerate(frozen_site_ids)}
        xs = xs[:, np.asarray([frozen_positions[int(site_id)] for site_id in p1_site_ids], dtype=int)]
        bank["x0"] = xs
    if not (0 <= start < stop <= len(xs)):
        raise ValueError(f"invalid event range [{start},{stop}) for d={d}, events={len(xs)}")
    event_bank_sha = canonical_x0_sha256(xs, p1_site_ids)
    identity = {"study_id": freeze["study_id"], "freeze_sha256": sha256(FREEZE_PATH),
                "preflight_sha256": sha256(preflight_path), "preflight_status": pre["status"],
                "dependencies": dependencies(), "distance": d, "schedule": schedule_name,
                "basis": basis, "event_start": start, "event_stop": stop,
                "event_bank_sha256": event_bank_sha, "event_bank": bank_meta,
                "public_preregistration": {"branch": lock["prereg_hashes_branch"],
                                            "commit": lock["prereg_hashes_commit"], "hashes": lock["hashes"]}}
    shard_dir = CACHE / "actions_shards"
    stem = f"d{d}_{schedule_name}_{basis}_{start}_{stop}"
    checkpoint = shard_dir / f"{stem}.json"
    state = {"identity": identity, "rows_by_waveform": {w: [] for w in WAVEFORMS}, "status": "partial"}
    if checkpoint.exists():
        prior = json.loads(checkpoint.read_text(encoding="utf-8"))
        if prior.get("identity") != identity:
            raise RuntimeError(f"shard checkpoint identity mismatch: {checkpoint}")
        state = prior
    rows_by = state["rows_by_waveform"]
    lengths = {len(rows_by.get(w, [])) for w in WAVEFORMS}
    if len(lengths) != 1 or set(rows_by) != set(WAVEFORMS):
        raise RuntimeError(f"waveform rows are not aligned in {checkpoint}")
    completed = lengths.pop()
    if completed > stop - start:
        raise RuntimeError(f"shard checkpoint contains extra event rows: {checkpoint}")

    model = m1.prepare_model(d, schedule_name, basis)
    P = model["P"]
    if not np.array_equal(p1_site_ids, np.asarray(P["layout"].site_ids, dtype=np.int64)):
        raise RuntimeError(f"P1/CNOT site order mismatch at d={d}, {schedule_name}, {basis}")
    onset = onset_round(d, schedules(d)[schedule_name])
    weak = np.zeros(len(P["layout"].site_ids), dtype=bool)
    weak[len(P["layout"]["data_ids"]):] = True
    shots = int(freeze["logical_sampling"]["shots_per_impact_basis_schedule_waveform"])
    for offset in range(completed, stop - start):
        i = start + offset
        base = m1.p.channels(P, xs[i], weak, 0)
        pending = {}
        for waveform in WAVEFORMS:
            ch = waveform_channels(P, xs[i], onset, waveform, base_channels=base)
            if any(not np.isfinite(a).all() or (a < -1e-12).any() or (a > 1.0 + 1e-12).any() for a in ch):
                raise RuntimeError(f"nonfinite/out-of-range channel at d={d}, event={i}, {schedule_name}, {waveform}")
            t_seed = m1.p.task_seed(int(freeze["logical_sampling"]["trajectory_seed_base"]),
                                    freeze["study_id"], d, i, basis, schedule_name, waveform)
            bins = m1.p.run_trajectories(P, model["C"], model["FT"], ch, shots,
                                         int(t_seed), decoders=("D0C",))["D0C"]
            fail = int(np.asarray(bins)[1:].sum())
            pending[waveform] = {"event_index": i, "seed": int(t_seed), "any_output_failures": fail,
                                 "shots": shots, "failure_mask_counts": [int(value) for value in bins]}
        for waveform in WAVEFORMS:
            rows_by[waveform].append(pending[waveform])
        state["status"] = "partial"
        atomic_json(checkpoint, state)
        print(f"d={d} {schedule_name} {basis}: events {i+1}/{stop}", flush=True)
    state["status"] = "complete_fixed_sample_shard"
    state["outcomes_sampled"] = True
    atomic_json(checkpoint, state)
    return state


def merge_shards(freeze: dict, merge_dir: Path | None = None) -> dict:
    """Validate complete disjoint Actions shards and create one frozen outcome file per distance."""
    pre, preflight_path = preflight_for_outcomes()
    lock = verify_public_preregistration(freeze)
    source_dir = merge_dir or (CACHE / "actions_shards")
    chunk = int(freeze["logical_sampling"]["event_shard_size"])
    n_events = int(freeze["events"]["fresh_impacts_per_distance"])
    expected_ranges = [(s, min(s + chunk, n_events)) for s in range(0, n_events, chunk)]
    merged = {}
    for d0 in freeze["operation"]["distances"]:
        d = int(d0)
        rows_by_condition = {f"{w}_{s}_{b}": [] for w in WAVEFORMS for s in SCHEDULES for b in ("Z", "X")}
        for schedule_name in SCHEDULES:
            for basis in ("Z", "X"):
                for start, stop in expected_ranges:
                    stem = f"d{d}_{schedule_name}_{basis}_{start}_{stop}.json"
                    path = source_dir / stem
                    if not path.is_file():
                        raise RuntimeError(f"missing M2A shard: {path}")
                    shard = json.loads(path.read_text(encoding="utf-8"))
                    ident = shard.get("identity", {})
                    if (shard.get("status") != "complete_fixed_sample_shard" or not shard.get("outcomes_sampled")
                            or ident.get("distance") != d or ident.get("schedule") != schedule_name
                            or ident.get("basis") != basis or ident.get("event_start") != start
                            or ident.get("event_stop") != stop or ident.get("freeze_sha256") != sha256(FREEZE_PATH)
                            or ident.get("preflight_sha256") != sha256(preflight_path)
                            or ident.get("dependencies") != dependencies()
                            or ident.get("study_id") != freeze["study_id"]
                            or ident.get("preflight_status") != pre["status"]
                            or ident.get("event_bank") != pre["event_banks"][str(d)]
                            or ident.get("event_bank_sha256") != pre["event_banks"][str(d)]["x0_canonical_site_id_order_sha256"]
                            or ident.get("public_preregistration") != {"branch": lock["prereg_hashes_branch"],
                                                                        "commit": lock["prereg_hashes_commit"],
                                                                        "hashes": lock["hashes"]}):
                        raise RuntimeError(f"shard identity/status mismatch: {path}")
                    for waveform in WAVEFORMS:
                        rows = shard.get("rows_by_waveform", {}).get(waveform, [])
                        if [r.get("event_index") for r in rows] != list(range(start, stop)):
                            raise RuntimeError(f"event coverage mismatch in {path} for {waveform}")
                        shots = int(freeze["logical_sampling"]["shots_per_impact_basis_schedule_waveform"])
                        for row in rows:
                            i = int(row["event_index"])
                            expected_seed = int(m1.p.task_seed(
                                int(freeze["logical_sampling"]["trajectory_seed_base"]),
                                freeze["study_id"], d, i, basis, schedule_name, waveform))
                            counts = row.get("failure_mask_counts")
                            if (row.get("seed") != expected_seed or row.get("shots") != shots
                                    or not isinstance(counts, list) or len(counts) != 4
                                    or sum(int(x) for x in counts) != shots
                                    or int(row.get("any_output_failures", -1)) != sum(int(x) for x in counts[1:])):
                                raise RuntimeError(f"row seed/count validation failed in {path} at event {i} ({waveform})")
                        rows_by_condition[f"{waveform}_{schedule_name}_{basis}"].extend(rows)
        for key, rows in rows_by_condition.items():
            if [r.get("event_index") for r in rows] != list(range(n_events)):
                raise RuntimeError(f"merged event coverage mismatch for d={d} {key}")
            if any(r.get("shots") != int(freeze["logical_sampling"]["shots_per_impact_basis_schedule_waveform"])
                   for r in rows):
                raise RuntimeError(f"shot count mismatch for d={d} {key}")
        out = {"study_id": freeze["study_id"], "distance": d,
               "identity": {"freeze_sha256": sha256(FREEZE_PATH), "preflight_sha256": sha256(preflight_path),
                            "dependencies": dependencies(), "public_preregistration": {
                                "branch": lock["prereg_hashes_branch"], "commit": lock["prereg_hashes_commit"],
                                "hashes": lock["hashes"]},
                            "event_bank": pre["event_banks"][str(d)]},
               "waveforms": list(WAVEFORMS), "schedules": list(SCHEDULES),
               "rows_by_condition": rows_by_condition, "status": "complete_fixed_sample", "outcomes_sampled": True}
        atomic_json(RESULTS / f"m2a_waveforms_d{d}.json", out)
        merged[str(d)] = {"status": out["status"], "condition_rows": len(rows_by_condition),
                          "events_per_condition": n_events}
    return {"study_id": freeze["study_id"], "status": "complete_fixed_sample", "distances": merged}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("preflight", "outcomes", "merge"), required=True)
    parser.add_argument("--distance", type=int, choices=(9, 13, 15))
    parser.add_argument("--schedule", choices=SCHEDULES)
    parser.add_argument("--basis", choices=("Z", "X"))
    parser.add_argument("--start", type=int)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--merge-dir", type=Path)
    args = parser.parse_args()
    freeze = verify_contract()
    if args.mode == "preflight":
        result = preflight(freeze)
        print(json.dumps({"status": result["status"], "outcomes_sampled": False,
                          "freeze_sha256": result["freeze_sha256"],
                          "w4_methodology_freeze_sha256": result["w4_methodology_freeze_sha256"]}, indent=2), flush=True)
        return
    if args.mode == "outcomes":
        if None in (args.distance, args.schedule, args.basis, args.start, args.stop):
            parser.error("outcomes requires --distance, --schedule, --basis, --start, and --stop")
        out = outcome_shard(args.distance, args.schedule, args.basis, args.start, args.stop, freeze)
        print(json.dumps({"status": out["status"], "distance": args.distance, "schedule": args.schedule,
                          "basis": args.basis, "start": args.start, "stop": args.stop,
                          "outcomes_sampled": out.get("outcomes_sampled", False)}, indent=2), flush=True)
        return
    out = merge_shards(freeze, args.merge_dir)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
