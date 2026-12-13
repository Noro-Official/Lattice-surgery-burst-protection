"""Matched distance-nine pilot for PACER protection/scheduling substitution.

The pilot uses the released P4 CNOT (37 rounds at d=9), the P1 typed protection
model, and the P4 two-timescale burst convention. It freezes one event bank,
then reuses each event across every protection and ZZ-hold arm. D0, D0C, F,
and FC decode the same sampled record within each arm.

This is an exploratory pilot. It does not include a live sensor/trigger policy
or an estimated burst decoder; F and FC are oracle references.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
SIM_ROOT = HERE.parents[1]
PROTOCOL_PATH = HERE / "PACER_SUBSTITUTION_D9_01.json"
DEFAULT_OUTPUT = HERE / "results" / "pacer_substitution_d9_01"
BASE_FREEZE = "P4_MB_FREEZE.json"
DECODERS = ("D0", "D0C", "F", "FC")
BASES = ("Z", "X")
PROTECTION_ROLE_ORDER = ("Z-anc", "X-anc")


def _canonical_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _write_once(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"{path} already exists; refusing to overwrite a frozen or completed artifact")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def protocol() -> dict:
    return json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))


def protocol_sha256() -> str:
    return _sha256_file(PROTOCOL_PATH)


def _runtime():
    """Activate the bundled, hash-checked PACER source set."""
    root_text = str(SIM_ROOT)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    import pinned_env  # noqa: PLC0415

    checked = pinned_env.activate(BASE_FREEZE)
    import finite_distance_crossover as fdc  # noqa: PLC0415
    import p1core as p  # noqa: PLC0415
    from src.analysis import pacer_fast_runtime as fr  # noqa: PLC0415

    cfg = protocol()
    p.P_BG = float(cfg["circuit"]["background_probability"])
    fdc.P_BG = float(cfg["circuit"]["background_probability"])
    p.CACHE = HERE / "cache" / "pacer_substitution_d9_01"
    p.CACHE.mkdir(parents=True, exist_ok=True)
    p.physics()
    hashes = {name: pinned_env.sha256(path) for name, path in pinned_env.PINNED.items()}
    hashes["baseline_freeze"] = _sha256_file(HERE / BASE_FREEZE)
    hashes["pilot_runner"] = _sha256_file(Path(__file__))
    return p, fdc, fr, hashes


def _typed_protection_order(p, distance: int) -> tuple[list[int], list[int]]:
    """Return site-array indices ordered by the existing typed seam-depth strategy.

    Each check type advances through increasing typed depth. The two type-specific
    lists are interleaved by protected fraction, so every prefix stays balanced
    across Z and X checks while remaining nested.
    """
    geo = p.cw.geometry(distance)
    eligible = np.asarray(p.eligible(distance), dtype=bool)
    depth = np.asarray(p.typed_depth(distance), dtype=float)
    role = np.asarray([str(x) for x in geo["role"]])
    if len(eligible) != len(depth) or len(role) != len(depth):
        raise RuntimeError("typed protection metadata does not match the layout")
    if np.any(depth[eligible] < 0) or not np.isfinite(depth[eligible]).all():
        raise RuntimeError("eligible sites have missing typed depths")

    groups: dict[str, list[int]] = {}
    for label in PROTECTION_ROLE_ORDER:
        ids = np.flatnonzero(eligible & (role == label)).tolist()
        groups[label] = sorted(ids, key=lambda i: (float(depth[i]), int(i)))
    if any(not groups[label] for label in PROTECTION_ROLE_ORDER):
        raise RuntimeError("both X and Z eligible check sites are required")

    offsets = {label: 0 for label in PROTECTION_ROLE_ORDER}
    chosen = {label: 0 for label in PROTECTION_ROLE_ORDER}
    order: list[int] = []
    while any(offsets[label] < len(groups[label]) for label in PROTECTION_ROLE_ORDER):
        available = [label for label in PROTECTION_ROLE_ORDER if offsets[label] < len(groups[label])]
        label = min(
            available,
            key=lambda x: (
                chosen[x] / len(groups[x]),
                float(depth[groups[x][offsets[x]]]),
                PROTECTION_ROLE_ORDER.index(x),
            ),
        )
        order.append(groups[label][offsets[label]])
        offsets[label] += 1
        chosen[label] += 1
    return order, np.flatnonzero(eligible).tolist()


def protection_layouts(p, distance: int) -> dict[int, dict]:
    cfg = protocol()
    geo = p.cw.geometry(distance)
    lay = geo["layout"]
    order, eligible = _typed_protection_order(p, distance)
    budgets = [int(x) for x in cfg["protection"]["protected_site_budgets"]]
    if any(k > len(order) for k in budgets):
        raise ValueError(f"protection budget exceeds eligible sites ({len(order)})")
    out = {}
    for budget in budgets:
        protected_idx = order[:budget]
        weak = np.zeros(len(lay.site_ids), dtype=bool)
        weak[eligible] = True
        weak[protected_idx] = False
        site_ids = [int(lay.site_ids[i]) for i in protected_idx]
        out[budget] = {
            "weak": weak,
            "protected_indices": protected_idx,
            "protected_site_ids": site_ids,
            "mask_sha256": _sha256_bytes(np.packbits(weak).tobytes()),
        }
    return out


def _event_channels(p, model: dict, x0: np.ndarray, onset: int, weak: np.ndarray) -> tuple:
    """P1 gap response plus the frozen P4 T1-like decay and slow dephasing tail."""
    cfg = protocol()["burst_channel"]
    P = model["P"]
    lay = P["layout"]
    tau = int(cfg["t1_tau_rounds"])
    q_phi = float(cfg["q_phi"])
    physical = p.channels(P, np.asarray(x0, float), np.asarray(weak, bool), int(onset))
    rows = np.arange(P["R"] + 1)
    elapsed = np.maximum(rows - int(onset), 0)
    envelope = np.where(rows >= int(onset), np.exp(-elapsed / tau), 0.0)
    ch = [np.zeros_like(np.asarray(a, float)) for a in physical]
    for j, arr in enumerate(physical):
        arr = np.asarray(arr, float)
        shape = (-1,) + (1,) * (arr.ndim - 1)
        ch[j][int(onset):] = arr[int(onset)][None, ...] * envelope[int(onset):].reshape(shape)
    if q_phi:
        dose = np.asarray(x0, float)
        normalized = np.sqrt(dose / max(float(dose.max()), 1e-300))
        q_phi_tau = int(cfg["q_phi_tau_rounds"])
        qsite = q_phi * normalized[None, :] * np.exp(-elapsed[:, None] / q_phi_tau)
        qsite[rows < int(onset)] = 0.0
        pos = {int(q): i for i, q in enumerate(lay.site_ids)}
        data_ix = np.asarray([pos[int(q)] for q in lay.data_ids], int)
        anc_ix = np.asarray([pos[int(q)] for q in lay.ancilla_ids], int)
        qd, qa = ch[1], ch[3]
        pd, pa = qsite[:, data_ix], qsite[:, anc_ix]
        ch[1] = qd + pd - 2 * qd * pd
        ch[3] = qa + pa - 2 * qa * pa
    return tuple(ch)


def _quiet_channels(model: dict) -> tuple:
    P = model["P"]
    R = int(P["R"]) + 1
    nd = len(P["layout"].data_ids)
    na = len(P["layout"].ancilla_ids)
    zd = np.zeros((R, nd), dtype=float)
    za = np.zeros((R, na), dtype=float)
    return zd, zd.copy(), za, za.copy(), za.copy(), za.copy(), za.copy()


def _cached_build(fdc, cache_dir: Path):
    original = fdc.fc.build

    def build(P: dict, clean_template):
        identity = {
            "mode": P["mode"],
            "distance": int(P["d"]),
            "schedule": P["sch"],
            "background_probability": float(fdc.P_BG),
            "template_sha256": _sha256_bytes(str(clean_template).encode("utf-8")),
        }
        key = _sha256_bytes(_canonical_bytes(identity))
        path = cache_dir / f"calibrated_{key}.pkl"
        if path.exists():
            return pickle.loads(path.read_bytes())
        cache_dir.mkdir(parents=True, exist_ok=True)
        result = original(P, clean_template)
        tmp = path.with_suffix(".pkl.tmp")
        tmp.write_bytes(pickle.dumps(result, protocol=pickle.HIGHEST_PROTOCOL))
        os.replace(tmp, path)
        return result

    return original, build


def _prepare_models(p, fdc, fr, out_dir: Path) -> dict:
    cfg = protocol()
    distance = int(cfg["circuit"]["distance"])
    base_zz = int(cfg["circuit"]["base_schedule"]["zz"])
    base_xx = int(cfg["circuit"]["base_schedule"]["xx"])
    holds = [int(x) for x in cfg["schedule"]["extra_zz_rounds"]]
    cache_dir = out_dir / "cache" / "calibrated"
    original, build = _cached_build(fdc, cache_dir)
    fdc.fc.build = build
    models = {}
    try:
        for basis in BASES:
            for hold in holds:
                model = fdc.prepare(basis, distance, base_zz + hold, base_xx)
                model["FT"] = fr.fill_tables(model["P"], model["C"])
                models[(basis, hold)] = model
    finally:
        fdc.fc.build = original
    return models


def _bank_body(bank: dict) -> dict:
    body = dict(bank)
    body.pop("bank_sha256", None)
    return body


def _verify_bank(path: Path) -> dict:
    bank = json.loads(path.read_text(encoding="utf-8"))
    recorded = bank.get("bank_sha256")
    actual = _sha256_bytes(_canonical_bytes(_bank_body(bank)))
    if recorded != actual:
        raise ValueError("event bank SHA-256 mismatch")
    if bank.get("study_id") != protocol()["study_id"]:
        raise ValueError("event bank belongs to a different study")
    if bank.get("protocol_sha256") != protocol_sha256():
        raise ValueError("event bank was made under a different protocol")
    if len(bank.get("events", [])) != int(protocol()["event_bank"]["events"]):
        raise ValueError("event bank has the wrong number of impacts")
    if [row.get("event_id") for row in bank["events"]] != [
        f"impact_{i:03d}" for i in range(len(bank["events"]))
    ]:
        raise ValueError("event bank impact IDs are missing, duplicated, or out of order")
    return bank


def freeze_bank(path: Path) -> dict:
    cfg = protocol()
    p, _fdc, _fr, source_hashes = _runtime()
    distance = int(cfg["circuit"]["distance"])
    base = cfg["circuit"]["base_schedule"]
    total = sum(int(base[k]) for k in ("preparation", "zz", "gap", "xx", "post"))
    onset = cfg["event_bank"]["onset_rounds"]
    start, stop = int(onset["first"]), int(onset["last"])
    if start < 0 or stop < start or stop >= total:
        raise ValueError("onset window must lie inside the standard CNOT")
    count = int(cfg["event_bank"]["events"])
    seed = int(cfg["event_bank"]["seed"])
    raw = p.sample_events(distance, count, seed, (start, stop), footprint_scale=1.0)
    layouts = protection_layouts(p, distance)
    order, eligible = _typed_protection_order(p, distance)
    lay = p.cw.geometry(distance)["layout"]
    events = []
    for i in range(count):
        events.append(
            {
                "event_id": f"impact_{i:03d}",
                "xy_mm": np.asarray(raw["xy"][i], float).tolist(),
                "energy_keV": float(raw["energy_keV"][i]),
                "onset_round": int(raw["onset"][i]),
                "x0": np.asarray(raw["x0"][i], float).tolist(),
            }
        )
    body = {
        "format": "pacer.substitution_event_bank/1",
        "study_id": cfg["study_id"],
        "protocol_sha256": protocol_sha256(),
        "distance": distance,
        "event_generation": {
            "seed": seed,
            "count": count,
            "onset_rounds": [start, stop],
            "site_order": [int(q) for q in lay.site_ids],
            "source_hashes": source_hashes,
        },
        "protection_order": {
            "strategy": cfg["protection"]["ordering"],
            "eligible_site_indices": eligible,
            "ordered_site_indices": order,
            "ordered_site_ids": [int(lay.site_ids[i]) for i in order],
            "layouts": {
                str(k): {
                    "protected_site_ids": v["protected_site_ids"],
                    "mask_sha256": v["mask_sha256"],
                }
                for k, v in layouts.items()
            },
        },
        "events": events,
    }
    bank = dict(body)
    bank["bank_sha256"] = _sha256_bytes(_canonical_bytes(body))
    _write_once(path, bank)
    return bank


def _cell_key(budget: int, hold: int, basis: str) -> str:
    return f"P{budget}_H{hold}_{basis}"


def run_pilot(bank_path: Path, out_dir: Path) -> Path:
    cfg = protocol()
    bank = _verify_bank(bank_path)
    p, fdc, fr, source_hashes = _runtime()
    if bank["event_generation"]["source_hashes"] != source_hashes:
        raise ValueError("event bank source hashes differ from the active PACER source set")
    runner_hash = _sha256_file(Path(__file__))
    distance = int(cfg["circuit"]["distance"])
    budgets = [int(x) for x in cfg["protection"]["protected_site_budgets"]]
    holds = [int(x) for x in cfg["schedule"]["extra_zz_rounds"]]
    shots = int(cfg["sampling"]["shots_per_event_basis_policy"])
    quiet_shots = int(cfg["sampling"]["quiet_shots_per_basis_schedule"])
    layouts = protection_layouts(p, distance)
    models = _prepare_models(p, fdc, fr, out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = out_dir / "checkpoint.json"
    result_path = out_dir / "result.json"
    if result_path.exists():
        raise FileExistsError(f"{result_path} already exists; refusing to overwrite")
    identity = {
        "study_id": cfg["study_id"],
        "protocol_sha256": protocol_sha256(),
        "bank_sha256": bank["bank_sha256"],
        "runner_sha256": runner_hash,
        "source_hashes": source_hashes,
        "distance": distance,
        "budgets": budgets,
        "holds": holds,
        "shots_per_event_basis_policy": shots,
        "quiet_shots_per_basis_schedule": quiet_shots,
        "decoders": list(DECODERS),
    }
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        if state.get("identity") != identity:
            raise ValueError("checkpoint identity differs from the requested protocol or source set")
    else:
        state = {
            "identity": identity,
            "status": "running",
            "quiet_cells": {},
            "event_records": [],
        }
        _atomic_json(checkpoint, state)

    for basis in BASES:
        for hold in holds:
            key = f"H{hold}_{basis}"
            if key in state["quiet_cells"]:
                continue
            model = models[(basis, hold)]
            seed = p.task_seed(int(cfg["sampling"]["trajectory_seed_base"]), cfg["study_id"], "quiet", hold, basis)
            started = time.perf_counter()
            bins = p.run_trajectories(
                model["P"], model["C"], model["FT"], _quiet_channels(model),
                quiet_shots, seed, decoders=DECODERS,
            )
            state["quiet_cells"][key] = {
                "hold_extra_zz_rounds": hold,
                "basis": basis,
                "seed": int(seed),
                "shots": quiet_shots,
                "decoder_bins": bins,
                "seconds": float(time.perf_counter() - started),
            }
            _atomic_json(checkpoint, state)
            print(f"quiet {key}: {quiet_shots} shots", flush=True)

    done = {int(row["event_index"]) for row in state["event_records"]}
    event_list = bank["events"]
    if len(done) != len(state["event_records"]) or any(i < 0 or i >= len(event_list) for i in done):
        raise ValueError("checkpoint impact records are duplicated or outside the frozen bank")
    for event_index, event in enumerate(event_list):
        if event_index in done:
            continue
        row = {
            "event_index": event_index,
            "event_id": event["event_id"],
            "onset_round": int(event["onset_round"]),
            "cells": {},
        }
        x0 = np.asarray(event["x0"], float)
        for basis in BASES:
            for hold in holds:
                model = models[(basis, hold)]
                seed = p.task_seed(
                    int(cfg["sampling"]["trajectory_seed_base"]),
                    cfg["study_id"], event["event_id"], basis,
                )
                for budget in budgets:
                    weak = layouts[budget]["weak"]
                    ch = _event_channels(p, model, x0, int(event["onset_round"]), weak)
                    started = time.perf_counter()
                    bins = p.run_trajectories(
                        model["P"], model["C"], model["FT"], ch,
                        shots, seed, decoders=DECODERS,
                    )
                    row["cells"][_cell_key(budget, hold, basis)] = {
                        "protected_site_count": budget,
                        "protected_site_ids": layouts[budget]["protected_site_ids"],
                        "protection_mask_sha256": layouts[budget]["mask_sha256"],
                        "hold_extra_zz_rounds": hold,
                        "basis": basis,
                        "trajectory_seed": int(seed),
                        "shots": shots,
                        "decoder_bins": bins,
                        "seconds": float(time.perf_counter() - started),
                    }
        state["event_records"].append(row)
        state["event_records"].sort(key=lambda x: int(x["event_index"]))
        _atomic_json(checkpoint, state)
        print(f"impact {event_index + 1}/{len(event_list)} complete", flush=True)

    if len(state["event_records"]) != len(event_list):
        raise RuntimeError("cannot mark a run complete until every frozen impact is present")
    state["status"] = "complete"
    state["completed_events"] = len(state["event_records"])
    state["written_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _write_once(result_path, state)
    return result_path


def _failure_count(decoder_bins: list[int], expected_shots: int | None = None) -> int:
    bins = [int(x) for x in decoder_bins]
    if len(bins) != 4 or any(x < 0 for x in bins):
        raise ValueError(f"expected a four-bin output-error histogram, got {decoder_bins!r}")
    if expected_shots is not None and sum(bins) != int(expected_shots):
        raise ValueError(f"decoder histogram contains {sum(bins)} samples, expected {expected_shots}")
    return sum(bins[1:])


def _bootstrap_means(event_counts: np.ndarray, draws: np.ndarray, chunk: int = 128) -> np.ndarray:
    n, _m = event_counts.shape
    out = np.empty((len(draws), event_counts.shape[1]), dtype=float)
    for start in range(0, len(draws), chunk):
        d = draws[start:start + chunk]
        out[start:start + len(d)] = event_counts[d].mean(axis=1)
    return out


def _clopper_pearson_upper(k: int, n: int, alpha: float) -> float:
    if k >= n:
        return 1.0
    if k <= 0:
        return float(1.0 - alpha ** (1.0 / n))
    from scipy.stats import beta  # noqa: PLC0415

    return float(beta.ppf(1.0 - alpha, k + 1, n - k))


def _stratified_binomial_upper(
    counts_by_event: np.ndarray,
    shots_per_event: int,
    family_alpha: float,
    family_size: int,
) -> float:
    """Upper bound on mean event-conditional risk with event-level heterogeneity."""
    from scipy.stats import beta  # noqa: PLC0415

    counts = np.asarray(counts_by_event, dtype=np.int64)
    if counts.ndim != 1 or not len(counts) or np.any(counts < 0) or np.any(counts > shots_per_event):
        raise ValueError("invalid per-impact failure counts")
    alpha = family_alpha / (family_size * len(counts))
    upper = np.ones(len(counts), dtype=float)
    zero = counts == 0
    mid = (counts > 0) & (counts < shots_per_event)
    upper[zero] = 1.0 - alpha ** (1.0 / shots_per_event)
    upper[mid] = beta.ppf(1.0 - alpha, counts[mid] + 1, shots_per_event - counts[mid])
    return float(upper.mean())


def analyze_result(result_path: Path, bank_path: Path, out_path: Path) -> dict:
    cfg = protocol()
    result = json.loads(result_path.read_text(encoding="utf-8"))
    bank = _verify_bank(bank_path)
    if result.get("identity", {}).get("protocol_sha256") != protocol_sha256():
        raise ValueError("result protocol hash mismatch")
    if result.get("identity", {}).get("bank_sha256") != bank["bank_sha256"]:
        raise ValueError("result event bank hash mismatch")
    if result.get("identity", {}).get("source_hashes") != bank["event_generation"].get("source_hashes"):
        raise ValueError("result source hashes differ from the frozen event bank")
    if result.get("identity", {}).get("runner_sha256") != bank["event_generation"].get("source_hashes", {}).get("pilot_runner"):
        raise ValueError("result runner hash differs from the frozen event bank")
    if result.get("status") != "complete":
        raise ValueError("result is incomplete")

    budgets = [int(x) for x in cfg["protection"]["protected_site_budgets"]]
    holds = [int(x) for x in cfg["schedule"]["extra_zz_rounds"]]
    shots = int(cfg["sampling"]["shots_per_event_basis_policy"])
    n_events = len(result["event_records"])
    if n_events != len(bank["events"]):
        raise ValueError("result does not contain every impact in the frozen bank")
    if [row.get("event_id") for row in result["event_records"]] != [
        row["event_id"] for row in bank["events"]
    ]:
        raise ValueError("result impact records do not match the frozen bank order")
    cell_specs = [
        (budget, hold, basis, decoder)
        for budget in budgets
        for hold in holds
        for basis in BASES
        for decoder in DECODERS
    ]
    event_counts = np.zeros((n_events, len(cell_specs)), dtype=np.int64)
    cell_index = {spec: j for j, spec in enumerate(cell_specs)}
    event_ids = []
    for i, event_row in enumerate(result["event_records"]):
        event_ids.append(event_row["event_id"])
        for budget in budgets:
            for hold in holds:
                for basis in BASES:
                    cell = event_row["cells"][_cell_key(budget, hold, basis)]
                    for decoder in DECODERS:
                        if int(cell["shots"]) != shots:
                            raise ValueError("burst cell shot count differs from the frozen protocol")
                        event_counts[i, cell_index[(budget, hold, basis, decoder)]] = _failure_count(
                            cell["decoder_bins"][decoder], shots
                        )
    event_rates = event_counts.astype(float) / shots
    point = event_rates.mean(axis=0)
    n_boot = int(cfg["analysis"]["bootstrap_replicates"])
    boot_seed = int(cfg["analysis"]["bootstrap_seed"])
    rng = np.random.default_rng(boot_seed)
    draws = rng.integers(0, n_events, size=(n_boot, n_events))
    boot = _bootstrap_means(event_rates, draws)
    se = boot.std(axis=0, ddof=1)
    nonzero = se > 0
    confidence = float(cfg["analysis"]["confidence_level"])
    family_alpha = 1.0 - confidence
    # Allocate one third of the family error to each of three simultaneous
    # families: event-cluster bootstrap, impact-stratified shot bounds, and quiet.
    family_alpha_part = family_alpha / 3.0
    burst_confidence = 1.0 - family_alpha_part
    if nonzero.any():
        max_t = ((boot[:, nonzero] - point[nonzero]) / se[nonzero]).max(axis=1)
        q_sim = float(np.quantile(max_t, burst_confidence))
    else:
        q_sim = 0.0

    quiet_rates = {}
    quiet_failures = {}
    quiet_upper = {}
    quiet_family_size = len(holds) * len(BASES) * len(DECODERS)
    for hold in holds:
        for basis in BASES:
            qrow = result["quiet_cells"][f"H{hold}_{basis}"]
            if int(qrow["shots"]) != int(cfg["sampling"]["quiet_shots_per_basis_schedule"]):
                raise ValueError("quiet cell shot count differs from the frozen protocol")
            for decoder in DECODERS:
                key = f"H{hold}_{basis}_{decoder}"
                k = _failure_count(qrow["decoder_bins"][decoder], int(qrow["shots"]))
                quiet_failures[key] = {"failures": k, "shots": int(qrow["shots"])}
                quiet_rates[key] = k / int(qrow["shots"])
                quiet_upper[key] = _clopper_pearson_upper(
                    k,
                    int(qrow["shots"]),
                    family_alpha_part / quiet_family_size,
                )

    cell_rows = []
    for j, (budget, hold, basis, decoder) in enumerate(cell_specs):
        k = int(event_counts[:, j].sum())
        n_total = n_events * shots
        cluster_upper = min(1.0, float(point[j] + q_sim * se[j]))
        shot_upper = _stratified_binomial_upper(
            event_counts[:, j], shots, family_alpha_part, len(cell_specs)
        )
        upper = max(cluster_upper, shot_upper)
        quiet = quiet_rates[f"H{hold}_{basis}_{decoder}"]
        quiet_u = quiet_upper[f"H{hold}_{basis}_{decoder}"]
        total_rounds = (
            int(cfg["circuit"]["base_schedule"]["preparation"])
            + int(cfg["circuit"]["base_schedule"]["zz"]) + hold
            + int(cfg["circuit"]["base_schedule"]["gap"])
            + int(cfg["circuit"]["base_schedule"]["xx"])
            + int(cfg["circuit"]["base_schedule"]["post"])
        )
        base_rounds = int(cfg["circuit"]["base_schedule"]["total_rounds"])
        cell_rows.append(
            {
                "policy": f"P{budget}_H{hold}_{decoder}",
                "protected_site_count": budget,
                "hold_extra_zz_rounds": hold,
                "basis": basis,
                "decoder": decoder,
                "deployable": decoder in ("D0", "D0C"),
                "oracle_reference": decoder in ("F", "FC"),
                "burst_failures": k,
                "burst_shots": n_total,
                "burst_rate": float(point[j]),
                "impact_cluster_upper": cluster_upper,
                "impact_stratified_shot_upper": shot_upper,
                "simultaneous_upper_95": upper,
                "quiet_failures": quiet_failures[f"H{hold}_{basis}_{decoder}"]["failures"],
                "quiet_shots": quiet_failures[f"H{hold}_{basis}_{decoder}"]["shots"],
                "quiet_rate": quiet,
                "quiet_upper": quiet_u,
                "runtime_overhead": float((total_rounds - base_rounds) / base_rounds),
                "total_rounds": total_rounds,
            }
        )

    # Matched additive interaction: change from P0/H0 not explained by either
    # intervention alone, estimated within impact before resampling impacts.
    interaction_specs = [
        (budget, hold, basis, decoder)
        for budget in budgets if budget > 0
        for hold in holds if hold > 0
        for basis in BASES
        for decoder in DECODERS
    ]
    interaction_events = np.empty((n_events, len(interaction_specs)), dtype=float)
    interaction_point = np.empty(len(interaction_specs), dtype=float)
    for j, (budget, hold, basis, decoder) in enumerate(interaction_specs):
        ids = {
            (b, h): cell_index[(b, h, basis, decoder)]
            for b, h in ((budget, hold), (budget, 0), (0, hold), (0, 0))
        }
        interaction_events[:, j] = (
            event_rates[:, ids[(budget, hold)]]
            - event_rates[:, ids[(budget, 0)]]
            - event_rates[:, ids[(0, hold)]]
            + event_rates[:, ids[(0, 0)]]
        )
        interaction_point[j] = interaction_events[:, j].mean()
    interaction_boot = _bootstrap_means(interaction_events, draws)
    interaction_se = interaction_boot.std(axis=0, ddof=1)
    iv = interaction_se > 0
    if iv.any():
        max_abs_t = (np.abs((interaction_boot[:, iv] - interaction_point[iv]) / interaction_se[iv])).max(axis=1)
        q_interaction = float(np.quantile(max_abs_t, float(cfg["analysis"]["confidence_level"])))
    else:
        q_interaction = 0.0
    interactions = []
    for j, (budget, hold, basis, decoder) in enumerate(interaction_specs):
        interactions.append(
            {
                "protected_site_count": budget,
                "hold_extra_zz_rounds": hold,
                "basis": basis,
                "decoder": decoder,
                "additive_interaction": float(interaction_point[j]),
                "simultaneous_95_interval": [
                    float(interaction_point[j] - q_interaction * interaction_se[j]),
                    float(interaction_point[j] + q_interaction * interaction_se[j]),
                ],
                "interpretation": (
                    "positive: less combined benefit than additive" if interaction_point[j] > 0
                    else "negative: more combined benefit than additive" if interaction_point[j] < 0
                    else "no estimated additive interaction"
                ),
            }
        )

    experiment_hash = _sha256_bytes(_canonical_bytes(result["identity"]))
    policy_rows = []
    for budget in budgets:
        lay = bank["protection_order"]["layouts"][str(budget)]
        for hold in holds:
            overhead = float(
                (int(cfg["circuit"]["base_schedule"]["total_rounds"]) + hold
                 - int(cfg["circuit"]["base_schedule"]["total_rounds"]))
                / int(cfg["circuit"]["base_schedule"]["total_rounds"])
            )
            for decoder in DECODERS:
                name = f"P{budget}_H{hold}_{decoder}"
                for basis in BASES:
                    row = next(
                        x for x in cell_rows
                        if x["policy"] == name and x["basis"] == basis
                    )
                    policy_rows.append(
                        {
                            "policy": name,
                            "scenario": f"d9_tau{cfg['burst_channel']['t1_tau_rounds']}_qphi{cfg['burst_channel']['q_phi']}_{basis}",
                            "protected": lay["protected_site_ids"],
                            "schedule": f"zz_hold_{hold}",
                            "decoder": decoder,
                            "deployable": row["deployable"],
                            "quiet": row["quiet_rate"],
                            "burst": row["burst_rate"],
                            "quiet_upper": row["quiet_upper"],
                            "burst_upper": row["simultaneous_upper_95"],
                            "quiet_overhead": overhead,
                            "burst_overhead": overhead,
                            "source": experiment_hash,
                            "burst_probability": None,
                        }
                    )

    out = {
        "study_id": cfg["study_id"],
        "format": "pacer.substitution_analysis/1",
        "status": "exploratory_pilot_analysis",
        "protocol_sha256": protocol_sha256(),
        "event_bank_sha256": bank["bank_sha256"],
        "experiment_sha256": experiment_hash,
        "n_impacts": n_events,
        "shots_per_event_basis_policy": shots,
        "decoders": {
            "D0": {"information": "background", "deployable": True},
            "D0C": {"information": "correlated background", "deployable": True},
            "F": {"information": "true event", "deployable": False},
            "FC": {"information": "true event plus correlated matching", "deployable": False},
        },
        "not_evaluated": ["estimated burst decoder", "syndrome or external sensor triggers"],
        "simultaneous_confidence": {
            "method": "Three-way union bound: simultaneous impact-cluster max-t bootstrap, impact-stratified exact-binomial bounds for burst means, and Bonferroni exact-binomial bounds for quiet cells; each family receives one third of the 5% error budget.",
            "level": float(cfg["analysis"]["confidence_level"]),
            "family_size": len(cell_specs) + quiet_family_size,
            "burst_family_size": len(cell_specs),
            "impact_stratified_shot_family_size": len(cell_specs) * n_events,
            "quiet_family_size": quiet_family_size,
            "burst_bootstrap_confidence": burst_confidence,
            "per_family_alpha": family_alpha_part,
            "bootstrap_replicates": n_boot,
            "bootstrap_seed": boot_seed,
            "max_t_quantile": q_sim,
        },
        "cells": cell_rows,
        "protection_schedule_interactions": interactions,
        "interaction_confidence": {
            "level": float(cfg["analysis"]["confidence_level"]),
            "method": "Impact-paired max-absolute-t bootstrap simultaneous across the interaction family.",
            "family_size": len(interaction_specs),
            "bootstrap_replicates": n_boot,
            "bootstrap_seed": boot_seed,
            "max_abs_t_quantile": q_interaction,
        },
        "optimizer_inputs": {
            "required_external_value": "burst_probability per scenario",
            "records": policy_rows,
            "note": "Operational p_L and feasible minimum protection remain undefined until burst_probability and target_failure are supplied.",
        },
        "source_hashes": result["identity"]["source_hashes"],
    }
    _write_once(out_path, out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("protocol", help="print the frozen pilot protocol and shot count")
    bank_p = sub.add_parser("freeze-bank", help="generate and seal the shared physical event bank")
    bank_p.add_argument("--out", type=Path, default=DEFAULT_OUTPUT / "event_bank.json")
    run_p = sub.add_parser("run", help="run the matched protection x ZZ-hold pilot, resumably")
    run_p.add_argument("--bank", type=Path, default=DEFAULT_OUTPUT / "event_bank.json")
    run_p.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    analyze_p = sub.add_parser("analyze", help="compute matched interactions and simultaneous bounds")
    analyze_p.add_argument("--bank", type=Path, default=DEFAULT_OUTPUT / "event_bank.json")
    analyze_p.add_argument("--result", type=Path, default=DEFAULT_OUTPUT / "result.json")
    analyze_p.add_argument("--out", type=Path, default=DEFAULT_OUTPUT / "analysis.json")
    args = parser.parse_args()
    if args.command == "protocol":
        cfg = protocol()
        burst_shots = (
            len(cfg["protection"]["protected_site_budgets"])
            * len(cfg["schedule"]["extra_zz_rounds"])
            * int(cfg["event_bank"]["events"])
            * int(cfg["sampling"]["shots_per_event_basis_policy"])
            * len(BASES)
        )
        quiet_shots = (
            len(cfg["schedule"]["extra_zz_rounds"])
            * int(cfg["sampling"]["quiet_shots_per_basis_schedule"])
            * len(BASES)
        )
        print(json.dumps(
            {
                "protocol": cfg,
                "protocol_sha256": protocol_sha256(),
                "burst_circuit_shots": burst_shots,
                "quiet_circuit_shots": quiet_shots,
                "total_circuit_shots": burst_shots + quiet_shots,
                "decoder_replays_per_sample": len(DECODERS),
            },
            indent=2,
        ))
    elif args.command == "freeze-bank":
        bank = freeze_bank(args.out)
        print(json.dumps(
            {"bank": str(args.out), "bank_sha256": bank["bank_sha256"], "events": len(bank["events"])},
            indent=2,
        ))
    elif args.command == "run":
        path = run_pilot(args.bank, args.out)
        print(f"completed: {path}")
    elif args.command == "analyze":
        report = analyze_result(args.result, args.bank, args.out)
        print(json.dumps(
            {
                "analysis": str(args.out),
                "cells": len(report["cells"]),
                "interactions": len(report["protection_schedule_interactions"]),
                "experiment_sha256": report["experiment_sha256"],
            },
            indent=2,
        ))


if __name__ == "__main__":
    main()
