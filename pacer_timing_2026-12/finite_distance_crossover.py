"""No-fit finite-distance fault-path prediction checked against PACER December S20."""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P1 = ROOT / "experiments" / "pacer_p1"
WG = Path(r"C:\Users\admin\pacer_m1_vm\breakwater_m3\waveguide-please")
SOURCE_ZIP = Path(r"C:\Users\admin\Downloads\pacer_december.zip")
FREEZE_PATH = HERE / "FINITE_DISTANCE_CROSSOVER_FREEZE.json"
FREEZE = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
OUTPUT = HERE / "results" / "finite_distance_crossover.json"
sys.path.insert(0, str(WG))
# Preload the pinned Waveguide analysis modules before p1core inserts its local
# simulation path. This keeps the timing and circuit code bound to the frozen ref.
from src.analysis import (  # noqa: E402
    pacer_bridge_v1_qec as qec,
    pacer_cnot_surgery as cn,
    pacer_continuous as pc,
    pacer_lattice_surgery as ls,
    pacer_surgery_continuous as sx,
)
from src.analysis import pacer_fast_calibrated as fc  # noqa: E402
sys.path.insert(0, str(P1))
import p1core as p  # noqa: E402
import calc  # noqa: E402
from finite_chain_bound import best_chain, chain_bound, dem_entries  # noqa: E402

P_BG = float(FREEZE["circuit"]["background_p"])
BOOT = int(FREEZE["uncertainty"]["event_cluster_bootstrap_replicates"])
BOOT_SEED = int(FREEZE["uncertainty"]["seed"])


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def prepare(mode: str, d: int, t_zz: int, t_xx: int) -> dict:
    pre, post = d + 1, d
    phases = cn.phases(d, pre, t_zz, 0, t_xx, post, keep="T")
    cc = cn.cnot_circuit(d, mode, phases)
    template = cn.template_cnot(d, mode, phases, P_BG)
    chunks, groups, rid = pc.split_rounds(template)
    if max(rid) != len(phases):
        raise AssertionError("round slots do not end at the final data measurement")
    background = cn.noisy_cnot(d, mode, phases, P_BG)
    if (background.num_detectors, background.num_measurements) != (template.num_detectors, template.num_measurements):
        raise AssertionError("template and background circuits differ")
    fixed = ls.matcher_for(background)
    P = {
        "layout": cc.layout,
        "chunks": chunks,
        "groups": groups,
        "rid": rid,
        "R": len(phases),
        "phases": phases,
        "records": sx.record_map(template, cc.layout),
        "observables": cc.observables,
        "detector_phase": cc.detector_phase,
        "background": background,
        "fixed": fixed,
        "fmask": qec.observable_support_mask(fixed),
        "template": template,
        "mode": mode,
        "d": d,
        "sch": {"pre": pre, "t_zz": t_zz, "t_xx": t_xx, "gap": 0, "post": post},
    }
    clean = cn.template_cnot(d, mode, phases, 0.0)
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
    return {"P": P, "C": C, "gs": gs, "lam0": lam0, "d0_dist": d0_dist, "nd": nd, "na": na}


def event_channels(model: dict, x0: np.ndarray, onset: int, tau: int, q_phi: float) -> tuple:
    P = model["P"]
    lay = P["layout"]
    n_sites = len(lay.site_ids)
    weak = np.zeros(n_sites, dtype=bool)
    weak[len(lay.data_ids):] = True
    # The P1 channel at the event onset is the frozen initial amplitude. Apply
    # the declared S20 exponential T1-like envelope, then add a separate slow Z tail.
    plateau = p.channels(P, x0, weak, int(onset))
    rows = np.arange(P["R"] + 1)
    elapsed = np.maximum(rows - int(onset), 0)
    envelope = np.where(rows >= int(onset), np.exp(-elapsed / float(tau)), 0.0)
    ch = [np.zeros_like(a) for a in plateau]
    for j, arr in enumerate(plateau):
        ch[j][int(onset):] = arr[int(onset)][None, ...] * envelope[int(onset):].reshape((-1,) + (1,) * (arr.ndim - 1))

    if q_phi:
        x0 = np.asarray(x0, float)
        normalized = np.sqrt(x0 / max(float(x0.max()), 1e-300))
        qsite = q_phi * normalized[None, :] * np.exp(-elapsed[:, None] / 1000.0)
        qsite[rows < int(onset)] = 0.0
        pos = {int(q): i for i, q in enumerate(lay.site_ids)}
        data_ix = np.asarray([pos[int(q)] for q in lay.data_ids], int)
        anc_ix = np.asarray([pos[int(q)] for q in lay.ancilla_ids], int)
        qd, qa = ch[1], ch[3]
        pd, pa = qsite[:, data_ix], qsite[:, anc_ix]
        ch[1] = qd + pd - 2 * qd * pd
        ch[3] = qa + pa - 2 * qa * pa
    return tuple(ch)


def summarize_observable_chains(model: dict, channels: tuple) -> dict:
    _trajectory, dem_circuit = pc.fill_rounds_pair(
        model["P"]["chunks"], model["P"]["groups"], model["P"]["rid"], model["P"]["layout"],
        *channels[:5], 0.5 * (channels[5] + channels[6]),
    )
    dem = dem_circuit.detector_error_model(decompose_errors=False, approximate_disjoint_errors=True)
    entries = dem_entries(dem)
    per_observable = []
    for obs in range(dem.num_observables):
        chain = best_chain(entries, obs)
        if not chain:
            per_observable.append({"observable": obs, "chain_length": None, "lower_bound": 0.0})
            continue
        per_observable.append({
            "observable": obs,
            "chain_length": len(chain),
            "lower_bound": chain_bound([entries[k][0] for k in chain]),
        })
    any_output_floor = max((x["lower_bound"] for x in per_observable), default=0.0)
    return {"per_observable": per_observable, "any_output_floor": float(any_output_floor), "dem_error_mechanisms": len(entries)}


def predict_event(model: dict, x0: np.ndarray, onset: int, tau: int, q_phi: float) -> dict:
    channels = event_channels(model, x0, onset, tau, q_phi)
    e0, e1 = channels[5], channels[6]
    p_edges = fc.edge_probabilities(model["C"], *channels[:5], 0.5 * (e0 + e1))
    lam = calc.logodds(p_edges)
    q = calc.intensity(model["gs"], lam, model["lam0"], dec_dist=model["d0_dist"])
    chain = summarize_observable_chains(model, channels)
    return {"q_d0_any": q["Q_any"], "q_d0_by_observable": q["Q"], "chain_floor_any_output": chain["any_output_floor"],
            "chain_floor_by_observable": chain["per_observable"], "dem_error_mechanisms": chain["dem_error_mechanisms"]}


def event_bank(d: int) -> tuple[np.ndarray, np.ndarray]:
    xs, seeds = [], []
    for item in FREEZE["event_banks"][f"distance_{d}"]:
        bank = p.sample_events(d, int(item["events"]), int(item["seed"]), (0, 0))
        xs.extend(np.asarray(bank["x0"], float))
        seeds.extend([int(item["seed"])] * int(item["events"]))
    return np.asarray(xs), np.asarray(seeds, dtype=np.int64)


def summarize_condition(models: dict, events: np.ndarray, d: int, tau: int, q_phi: float, actual: dict | None) -> dict:
    onset = d - 1
    all_results = {basis: {action: [] for action in ("base", "hold50")} for basis in ("Z", "X")}
    action_models = {
        basis: {
            "base": models[(d, basis, "base")],
            "hold50": models[(d, basis, "hold50")],
        }
        for basis in ("Z", "X")
    }
    for basis in ("Z", "X"):
        for i, x0 in enumerate(events):
            for action in ("base", "hold50"):
                all_results[basis][action].append(
                    predict_event(action_models[basis][action], x0, onset, tau, q_phi)
                )
    out = {"distance": d, "tau_rounds": tau, "q_phi": q_phi, "onset_round": onset, "basis": {}}
    rng = np.random.default_rng(BOOT_SEED + d * 10000 + tau * 100 + round(q_phi * 1000))
    draws = rng.integers(0, len(events), size=(BOOT, len(events)))
    for basis in ("Z", "X"):
        b = all_results[basis]["base"]
        h = all_results[basis]["hold50"]
        qb = np.asarray([x["q_d0_any"] for x in b], float)
        qh = np.asarray([x["q_d0_any"] for x in h], float)
        fb = np.asarray([x["chain_floor_any_output"] for x in b], float)
        fh = np.asarray([x["chain_floor_any_output"] for x in h], float)
        boot_q_ratio = np.divide(qh[draws].sum(axis=1), qb[draws].sum(axis=1), out=np.full(BOOT, np.inf), where=qb[draws].sum(axis=1) > 0)
        boot_floor_diff = (fh - fb)[draws].mean(axis=1)
        q_ratio = float(qh.sum() / qb.sum()) if qb.sum() else math.inf
        floor_ratio = float(fh.mean() / fb.mean()) if fb.mean() else math.inf
        actual_basis = actual.get("per_basis", {}).get(basis) if actual else None
        out["basis"][basis] = {
            "q_d0_any_mean_base": float(qb.mean()),
            "q_d0_any_mean_hold": float(qh.mean()),
            "q_d0_hold_over_base": q_ratio,
            "q_d0_ratio_event_bootstrap_95pct": [float(x) for x in np.quantile(boot_q_ratio[np.isfinite(boot_q_ratio)], [0.025, 0.975])],
            "predicts_hold_benefit_by_q": bool(q_ratio < 1),
            "mean_chain_floor_any_output_base": float(fb.mean()),
            "mean_chain_floor_any_output_hold": float(fh.mean()),
            "chain_floor_hold_over_base": floor_ratio,
            "chain_floor_difference_event_bootstrap_95pct": [float(x) for x in np.quantile(boot_floor_diff, [0.025, 0.975])],
            "actual_s20_per_basis_counts_and_ratio": actual_basis,
            "actual_s20_hold_benefit": (bool(actual_basis[2] < 1) if actual_basis else None),
            "q_sign_matches_s20": (bool((q_ratio < 1) == (actual_basis[2] < 1)) if actual_basis else None),
            "event_q_base": qb.tolist(),
            "event_q_hold": qh.tolist(),
            "event_floor_base": fb.tolist(),
            "event_floor_hold": fh.tolist(),
        }
    out["events"] = len(events)
    out["predicted_q_total_hold_over_base"] = float(
        sum(sum(x["q_d0_any"] for x in all_results[b]["hold50"]) for b in ("Z", "X")) /
        sum(sum(x["q_d0_any"] for x in all_results[b]["base"]) for b in ("Z", "X"))
    )
    out["actual_s20_total_hold_over_base"] = float(actual["H"]) if actual else None
    out["q_total_sign_matches_s20"] = (bool((out["predicted_q_total_hold_over_base"] < 1) == (actual["H"] < 1)) if actual else None)
    return out


def actual_s20_data() -> dict:
    if digest(SOURCE_ZIP).lower() != FREEZE["source_archive"]["sha256"]:
        raise RuntimeError("PACER December source archive hash mismatch")
    with zipfile.ZipFile(SOURCE_ZIP) as z:
        scan = json.loads(z.read("pacer_december/s20_scan.json"))
        d13 = json.loads(z.read("pacer_december/s20_d13.json"))
        primary = json.loads(z.read("pacer_december/s20_primary.json"))
    return {
        "d9": {
            "tau30": {
                0.0: scan["q0"],
                0.02: scan["P"],
                0.05: scan["q05"],
                0.1: scan["q10"],
            },
            "tau100": {0.02: scan["t100"]},
        },
        "d13": {"tau30": {0.02: d13}},
        "primary_summary": primary.get("d0c", {}),
    }


def main() -> None:
    expected_wg = FREEZE["reference"]["waveguide_commit"] if "reference" in FREEZE else "9848047eda0ca0ae0d68038f6f0a87bd367ebd30"
    revision = __import__("subprocess").check_output(["git", "-C", str(WG), "rev-parse", "HEAD"], text=True).strip()
    if revision != expected_wg:
        raise RuntimeError(f"Waveguide pin mismatch: expected {expected_wg}, got {revision}")
    if digest(SOURCE_ZIP).lower() != FREEZE["source_archive"]["sha256"]:
        raise RuntimeError("PACER December source archive hash mismatch")
    p.CACHE = HERE / "cache" / "finite_distance_crossover"
    p.CACHE.mkdir(parents=True, exist_ok=True)
    p.P_BG = P_BG
    _ = p.physics()
    actual = actual_s20_data()
    tasks = [(9, 30, qphi) for qphi in (0.0, 0.02, 0.05, 0.1)] + [(9, 100, 0.02), (13, 30, 0.02)]
    started = time.perf_counter()
    all_output = []
    for d in (9, 13):
        xs, _seeds = event_bank(d)
        for basis in ("Z", "X"):
            for action, t_zz in (("base", d), ("hold50", d + 50)):
                # M_X remains d in both actions; only the Z-parity merge is held.
                P = prepare(basis, d, t_zz, d)
                if not P["P"]["template"].num_observables:
                    raise AssertionError("prepared CNOT has no observables")
                # Retain one model object per circuit contract for the condition loop.
                globals().setdefault("_MODELS", {})[(d, basis, action)] = P
        for td, tau, qphi in [x for x in tasks if x[0] == d]:
            source_actual = actual["d9"][f"tau{tau}"][qphi] if d == 9 else actual["d13"]["tau30"][qphi]
            all_output.append(summarize_condition(globals()["_MODELS"], xs, d, tau, qphi, source_actual))
    # Summarize whether the unfit Q proxy brackets the d=9 tested crossover.
    d9 = {row["q_phi"]: row for row in all_output if row["distance"] == 9 and row["tau_rounds"] == 30}
    q_benefit = [q for q in sorted(d9) if d9[q]["predicted_q_total_hold_over_base"] < 1]
    q_harm = [q for q in sorted(d9) if d9[q]["predicted_q_total_hold_over_base"] >= 1]
    result = {
        "study_id": FREEZE["study_id"],
        "status": "frozen_model_checked_against_s20",
        "freeze": FREEZE_PATH.name,
        "freeze_sha256": digest(FREEZE_PATH),
        "source_archive_sha256": digest(SOURCE_ZIP),
        "waveguide_commit": revision,
        "model_conditions": all_output,
        "d9_tau30_qphi_crossover_bracket_predicted_by_q": [max(q_benefit), min(q_harm)] if q_benefit and q_harm else None,
        "overall_q_basis_sign_matches": sum(int(row["basis"][b]["q_sign_matches_s20"]) for row in all_output for b in ("Z", "X")),
        "overall_q_basis_sign_tests": sum(row["basis"][b]["q_sign_matches_s20"] is not None for row in all_output for b in ("Z", "X")),
        "model_scope": "Q is a no-fit finite-circuit boundary-chain intensity, not a risk probability. The selected-chain Bayes floor is decoder-independent under the approximate DEM but is not a risk-ratio predictor. This compares declared channel inputs to existing S20 outcomes only.",
        "seconds": time.perf_counter() - started,
        "source_hashes": {
            "runner": digest(Path(__file__).resolve()),
            "chain_bound_helper": digest(HERE / "finite_chain_bound.py"),
            "p1core": digest(P1 / "p1core.py"),
            "p1_calc": digest(P1 / "calc.py"),
            "waveguide_cnot": digest(WG / "src" / "analysis" / "pacer_cnot_surgery.py"),
            "waveguide_continuous": digest(WG / "src" / "analysis" / "pacer_continuous.py"),
            "waveguide_fast_calibrated": digest(WG / "src" / "analysis" / "pacer_fast_calibrated.py"),
        },
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "model_conditions"}, indent=2))
    print(json.dumps([{"distance": x["distance"], "tau": x["tau_rounds"], "q_phi": x["q_phi"],
                       "Qhold_over_Qbase": x["predicted_q_total_hold_over_base"],
                       "actual_hold_over_base": x["actual_s20_total_hold_over_base"],
                       "sign_match": x["q_total_sign_matches_s20"]} for x in all_output], indent=2))


if __name__ == "__main__":
    main()
