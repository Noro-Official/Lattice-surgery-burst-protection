"""Fresh-bank d=9 follow-up of the finite-distance Q crossover proxy.

Use `--mode predict` first. Only after the prediction JSON is written should
`--mode outcomes` sample the frozen D0C logical outcomes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import finite_distance_crossover as fdc  # noqa: E402
import p1core as p  # noqa: E402
from src.analysis import pacer_fast_runtime as fr  # noqa: E402

FREEZE_PATH = HERE / "S20_FOLLOWUP_FREEZE.json"
PREDICTION_PATH = HERE / "results" / "s20_crossover_followup_prediction.json"
OUTCOME_PATH = HERE / "results" / "s20_crossover_followup.json"
CHECKPOINT_PATH = HERE / "cache" / "s20_crossover_followup_checkpoint.json"
MODEL_CACHE = HERE / "cache" / "s20_crossover_followup_models"
READOUT_CACHE = HERE / "cache" / "finite_distance_crossover"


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


def verify_freeze() -> dict:
    freeze = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    # Expand the human-readable nested freeze into internal runner aliases.
    circuit = freeze["circuit"]
    burst = freeze["burst_channel"]
    sampling = freeze["logical_sampling"]
    analysis = freeze["analysis"]
    freeze["distance"] = circuit["distance"]
    freeze["background_probability"] = circuit["background_probability"]
    freeze["base_zz_rounds"] = circuit["base_schedule"]["zz"]
    freeze["hold_extra_zz_rounds"] = circuit["hold_schedule"]["zz"] - circuit["base_schedule"]["zz"]
    freeze["onset_round"] = circuit["onset_round"]
    freeze["tau_rounds"] = burst["t1_tau_rounds"]
    freeze["q_phi"] = burst["q_phi"]
    freeze["shots_per_event_basis_action"] = sampling["shots_per_event_basis_action"]
    freeze["trajectory_seed_base"] = sampling["trajectory_seed_base"]
    freeze["bootstrap_replicates"] = analysis["bootstrap_replicates"]
    freeze["bootstrap_seed"] = analysis["bootstrap_seed"]
    wg = fdc.WG
    commit = subprocess.check_output(["git", "-C", str(wg), "rev-parse", "HEAD"], text=True).strip()
    if commit != freeze["waveguide_commit"]:
        raise RuntimeError(f"Waveguide pin mismatch: {commit}")
    if sha256(fdc.SOURCE_ZIP).lower() != freeze["source_archive_sha256"]:
        raise RuntimeError("PACER December archive hash mismatch")
    source_paths = {
        "runner": Path(__file__).resolve(),
        "finite_distance_runner": HERE / "finite_distance_crossover.py",
        "p1core": fdc.P1 / "p1core.py",
        "p1_calc": fdc.P1 / "calc.py",
        "waveguide_cnot": wg / "src" / "analysis" / "pacer_cnot_surgery.py",
        "waveguide_continuous": wg / "src" / "analysis" / "pacer_continuous.py",
        "waveguide_fast_calibrated": wg / "src" / "analysis" / "pacer_fast_calibrated.py",
        "waveguide_fast_runtime": wg / "src" / "analysis" / "pacer_fast_runtime.py",
        "waveguide_surgery_continuous": wg / "src" / "analysis" / "pacer_surgery_continuous.py",
        "waveguide_readout_model": wg / "src" / "analysis" / "pacer_readout_model.py",
    }
    actual_hashes = {name: sha256(path) for name, path in source_paths.items()}
    if actual_hashes != freeze["source_hashes"]:
        raise RuntimeError("Runner/source hash mismatch with the frozen follow-up")
    cache_hashes = {
        name: sha256(READOUT_CACHE / name)
        for name in freeze["readout_cache_sha256"]
    }
    if cache_hashes != freeze["readout_cache_sha256"]:
        raise RuntimeError("Readout cache hash mismatch")
    p.CACHE = READOUT_CACHE
    p.P_BG = float(freeze["background_probability"])
    _ = p.physics()
    return freeze


def event_bank(freeze: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    d = int(freeze["distance"])
    xs, labels, meta = [], [], []
    for spec in freeze["event_banks"]:
        bank = p.sample_events(d, int(spec["events"]), int(spec["seed"]), (0, 0))
        x0 = np.asarray(bank["x0"], float)
        xs.extend(x0)
        labels.extend([int(spec["seed"])] * len(x0))
        meta.append({
            "seed": int(spec["seed"]), "events": len(x0),
            "xy_mm": np.asarray(bank["xy"], float).tolist(),
            "energy_keV": np.asarray(bank["energy_keV"], float).tolist(),
        })
    xs = np.asarray(xs, float)
    h = hashlib.sha256()
    h.update(str(xs.shape).encode())
    h.update(xs.dtype.str.encode())
    h.update(np.ascontiguousarray(xs).tobytes())
    h.update(np.asarray(labels, dtype=np.int64).tobytes())
    return xs, np.asarray(labels, dtype=np.int64), {"sha256": h.hexdigest(), "banks": meta}


def cached_build(P: dict, clean_template):
    """Persist fast calibrated tables by the full asymmetric ZZ/XX schedule."""
    MODEL_CACHE.mkdir(parents=True, exist_ok=True)
    sch = P["sch"]
    path = MODEL_CACHE / (
        f"fast_{P['mode']}_d{P['d']}_pre{sch['pre']}_zz{sch['t_zz']}"
        f"_xx{sch['t_xx']}_gap{sch['gap']}_post{sch['post']}.pkl"
    )
    if path.exists():
        return pickle.loads(path.read_bytes())
    result = _ORIGINAL_FC_BUILD(P, clean_template)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(pickle.dumps(result, protocol=pickle.HIGHEST_PROTOCOL))
    tmp.replace(path)
    return result


_ORIGINAL_FC_BUILD = fdc.fc.build


def prepare_models(freeze: dict) -> dict:
    fdc.fc.build = cached_build
    d = int(freeze["distance"])
    tzz_base = int(freeze["base_zz_rounds"])
    tzz_hold = tzz_base + int(freeze["hold_extra_zz_rounds"])
    models = {}
    for basis in ("Z", "X"):
        for action, tzz in (("base", tzz_base), ("hold50", tzz_hold)):
            models[(basis, action)] = fdc.prepare(basis, d, tzz, d)
            models[(basis, action)]["FT"] = fr.fill_tables(
                models[(basis, action)]["P"], models[(basis, action)]["C"]
            )
    return models


def q_for_event(model: dict, x0: np.ndarray, freeze: dict) -> dict:
    ch = fdc.event_channels(
        model, x0, int(freeze["onset_round"]), int(freeze["tau_rounds"]), float(freeze["q_phi"])
    )
    pe = fdc.fc.edge_probabilities(model["C"], *ch[:5], 0.5 * (ch[5] + ch[6]))
    lam = fdc.calc.logodds(pe)
    q = fdc.calc.intensity(model["gs"], lam, model["lam0"], dec_dist=model["d0_dist"])
    return {"Q_any": float(q["Q_any"]), "Q_by_observable": [float(v) for v in q["Q"]]}


def paired_ratio_ci(base: np.ndarray, hold: np.ndarray, draws: np.ndarray) -> list[float]:
    den = base[draws].sum(axis=1)
    ratios = np.divide(hold[draws].sum(axis=1), den, out=np.full(len(den), np.inf), where=den > 0)
    return [float(v) for v in np.quantile(ratios[np.isfinite(ratios)], [0.025, 0.975])]


def predict(freeze: dict) -> dict:
    xs, labels, event_meta = event_bank(freeze)
    models = prepare_models(freeze)
    rows = []
    for i, x0 in enumerate(xs):
        row = {"event_index": i, "bank_seed": int(labels[i]), "q": {}}
        for basis in ("Z", "X"):
            row["q"][basis] = {}
            for action in ("base", "hold50"):
                row["q"][basis][action] = q_for_event(models[(basis, action)], x0, freeze)
        rows.append(row)
        if (i + 1) % 8 == 0:
            print(f"prediction event {i + 1}/{len(xs)}", flush=True)
    n = len(rows)
    draws = np.random.default_rng(int(freeze["bootstrap_seed"])).integers(
        0, n, size=(int(freeze["bootstrap_replicates"]), n)
    )
    basis_out = {}
    for basis in ("Z", "X"):
        b = np.asarray([r["q"][basis]["base"]["Q_any"] for r in rows])
        h = np.asarray([r["q"][basis]["hold50"]["Q_any"] for r in rows])
        basis_out[basis] = {
            "Q_base_sum": float(b.sum()), "Q_hold50_sum": float(h.sum()),
            "Q_hold50_over_base": float(h.sum() / b.sum()),
            "Q_ratio_paired_event_bootstrap_95pct": paired_ratio_ci(b, h, draws),
        }
    btotal = np.asarray([
        sum(r["q"][basis]["base"]["Q_any"] for basis in ("Z", "X")) for r in rows
    ])
    htotal = np.asarray([
        sum(r["q"][basis]["hold50"]["Q_any"] for basis in ("Z", "X")) for r in rows
    ])
    result = {
        "study_id": freeze["study_id"], "status": "frozen_prediction_before_logical_sampling",
        "freeze_sha256": sha256(FREEZE_PATH), "event_bank": event_meta,
        "distance": freeze["distance"], "tau_rounds": freeze["tau_rounds"], "q_phi": freeze["q_phi"],
        "events": n, "basis": basis_out,
        "Q_total_base_sum": float(btotal.sum()), "Q_total_hold50_sum": float(htotal.sum()),
        "Q_total_hold50_over_base": float(htotal.sum() / btotal.sum()),
        "Q_total_ratio_paired_event_bootstrap_95pct": paired_ratio_ci(btotal, htotal, draws),
        "Q_predicts_aggregate_hold_benefit": bool(htotal.sum() < btotal.sum()),
        "event_records": rows,
        "source_hashes": freeze["source_hashes"],
    }
    atomic_json(PREDICTION_PATH, result)
    print(json.dumps({k: v for k, v in result.items() if k != "event_records"}, indent=2))
    return result


def outcomes(freeze: dict) -> dict:
    if not PREDICTION_PATH.is_file():
        raise RuntimeError("Run --mode predict and freeze its output before sampling outcomes")
    prediction_bytes = PREDICTION_PATH.read_bytes()
    prediction = json.loads(prediction_bytes)
    prediction_hash = hashlib.sha256(prediction_bytes).hexdigest()
    if prediction["freeze_sha256"] != sha256(FREEZE_PATH):
        raise RuntimeError("Prediction was made under a different freeze")
    if prediction["status"] != "frozen_prediction_before_logical_sampling":
        raise RuntimeError("Prediction file has unexpected status")

    xs, labels, event_meta = event_bank(freeze)
    if event_meta != prediction["event_bank"]:
        raise RuntimeError("Regenerated event bank differs from frozen prediction")
    models = prepare_models(freeze)
    identity = {
        "freeze_sha256": sha256(FREEZE_PATH),
        "prediction_sha256": prediction_hash,
        "event_bank_sha256": event_meta["sha256"],
        "source_hashes": freeze["source_hashes"],
    }
    checkpoint = {"identity": identity, "records": []}
    if CHECKPOINT_PATH.exists():
        old = json.loads(CHECKPOINT_PATH.read_text(encoding="utf-8"))
        if old.get("identity") != identity:
            raise RuntimeError("Outcome checkpoint identity mismatch")
        checkpoint = old
    records = checkpoint["records"]
    shots = int(freeze["shots_per_event_basis_action"])
    for i in range(len(records), len(xs)):
        row = {"event_index": i, "bank_seed": int(labels[i]), "basis": {}}
        for basis in ("Z", "X"):
            sample_seed = p.task_seed(int(freeze["trajectory_seed_base"]), freeze["study_id"], i, basis)
            row["basis"][basis] = {}
            for action in ("base", "hold50"):
                model = models[(basis, action)]
                ch = fdc.event_channels(
                    model, xs[i], int(freeze["onset_round"]), int(freeze["tau_rounds"]), float(freeze["q_phi"])
                )
                bins = p.run_trajectories(
                    model["P"], model["C"], model["FT"], ch, shots, sample_seed, decoders=("D0C",)
                )["D0C"]
                row["basis"][basis][action] = {
                    "failure_bitmask_counts": bins,
                    "any_output_failures": int(sum(bins[1:])),
                    "shots": shots,
                    "trajectory_seed": sample_seed,
                }
        records.append(row)
        checkpoint["records"] = records
        atomic_json(CHECKPOINT_PATH, checkpoint)
        if (i + 1) % 2 == 0 or i + 1 == len(xs):
            print(f"logical outcomes event {i + 1}/{len(xs)}", flush=True)

    n = len(records)
    boot_n = int(freeze["bootstrap_replicates"])
    draws = np.random.default_rng(int(freeze["bootstrap_seed"])).integers(0, n, size=(boot_n, n))
    result_basis = {}
    for basis in ("Z", "X"):
        b = np.asarray([r["basis"][basis]["base"]["any_output_failures"] for r in records], dtype=float)
        h = np.asarray([r["basis"][basis]["hold50"]["any_output_failures"] for r in records], dtype=float)
        result_basis[basis] = {
            "base_failure_rate": float(b.sum() / (n * shots)),
            "hold50_failure_rate": float(h.sum() / (n * shots)),
            "hold50_over_base": float(h.sum() / b.sum()) if b.sum() else None,
            "paired_event_bootstrap_ratio_95pct": paired_ratio_ci(b, h, draws),
            "base_event_failures": b.astype(int).tolist(),
            "hold50_event_failures": h.astype(int).tolist(),
        }
    base_total = np.asarray([
        sum(r["basis"][b]["base"]["any_output_failures"] for b in ("Z", "X")) for r in records
    ], dtype=float)
    hold_total = np.asarray([
        sum(r["basis"][b]["hold50"]["any_output_failures"] for b in ("Z", "X")) for r in records
    ], dtype=float)
    pred_ratio = float(prediction["Q_total_hold50_over_base"])
    actual_ratio = float(hold_total.sum() / base_total.sum()) if base_total.sum() else None
    result = {
        "study_id": freeze["study_id"], "status": "completed_fresh_bank_D0C_outcomes",
        "freeze_sha256": identity["freeze_sha256"], "prediction_sha256": prediction_hash,
        "event_bank": event_meta, "events": n,
        "shots_per_event_basis_action": shots,
        "decoder": freeze["decoder"], "basis": result_basis,
        "aggregate": {
            "base_failure_rate": float(base_total.sum() / (2 * n * shots)),
            "hold50_failure_rate": float(hold_total.sum() / (2 * n * shots)),
            "hold50_over_base": actual_ratio,
            "paired_event_bootstrap_ratio_95pct": paired_ratio_ci(base_total, hold_total, draws),
            "paired_event_bootstrap_difference_95pct": [
                float(v) for v in np.quantile(
                    (hold_total[draws] - base_total[draws]).sum(axis=1) / (2 * n * shots), [0.025, 0.975]
                )
            ],
            "Q_prediction_ratio": pred_ratio,
            "Q_predicted_hold_benefit": bool(pred_ratio < 1),
            "D0C_observed_hold_benefit": bool(actual_ratio < 1) if actual_ratio is not None else None,
            "Q_sign_matches_D0C": bool((pred_ratio < 1) == (actual_ratio < 1)) if actual_ratio is not None else None,
        },
        "event_records": records,
        "source_hashes": freeze["source_hashes"],
        "limits": [
            "The q_phi=0.075 point was chosen after seeing the earlier S20 crossover and Q miss; this is fresh-event validation, not blind condition selection.",
            "The result is a P1 model simulation with D0C, not hardware data.",
            "The no-fit Q proxy is compared with one fresh bank at one new q_phi point; this does not establish calibration or a general crossover law."
        ],
    }
    atomic_json(OUTCOME_PATH, result)
    print(json.dumps({k: v for k, v in result.items() if k != "event_records"}, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("predict", "outcomes"), required=True)
    args = parser.parse_args()
    freeze = verify_freeze()
    if args.mode == "predict":
        if OUTCOME_PATH.exists():
            raise RuntimeError("Outcome file already exists; refusing to overwrite completed data")
        predict(freeze)
    else:
        outcomes(freeze)


if __name__ == "__main__":
    main()
