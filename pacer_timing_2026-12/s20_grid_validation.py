"""Run the frozen fresh-bank q_phi x T1-duration Q validation grid.

Run ``--mode predict`` first. The prediction JSON is hash-bound before
``--mode outcomes`` is permitted. The grid reuses the pinned S20 circuit
builders but generates a new event bank and fresh logical trajectories.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s20_crossover_followup as upstream  # noqa: E402

FREEZE_PATH = HERE / "S20_GRID_VALIDATION_FREEZE.json"
PREDICTION_PATH = HERE / "results" / "s20_grid_validation_prediction.json"
OUTCOME_PATH = HERE / "results" / "s20_grid_validation.json"
CHECKPOINT_PATH = HERE / "cache" / "s20_grid_validation_checkpoint.json"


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


def verify_freeze() -> tuple[dict, dict]:
    freeze = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    base = upstream.verify_freeze()
    source_hashes = freeze["source_hashes"]
    expected = {
        "grid_runner": sha256(Path(__file__).resolve()),
        "upstream_runner": sha256(Path(upstream.__file__).resolve()),
        "upstream_freeze": sha256(upstream.FREEZE_PATH),
    }
    if expected != {k: source_hashes[k] for k in expected}:
        raise RuntimeError("Grid runner/upstream source hash mismatch with freeze")
    if source_hashes.get("upstream_source_hashes") != base["source_hashes"]:
        raise RuntimeError("Pinned upstream dependency hashes differ from the S20 follow-up")
    freeze_hash = sha256(FREEZE_PATH)
    return freeze, {"base": base, "freeze_sha256": freeze_hash, "source_hashes": source_hashes}


def grid_event_bank(freeze: dict, base: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    event_freeze = dict(base)
    event_freeze["event_banks"] = freeze["event_banks"]
    xs, labels, event_meta = upstream.event_bank(event_freeze)
    if len(xs) != int(freeze["expected_events"]):
        raise RuntimeError(f"Expected {freeze['expected_events']} events, regenerated {len(xs)}")
    return xs, labels, event_meta


def cell_id(tau: int, q_phi: float) -> str:
    return f"tau{int(tau)}_q{int(round(float(q_phi) * 1000)):03d}"


def cells_from_freeze(freeze: dict) -> list[dict]:
    return [
        {"cell_id": cell_id(tau, q_phi), "tau_rounds": int(tau), "q_phi": float(q_phi)}
        for tau in freeze["grid"]["tau_rounds"]
        for q_phi in freeze["grid"]["q_phi"]
    ]


def ratio_interval(base: np.ndarray, hold: np.ndarray, draws: np.ndarray) -> list[float]:
    den = base[draws].sum(axis=1)
    ratios = np.divide(hold[draws].sum(axis=1), den, out=np.full(len(den), np.inf), where=den > 0)
    finite = ratios[np.isfinite(ratios)]
    return [float(v) for v in np.quantile(finite, [0.025, 0.975])]


def ratio_draws(base: np.ndarray, hold: np.ndarray, draws: np.ndarray) -> np.ndarray:
    den = base[draws].sum(axis=1)
    return np.divide(hold[draws].sum(axis=1), den, out=np.full(len(den), np.nan), where=den > 0)


def predict(freeze: dict, context: dict) -> dict:
    if OUTCOME_PATH.exists():
        raise RuntimeError("Outcome file already exists; refusing to replace a completed run")
    xs, labels, event_meta = grid_event_bank(freeze, context["base"])
    models = upstream.prepare_models(context["base"])
    cells = cells_from_freeze(freeze)
    all_records = {}
    draws = np.random.default_rng(int(freeze["analysis"]["bootstrap_seed"])).integers(
        0, len(xs), size=(int(freeze["analysis"]["bootstrap_replicates"]), len(xs))
    )
    summary = {}
    for cell in cells:
        tau, q_phi = cell["tau_rounds"], cell["q_phi"]
        records = []
        event_config = dict(context["base"])
        event_config["tau_rounds"] = tau
        event_config["q_phi"] = q_phi
        for i, x0 in enumerate(xs):
            row = {"event_index": i, "bank_seed": int(labels[i]), "q": {}}
            for basis in ("Z", "X"):
                row["q"][basis] = {}
                for action in ("base", "hold50"):
                    row["q"][basis][action] = upstream.q_for_event(models[(basis, action)], x0, event_config)
            records.append(row)
        all_records[cell["cell_id"]] = records
        basis_results = {}
        for basis in ("Z", "X"):
            b = np.asarray([r["q"][basis]["base"]["Q_any"] for r in records])
            h = np.asarray([r["q"][basis]["hold50"]["Q_any"] for r in records])
            basis_results[basis] = {
                "Q_base_sum": float(b.sum()),
                "Q_hold50_sum": float(h.sum()),
                "Q_hold50_over_base": float(h.sum() / b.sum()),
                "Q_ratio_paired_event_bootstrap_95pct": ratio_interval(b, h, draws),
            }
        btotal = np.asarray([sum(r["q"][b]["base"]["Q_any"] for b in ("Z", "X")) for r in records])
        htotal = np.asarray([sum(r["q"][b]["hold50"]["Q_any"] for b in ("Z", "X")) for r in records])
        summary[cell["cell_id"]] = {
            **cell,
            "basis": basis_results,
            "Q_total_base_sum": float(btotal.sum()),
            "Q_total_hold50_sum": float(htotal.sum()),
            "Q_total_hold50_over_base": float(htotal.sum() / btotal.sum()),
            "Q_total_ratio_paired_event_bootstrap_95pct": ratio_interval(btotal, htotal, draws),
            "Q_predicts_aggregate_hold_benefit": bool(htotal.sum() < btotal.sum()),
        }
    result = {
        "study_id": freeze["study_id"],
        "status": "frozen_grid_predictions_before_logical_sampling",
        "freeze_sha256": context["freeze_sha256"],
        "event_bank": event_meta,
        "events": len(xs),
        "grid": summary,
        "event_records": all_records,
        "source_hashes": context["source_hashes"],
    }
    atomic_json(PREDICTION_PATH, result)
    print(json.dumps({"study_id": result["study_id"], "status": result["status"], "grid": summary}, indent=2))
    return result


def outcomes(freeze: dict, context: dict) -> dict:
    if not PREDICTION_PATH.is_file():
        raise RuntimeError("Run --mode predict and freeze the grid output before sampling outcomes")
    if OUTCOME_PATH.exists():
        raise RuntimeError("Outcome file already exists; refusing to overwrite a completed run")
    prediction_bytes = PREDICTION_PATH.read_bytes()
    prediction = json.loads(prediction_bytes)
    prediction_hash = hashlib.sha256(prediction_bytes).hexdigest()
    if prediction.get("freeze_sha256") != context["freeze_sha256"]:
        raise RuntimeError("Prediction was made under a different freeze")
    if prediction.get("status") != "frozen_grid_predictions_before_logical_sampling":
        raise RuntimeError("Unexpected prediction status")

    xs, labels, event_meta = grid_event_bank(freeze, context["base"])
    if event_meta != prediction["event_bank"]:
        raise RuntimeError("Regenerated event bank differs from frozen prediction")
    models = upstream.prepare_models(context["base"])
    identity = {
        "freeze_sha256": context["freeze_sha256"],
        "prediction_sha256": prediction_hash,
        "event_bank_sha256": event_meta["sha256"],
        "source_hashes": context["source_hashes"],
    }
    checkpoint = {"identity": identity, "records_by_cell": {}}
    if CHECKPOINT_PATH.exists():
        old = json.loads(CHECKPOINT_PATH.read_text(encoding="utf-8"))
        if old.get("identity") != identity:
            raise RuntimeError("Outcome checkpoint identity mismatch")
        checkpoint = old
    rows_by_cell = checkpoint["records_by_cell"]
    cells = cells_from_freeze(freeze)
    shots = int(freeze["logical_sampling"]["shots_per_event_basis_action"])
    for cell in cells:
        cid = cell["cell_id"]
        records = rows_by_cell.setdefault(cid, [])
        if len(records) > len(xs):
            raise RuntimeError(f"Checkpoint has too many records for {cid}")
        tau, q_phi = cell["tau_rounds"], cell["q_phi"]
        event_config = dict(context["base"])
        event_config["tau_rounds"] = tau
        event_config["q_phi"] = q_phi
        for i in range(len(records), len(xs)):
            row = {"event_index": i, "bank_seed": int(labels[i]), "basis": {}}
            for basis in ("Z", "X"):
                sample_seed = upstream.p.task_seed(
                    int(freeze["logical_sampling"]["trajectory_seed_base"]), freeze["study_id"], i, basis
                )
                row["basis"][basis] = {}
                for action in ("base", "hold50"):
                    model = models[(basis, action)]
                    ch = upstream.fdc.event_channels(
                        model, xs[i], int(freeze["circuit"]["onset_round"]), tau, q_phi
                    )
                    bins = upstream.p.run_trajectories(
                        model["P"], model["C"], model["FT"], ch, shots, sample_seed, decoders=("D0C",)
                    )["D0C"]
                    row["basis"][basis][action] = {
                        "failure_bitmask_counts": bins,
                        "any_output_failures": int(sum(bins[1:])),
                        "shots": shots,
                        "trajectory_seed": sample_seed,
                    }
            records.append(row)
            rows_by_cell[cid] = records
            checkpoint["records_by_cell"] = rows_by_cell
            atomic_json(CHECKPOINT_PATH, checkpoint)
            if (i + 1) % 4 == 0 or i + 1 == len(xs):
                print(f"outcomes {cid} event {i + 1}/{len(xs)}", flush=True)

    boot_n = int(freeze["analysis"]["bootstrap_replicates"])
    draws = np.random.default_rng(int(freeze["analysis"]["bootstrap_seed"])).integers(
        0, len(xs), size=(boot_n, len(xs))
    )
    output_grid = {}
    all_cell_predictions = prediction["grid"]
    for cell in cells:
        cid = cell["cell_id"]
        records = rows_by_cell[cid]
        if len(records) != len(xs):
            raise RuntimeError(f"Incomplete checkpoint for {cid}: {len(records)}/{len(xs)}")
        basis_results = {}
        basis_arrays = {}
        for basis in ("Z", "X"):
            b = np.asarray([r["basis"][basis]["base"]["any_output_failures"] for r in records], dtype=float)
            h = np.asarray([r["basis"][basis]["hold50"]["any_output_failures"] for r in records], dtype=float)
            basis_arrays[basis] = (b, h)
            basis_results[basis] = {
                "base_failure_rate": float(b.sum() / (len(xs) * shots)),
                "hold50_failure_rate": float(h.sum() / (len(xs) * shots)),
                "hold50_over_base": float(h.sum() / b.sum()) if b.sum() else None,
                "paired_event_bootstrap_ratio_95pct": ratio_interval(b, h, draws),
            }
        base_total = basis_arrays["Z"][0] + basis_arrays["X"][0]
        hold_total = basis_arrays["Z"][1] + basis_arrays["X"][1]
        pred = all_cell_predictions[cid]
        qbase = np.asarray([
            sum(row["q"][basis]["base"]["Q_any"] for basis in ("Z", "X"))
            for row in prediction["event_records"][cid]
        ], dtype=float)
        qhold = np.asarray([
            sum(row["q"][basis]["hold50"]["Q_any"] for basis in ("Z", "X"))
            for row in prediction["event_records"][cid]
        ], dtype=float)
        obs_boot = ratio_draws(base_total, hold_total, draws)
        q_boot = ratio_draws(qbase, qhold, draws)
        cal_boot = obs_boot / q_boot
        cal_boot = cal_boot[np.isfinite(cal_boot)]
        actual_ratio = float(hold_total.sum() / base_total.sum()) if base_total.sum() else None
        pred_ratio = float(pred["Q_total_hold50_over_base"])
        observed_ci = ratio_interval(base_total, hold_total, draws)
        if actual_ratio is None:
            directional = "undefined_zero_base_failures"
        elif pred_ratio < 1 and observed_ci[1] < 1:
            directional = "resolved_match_benefit"
        elif pred_ratio > 1 and observed_ci[0] > 1:
            directional = "resolved_match_harm"
        elif pred_ratio < 1 and observed_ci[0] > 1:
            directional = "resolved_contradiction"
        elif pred_ratio > 1 and observed_ci[1] < 1:
            directional = "resolved_contradiction"
        else:
            directional = "unresolved"
        output_grid[cid] = {
            **cell,
            "basis": basis_results,
            "aggregate": {
                "base_failure_rate": float(base_total.sum() / (2 * len(xs) * shots)),
                "hold50_failure_rate": float(hold_total.sum() / (2 * len(xs) * shots)),
                "hold50_over_base": actual_ratio,
                "paired_event_bootstrap_ratio_95pct": observed_ci,
                "paired_event_bootstrap_difference_95pct": [
                    float(v) for v in np.quantile(
                        (hold_total[draws] - base_total[draws]).sum(axis=1) / (2 * len(xs) * shots),
                        [0.025, 0.975]
                    )
                ],
                "Q_prediction_ratio": pred_ratio,
                "Q_prediction_ratio_95pct": pred["Q_total_ratio_paired_event_bootstrap_95pct"],
                "observed_over_Q_ratio": actual_ratio / pred_ratio if actual_ratio is not None else None,
                "observed_over_Q_ratio_paired_event_bootstrap_95pct": [
                    float(v) for v in np.quantile(cal_boot, [0.025, 0.975])
                ],
                "Q_predicted_hold_benefit": bool(pred_ratio < 1),
                "D0C_observed_hold_benefit": bool(actual_ratio < 1) if actual_ratio is not None else None,
                "Q_sign_matches_D0C_point": bool((pred_ratio < 1) == (actual_ratio < 1))
                if actual_ratio is not None else None,
                "directional_decision": directional,
                "factor_two_point_magnitude_agreement": bool(
                    0.5 <= (actual_ratio / pred_ratio) <= 2.0
                ) if actual_ratio is not None else None,
            },
            "event_records": records,
        }
    point_matches = [v["aggregate"]["Q_sign_matches_D0C_point"] for v in output_grid.values()]
    resolved = [v["aggregate"]["directional_decision"] for v in output_grid.values()]
    result = {
        "study_id": freeze["study_id"],
        "status": "completed_fresh_bank_grid_D0C_outcomes",
        "freeze_sha256": context["freeze_sha256"],
        "prediction_sha256": prediction_hash,
        "event_bank": event_meta,
        "events": len(xs),
        "shots_per_event_basis_action_cell": shots,
        "total_logical_trajectories": len(xs) * len(cells) * 2 * 2 * shots,
        "decoder": freeze["circuit"]["decoder"],
        "grid": output_grid,
        "summary": {
            "aggregate_point_sign_matches": int(sum(bool(v) for v in point_matches)),
            "aggregate_cells": len(point_matches),
            "resolved_directions": resolved,
            "factor_two_point_magnitude_matches": int(sum(
                bool(v["aggregate"]["factor_two_point_magnitude_agreement"]) for v in output_grid.values()
            )),
        },
        "source_hashes": context["source_hashes"],
        "limits": [
            "The q_phi/tau grid was selected after prior S20 and q_phi=0.075 results were inspected; outcomes use a fresh event bank, but grid selection was not blind.",
            "This is a finite-distance P1 model simulation with D0C decoding, not hardware validation.",
            "Factor-two point agreement is a descriptive frozen check, not evidence of a calibrated logical-risk model.",
        ],
    }
    atomic_json(OUTCOME_PATH, result)
    print(json.dumps({k: v for k, v in result.items() if k != "grid"}, indent=2))
    print(json.dumps({cid: {"Q": v["aggregate"]["Q_prediction_ratio"],
                            "D0C": v["aggregate"]["hold50_over_base"],
                            "D0C_CI": v["aggregate"]["paired_event_bootstrap_ratio_95pct"],
                            "observed_over_Q": v["aggregate"]["observed_over_Q_ratio"],
                            "direction": v["aggregate"]["directional_decision"]}
                      for cid, v in output_grid.items()}, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("predict", "outcomes"), required=True)
    args = parser.parse_args()
    freeze, context = verify_freeze()
    if args.mode == "predict":
        if PREDICTION_PATH.exists():
            raise RuntimeError("Prediction already exists; refusing to replace a frozen prediction")
        predict(freeze, context)
    else:
        outcomes(freeze, context)


if __name__ == "__main__":
    main()
