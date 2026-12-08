"""F1: severity-stratified replication of the d=9, q_phi=0.02 hold result.

The numerical prediction and outcome code is the unchanged, hash-pinned
``s20_grid_validation`` runner. This driver points it at the F1 freeze and,
before any logical outcome is sampled, writes the pre-outcome dose strata
(terciles of the simulator dose x0.max() over the new event bank).

Order: --mode predict  ->  --mode strata  ->  --mode outcomes  ->  f1_stratified_analysis.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import s20_grid_validation as grid

HERE = Path(__file__).resolve().parent
FREEZE_PATH = HERE / "F1_SEVERITY_REPLICATION_FREEZE.json"
PREDICTION_PATH = HERE / "results" / "f1_severity_replication_prediction.json"
STRATA_PATH = HERE / "results" / "f1_dose_strata.json"
OUTCOME_PATH = HERE / "results" / "f1_severity_replication.json"
CHECKPOINT_PATH = HERE / "cache" / "f1_severity_replication_checkpoint.json"


def configure_runner() -> None:
    grid.FREEZE_PATH = FREEZE_PATH
    grid.PREDICTION_PATH = PREDICTION_PATH
    grid.OUTCOME_PATH = OUTCOME_PATH
    grid.CHECKPOINT_PATH = CHECKPOINT_PATH


def write_strata(freeze: dict, context: dict) -> None:
    if OUTCOME_PATH.exists() or CHECKPOINT_PATH.exists():
        raise RuntimeError("Outcomes already started; strata must be written before any outcome sampling")
    xs, labels, _ = grid.grid_event_bank(freeze, context["base"])
    dose = np.asarray([float(np.max(x)) for x in xs])
    order = sorted(range(len(dose)), key=lambda i: (dose[i], i))
    n = len(order)
    cuts = [0, n // 3, 2 * n // 3, n]
    names = ["low", "middle", "high"]
    strata = {}
    for k, name in enumerate(names):
        for i in order[cuts[k]:cuts[k + 1]]:
            strata[i] = name
    data = {
        "study_id": freeze["study_id"],
        "freeze_sha256": context["freeze_sha256"],
        "dose_definition": freeze["stratification"]["dose"],
        "events": n,
        "event_dose": [float(v) for v in dose],
        "event_bank_seed": [int(v) for v in labels],
        "event_stratum": [strata[i] for i in range(n)],
        "stratum_sizes": {name: cuts[k + 1] - cuts[k] for k, name in enumerate(names)},
        "stratum_dose_ranges": {
            name: [float(dose[order[cuts[k]]]), float(dose[order[cuts[k + 1] - 1]])]
            for k, name in enumerate(names)
        },
        "status": "written_before_any_logical_outcome_sampling",
    }
    grid.atomic_json(STRATA_PATH, data)
    print(json.dumps({k: data[k] for k in ("events", "stratum_sizes", "stratum_dose_ranges")}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("predict", "strata", "outcomes"), required=True)
    args = parser.parse_args()
    configure_runner()
    freeze, context = grid.verify_freeze()
    driver_hash = grid.sha256(Path(__file__).resolve())
    if freeze["source_hashes"].get("study_driver") != driver_hash:
        raise RuntimeError("Study driver hash differs from the F1 freeze")
    analysis_hash = grid.sha256(HERE / "f1_stratified_analysis.py")
    if freeze["source_hashes"].get("stratified_analysis") != analysis_hash:
        raise RuntimeError("Stratified analysis hash differs from the F1 freeze")
    if args.mode == "predict":
        grid.predict(freeze, context)
        return
    if args.mode == "strata":
        write_strata(freeze, context)
        return
    if not STRATA_PATH.exists():
        raise RuntimeError("Write the dose strata (--mode strata) before sampling outcomes")
    result = grid.outcomes(freeze, context)
    result["study_driver"] = {
        "path": Path(__file__).name,
        "sha256": driver_hash,
        "role": "path configuration, pre-outcome dose strata, provenance; numerical code is the pinned grid runner",
    }
    grid.atomic_json(OUTCOME_PATH, result)
    print(json.dumps({"study_id": result["study_id"], "status": result["status"],
                      "events": result["events"], "summary": result["summary"]}, indent=2))


if __name__ == "__main__":
    main()
