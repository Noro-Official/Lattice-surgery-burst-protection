"""BQ1 BAQIS-parameter scenario: the pinned S20 runner at the burst recovery times measured by Li et al. (arXiv:2402.04245, Nat. Commun. 2025).

The numerical sampler is the unchanged, hash-pinned ``s20_grid_validation``
runner. This driver points it at a separate freeze, prediction, checkpoint,
and result so earlier studies remain immutable.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import s20_grid_validation as grid

HERE = Path(__file__).resolve().parent
FREEZE_PATH = HERE / "BQ1_BAQIS_SCENARIO_FREEZE.json"
PREDICTION_PATH = HERE / "results" / "bq1_baqis_scenario_prediction.json"
OUTCOME_PATH = HERE / "results" / "bq1_baqis_scenario.json"
CHECKPOINT_PATH = HERE / "cache" / "bq1_baqis_scenario_checkpoint.json"


def configure_runner() -> None:
    grid.FREEZE_PATH = FREEZE_PATH
    grid.PREDICTION_PATH = PREDICTION_PATH
    grid.OUTCOME_PATH = OUTCOME_PATH
    grid.CHECKPOINT_PATH = CHECKPOINT_PATH


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("predict", "outcomes"), required=True)
    args = parser.parse_args()
    configure_runner()
    freeze, context = grid.verify_freeze()
    driver_hash = grid.sha256(Path(__file__).resolve())
    if freeze["source_hashes"].get("study_driver") != driver_hash:
        raise RuntimeError("Study driver hash differs from the new freeze")
    if args.mode == "predict":
        grid.predict(freeze, context)
        return
    result = grid.outcomes(freeze, context)
    result["study_driver"] = {
        "path": Path(__file__).name,
        "sha256": driver_hash,
        "role": "path configuration and provenance only; numerical prediction and outcome code is the pinned grid runner",
    }
    grid.atomic_json(OUTCOME_PATH, result)
    print(json.dumps({
        "study_id": result["study_id"],
        "status": result["status"],
        "events": result["events"],
        "total_logical_trajectories": result["total_logical_trajectories"],
        "summary": result["summary"],
        "study_driver": result["study_driver"],
    }, indent=2))


if __name__ == "__main__":
    main()
