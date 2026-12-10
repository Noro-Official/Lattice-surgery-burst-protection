"""Plateau-amplitude follow-ups after R2 closed the S20 pipeline comparison.

R2 (preregistered, results commit 6106869c) showed that the pinned grid runner reproduces S20 once the burst is read
at its plateau, and that with the plateau burst the hold helps at the field-standard background p = 1e-3
(d=9, tau 30, q_phi 0.02: 0.41 [0.24, 0.70]). Two studies follow:

  bq1p   BQ1 repeated with the plateau burst: d=9, BAQIS-measured recovery times (21, 36 rounds), q_phi 0/0.01/0.02,
         background 1e-3, the same 64 events as BQ1 (paired with it).
  d13p   distance 13 with the plateau burst at background 1e-3: tau 30, q_phi 0.02 and 0.05, fresh banks. Tests
         whether the d=13 always-hold benefit (S20 d=13 0.0066, S21/S22, all at 3e-4) holds at p = 1e-3.

The numerical code is the unchanged, hash-pinned s20_grid_validation runner. This driver (1) points it at
study-specific paths, (2) sets background 1e-3, (3) uses r2_pipeline_closure.plateau_event_channels (hash pinned in
the freeze), and (4) for d13p sets distance 13, merges of 13 rounds and onset round 12 (S20 convention: onset d-1).

Order per study: --study S --mode predict, then --study S --mode outcomes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import r2_pipeline_closure as r2

grid = r2.grid
upstream = r2.upstream
fdc = r2.fdc
p = r2.p

HERE = Path(__file__).resolve().parent
BACKGROUND = 1e-3
STUDIES = {
    "bq1p": {"freeze": "BQ1P_BAQIS_PLATEAU_FREEZE.json", "distance": 9},
    "d13p": {"freeze": "D13P_PLATEAU_BG1E3_FREEZE.json", "distance": 13},
}


def configure(study: str) -> None:
    grid.FREEZE_PATH = HERE / STUDIES[study]["freeze"]
    grid.PREDICTION_PATH = HERE / "results" / f"{study}_prediction.json"
    grid.OUTCOME_PATH = HERE / "results" / f"{study}.json"
    grid.CHECKPOINT_PATH = HERE / "cache" / f"{study}_checkpoint.json"
    # Model pickles are keyed by schedule and distance; background 1e-3 matches the default cache.
    upstream.MODEL_CACHE = HERE / "cache" / "s20_crossover_followup_models"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", choices=tuple(STUDIES), required=True)
    parser.add_argument("--mode", choices=("predict", "outcomes"), required=True)
    args = parser.parse_args()
    configure(args.study)
    freeze, context = grid.verify_freeze()
    hashes = freeze["source_hashes"]
    if hashes.get("study_driver") != grid.sha256(Path(__file__).resolve()):
        raise RuntimeError("Study driver hash differs from the freeze")
    if hashes.get("plateau_channels_module") != grid.sha256(Path(r2.__file__).resolve()):
        raise RuntimeError("r2_pipeline_closure.py hash differs from the freeze")

    d = STUDIES[args.study]["distance"]
    if int(freeze["circuit"]["distance"]) != d or int(freeze["circuit"]["onset_round"]) != d - 1:
        raise RuntimeError("Freeze circuit does not match the study distance")
    base = context["base"]
    base["distance"] = d
    base["base_zz_rounds"] = d
    base["hold_extra_zz_rounds"] = 50
    base["onset_round"] = d - 1
    base["background_probability"] = BACKGROUND
    fdc.P_BG = BACKGROUND
    p.P_BG = BACKGROUND
    fdc.event_channels = r2.plateau_event_channels

    if args.mode == "predict":
        grid.predict(freeze, context)
        return
    result = grid.outcomes(freeze, context)
    result["study_settings"] = {"study": args.study, "distance": d, "background_probability": BACKGROUND,
                                "amplitude": "plateau (row 10 from onset 0)", "onset_round": d - 1}
    result["study_driver"] = {
        "path": Path(__file__).name,
        "sha256": grid.sha256(Path(__file__).resolve()),
        "role": "paths, distance, background and plateau amplitude; numerical sampling is the pinned grid runner",
    }
    grid.atomic_json(grid.OUTCOME_PATH, result)
    print(json.dumps({k: result[k] for k in ("study_id", "status", "events", "total_logical_trajectories", "summary",
                                              "study_settings")}, indent=2))


if __name__ == "__main__":
    main()
