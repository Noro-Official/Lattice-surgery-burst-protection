"""Distance scaling of the plateau-burst hold benefit at background 1e-3 (study DSC).

Context: R2 (d=9, 0.41 [0.24, 0.70]) and D13P (d=13, 0.245 [0.12, 0.57]) both found a hold benefit at tau 30,
q_phi 0.02, plateau burst, p = 1e-3, but their intervals overlap, so no distance trend can be claimed. DSC adds
d = 11 and d = 15 on fresh banks with the same cell, then tests the trend across d = 9, 11, 13, 15.

  d11s   d = 11, tau 30, q_phi 0.02, 64 fresh events, 5,000 shots per event/basis/action.
  d15s   d = 15, tau 30, q_phi 0.02, 64 fresh events, 20,000 shots per event/basis/action.
  trend  frozen trend analysis over R2 plateau_bg1e3 (d=9), d11s, D13P tau30_q020 (d=13) and d15s.

Numerical sampling is the unchanged, hash-pinned s20_grid_validation runner with the same configuration as
p2_plateau_studies (background 1e-3, r2_pipeline_closure.plateau_event_channels, onset round d-1, hold +50).

Order: --study d11s --mode predict, --study d11s --mode outcomes, the same for d15s, then --mode trend.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import r2_pipeline_closure as r2

grid = r2.grid
upstream = r2.upstream
fdc = r2.fdc
p = r2.p

HERE = Path(__file__).resolve().parent
BACKGROUND = 1e-3
CELL = "tau30_q020"
STUDIES = {
    "d11s": {"freeze": "DSC_D11_FREEZE.json", "distance": 11},
    "d15s": {"freeze": "DSC_D15_FREEZE.json", "distance": 15},
}
TREND_FREEZE = "DSC_TREND_FREEZE.json"


def configure(study: str) -> None:
    grid.FREEZE_PATH = HERE / STUDIES[study]["freeze"]
    grid.PREDICTION_PATH = HERE / "results" / f"{study}_prediction.json"
    grid.OUTCOME_PATH = HERE / "results" / f"{study}.json"
    grid.CHECKPOINT_PATH = HERE / "cache" / f"{study}_checkpoint.json"
    upstream.MODEL_CACHE = HERE / "cache" / "s20_crossover_followup_models"


def run_study(study: str, mode: str) -> None:
    configure(study)
    freeze, context = grid.verify_freeze()
    hashes = freeze["source_hashes"]
    if hashes.get("study_driver") != grid.sha256(Path(__file__).resolve()):
        raise RuntimeError("Study driver hash differs from the freeze")
    if hashes.get("plateau_channels_module") != grid.sha256(Path(r2.__file__).resolve()):
        raise RuntimeError("r2_pipeline_closure.py hash differs from the freeze")
    d = STUDIES[study]["distance"]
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
    if mode == "predict":
        grid.predict(freeze, context)
        return
    result = grid.outcomes(freeze, context)
    result["study_settings"] = {"study": study, "distance": d, "background_probability": BACKGROUND,
                                "amplitude": "plateau (row 10 from onset 0)", "onset_round": d - 1}
    result["study_driver"] = {"path": Path(__file__).name, "sha256": grid.sha256(Path(__file__).resolve()),
                              "role": "paths, distance, background and plateau amplitude; sampling is the pinned grid runner"}
    grid.atomic_json(grid.OUTCOME_PATH, result)
    print(json.dumps({k: result[k] for k in ("study_id", "status", "events", "total_logical_trajectories",
                                              "summary", "study_settings")}, indent=2))


def event_counts(path: Path) -> tuple[np.ndarray, np.ndarray]:
    records = json.loads(path.read_text(encoding="utf-8"))["grid"][CELL]["event_records"]
    b = np.zeros(len(records))
    h = np.zeros(len(records))
    for i, r in enumerate(records):
        for basis in ("Z", "X"):
            b[i] += r["basis"][basis]["base"]["any_output_failures"]
            h[i] += r["basis"][basis]["hold50"]["any_output_failures"]
    return b, h


def run_trend() -> None:
    freeze_path = HERE / TREND_FREEZE
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    if freeze["source_hashes"]["study_driver"] != grid.sha256(Path(__file__).resolve()):
        raise RuntimeError("Study driver hash differs from the trend freeze")
    for key, name in (("d11_freeze", STUDIES["d11s"]["freeze"]), ("d15_freeze", STUDIES["d15s"]["freeze"])):
        if freeze["source_hashes"][key] != grid.sha256(HERE / name):
            raise RuntimeError(f"{name} hash differs from the trend freeze")
    inputs = freeze["inputs"]
    for item in inputs:
        if not (HERE / item["path"]).is_file():
            raise RuntimeError(f"Missing input {item['path']}")
    reps = int(freeze["analysis"]["bootstrap_replicates"])
    rng = np.random.default_rng(int(freeze["analysis"]["bootstrap_seed"]))
    ds = np.array([int(item["distance"]) for item in inputs], dtype=float)
    log_ratios = np.full((reps, len(inputs)), np.nan)
    per_distance = []
    for j, item in enumerate(inputs):
        b, h = event_counts(HERE / item["path"])
        draws = rng.integers(0, len(b), size=(reps, len(b)))  # independent banks: independent resampling
        bs, hs = b[draws].sum(axis=1), h[draws].sum(axis=1)
        ok = (bs > 0) & (hs > 0)
        log_ratios[ok, j] = np.log(hs[ok] / bs[ok])
        lo, hi = np.quantile(np.exp(log_ratios[ok, j]), [0.025, 0.975])
        per_distance.append({"distance": int(item["distance"]), "source": item["path"],
                             "base_failures": int(b.sum()), "hold_failures": int(h.sum()),
                             "ratio": float(h.sum() / b.sum()) if b.sum() else None,
                             "ratio_95pct": [float(lo), float(hi)],
                             "replicates_dropped_zero_count": int((~ok).sum())})
    valid = np.all(np.isfinite(log_ratios), axis=1)
    x = ds - ds.mean()
    slopes = (log_ratios[valid] - log_ratios[valid].mean(axis=1, keepdims=True)) @ x / (x @ x)
    point = np.array([np.log(r["ratio"]) for r in per_distance])
    slope_point = float((point - point.mean()) @ x / (x @ x))
    lo, hi = (float(v) for v in np.quantile(slopes, [0.025, 0.975]))
    label = "GROWS" if hi < 0 else ("SHRINKS" if lo > 0 else "UNRESOLVED")
    result = {
        "study_id": freeze["study_id"],
        "trend_freeze_sha256": grid.sha256(freeze_path),
        "per_distance": per_distance,
        "log_ratio_slope_per_unit_distance": slope_point,
        "log_ratio_slope_95pct": [lo, hi],
        "ratio_change_per_two_distance_steps": float(np.exp(2 * slope_point)),
        "replicates_used": int(valid.sum()),
        "label": label,
        "decision_rule": freeze["analysis"]["decision_rule"],
    }
    grid.atomic_json(HERE / "results" / "dsc_trend.json", result)
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", choices=tuple(STUDIES))
    parser.add_argument("--mode", choices=("predict", "outcomes", "trend"), required=True)
    args = parser.parse_args()
    if args.mode == "trend":
        run_trend()
        return
    if not args.study:
        raise SystemExit("--study is required for predict/outcomes")
    run_study(args.study, args.mode)


if __name__ == "__main__":
    main()
