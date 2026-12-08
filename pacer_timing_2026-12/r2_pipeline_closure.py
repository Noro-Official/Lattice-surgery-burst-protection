"""R2 pipeline closure: can the current runner reproduce S20 once its two known contract differences are removed?

B1 found that the current runner (re-implementation) and the December s20_run.py disagree on the original S20 d=9
events. Two differences were found in the code on 2026-12-08:

  amplitude   the re-implementation starts the burst at the P1 channel value in the onset round (the first round of
              the ~5-round ramp); S20's freeze and the December S11-C/S12/S16 code use the plateau value, read 10 rounds
              after an onset at round 0, then decay it exp(-t/TAU) from the onset.
  background  the re-implementation uses p = 1e-3; the December s12/s15/s16 run scripts hard-code P_BG = 3e-4
              (s20_run.py itself is not in the December archive, so this is inferred for S20).

Arms (B1 is the fourth corner: onset amplitude, p = 1e-3):
  plateau_bg1e3   plateau amplitude, p = 1e-3
  onset_bg3e4     onset amplitude,   p = 3e-4
  plateau_bg3e4   plateau amplitude, p = 3e-4   (closure arm: should reproduce S20)

The numerical code is the unchanged, hash-pinned s20_grid_validation runner. For each arm this driver only
(1) points the runner at arm-specific prediction, outcome, checkpoint and model-cache paths, (2) sets the background
probability used to build the circuits and decoders, and (3) for plateau arms replaces the amplitude read in
finite_distance_crossover.event_channels; the exponential envelope and the q_phi dephasing tail are copied unchanged.

Order: --arm A --mode predict, --arm A --mode outcomes for each arm, then --mode summary.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import s20_grid_validation as grid

upstream = grid.upstream
fdc = upstream.fdc
p = upstream.p

HERE = Path(__file__).resolve().parent
FREEZE_PATH = HERE / "R2_PIPELINE_CLOSURE_FREEZE.json"
B1_RESULT = HERE / "results" / "b1_s20_bank_bridge.json"
SUMMARY_PATH = HERE / "results" / "r2_pipeline_closure_summary.json"
PLATEAU_ROW = 10
ARMS = {
    "plateau_bg1e3": ("plateau", 1e-3),
    "onset_bg3e4": ("onset", 3e-4),
    "plateau_bg3e4": ("plateau", 3e-4),
}


def plateau_event_channels(model: dict, x0: np.ndarray, onset: int, tau: int, q_phi: float) -> tuple:
    """finite_distance_crossover.event_channels with the S20 plateau amplitude instead of the onset-round value."""
    P = model["P"]
    lay = P["layout"]
    n_sites = len(lay.site_ids)
    weak = np.zeros(n_sites, dtype=bool)
    weak[len(lay.data_ids):] = True
    # S20 / S11-C convention: the plateau excess U is the channel 10 rounds after an onset at round 0.
    from_zero = p.channels(P, x0, weak, 0)
    rows = np.arange(P["R"] + 1)
    elapsed = np.maximum(rows - int(onset), 0)
    envelope = np.where(rows >= int(onset), np.exp(-elapsed / float(tau)), 0.0)
    ch = [np.zeros_like(a) for a in from_zero]
    for j, arr in enumerate(from_zero):
        ch[j][int(onset):] = arr[PLATEAU_ROW][None, ...] * envelope[int(onset):].reshape((-1,) + (1,) * (arr.ndim - 1))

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


def arm_paths(arm: str) -> dict:
    return {
        "prediction": HERE / "results" / f"r2_{arm}_prediction.json",
        "outcome": HERE / "results" / f"r2_{arm}.json",
        "checkpoint": HERE / "cache" / f"r2_{arm}_checkpoint.json",
        # Model pickles are keyed by schedule only, so each background needs its own cache folder.
        "models": upstream.MODEL_CACHE if ARMS[arm][1] == 1e-3 else HERE / "cache" / f"r2_models_bg{ARMS[arm][1]:g}",
    }


def configure(arm: str) -> None:
    paths = arm_paths(arm)
    grid.FREEZE_PATH = FREEZE_PATH
    grid.PREDICTION_PATH = paths["prediction"]
    grid.OUTCOME_PATH = paths["outcome"]
    grid.CHECKPOINT_PATH = paths["checkpoint"]
    upstream.MODEL_CACHE = paths["models"]


def apply_arm(arm: str) -> None:
    amplitude, background = ARMS[arm]
    fdc.P_BG = background
    p.P_BG = background
    fdc.event_channels = plateau_event_channels if amplitude == "plateau" else fdc.event_channels


def verify(freeze_only: bool = False) -> tuple[dict, dict | None]:
    if freeze_only:
        return json.loads(FREEZE_PATH.read_text(encoding="utf-8")), None
    freeze, context = grid.verify_freeze()
    driver_hash = grid.sha256(Path(__file__).resolve())
    if freeze["source_hashes"].get("study_driver") != driver_hash:
        raise RuntimeError("Study driver hash differs from the R2 freeze")
    return freeze, context


def summary() -> None:
    freeze, _ = verify(freeze_only=True)
    driver_hash = grid.sha256(Path(__file__).resolve())
    if freeze["source_hashes"].get("study_driver") != driver_hash:
        raise RuntimeError("Study driver hash differs from the R2 freeze")
    cid = "tau30_q020"
    rows = {}
    b1 = json.loads(B1_RESULT.read_text(encoding="utf-8"))
    rows["onset_bg1e3 (B1)"] = b1["grid"][cid]
    for arm in ARMS:
        rows[arm] = json.loads(arm_paths(arm)["outcome"].read_text(encoding="utf-8"))["grid"][cid]
    table = {}
    for name, cell in rows.items():
        a = cell["aggregate"]
        table[name] = {
            "base_failure_rate": a["base_failure_rate"],
            "hold_over_base": a["hold50_over_base"],
            "ratio_95pct": a["paired_event_bootstrap_ratio_95pct"],
            "Z_ratio": cell["basis"]["Z"]["hold50_over_base"],
            "X_ratio": cell["basis"]["X"]["hold50_over_base"],
        }
    rule = freeze["analysis"]["closure_rule"]
    c = table["plateau_bg3e4"]
    s20 = freeze["s20_reference"]
    includes_s20 = c["ratio_95pct"][0] <= s20["hold_over_base"] <= c["ratio_95pct"][1]
    base_close = abs(np.log(c["base_failure_rate"] / s20["base_failure_rate"])) <= np.log(1.5)
    closure = "reproduced" if (includes_s20 and base_close) else "not_reproduced"
    out = {
        "study_id": freeze["study_id"],
        "freeze_sha256": grid.sha256(FREEZE_PATH),
        "cell": cid,
        "arms": table,
        "closure_rule": rule,
        "closure_arm_interval_includes_s20": bool(includes_s20),
        "closure_arm_base_rate_within_1p5x_of_s20": bool(base_close),
        "closure": closure,
    }
    grid.atomic_json(SUMMARY_PATH, out)
    print(json.dumps(out, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("predict", "outcomes", "summary"), required=True)
    parser.add_argument("--arm", choices=tuple(ARMS))
    args = parser.parse_args()
    if args.mode == "summary":
        summary()
        return
    if not args.arm:
        raise SystemExit("--arm is required for predict and outcomes")
    configure(args.arm)
    freeze, context = verify()
    apply_arm(args.arm)
    if args.mode == "predict":
        grid.predict(freeze, context)
        return
    result = grid.outcomes(freeze, context)
    result["arm"] = {"name": args.arm, "amplitude": ARMS[args.arm][0], "background_probability": ARMS[args.arm][1]}
    result["study_driver"] = {
        "path": Path(__file__).name,
        "sha256": grid.sha256(Path(__file__).resolve()),
        "role": "per-arm paths, background and burst-amplitude read; numerical sampling is the pinned grid runner",
    }
    grid.atomic_json(arm_paths(args.arm)["outcome"], result)
    print(json.dumps({k: result[k] for k in ("study_id", "status", "events", "total_logical_trajectories", "summary", "arm")}, indent=2))


if __name__ == "__main__":
    main()
