"""Frozen F1 analysis: hold-minus-base risk by pre-outcome dose tercile.

Reads results/f1_severity_replication.json and results/f1_dose_strata.json.
Writes results/f1_stratified_analysis.json. No outcome-dependent choices.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FREEZE = json.loads((HERE / "F1_SEVERITY_REPLICATION_FREEZE.json").read_text(encoding="utf-8"))
OUT = json.loads((HERE / "results" / "f1_severity_replication.json").read_text(encoding="utf-8"))
STRATA = json.loads((HERE / "results" / "f1_dose_strata.json").read_text(encoding="utf-8"))


def per_event(cell: dict) -> tuple[np.ndarray, np.ndarray, int]:
    recs = sorted(cell["event_records"], key=lambda r: r["event_index"])
    b = np.asarray([sum(r["basis"][k]["base"]["any_output_failures"] for k in ("Z", "X")) for r in recs], float)
    h = np.asarray([sum(r["basis"][k]["hold50"]["any_output_failures"] for k in ("Z", "X")) for r in recs], float)
    shots = 2 * int(recs[0]["basis"]["Z"]["base"]["shots"])
    return b, h, shots


def summarize(b, h, shots, idx, draws_rng, reps):
    bb, hh = b[idx], h[idx]
    n = len(idx)
    draws = draws_rng.integers(0, n, size=(reps, n))
    diff = (hh[draws].sum(1) - bb[draws].sum(1)) / (n * shots)
    den = bb[draws].sum(1)
    ratio = np.divide(hh[draws].sum(1), den, out=np.full(reps, np.nan), where=den > 0)
    return {
        "events": int(n),
        "base_risk": float(bb.sum() / (n * shots)),
        "hold_risk": float(hh.sum() / (n * shots)),
        "risk_difference_hold_minus_base": float((hh.sum() - bb.sum()) / (n * shots)),
        "risk_difference_95": [float(v) for v in np.quantile(diff, [0.025, 0.975])],
        "ratio_hold_over_base": float(hh.sum() / bb.sum()) if bb.sum() > 0 else None,
        "ratio_95": [float(v) for v in np.nanquantile(ratio, [0.025, 0.975])],
    }


def decide(s):
    lo, hi = s["risk_difference_95"]
    return "harm" if lo > 0 else ("benefit" if hi < 0 else "unresolved")


def main() -> None:
    a = FREEZE["analysis"]
    reps, seed = int(a["bootstrap_replicates"]), int(a["stratified_bootstrap_seed"])
    strata = np.asarray(STRATA["event_stratum"])
    result = {"study_id": FREEZE["study_id"], "cells": {}}
    for cid, cell in OUT["grid"].items():
        b, h, shots = per_event(cell)
        rng = np.random.default_rng(seed)
        row = {"all": summarize(b, h, shots, np.arange(len(b)), rng, reps)}
        for name in ("low", "middle", "high"):
            row[name] = summarize(b, h, shots, np.flatnonzero(strata == name), rng, reps)
        for k in row:
            row[k]["decision"] = decide(row[k])
        result["cells"][cid] = row
    p = result["cells"][a["primary_cell"]]
    result["primary"] = {
        "cell": a["primary_cell"],
        "H1_low_tercile_harm": p["low"]["decision"] == "harm",
        "H2_high_tercile_benefit": p["high"]["decision"] == "benefit",
        "consequence": a["consequence_rule"],
    }
    path = HERE / "results" / "f1_stratified_analysis.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["primary"], indent=2))
    for cid, row in result["cells"].items():
        print(cid, {k: (round(v["risk_difference_hold_minus_base"] * 100, 4), v["decision"]) for k, v in row.items()})


if __name__ == "__main__":
    main()
