#!/usr/bin/env python3
"""Frozen M2A whole-impact analysis for W1-W3 waveform outcomes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

import m2a_waveforms as m2a

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FREEZE = HERE / "M2A_WAVEFORMS_FREEZE.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def counts_by_event(rows: list[dict], n_events: int) -> tuple[np.ndarray, np.ndarray]:
    failures = np.zeros(n_events, dtype=np.int64)
    shots = np.zeros(n_events, dtype=np.int64)
    for row in rows:
        i = int(row["event_index"])
        if not 0 <= i < n_events or shots[i] != 0:
            raise RuntimeError(f"duplicate or out-of-range event index: {i}")
        counts = row.get("failure_mask_counts")
        if not isinstance(counts, list) or sum(int(x) for x in counts) != int(row["shots"]):
            raise RuntimeError(f"failure-mask count mismatch at impact {i}")
        f = int(sum(int(x) for x in counts[1:]))
        if f != int(row["any_output_failures"]):
            raise RuntimeError(f"any-output count mismatch at impact {i}")
        failures[i] = f
        shots[i] = int(row["shots"])
    if len(rows) != n_events or np.any(shots == 0):
        raise RuntimeError(f"incomplete outcome series: {len(rows)}/{n_events}")
    return failures, shots


def risk_ratio_interval(num: np.ndarray, den: np.ndarray, *, seed: int,
                        replicates: int, confidence: float, minimum_failures: int) -> dict:
    total_num, total_den = int(num.sum()), int(den.sum())
    point = None if total_den == 0 else float(total_num / total_den)
    rng = np.random.default_rng(int(seed))
    n = len(num)
    indices = rng.integers(0, n, size=(int(replicates), n), endpoint=False)
    boot_num = num[indices].sum(axis=1)
    boot_den = den[indices].sum(axis=1)
    valid = boot_den > 0
    vals = boot_num[valid] / boot_den[valid] if valid.any() else np.asarray([], dtype=float)
    dropped = int((~valid).sum())
    interval = None
    if vals.size:
        alpha = (1.0 - float(confidence)) / 2.0
        interval = [float(np.quantile(vals, alpha)), float(np.quantile(vals, 1.0 - alpha))]
    sparse = (total_num < int(minimum_failures) or total_den < int(minimum_failures) or not vals.size
              or dropped / int(replicates) > 0.25)
    decision = "unresolved" if sparse or interval is None else (
        "benefit" if interval[1] < 1.0 else "harm" if interval[0] > 1.0 else "unresolved"
    )
    return {"risk_ratio": point, "interval": interval, "confidence": float(confidence),
            "numerator_failures": total_num, "denominator_failures": total_den,
            "bootstrap_replicates": int(replicates), "bootstrap_valid": int(valid.sum()),
            "bootstrap_denominator_zero_dropped": dropped, "decision": decision,
            "sparse_or_zero_denominator": bool(sparse)}


def analyze(freeze: dict) -> dict:
    n_events = int(freeze["events"]["fresh_impacts_per_distance"])
    shots_target = int(freeze["logical_sampling"]["shots_per_impact_basis_schedule_waveform"])
    preflight, preflight_path = m2a.preflight_for_outcomes()
    lock = m2a.verify_public_preregistration(freeze)
    base_identity = {"freeze_sha256": sha256(FREEZE),
                     "preflight_sha256": sha256(preflight_path),
                     "dependencies": m2a.dependencies(),
                     "public_preregistration": {"branch": lock["prereg_hashes_branch"],
                                                 "commit": lock["prereg_hashes_commit"], "hashes": lock["hashes"]}}
    files: dict[str, dict] = {}
    series: dict[tuple[int, str, str, str], tuple[np.ndarray, np.ndarray]] = {}
    for d0 in freeze["operation"]["distances"]:
        d = int(d0)
        path = RESULTS / f"m2a_waveforms_d{d}.json"
        if not path.is_file():
            raise RuntimeError(f"missing merged outcomes: {path}")
        result = json.loads(path.read_text(encoding="utf-8"))
        expected_identity = {**base_identity, "event_bank": preflight["event_banks"][str(d)]}
        if (result.get("study_id") != freeze["study_id"] or result.get("distance") != d
                or result.get("status") != "complete_fixed_sample" or result.get("outcomes_sampled") is not True
                or result.get("identity") != expected_identity):
            raise RuntimeError(f"outcome identity/status mismatch: {path}")
        rows_by = result.get("rows_by_condition", {})
        expected_keys = {f"{w}_{s}_{b}" for w in m2a.WAVEFORMS for s in m2a.SCHEDULES for b in ("Z", "X")}
        if set(rows_by) != expected_keys:
            raise RuntimeError(f"outcome condition keys mismatch: {path}")
        for waveform in m2a.WAVEFORMS:
            for schedule in m2a.SCHEDULES:
                for basis in ("Z", "X"):
                    key = f"{waveform}_{schedule}_{basis}"
                    rows = rows_by[key]
                    failures, shots = counts_by_event(rows, n_events)
                    if np.any(shots != shots_target):
                        raise RuntimeError(f"shot count mismatch in d{d} {key}")
                    series[(d, waveform, schedule, basis)] = failures, shots
        files[str(d)] = {"sha256": sha256(path), "conditions": len(rows_by), "events_per_condition": n_events}
    finite_window_mass = [{"distance": int(row["distance"]), "schedule": row["schedule"],
                           "envelope_mass_ratio_W3_to_W1": row["finite_window_envelope_mass_ratio_W3_to_W1"],
                           "realized_channel_mass_ratio_min": row["matching_max_relative_errors"]["W3_finite_integral_to_W1_ratio_min"],
                           "realized_channel_mass_ratio_max": row["matching_max_relative_errors"]["W3_finite_integral_to_W1_ratio_max"]}
                          for row in preflight["channel_checks"]]

    family_n = int(freeze["analysis"]["primary_family_size"])
    alpha = float(freeze["analysis"]["familywise_alpha"])
    primary_confidence = 1.0 - alpha / family_n
    reps = int(freeze["analysis"]["bootstrap_replicates"])
    base_seed = int(freeze["analysis"]["bootstrap_seed"])
    min_failures = int(freeze["analysis"]["minimum_failures_per_arm_for_resolution"])
    primary = []
    secondary = []
    waveform_index = {w: i for i, w in enumerate(m2a.WAVEFORMS)}
    for d0 in freeze["operation"]["distances"]:
        d = int(d0)
        for waveform in m2a.WAVEFORMS:
            num = sum((series[(d, waveform, "B_hold_ZZ", b)][0] for b in ("Z", "X")), start=np.zeros(n_events, dtype=np.int64))
            den = sum((series[(d, waveform, "C_separate_wait", b)][0] for b in ("Z", "X")), start=np.zeros(n_events, dtype=np.int64))
            seed = base_seed + d * 10000 + waveform_index[waveform] * 100
            row = {"distance": d, "waveform": waveform,
                   **risk_ratio_interval(num, den, seed=seed, replicates=reps, confidence=primary_confidence,
                                         minimum_failures=min_failures)}
            primary.append(row)
            for ni, (numerator_schedule, denominator_schedule) in enumerate((
                ("B_hold_ZZ", "A_standard"), ("C_separate_wait", "A_standard")
            )):
                nsum = sum((series[(d, waveform, numerator_schedule, b)][0] for b in ("Z", "X")), start=np.zeros(n_events, dtype=np.int64))
                dsum = sum((series[(d, waveform, denominator_schedule, b)][0] for b in ("Z", "X")), start=np.zeros(n_events, dtype=np.int64))
                secondary.append({"distance": d, "waveform": waveform,
                                  "numerator_schedule": numerator_schedule, "denominator_schedule": denominator_schedule,
                                  **risk_ratio_interval(nsum, dsum, seed=seed + ni + 1, replicates=reps, confidence=0.95,
                                                        minimum_failures=min_failures)})
            for basis_i, basis in enumerate(("Z", "X")):
                nvec = series[(d, waveform, "B_hold_ZZ", basis)][0]
                dvec = series[(d, waveform, "C_separate_wait", basis)][0]
                secondary.append({"distance": d, "waveform": waveform, "basis": basis,
                                  "numerator_schedule": "B_hold_ZZ", "denominator_schedule": "C_separate_wait",
                                  **risk_ratio_interval(nvec, dvec, seed=seed + 10 + basis_i, replicates=reps,
                                                        confidence=0.95, minimum_failures=min_failures)})

    return {"study_id": freeze["study_id"], "status": "analyzed_fixed_sample",
            "freeze_sha256": sha256(FREEZE), "preflight_sha256": base_identity["preflight_sha256"],
            "dependencies": m2a.dependencies(), "public_preregistration": base_identity["public_preregistration"],
            "input_files": files, "preflight_finite_window_channel_mass": finite_window_mass,
            "analysis_contract": {"primary_family_size": family_n, "familywise_alpha": alpha,
                                  "primary_confidence": primary_confidence,
                                  "resampling_unit": "whole impact, paired across schedules and waveform arms, with Z/X counts pooled equally by shot exposure",
                                  "minimum_failures_per_arm_for_resolution": min_failures,
                                  "within_impact_shot_uncertainty": "not included; intervals are conditional on the frozen 10,000 shots per event/basis/cell",
                                  "sparse_rule": "unresolved if observed denominator failures are zero or more than 25% of bootstrap denominators are zero"},
            "primary_hold_vs_separate_wait": primary, "secondary_descriptive": secondary}


def write_report(result: dict) -> None:
    lines = ["# M2A waveform study", "",
             "Primary comparison: B hold-ZZ versus C separate-wait, pooled over Z/X at equal shot exposure. "
             "Intervals use 20,000 whole-impact bootstrap replicates with familywise Bonferroni confidence across 12 contrasts. "
             "They do not include a second within-impact shot-noise layer.", "",
             "| d | Waveform | B/C risk ratio | Familywise interval | B failures | C failures | Decision |",
             "|---:|---|---:|---|---:|---:|---|"]
    for row in result["primary_hold_vs_separate_wait"]:
        rr = "unresolved" if row["risk_ratio"] is None else f"{row['risk_ratio']:.5g}"
        ci = "unresolved" if row["interval"] is None else f"[{row['interval'][0]:.5g}, {row['interval'][1]:.5g}]"
        lines.append(f"| {row['distance']} | {row['waveform']} | {rr} | {ci} | {row['numerator_failures']} | {row['denominator_failures']} | {row['decision']} |")
    lines += ["", "W1/W2 preserve the native P1 row-amplitude conventions. W3 is phenomenological and uses a frozen infinite-support envelope normalizer; finite circuit horizons truncate its tail.", "",
              "## Realized finite-window W3 channel mass", "",
              "| d | Schedule | Envelope W3/W1 | Realized channel-mass ratio range |",
              "|---:|---|---:|---:|"]
    for row in result["preflight_finite_window_channel_mass"]:
        lines.append(f"| {row['distance']} | {row['schedule']} | {row['envelope_mass_ratio_W3_to_W1']:.5g} | [{row['realized_channel_mass_ratio_min']:.5g}, {row['realized_channel_mass_ratio_max']:.5g}] |")
    lines += ["", "W4 remains a separate, pending model-derived study.", ""]
    (RESULTS / "M2A_WAVEFORMS_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    freeze = m2a.verify_contract()
    preflight, _ = m2a.preflight_for_outcomes()
    if preflight.get("outcomes_sampled") is not False:
        raise RuntimeError("preflight must remain outcome-free")
    result = analyze(freeze)
    m2a.atomic_json(RESULTS / "m2a_waveforms_analysis.json", result)
    write_report(result)
    print(json.dumps({"status": result["status"], "primary_contrasts": len(result["primary_hold_vs_separate_wait"])}, indent=2))


if __name__ == "__main__":
    main()
