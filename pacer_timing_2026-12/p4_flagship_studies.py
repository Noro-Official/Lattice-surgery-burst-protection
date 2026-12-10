"""Flagship-strengthening studies for the plateau-burst hold at p = 1e-3 (Dec 9 2026).

Four frozen studies on the same pinned runner as R2, BQ1P, D13P and DSC (s20_grid_validation ->
s20_crossover_followup -> finite_distance_crossover / p1core, waveguide 9848047e). Each has its own freeze:

  qc    P4_QC_FREEZE.json    cost of a false alarm: base vs hold on burst-free (background-only) shots, d = 9, 15.
  ti9   P4_TI9_FREEZE.json   d = 9 fresh bank; every shot decoded by D0C (blind) and FC (impact-informed oracle) and
                             scored by a detection-count trigger, giving (a) a syndrome-triggered hold and (b) the hold
                             with a blind decoder against the normal schedule with an informed decoder.
  amp   P4_AMP_FREEZE.json   d = 9 fresh bank; burst amplitude scaled by s in {0.33, 0.5, 0.7, 1.0}.
  mb    P4_MB_FREEZE.json    d = 9, 11, 13, 15 on banks matched in peak-dose distribution; distance trend.

Run order (run_p4.bat): qc outcomes; ti9 calibrate, ti9 outcomes; amp outcomes; mb select, mb outcomes for each
distance, mb trend. Every mode refuses to overwrite an existing result. Calibration and selection outputs are
hash-bound before outcome sampling. `--mode smoke` samples a few shots on separate seeds (never the study seeds)
to check the pipeline and writes only to cache/; its numbers are not inspected for any study statistic.

The trigger estimator. The hold and normal circuits are identical up to the decision round, so whether a
detection-count trigger has fired by then has the same distribution in both. With the same shots per arm, the
failures of the policy "hold if fired, otherwise normal" are estimated without bias by
    F_trig = (hold failures on shots where the trigger fired) + (normal failures on shots where it did not).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import r2_pipeline_closure as r2

grid = r2.grid
upstream = r2.upstream
fdc = r2.fdc
p = r2.p

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
CACHE = HERE / "cache"
BACKGROUND = 1e-3
STUDIES = {"qc": "P4_QC_FREEZE.json", "ti9": "P4_TI9_FREEZE.json", "amp": "P4_AMP_FREEZE.json",
           "mb": "P4_MB_FREEZE.json"}


# ------------------------------------------------------------------------------------------------ setup
def load(study: str) -> tuple[dict, dict]:
    grid.FREEZE_PATH = HERE / STUDIES[study]
    upstream.MODEL_CACHE = HERE / "cache" / "s20_crossover_followup_models"
    freeze, context = grid.verify_freeze()
    hashes = freeze["source_hashes"]
    if hashes.get("study_driver") != grid.sha256(Path(__file__).resolve()):
        raise RuntimeError("Study driver hash differs from the freeze")
    if hashes.get("plateau_channels_module") != grid.sha256(Path(r2.__file__).resolve()):
        raise RuntimeError("r2_pipeline_closure.py hash differs from the freeze")
    fdc.P_BG = BACKGROUND
    p.P_BG = BACKGROUND
    fdc.event_channels = r2.plateau_event_channels
    return freeze, context


def configure(context: dict, d: int) -> dict:
    base = context["base"]
    base["distance"] = d
    base["base_zz_rounds"] = d
    base["hold_extra_zz_rounds"] = 50
    base["onset_round"] = d - 1
    base["background_probability"] = BACKGROUND
    return base


def bank(freeze: dict, base: dict, specs: list) -> tuple[np.ndarray, np.ndarray, dict]:
    ev = dict(base)
    ev["event_banks"] = specs
    return upstream.event_bank(ev)


def refuse(path: Path) -> None:
    if path.exists():
        raise RuntimeError(f"{path.name} already exists; refusing to overwrite a completed step")


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------ channels
def phase_compose(model: dict, ch: list, x0: np.ndarray, onset: int, q_phi: float) -> tuple:
    """The S20 dephasing tail, composed exactly as r2.plateau_event_channels does."""
    if q_phi:
        P = model["P"]
        lay = P["layout"]
        rows = np.arange(P["R"] + 1)
        elapsed = np.maximum(rows - int(onset), 0)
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


def scaled_channels(model: dict, x0: np.ndarray, onset: int, tau: int, q_phi: float, s: float) -> tuple:
    """Plateau channels with every burst-excess array multiplied by s (capped at 1/2); dephasing tail unchanged."""
    ch = r2.plateau_event_channels(model, x0, onset, tau, 0.0)
    ch = [np.minimum(np.asarray(a, float) * float(s), 0.5) for a in ch]
    return phase_compose(model, ch, x0, onset, q_phi)


_QUIET: dict = {}


def quiet_channels(model: dict) -> tuple:
    """All-zero burst channels with the exact shapes of a real event's channels (background noise only).

    v2 (2026-12-09, before any study outcome): v1 took the shapes from an all-ones dose, which is far outside the
    readout adapter's table and raised in the smoke check. The shapes now come from one real impact of the
    smoke-template bank (seed 9999999); every value is then set to zero, so the impact itself has no effect.
    """
    key = id(model)
    if key not in _QUIET:
        d = int(model["P"]["d"])
        ev = {"distance": d, "event_banks": [{"events": 1, "seed": 9999999}]}
        x_ref = np.asarray(upstream.event_bank(ev)[0][0], float)
        ch = r2.plateau_event_channels(model, x_ref, d - 1, 30, 0.0)
        _QUIET[key] = tuple(np.zeros_like(np.asarray(a, float)) for a in ch)
    return _QUIET[key]


# ------------------------------------------------------------------------------------------------ sampling
def trigger_geometry(model: dict, d: int) -> dict:
    """Detector rounds (syndrome detectors only) and the decision round: 2 rounds before the normal ZZ merge ends."""
    P = model["P"]
    phases = list(P["phases"])
    z0 = phases.index("zz")
    rounds = np.asarray([int(r) for _, r in P["detector_phase"]])
    syndrome = np.asarray([name != "close" for name, _ in P["detector_phase"]])
    return {"rounds": rounds, "syndrome": syndrome, "decision_round": z0 + d - 3, "zz_start": z0}


def window_max(full: np.ndarray, geo: dict) -> np.ndarray:
    """Per shot, the largest count of detection events in any 2-round window ending at or before the decision round."""
    r_dec = geo["decision_round"]
    sel = geo["syndrome"] & (geo["rounds"] <= r_dec)
    rr = geo["rounds"][sel]
    counts = np.zeros((full.shape[0], r_dec + 1), dtype=np.int32)
    sub = full[:, sel].astype(np.int32)
    for r in range(r_dec + 1):
        m = rr == r
        if m.any():
            counts[:, r] = sub[:, m].sum(axis=1)
    win = counts.copy()
    win[:, 1:] += counts[:, :-1]
    return win.max(axis=1)


def run_shots(model: dict, ch: tuple, shots: int, seed: int, decoders: tuple, geo: dict | None) -> dict:
    """p1core.run_trajectories, returning per-shot any-output failures and the trigger statistic."""
    from src.analysis import pacer_fast_runtime as fr, pacer_surgery_continuous as sx
    P, C, FT = model["P"], model["C"], model["FT"]
    gd, qd, ga, qa, pr, e0, e1 = ch
    circ = fr.fast_fill(P, C, FT, gd, qd, ga, qa, pr)
    full, obs, _y = sx.sample(circ, shots, seed, P["records"], e0, e1)
    if geo is not None and len(geo["rounds"]) != full.shape[1]:
        raise RuntimeError("detector_phase length differs from the sampled detector count")
    out = {}
    for name in decoders:
        if name == "D0C":
            pred = p.background_correlated(P).decode_batch(full, enable_correlations=True)
        elif name == "FC":
            pred = p.event_dem_matcher(P, ch, correlated=True).decode_batch(full, enable_correlations=True)
        else:
            raise ValueError(name)
        out[name] = (pred != obs).any(axis=1)
    if geo is not None:
        out["wmax"] = window_max(full, geo)
    return out


def checkpointed(path: Path, identity: dict, n: int, make_row) -> list:
    state = {"identity": identity, "rows": []}
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("identity") != identity:
            raise RuntimeError(f"Checkpoint identity mismatch: {path.name}")
        state = old
    rows = state["rows"]
    for i in range(len(rows), n):
        rows.append(make_row(i))
        grid.atomic_json(path, state)
        print(f"{path.stem}: {i + 1}/{n}", flush=True)
    return rows


def boot(n: int, freeze: dict) -> np.ndarray:
    a = freeze["analysis"]
    return np.random.default_rng(int(a["bootstrap_seed"])).integers(0, n, size=(int(a["bootstrap_replicates"]), n))


def ratio(num: np.ndarray, den: np.ndarray, draws: np.ndarray) -> dict:
    point = float(num.sum() / den.sum()) if den.sum() else None
    return {"ratio": point, "ratio_95pct": grid.ratio_interval(den, num, draws),
            "numerator_failures": int(num.sum()), "denominator_failures": int(den.sum())}


def label(ci: list) -> str:
    return "BENEFIT" if ci[1] < 1 else ("HARM" if ci[0] > 1 else "UNRESOLVED")


def clopper(k: int, n: int) -> list:
    from scipy.stats import beta
    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return [lo, hi]


# ------------------------------------------------------------------------------------------------ QC
def run_qc(freeze: dict, context: dict) -> None:
    out = RES / "p4_qc.json"
    refuse(out)
    res = {"study_id": freeze["study_id"], "freeze_sha256": context["freeze_sha256"], "distances": {}}
    for item in freeze["design"]["cells"]:
        d, shots, chunk = int(item["distance"]), int(item["shots_per_basis_action"]), int(freeze["design"]["chunk"])
        base = configure(context, d)
        models = upstream.prepare_models(base)
        ident = {"freeze": context["freeze_sha256"], "d": d}
        n_chunks = shots // chunk

        def row(k, d=d, models=models, chunk=chunk):
            r = {}
            for basis in ("Z", "X"):
                seed = p.task_seed(int(freeze["logical_sampling"]["trajectory_seed_base"]), "qc", d, basis, k)
                for action in ("base", "hold50"):
                    m = models[(basis, action)]
                    f = run_shots(m, quiet_channels(m), chunk, seed, ("D0C",), None)["D0C"]
                    r[f"{basis}_{action}"] = int(f.sum())
            return r

        rows = checkpointed(CACHE / f"p4_qc_d{d}.json", ident, n_chunks, row)
        n = n_chunks * chunk * 2
        b = sum(r["Z_base"] + r["X_base"] for r in rows)
        h = sum(r["Z_hold50"] + r["X_hold50"] for r in rows)
        pb, ph = b / n, h / n
        # difference interval from per-chunk paired totals (chunks are i.i.d. and share seeds across actions)
        diff = np.asarray([(r["Z_hold50"] + r["X_hold50"]) - (r["Z_base"] + r["X_base"]) for r in rows], float)
        draws = np.random.default_rng(int(freeze["analysis"]["bootstrap_seed"])).integers(
            0, len(diff), size=(int(freeze["analysis"]["bootstrap_replicates"]), len(diff)))
        dci = [float(v) for v in np.quantile(diff[draws].sum(axis=1) / n, [0.025, 0.975])]
        burst = freeze["design"]["burst_benefit_per_shot"][str(d)]
        res["distances"][str(d)] = {
            "shots_per_action_both_bases": n,
            "base_quiet_failures": b, "hold_quiet_failures": h,
            "base_quiet_rate": pb, "hold_quiet_rate": ph,
            "base_rate_95pct": clopper(b, n), "hold_rate_95pct": clopper(h, n),
            "excess_from_hold": ph - pb, "excess_95pct": dci,
            "burst_benefit_per_shot_given_burst": burst,
            "break_even_false_alarms_per_burst": (burst / (ph - pb)) if ph > pb else None,
            "break_even_lower_bound": (burst / dci[1]) if dci[1] > 0 else None,
            "label": ("CHEAP" if dci[1] <= burst / 100 else "NOT_CHEAP"),
            "per_basis": {k: int(sum(r[k] for r in rows)) for k in rows[0]},
        }
    res["decision_rule"] = freeze["analysis"]["decision_rule"]
    grid.atomic_json(out, res)
    print(json.dumps(res, indent=2))


# ------------------------------------------------------------------------------------------------ TI9
def run_ti9_calibrate(freeze: dict, context: dict) -> None:
    out = RES / "p4_ti9_calibration.json"
    refuse(out)
    d = int(freeze["circuit"]["distance"])
    base = configure(context, d)
    models = upstream.prepare_models(base)
    cal = freeze["trigger"]["calibration"]
    res = {"study_id": freeze["study_id"], "freeze_sha256": context["freeze_sha256"], "per_basis": {}}
    for basis in ("Z", "X"):
        m = models[(basis, "base")]
        geo = trigger_geometry(m, d)
        w = []
        for k in range(int(cal["shots_per_basis"]) // int(cal["chunk"])):
            seed = p.task_seed(int(cal["seed_base"]), "ti9-cal", basis, k)
            w.append(run_shots(m, quiet_channels(m), int(cal["chunk"]), seed, (), geo)["wmax"])
        w = np.concatenate(w)
        hist = np.bincount(w)
        tail = hist[::-1].cumsum()[::-1] / len(w)  # tail[T] = P(wmax >= T)
        T = int(next(t for t in range(len(tail) + 1) if t >= len(tail) or tail[t] <= float(cal["max_false_trigger_per_gate"])))
        res["per_basis"][basis] = {"threshold": T, "quiet_false_trigger_per_gate": float(tail[T]) if T < len(tail) else 0.0,
                                   "shots": int(len(w)), "wmax_histogram": hist.tolist(),
                                   "decision_round": geo["decision_round"], "zz_start": geo["zz_start"]}
    grid.atomic_json(out, res)
    print(json.dumps({b: {k: v for k, v in r.items() if k != "wmax_histogram"} for b, r in res["per_basis"].items()}, indent=2))


def run_ti9_outcomes(freeze: dict, context: dict) -> None:
    out = RES / "p4_ti9.json"
    refuse(out)
    calp = RES / "p4_ti9_calibration.json"
    if not calp.is_file():
        raise RuntimeError("Run --mode calibrate first")
    cal = json.loads(calp.read_text(encoding="utf-8"))
    if cal["freeze_sha256"] != context["freeze_sha256"]:
        raise RuntimeError("Calibration was made under a different freeze")
    d = int(freeze["circuit"]["distance"])
    base = configure(context, d)
    xs, labels, meta = bank(freeze, base, freeze["event_banks"])
    if len(xs) != int(freeze["expected_events"]):
        raise RuntimeError("event count")
    models = upstream.prepare_models(base)
    b = freeze["burst_model"]
    tau, q_phi = int(b["tau_rounds"]), float(b["q_phi"])
    shots = int(freeze["logical_sampling"]["shots_per_event_basis_action"])
    T = {k: int(v["threshold"]) for k, v in cal["per_basis"].items()}
    ident = {"freeze": context["freeze_sha256"], "calibration": file_hash(calp), "bank": meta["sha256"]}

    def row(i):
        r = {"event_index": i, "bank_seed": int(labels[i])}
        for basis in ("Z", "X"):
            seed = p.task_seed(int(freeze["logical_sampling"]["trajectory_seed_base"]), freeze["study_id"], i, basis)
            for action in ("base", "hold50"):
                m = models[(basis, action)]
                ch = r2.plateau_event_channels(m, xs[i], d - 1, tau, q_phi)
                o = run_shots(m, ch, shots, seed, ("D0C", "FC"), trigger_geometry(m, d))
                fired = o["wmax"] >= T[basis]
                r[f"{basis}_{action}"] = {"D0C": int(o["D0C"].sum()), "FC": int(o["FC"].sum()),
                                          "fired": int(fired.sum()),
                                          "D0C_fired": int(o["D0C"][fired].sum()),
                                          "D0C_not_fired": int(o["D0C"][~fired].sum())}
        return r

    rows = checkpointed(CACHE / "p4_ti9.json", ident, len(xs), row)
    draws = boot(len(xs), freeze)

    def tot(key, sub):
        return np.asarray([r[f"Z_{key}"][sub] + r[f"X_{key}"][sub] for r in rows], float)

    base_d, hold_d = tot("base", "D0C"), tot("hold50", "D0C")
    base_f, hold_f = tot("base", "FC"), tot("hold50", "FC")
    trig = tot("hold50", "D0C_fired") + tot("base", "D0C_not_fired")
    fired = (tot("base", "fired") + tot("hold50", "fired")) / (4 * shots)
    always, trig_r, inf_r = ratio(hold_d, base_d, draws), ratio(trig, base_d, draws), ratio(hold_d, base_f, draws)
    retained = (base_d[draws].sum(1) - trig[draws].sum(1)) / (base_d[draws].sum(1) - hold_d[draws].sum(1))
    retained = retained[np.isfinite(retained)]
    res = {
        "study_id": freeze["study_id"], "freeze_sha256": context["freeze_sha256"],
        "calibration_sha256": file_hash(calp), "event_bank": meta, "events": len(xs),
        "shots_per_event_basis_action": shots, "thresholds": T,
        "always_hold_over_normal": always | {"label": label(always["ratio_95pct"])},
        "triggered_hold_over_normal": trig_r | {"label": label(trig_r["ratio_95pct"])},
        "hold_blind_over_normal_informed": inf_r | {"label": label(inf_r["ratio_95pct"])},
        "normal_informed_over_normal_blind": ratio(base_f, base_d, draws),
        "hold_informed_over_normal_informed": ratio(hold_f, base_f, draws),
        "benefit_retained_by_trigger": {"point": float((base_d.sum() - trig.sum()) / (base_d.sum() - hold_d.sum()))
                                        if base_d.sum() != hold_d.sum() else None,
                                        "95pct": [float(v) for v in np.quantile(retained, [0.025, 0.975])]},
        "mean_fired_fraction_on_burst_shots": float(fired.mean()),
        "per_basis": {f"{bs}_{a}": {k: int(sum(r[f"{bs}_{a}"][k] for r in rows)) for k in rows[0][f"{bs}_{a}"]}
                      for bs in ("Z", "X") for a in ("base", "hold50")},
        "decision_rule": freeze["analysis"]["decision_rule"],
        "event_records": rows,
    }
    grid.atomic_json(out, res)
    print(json.dumps({k: v for k, v in res.items() if k not in ("event_records", "event_bank")}, indent=2))


# ------------------------------------------------------------------------------------------------ AMP
def run_amp(freeze: dict, context: dict) -> None:
    out = RES / "p4_amp.json"
    refuse(out)
    d = int(freeze["circuit"]["distance"])
    base = configure(context, d)
    xs, labels, meta = bank(freeze, base, freeze["event_banks"])
    if len(xs) != int(freeze["expected_events"]):
        raise RuntimeError("event count")
    models = upstream.prepare_models(base)
    b = freeze["burst_model"]
    tau, q_phi, scales = int(b["tau_rounds"]), float(b["q_phi"]), [float(s) for s in b["amplitude_scales"]]
    shots = int(freeze["logical_sampling"]["shots_per_event_basis_action"])
    ident = {"freeze": context["freeze_sha256"], "bank": meta["sha256"]}

    def row(i):
        r = {"event_index": i}
        for s in scales:
            for basis in ("Z", "X"):
                seed = p.task_seed(int(freeze["logical_sampling"]["trajectory_seed_base"]), freeze["study_id"], i, basis)
                for action in ("base", "hold50"):
                    m = models[(basis, action)]
                    ch = scaled_channels(m, xs[i], d - 1, tau, q_phi, s)
                    r[f"s{s:g}_{basis}_{action}"] = int(run_shots(m, ch, shots, seed, ("D0C",), None)["D0C"].sum())
        return r

    rows = checkpointed(CACHE / "p4_amp.json", ident, len(xs), row)
    draws = boot(len(xs), freeze)
    per = {}
    logs = []
    for s in scales:
        bb = np.asarray([r[f"s{s:g}_Z_base"] + r[f"s{s:g}_X_base"] for r in rows], float)
        hh = np.asarray([r[f"s{s:g}_Z_hold50"] + r[f"s{s:g}_X_hold50"] for r in rows], float)
        rr = ratio(hh, bb, draws)
        per[f"{s:g}"] = rr | {"label": label(rr["ratio_95pct"]),
                              "base_failure_rate": float(bb.sum() / (2 * len(xs) * shots))}
        bs, hs = bb[draws].sum(1), hh[draws].sum(1)
        logs.append(np.where((bs > 0) & (hs > 0), np.log(np.maximum(hs, 1e-300) / np.maximum(bs, 1e-300)), np.nan))
    L = np.vstack(logs).T
    ok = np.all(np.isfinite(L), axis=1)
    x = np.log(np.asarray(scales))
    xc = x - x.mean()
    slopes = (L[ok] - L[ok].mean(1, keepdims=True)) @ xc / (xc @ xc)
    pt = np.asarray([np.log(per[f"{s:g}"]["ratio"]) for s in scales])
    slope = float((pt - pt.mean()) @ xc / (xc @ xc))
    lo, hi = (float(v) for v in np.quantile(slopes, [0.025, 0.975]))

    def crossing(logr):
        # amplitude where log ratio crosses 0, interpolated linearly in log s between adjacent scales
        for j in range(len(scales) - 1):
            a, c = logr[j], logr[j + 1]
            if np.isfinite(a) and np.isfinite(c) and (a - 0) * (c - 0) <= 0 and a != c:
                return float(np.exp(x[j] + (0 - a) * (x[j + 1] - x[j]) / (c - a)))
        return np.nan

    cross_pt = crossing(pt)
    cross_bt = np.asarray([crossing(r) for r in L[ok]])
    found = np.isfinite(cross_bt)
    res = {"study_id": freeze["study_id"], "freeze_sha256": context["freeze_sha256"], "event_bank": meta,
           "events": len(xs), "per_scale": per,
           "log_ratio_slope_vs_log_scale": slope, "slope_95pct": [lo, hi],
           "trend_label": "BENEFIT_GROWS_WITH_AMPLITUDE" if hi < 0 else ("SHRINKS" if lo > 0 else "UNRESOLVED"),
           "crossover_scale_point": None if not np.isfinite(cross_pt) else cross_pt,
           "crossover_found_fraction_of_replicates": float(found.mean()),
           "crossover_scale_95pct": [float(v) for v in np.quantile(cross_bt[found], [0.025, 0.975])] if found.sum() > 100 else None,
           "decision_rule": freeze["analysis"]["decision_rule"], "event_records": rows}
    grid.atomic_json(out, res)
    print(json.dumps({k: v for k, v in res.items() if k not in ("event_records", "event_bank")}, indent=2))


# ------------------------------------------------------------------------------------------------ MB
def run_mb_select(freeze: dict, context: dict) -> None:
    out = RES / "p4_mb_selection.json"
    refuse(out)
    sel = freeze["selection"]
    pools, logdose = {}, {}
    for d in (9, 11, 13, 15):
        base = configure(context, d)
        xs, labels, meta = bank(freeze, base, sel["pools"][str(d)])
        pools[d] = (xs, labels, meta)
        logdose[d] = np.log10(np.maximum(xs.max(axis=1), 1e-300))
    pooled = np.concatenate([logdose[d] for d in pools])
    k = int(sel["events_per_distance"])
    target = np.quantile(pooled, (np.arange(k) + 0.5) / k)
    res = {"study_id": freeze["study_id"], "freeze_sha256": context["freeze_sha256"],
           "target_log10_peak_dose": target.tolist(), "per_distance": {}}
    for d, (xs, _labels, meta) in pools.items():
        free = np.ones(len(xs), bool)
        chosen = []
        for t in target:  # nearest unused candidate, in target order (deterministic)
            cand = np.where(free)[0]
            j = int(cand[np.argmin(np.abs(logdose[d][cand] - t))])
            free[j] = False
            chosen.append(j)
        chosen = np.asarray(chosen)
        ld = logdose[d][chosen]
        res["per_distance"][str(d)] = {"pool_sha256": meta["sha256"], "chosen_indices": chosen.tolist(),
                                       "max_abs_log10_dose_gap": float(np.max(np.abs(ld - target))),
                                       "median_log10_peak_dose": float(np.median(ld))}
    grid.atomic_json(out, res)
    print(json.dumps({d: {k: v for k, v in r.items() if k != "chosen_indices"} for d, r in res["per_distance"].items()}, indent=2))


def run_mb_outcomes(freeze: dict, context: dict, d: int) -> None:
    out = RES / f"p4_mb_d{d}.json"
    refuse(out)
    selp = RES / "p4_mb_selection.json"
    if not selp.is_file():
        raise RuntimeError("Run --mode select first")
    sel = json.loads(selp.read_text(encoding="utf-8"))
    if sel["freeze_sha256"] != context["freeze_sha256"]:
        raise RuntimeError("Selection was made under a different freeze")
    base = configure(context, d)
    xs, labels, meta = bank(freeze, base, freeze["selection"]["pools"][str(d)])
    if meta["sha256"] != sel["per_distance"][str(d)]["pool_sha256"]:
        raise RuntimeError("Regenerated pool differs from the selection")
    idx = np.asarray(sel["per_distance"][str(d)]["chosen_indices"], int)
    xs = xs[idx]
    models = upstream.prepare_models(base)
    b = freeze["burst_model"]
    tau, q_phi = int(b["tau_rounds"]), float(b["q_phi"])
    shots = int(freeze["logical_sampling"]["shots_per_event_basis_action"][str(d)])
    ident = {"freeze": context["freeze_sha256"], "selection": file_hash(selp), "d": d}

    def row(i):
        r = {"event_index": int(idx[i])}
        for basis in ("Z", "X"):
            seed = p.task_seed(int(freeze["logical_sampling"]["trajectory_seed_base"]), freeze["study_id"], d, i, basis)
            for action in ("base", "hold50"):
                m = models[(basis, action)]
                ch = r2.plateau_event_channels(m, xs[i], d - 1, tau, q_phi)
                r[f"{basis}_{action}"] = int(run_shots(m, ch, shots, seed, ("D0C",), None)["D0C"].sum())
        return r

    rows = checkpointed(CACHE / f"p4_mb_d{d}.json", ident, len(xs), row)
    draws = boot(len(xs), freeze)
    bb = np.asarray([r["Z_base"] + r["X_base"] for r in rows], float)
    hh = np.asarray([r["Z_hold50"] + r["X_hold50"] for r in rows], float)
    rr = ratio(hh, bb, draws)
    res = {"study_id": freeze["study_id"], "distance": d, "freeze_sha256": context["freeze_sha256"],
           "selection_sha256": file_hash(selp), "events": len(xs), "shots_per_event_basis_action": shots,
           "hold_over_normal": rr | {"label": label(rr["ratio_95pct"])},
           "base_failure_rate": float(bb.sum() / (2 * len(xs) * shots)), "event_records": rows}
    grid.atomic_json(out, res)
    print(json.dumps({k: v for k, v in res.items() if k != "event_records"}, indent=2))


def run_mb_trend(freeze: dict, context: dict) -> None:
    out = RES / "p4_mb_trend.json"
    refuse(out)
    a = freeze["analysis"]
    reps = int(a["bootstrap_replicates"])
    rng = np.random.default_rng(int(a["bootstrap_seed"]) + 1)
    ds = np.asarray([9, 11, 13, 15], float)
    L = np.full((reps, 4), np.nan)
    per = []
    for j, d in enumerate((9, 11, 13, 15)):
        r = json.loads((RES / f"p4_mb_d{d}.json").read_text(encoding="utf-8"))
        bb = np.asarray([e["Z_base"] + e["X_base"] for e in r["event_records"]], float)
        hh = np.asarray([e["Z_hold50"] + e["X_hold50"] for e in r["event_records"]], float)
        dr = rng.integers(0, len(bb), size=(reps, len(bb)))
        bs, hs = bb[dr].sum(1), hh[dr].sum(1)
        ok = (bs > 0) & (hs > 0)
        L[ok, j] = np.log(hs[ok] / bs[ok])
        per.append({"distance": d, "ratio": float(hh.sum() / bb.sum()), "base_failure_rate": r["base_failure_rate"]})
    valid = np.all(np.isfinite(L), axis=1)
    x = ds - ds.mean()
    slopes = (L[valid] - L[valid].mean(1, keepdims=True)) @ x / (x @ x)
    pt = np.log([q["ratio"] for q in per])
    lo, hi = (float(v) for v in np.quantile(slopes, [0.025, 0.975]))
    res = {"study_id": freeze["study_id"], "per_distance": per,
           "log_ratio_slope_per_unit_distance": float((pt - pt.mean()) @ x / (x @ x)), "slope_95pct": [lo, hi],
           "label": "GROWS" if hi < 0 else ("SHRINKS" if lo > 0 else "UNRESOLVED"),
           "replicates_used": int(valid.sum()), "decision_rule": a["decision_rule"]}
    grid.atomic_json(out, res)
    print(json.dumps(res, indent=2))


# ------------------------------------------------------------------------------------------------ smoke
def run_smoke(freeze: dict, context: dict, study: str) -> None:
    """A few shots on seeds that no study uses; checks shapes, decoders and the trigger. Not a study statistic."""
    d = 9
    base = configure(context, d)
    models = upstream.prepare_models(base)
    xs, _, _ = bank(freeze, base, [{"events": 1, "seed": 9999999}])
    report = {}
    for basis in ("Z", "X"):
        for action in ("base", "hold50"):
            m = models[(basis, action)]
            geo = trigger_geometry(m, d)
            ch = scaled_channels(m, xs[0], d - 1, 30, 0.02, 0.5)
            o = run_shots(m, ch, 64, 12345, ("D0C", "FC"), geo)
            q = run_shots(m, quiet_channels(m), 64, 12346, ("D0C",), geo)
            report[f"{basis}_{action}"] = {"burst_D0C": int(o["D0C"].sum()), "burst_FC": int(o["FC"].sum()),
                                           "burst_wmax_median": float(np.median(o["wmax"])),
                                           "quiet_D0C": int(q["D0C"].sum()), "quiet_wmax_median": float(np.median(q["wmax"])),
                                           "decision_round": geo["decision_round"], "detectors": int(len(geo["rounds"]))}
    CACHE.mkdir(exist_ok=True)
    grid.atomic_json(CACHE / f"p4_smoke_{study}.json", report)
    print("smoke OK:", json.dumps(report))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", choices=tuple(STUDIES), required=True)
    ap.add_argument("--mode", choices=("smoke", "outcomes", "calibrate", "select", "trend"), required=True)
    ap.add_argument("--distance", type=int)
    a = ap.parse_args()
    freeze, context = load(a.study)
    if a.mode == "smoke":
        return run_smoke(freeze, context, a.study)
    if a.study == "qc" and a.mode == "outcomes":
        return run_qc(freeze, context)
    if a.study == "ti9" and a.mode == "calibrate":
        return run_ti9_calibrate(freeze, context)
    if a.study == "ti9" and a.mode == "outcomes":
        return run_ti9_outcomes(freeze, context)
    if a.study == "amp" and a.mode == "outcomes":
        return run_amp(freeze, context)
    if a.study == "mb" and a.mode == "select":
        return run_mb_select(freeze, context)
    if a.study == "mb" and a.mode == "outcomes":
        if a.distance not in (9, 11, 13, 15):
            raise SystemExit("--distance 9, 11, 13 or 15")
        return run_mb_outcomes(freeze, context, a.distance)
    if a.study == "mb" and a.mode == "trend":
        return run_mb_trend(freeze, context)
    raise SystemExit(f"mode {a.mode} is not defined for study {a.study}")


if __name__ == "__main__":
    main()
