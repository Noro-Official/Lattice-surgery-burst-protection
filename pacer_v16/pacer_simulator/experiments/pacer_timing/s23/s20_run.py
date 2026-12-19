"""S20: S12 script plus PROFILE=TWO, a two-timescale burst: the relaxation-driven channels (data and ancilla
amplitude damping, reset and readout excess) decay with time constant TAU (rounds) and the pure-dephasing channels
(data and ancilla) with TAUPHI (rounds), both from s = ZZ start + PSTART. Motivated by gap-engineered devices where
T1 bursts last ~10-100 us and dephasing (frequency-shift) bursts ~1 ms.

S12 (merge-transition test and realistic decay). Schedule: d+1 separate rounds, MZ ZZ rounds, no gap, MX XX rounds,
d post rounds (env MZ, MX; 0 means d). Burst time courses, all built from each impact's plateau excess U with no ramp:
  PULSE : w = 1 for 16 rounds ending at (end of the REF merge) + END, REF in {zz, xx}  (equal dose for every END)
  EXP   : w = exp(-(t - s)/TAU) from s = ZZ start + PSTART on (realistic decay; TAU in rounds)
  PLAT  : w = 1 from s = ZZ start + PSTART to the end of the gate (persistent)
PRE: rounds of separate memory before the ZZ merge (0 means d + 1); a burst that arrives before a delayed merge is modelled
with PSTART = -2 - (PRE - d - 1).
Other options as in S11-C / S11.

S11-C (equal-dose burst profiles): PROFILE in {C16, LW32, INT} and PSTART (start round relative to the ZZ merge start)
replace the burst time course. Every profile is built from the impact's plateau excess U (per site, per channel; taken
from the uncapped burst at round 10 after an onset at round 0): excess(t) = w(t) * U, with no ramp.
  C16  : w = 1 on [s, s+16)                      (reference)
  LW32 : w = 0.5 on [s, s+32)                    (same dose, half intensity, twice as long)
  INT  : w = 1 on [s, s+8) and [s+16, s+24)      (same dose, an 8-round clean gap)
Rounds past the end of the gate are dropped, so a profile cut by the gate end has less dose; dose_rel records it.

S11 (spatiotemporal persistence crossover). Adds to S9/S10: TM (merge rounds, default d), ANCHOR (unif: onset uniform
over the gate as before; zz / xx: onset fixed 2 rounds before that merge starts, so the ~5-round ramp ends early in
the merge), BANK (impact bank seed; S11 uses a fresh bank 7,000,701, all 32 draws), and mask quiet (background only).

S9 (test of protection-controlled scaling): distance scaling extended to d = 9, with a check-only mask.
Mask chk: every check qubit unprotected, data qubits protected.

Distance scaling of the burst penalty and of protection (Jan-Feb, second track).
FOOT env sets the burst footprint scale (S8: 3.0 matches chip-wide bursts on Starmon-7).
MASKS env adds randK: the memory rule's weak counts per patch and check type, placed uniformly at random (seed K).

For d in DS: W_T CNOT (keep T), schedule S2a (pre d+1, ZZ d, gap 0, XX d, post d), p_bg = 3e-4, the 32-impact bank
(seed 3,000,301, onset drawn as in P1) and three masks: none protected, the memory rule (weak fraction 0.30), all
protected. Per (d, basis, mask, impact): SHOTS shots decoded by D0C (deployable, background correlated matching) and
by event-informed correlated matching (an oracle on the model). Background-only failure rates are measured too.
Output: failure counts per cell; the analysis reports burst penalty = rate - background and the protection value.
usage: python dscale_run.py <p1_dir> <out.json> [shots] [workers] [ds]
"""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
P1, OUT = sys.argv[1], sys.argv[2]
SHOTS = int(sys.argv[3]) if len(sys.argv) > 3 else 20000
WORKERS = (int(sys.argv[4]) if len(sys.argv) > 4 else 0) or max(1, (os.cpu_count() or 2) - 2)
DS = tuple(int(x) for x in (sys.argv[5] if len(sys.argv) > 5 else "3,5,7").split(","))
PBG, EVENT_SEED, NEV = 3e-4, 3_000_301, 32
FOOT = float(os.environ.get("FOOT", "1.0"))  # footprint_scale of p1core.sample_events (delivery length x FOOT)


def _setup():
    sys.path.insert(0, P1)
    import p1core as p
    from src.analysis import pacer_cnot_surgery as cn
    p.P_BG = PBG
    p.phase_names = lambda d, sch: cn.phases(d, sch["pre"], sch.get("t_zz", sch["t_merge"]), sch["gap"], sch.get("t_xx", sch["t_merge"]), sch["post"], keep=sch.get("keep", "T"))
    return p


_ov = json.load(open(OUT + ".override.json")) if os.path.exists(OUT + ".override.json") else {}  # run settings kept beside the output
SHOTS = int(_ov.get("SHOTS", SHOTS))
ORACLE = str(_ov.get("ORACLE", os.environ.get("ORACLE", "1"))) == "1"   # 0: skip the oracle decode (D0C only, about 2x faster)
REPS = int(_ov.get("REPS", os.environ.get("REPS", "1")))
REP0 = int(os.environ.get("REP0", "0"))                # first rep index (extra statistics elsewhere use disjoint reps)
TM = int(os.environ.get("TM", "0"))                   # merge rounds; 0 means d
ANCHOR = os.environ.get("ANCHOR", "unif")
EVENT_SEED = int(os.environ.get("BANK", str(EVENT_SEED)))
CAP = int(os.environ.get("CAP", "0"))
PROFILE = os.environ.get("PROFILE", "")
MZ, MX = int(os.environ.get("MZ", "0")), int(os.environ.get("MX", "0"))
PRE = int(os.environ.get("PRE", "0"))
END, REF, TAU = int(os.environ.get("END", "0")), os.environ.get("REF", "zz"), float(os.environ.get("TAU", "70"))
PSTART = int(os.environ.get("PSTART", "0"))                 # >0: cap the burst at CAP rounds after onset (S10)
MODES = tuple(os.environ.get("MODES", "X,Z").split(","))
SHARD, NSHARD = int(os.environ.get("SHARD", "0")), int(os.environ.get("NSHARD", "1"))  # job i runs on shard i % NSHARD           # >1: split each (basis, mask, impact) cell into REPS independent jobs


def job(a):
    D, mode, mask, e = a[:4]
    rep = a[4] if len(a) > 4 else 0
    p = _setup()
    import pymatching
    from src.analysis import pacer_continuous as pc
    sch = {"pre": PRE or D + 1, "t_merge": TM or D, "t_zz": MZ or TM or D, "t_xx": MX or TM or D, "gap": 0, "post": D, "keep": "T"}
    lo, hi = p.onset_window({k: v for k, v in sch.items() if k != "keep"})
    win = {"zz": (sch["pre"], sch["pre"] + sch["t_zz"]), "xx": (sch["pre"] + sch["t_zz"], sch["pre"] + sch["t_zz"] + sch["t_xx"])}
    P = p.prepared(mode, D, sch)
    weak = p.mask_memory(D, 0.30).copy()
    if mask == "none":
        weak[:] = True
    elif mask == "chk":   # every check qubit unprotected, data qubits protected
        G = p.cw.geometry(D); weak[:] = np.array([str(r) != "data" for r in G["role"]])
    elif mask in ("all", "quiet"):
        weak[:] = False
    elif mask.startswith("rand"):
        G = p.cw.geometry(D); k = int(mask[4:])
        rng = np.random.default_rng(int(p.task_seed(193, D, k)))
        reg, role = np.array([str(x) for x in G["region"]]), np.array([str(x) for x in G["role"]])
        new = np.zeros_like(weak)
        for r in ("C", "A", "T"):
            for t in ("X-anc", "Z-anc"):
                pool = np.nonzero((reg == r) & (role == t))[0]
                n = int(np.sum(weak[pool]))
                new[rng.choice(pool, n, replace=False)] = True
        assert new.sum() == weak.sum()
        weak = new
    ev = p.sample_events(D, NEV, EVENT_SEED, (0, 0), footprint_scale=FOOT); u = np.random.default_rng(EVENT_SEED + 1).random(NEV)
    onset = int(lo + min(int(u[e] * (hi - lo + 1)), hi - lo)) if ANCHOR == "unif" else int(win[ANCHOR][0] - 2)
    ch = p.channels(P, ev["x0"][e], weak, onset) if not PROFILE else None
    if PROFILE:
        chU = p.channels(P, ev["x0"][e], weak, 0)
        R = np.asarray(chU[0]).shape[0]
        s0 = win["zz"][0] + PSTART
        w = np.zeros(R)
        def put(a, b, v):
            a, b = max(a, 0), min(b, R)
            if b > a: w[a:b] = v
        if PROFILE == "C16": put(s0, s0 + 16, 1.0)
        elif PROFILE == "LW32": put(s0, s0 + 32, 0.5)
        elif PROFILE == "INT": put(s0, s0 + 8, 1.0); put(s0 + 16, s0 + 24, 1.0)
        elif PROFILE == "PULSE":
            e_ = win[REF][1] + END; put(e_ - 16, e_, 1.0)
        elif PROFILE == "EXP":
            t = np.arange(R); w = np.where(t >= s0, np.exp(-(t - s0) / TAU), 0.0)
        elif PROFILE == "PLAT": put(s0, R, 1.0)
        elif PROFILE == "TWO":
            t = np.arange(R); TAUPHI = float(os.environ.get("TAUPHI", "1000"))
            w = np.where(t >= s0, np.exp(-(t - s0) / TAU), 0.0); wphi = np.where(t >= s0, np.exp(-(t - s0) / TAUPHI), 0.0)
        else: raise ValueError(PROFILE)
        ch = tuple(w.reshape(-1, *([1] * (np.asarray(a).ndim - 1))) * np.asarray(a)[10][None] for a in chU)
        if PROFILE == "TWO":   # channel order (gd, qd, ga, qa, pr, e0, e1): dephasing = qd (1), qa (3)
            PHIS = float(os.environ.get("PHISCALE", "1")); PHIQ = float(os.environ.get("PHIQ", "0"))
            if PHIQ > 0:   # measured-style dephasing burst: peak per-round Z probability PHIQ on the hottest qubit,
                # footprint sqrt(relaxation footprint / its max) (wider than the T1 footprint), time course wphi
                gdp, gap_ = np.asarray(chU[0])[10], np.asarray(chU[2])[10]; mx = max(gdp.max(), 1e-30)
                fd, fa = np.sqrt(np.clip(gdp / mx, 0, 1)), np.sqrt(np.clip(gap_ / max(gap_.max(), 1e-30), 0, 1))
                qd_new = np.minimum(0.5, PHIQ * wphi[:, None] * fd[None, :]); qa_new = np.minimum(0.5, PHIQ * wphi[:, None] * fa[None, :])
                ch = (ch[0], qd_new, ch[2], qa_new) + tuple(ch[4:])
            else:
                ch = tuple(np.minimum(0.5, PHIS * wphi.reshape(-1, *([1] * (np.asarray(a).ndim - 1))) * np.asarray(a)[10][None]) if i in (1, 3) else c for i, (a, c) in enumerate(zip(chU, ch)))
        dose_rel = float(w.sum() / 16.0)
    if CAP:   # burst-duration family: all burst excess removed from round onset + CAP on
        ch = p.cap_duration(ch, onset, CAP)
    gd, qd, ga, qa, pr, e0, e1 = ch
    if mask == "quiet":
        gd, qd, ga, qa, pr, e0, e1 = [np.zeros_like(x) for x in ch]
    _c, model = pc.fill_rounds_pair(P["chunks"], P["groups"], P["rid"], P["layout"], gd, qd, ga, qa, pr, 0.5 * (e0 + e1))
    seed = int(p.task_seed(191, D, mode, mask, e)) + (0 if FOOT == 1.0 else int(FOOT * 1000)) + 104729 * rep + 7 * CAP + 1009 * (TM or D) + {"unif": 0, "zz": 11, "xx": 23}[ANCHOR] + (EVENT_SEED - 3_000_301) + (sum(map(ord, PROFILE)) * 131 + 17 * PSTART + 29 * END + 3 * int(TAU) + 37 * (MZ + 2 * MX) + 53 * PRE + (int(os.environ.get("TAUPHI", "1000")) * 3 + 977 + int(10 * float(os.environ.get("PHISCALE", "1"))) * 13 + int(1000 * float(os.environ.get("PHIQ", "0"))) * 17 if PROFILE == "TWO" else 0) + (5 if REF == "xx" else 0) if PROFILE else 0)
    d0c = p.background_correlated(P)
    orc = pymatching.Matching.from_detector_error_model(model.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True), enable_correlations=True) if ORACLE else None
    out = {"tauphi": os.environ.get("TAUPHI", "") if PROFILE == "TWO" else "", "phiscale": os.environ.get("PHISCALE", "1"), "phiq": os.environ.get("PHIQ", "0"), "profile": PROFILE, "pstart": PSTART, "end": END, "ref": REF, "tau": TAU, "pre": sch["pre"], "mz": sch["t_zz"], "mx": sch["t_xx"], "dose_rel": dose_rel if PROFILE else None, "d": D, "mode": mode, "mask": mask, "event": e, "rep": rep, "shots": SHOTS, "d0c": 0, "oracle": 0 if ORACLE else None}
    CHK = 50000
    for k in range(0, SHOTS, CHK):   # chunked sampling; the first chunk reproduces the unchunked seed
        n = min(CHK, SHOTS - k)
        det, ob = model.compile_detector_sampler(seed=seed + 7919 * (k // CHK)).sample(n, separate_observables=True)
        out["d0c"] += int((d0c.decode_batch(det, enable_correlations=True) != ob).any(1).sum())
        if ORACLE:
            out["oracle"] += int((orc.decode_batch(det, enable_correlations=True) != ob).any(1).sum())
    if mask == "memory" and e == 0 and os.environ.get("BG", "1") == "1":
        bdet, bob = P["background"].compile_detector_sampler(seed=seed + 1).sample(SHOTS * 4, separate_observables=True)
        out["bg_shots"] = SHOTS * 4
        out["bg_d0c"] = int((d0c.decode_batch(bdet, enable_correlations=True) != bob).any(1).sum())
    return out


def main():
    t0 = time.time()
    MASKS = os.environ.get("MASKS", "none,memory,all").split(",")
    ck = OUT + ".jsonl"
    cells = [json.loads(l) for l in open(ck)] if os.path.exists(ck) else []
    done = {(c["d"], c["mode"], c["mask"], c["event"], c.get("rep", 0)) for c in cells}
    jobs = [(D, m, k, e, r) for D in DS for m in MODES for k in MASKS for e in range(NEV) for r in range(REP0, REP0 + REPS)]
    jobs = [j for i, j in enumerate(jobs) if i % NSHARD == SHARD and j not in done]
    with ProcessPoolExecutor(WORKERS) as ex:
        for c in ex.map(job, jobs, chunksize=1):
            cells.append(c)
            open(ck, "a").write(json.dumps(c) + "\n")
            if len(cells) % 16 == 0:
                print(len(cells), "/", len(jobs), round((time.time() - t0) / 60, 1), flush=True)
    json.dump({"doc": __doc__, "cells": cells, "minutes": (time.time() - t0) / 60}, open(OUT, "w"), indent=1)
    print("minutes", (time.time() - t0) / 60)


if __name__ == "__main__":
    main()
