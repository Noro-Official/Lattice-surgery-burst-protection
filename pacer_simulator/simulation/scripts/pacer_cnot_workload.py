#!/usr/bin/env python
"""Lattice-surgery CNOT as a PACER workload (preparation; no benchmark is defined or run here).

    L-shaped layout at d = 13 (`src/analysis/pacer_cnot_surgery.py`): ancilla patch A, control C above (ZZ merge),
    target T to the right (XX merge).  One continuous sequence, one fixed protection mask:
    PRE memory rounds -> ZZ merge (T_MERGE) -> GAP memory rounds -> XX merge (T_MERGE) -> A read out -> POST rounds.
    Inputs / outputs: mode "Z" (|00>; Z_C, Z_C Z_T) and mode "X" (|++>; X_T, X_C X_T), frame included.
Same noise slots, SI1000 background, burst channel, state-conditioned readout and decoders as the three-patch workload.

Modes: geometry      device, chip, roles, memory-rule and two-interface-heuristic masks, where the budget is asked for
       smoke         one burst trajectory and one quiet block through the full pipeline (D0 and F), with timing
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

for _n in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_n, "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.analysis import pacer_cnot_surgery as cn, pacer_lattice_surgery as ls  # noqa: E402

# The distance is fixed per process by PACER_CNOT_D (default 13).  Each merge and the gap between them last D rounds, as at
# d = 13; pitch, chip margin, noise and burst parameters do not depend on D.
D = int(os.environ.get("PACER_CNOT_D", "13"))
OUT = ROOT / ("data/reports/pacer_cnot_v0" if D == 13 else f"data/reports/pacer_cnot_v0_d{D}")
PRE, T_MERGE, GAP, POST = 32, D, D, 64
BUDGET = {13: 153, 11: 111}.get(D)                                          # weak ancillas: 28.8% of 532 at d = 13, 28.9% of 384 at d = 11
P_BG = 1e-3
CHIP_W_MEMORY, IMPACT_MARGIN = 30.0, 1.15
SEAM_BAND = 6
SCRATCH_SEED = 99990048
_C: dict = {}


def names(pre: int = PRE, post: int = POST, d: int = D, gap: int = GAP, keep: str = "T") -> list:
    return cn.phases(d, pre, d, gap, d, post, keep=keep)


def prepared(mode: str, pre: int = PRE, post: int = POST, d: int = D, gap: int = GAP, keep: str = "T", inputs: tuple = (0, 0)) -> dict:
    """Same fields as `pacer_three_patch.prepared`.  keep = "A": the target-teleporting variant; inputs: the input case."""
    key = ("prep", mode, pre, post, d, gap) if (keep == "T" and not any(inputs)) else ("prep", mode, pre, post, d, gap, keep, tuple(inputs))
    if key not in _C:
        from src.analysis import pacer_bridge_v1_qec as qec, pacer_continuous as pc, pacer_surgery_continuous as sx
        nm = names(pre, post, d, gap, keep)
        cc = cn.cnot_circuit(d, mode, nm, inputs=tuple(inputs))
        tpl = cn.template_cnot(d, mode, nm, P_BG, inputs=tuple(inputs))
        ch, gr, rid = pc.split_rounds(tpl)
        R = len(nm)
        if max(rid) != R:
            raise AssertionError("slot rounds do not end at the final data measurement")
        bg = cn.noisy_cnot(d, mode, nm, P_BG, inputs=tuple(inputs))
        if bg.num_detectors != tpl.num_detectors or bg.num_measurements != tpl.num_measurements:
            raise AssertionError("template and background circuit disagree")
        fixed = ls.matcher_for(bg)
        _C[key] = {"layout": cc.layout, "chunks": ch, "groups": gr, "rid": rid, "R": R, "phases": nm, "records": sx.record_map(tpl, cc.layout), "observables": cc.observables,
                   "detector_phase": cc.detector_phase, "background": bg, "fixed": fixed, "fmask": qec.observable_support_mask(fixed), "template": tpl}
    return _C[key]


def geometry(d: int = D) -> dict:
    key = ("geo", d)
    if key not in _C:
        config, _p = ls.load_params()
        dsd = config["design_study"]
        pitch, cell = float(dsd["pitch_mm"]), float(dsd["cell_mm"])
        unit = pitch / math.sqrt(2.0)
        lay = cn.cnot_layout(d)
        span = 4 * d + 2                                                   # lattice units of the L's bounding square
        margin = CHIP_W_MEMORY / 2.0 - d * unit                            # the outer margin of the one-patch chip
        W = math.ceil((span * unit + 2 * margin) / cell - 1e-9) * cell
        ids = lay.site_ids
        pos = np.array([[W / 2 + (lay.coordinates[q][0] - span / 2) * unit, W / 2 + (lay.coordinates[q][1] - span / 2) * unit] for q in ids])
        _C[key] = {"layout": lay, "pos": pos, "chip": (W, W), "role": np.array([lay.role[q] for q in ids]), "region": np.array([lay.region[q] for q in ids]),
                   "seam": np.array([q in lay.seam_only for q in ids]), "coords": np.array([lay.coordinates[q] for q in ids], float), "margin_mm": margin, "unit_mm": unit}
    return _C[key]


def mapping(n_events: int, seed: int, d: int = D) -> dict:
    """Event doses per site: the surgery mapping rules (impacts uniform over the bounding box of the sites + 1.15 mm,
    kappa x 0.5 loss with the reference total) on a square chip that holds the L with the one-patch outer margin.
    One quadrant of the chip carries no qubits; impacts there are part of the declared burst population."""
    key = ("map", d, n_events, seed)
    if key not in _C:
        from scripts import pacer_vulnerability_surgery as vs
        G = geometry(d)
        M = dict(vs.mapping(d, n_events, seed, sites_override=G["pos"], chip_override=G["chip"]))
        M["layout"] = G["layout"]
        _C[key] = M
    return _C[key]


def local_xy(d: int = D) -> np.ndarray:
    """Coordinates of every site inside its own patch (seam-only sites: nan)."""
    G = geometry(d)
    S = 2 * d + 2
    out = np.full((len(G["coords"]), 2), np.nan)
    for i, (c, reg) in enumerate(zip(G["coords"], G["region"])):
        if reg in ("A", "C", "T"):
            out[i] = (c[0] - (S if reg == "T" else 0), c[1] - (S if reg == "C" else 0))
    return out


def donor_rank(d: int = D) -> np.ndarray:
    """Priority under the memory boundary rule (lower = weakened earlier): Z checks by distance to the nearest
    horizontal (X) boundary of their own patch, X checks by distance to the nearest vertical (Z) boundary."""
    G = geometry(d)
    loc = local_xy(d)
    out = np.full(len(loc), np.inf)
    for i, r in enumerate(G["role"]):
        if r == "data" or G["seam"][i]:
            continue
        x, y = loc[i]
        out[i] = min(y, 2 * d - y) if r == "Z-anc" else min(x, 2 * d - x)
    return out


def mask_memory(d: int = D, counts: dict | None = None) -> np.ndarray:
    """The memory boundary rule applied to each patch (the rule's own selection and tie-break), seam-only sites protected."""
    from src.analysis import pacer_bridge_v1_qec as qec
    G = geometry(d)
    pl = qec.patch_layout(d)
    local = {(int(x), int(y)): q for q, (x, y) in pl.coordinates.items()}
    unp = ls.memory_rule_unprotected(d, counts)
    loc = local_xy(d)
    return np.array([(not G["seam"][i]) and G["role"][i] != "data" and local[(int(loc[i][0]), int(loc[i][1]))] in unp for i in range(len(loc))])


def seam_distance(d: int = D) -> dict:
    """Lattice distance of every site to each interface (inf for sites of the patch not adjacent to it)."""
    G = geometry(d)
    c, reg = G["coords"], G["region"]
    s = 2 * d + 1
    zz = np.where(np.isin(reg, ("A", "C", "seam_zz")), np.abs(c[:, 1] - s), np.inf)
    xx = np.where(np.isin(reg, ("A", "T", "seam_xx")), np.abs(c[:, 0] - s), np.inf)
    return {"zz": zz, "xx": xx}


def mask_seam(d: int = D, mem: np.ndarray | None = None) -> np.ndarray:
    """Two-interface heuristic: no weak ancilla within SEAM_BAND of either interface; donors in the memory rule's
    priority order outside both bands (the three-patch seam heuristic with two interfaces of different type)."""
    G = geometry(d)
    mem = mask_memory(d) if mem is None else mem
    sd = seam_distance(d)
    band = (sd["zz"] <= SEAM_BAND) | (sd["xx"] <= SEAM_BAND)
    rank = donor_rank(d)
    out = mem.copy()
    for t in ("Z", "X"):
        typ = G["role"] == f"{t}-anc"
        take = np.nonzero(mem & typ & band)[0]
        out[take] = False
        cand = [int(i) for i in np.argsort(rank, kind="stable") if typ[i] and np.isfinite(rank[i]) and not mem[i] and not band[i]]
        if len(cand) < len(take):
            raise ValueError(f"two-interface heuristic infeasible for {t}: {len(take)} to move, {len(cand)} donors")
        out[cand[:len(take)]] = True
    assert out.sum() == mem.sum()
    return out


DESIGN_SEED = 20456000                                                     # device, chip and channel parameters only; no sampled event is used
STAGES = {"cnot": (0, 1), "cnot_zz": (0,), "cnot_xx": (1,), "cnotA": (0, 1), "cnot_d11": (0, 1)}   # cnotA: the target-teleporting variant; cnot_d11: the same gate at d = 11


def budget_counts(total_weak: int) -> dict:
    """Weak ancillas per patch and type for a device budget (the memory rule's own Z : X split, 22 : 29)."""
    if total_weak % 3:
        raise ValueError("the budget must be a multiple of the number of patches")
    per = total_weak // 3
    z = int(round(22 * per / 51))
    return {"Z": z, "X": per - z}


def workload_for_procedure(adapter, pre_w: int, post_w: int, lead: int, name: str = "cnot") -> dict:
    """Everything `pacer_alloc_procedure` may read.  "cnot": one design burst before each merge (the frozen procedure's
    rule, whole circuit).  "cnot_zz" / "cnot_xx": the same circuit window and outputs with the design burst of that
    stage only (stage-by-stage comparator)."""
    if name.startswith("cnot_d") and int(name[6:]) != D:
        raise ValueError(f"workload {name} needs PACER_CNOT_D={name[6:]} (this process has D = {D})")
    if not name.startswith("cnot_d") and D != 13:
        raise ValueError("the d = 13 workload names must not be used with another PACER_CNOT_D")
    G = geometry()
    M = mapping(16, DESIGN_SEED)
    onsets = [pre_w - lead, pre_w + T_MERGE + GAP - lead]
    if name.startswith("cnot_b"):                                         # the standard CNOT at another protection budget (both design bursts)
        return {"M": M, "x0": M["x0"], "adapter": adapter, "coords_xy": G["coords"], "role": G["role"], "seam": G["seam"], "obs": cn.OBS,
                "prepared": lambda b: prepared(b, pre_w, post_w), "onsets_w": onsets, "start": mask_memory(counts=budget_counts(int(name[6:]))), "donor_rank": donor_rank()}
    return {"M": M, "x0": M["x0"], "adapter": adapter, "coords_xy": G["coords"], "role": G["role"], "seam": G["seam"], "obs": cn.OBS,
            "prepared": lambda b: prepared(b, pre_w, post_w, keep=("A" if name == "cnotA" else "T")), "onsets_w": [onsets[k] for k in STAGES[name]], "start": mask_memory(counts=(None if D == 13 else budget_counts(BUDGET))), "donor_rank": donor_rank()}


def combine_stage_masks(stage_masks: list, d: int = D) -> np.ndarray:
    """Stage-by-stage allocation at the same budget (rule fixed before any stage mask existed): per ancilla type, a
    site is ranked by the number of stage masks that leave it weak (more first), then by the memory rule's priority,
    then by index; the first `budget of that type` sites are weak."""
    G = geometry(d)
    rank = donor_rank(d)
    votes = np.sum([np.asarray(m, int) for m in stage_masks], axis=0)
    mem = mask_memory(d)
    out = np.zeros(len(mem), bool)
    for t in ("Z", "X"):
        typ = (G["role"] == f"{t}-anc") & np.isfinite(rank)
        ids = np.nonzero(typ)[0]
        order = sorted(ids, key=lambda i: (-votes[i], rank[i], i))
        out[order[:int((mem & (G["role"] == f"{t}-anc")).sum())]] = True
    return out


def mode_geometry() -> int:
    G = geometry()
    lay = G["layout"]
    role, reg = G["role"], G["region"]
    mem = mask_memory(counts=(None if D == 13 else budget_counts(BUDGET)))
    seam = mask_seam(mem=mem)
    sd = seam_distance()
    M = mapping(64, SCRATCH_SEED)
    out = {"chip_mm": list(G["chip"]), "sites": len(role), "roles": {k: int((role == k).sum()) for k in ("data", "X-anc", "Z-anc")}, "seam_only": int(G["seam"].sum()),
           "regions": {k: int((reg == k).sum()) for k in ("A", "C", "T", "seam_zz", "seam_xx")}, "mapping_checks": M["checks"], "impact_box": M["impact_box"]}
    print(f"chip {G['chip'][0]:.1f} x {G['chip'][1]:.1f} mm (outer margin {G['margin_mm']:.2f} mm); {out['sites']} sites {out['roles']}, {out['seam_only']} exist only during a merge; regions {out['regions']}")
    print(f"mapping checks {M['checks']}; impact box half-widths {[round(v, 2) for v in M['impact_box']['half_mm']]} mm")
    print("where each mask puts its weak ancillas (lattice units from an interface; a site of A can be near both):")
    for name, w in (("memory rule", mem), ("two-interface heuristic", seam)):
        row = {}
        for t in ("Z", "X"):
            typ = role == f"{t}-anc"
            row[t] = {"total": int((w & typ).sum()), "near ZZ seam": int((w & typ & (sd["zz"] <= SEAM_BAND)).sum()), "near XX seam": int((w & typ & (sd["xx"] <= SEAM_BAND)).sum()),
                      "by patch": {p: int((w & typ & (reg == p)).sum()) for p in ("A", "C", "T")}}
        out[name] = row
        print(f"  {name}: {row}")
    avail = {t: int(((role == f'{t}-anc') & ~G['seam'] & ~((sd['zz'] <= SEAM_BAND) | (sd['xx'] <= SEAM_BAND))).sum()) for t in ("Z", "X")}
    out["ancillas_outside_both_bands"] = avail
    print(f"ancillas outside both bands: {avail} (budget per type: Z {int((mem & (role == 'Z-anc')).sum())}, X {int((mem & (role == 'X-anc')).sum())})")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "geometry.json").write_text(json.dumps(out, indent=1, default=float))
    return 0


def mode_smoke() -> int:
    """Pipeline port check: one heavy burst trajectory per mode and mask through sampling, D0 and F; one quiet block."""
    import pymatching
    from src.analysis import pacer_continuous as pc, pacer_readout_model as rm, pacer_surgery_continuous as sx
    M = mapping(64, SCRATCH_SEED)
    adapter = rm.ReadoutAdapter(rm.ReadoutParameters(), cache_dir=ROOT / "tmp")
    e = int(np.argsort(M["x0"].sum(1))[-4])                                # a heavy event of a scratch sample
    masks = {"memory": mask_memory(), "seam": mask_seam(), "universal": np.zeros(len(geometry()["role"]), bool)}
    res = {}
    for mode in ("Z", "X"):
        t0 = time.perf_counter()
        P = prepared(mode)
        lay = P["layout"]
        t_prep = time.perf_counter() - t0
        q, _e0, _e1 = sx.fill(P, M, None, sx.design(M, masks["universal"]), adapter, None)
        det, obs, _y = sx.sample(q, 4096, 11, P["records"], _e0, _e1)
        if P["fmask"] is not None:
            det &= P["fmask"][None, :]
        quiet = int((P["fixed"].decode_batch(det) != obs).any(1).sum())
        print(f"mode {mode}: {len(lay.site_ids)} sites, {P['R']} rounds, {P['background'].num_detectors} detectors, prepared in {t_prep:.0f} s | quiet D0 failures {quiet} / 4096", flush=True)
        for name, w in masks.items():
            t1 = time.perf_counter()
            des = sx.design(M, w)
            onset = PRE - 8
            gd, qd, ga, qa, pr, e0, e1 = pc.trajectory_channels(M["x0"][e], des, M["pstar"], lay, adapter, P["R"], onset)
            circ, model = pc.fill_rounds_pair(P["chunks"], P["groups"], P["rid"], lay, gd, qd, ga, qa, pr, 0.5 * (e0 + e1))
            det, obs, _y = sx.sample(circ, 512, 12, P["records"], e0, e1)
            if P["fmask"] is not None:
                det &= P["fmask"][None, :]
            f0 = P["fixed"].decode_batch(det) != obs
            mF = pymatching.Matching.from_detector_error_model(model.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True))
            fF = mF.decode_batch(det) != obs
            res[f"{mode}|{name}"] = {"D0": f0.sum(0).astype(int).tolist(), "F": fF.sum(0).astype(int).tolist(), "seconds": time.perf_counter() - t1, "max_eps1": float(e1.max())}
            print(f"    {name:9s} onset {onset}: D0 {f0.sum(0).astype(int).tolist()} any {int(f0.any(1).sum())} | F {fF.sum(0).astype(int).tolist()} any {int(fF.any(1).sum())} of 512 | max eps1 {e1.max():.2f} | {time.perf_counter() - t1:.0f} s", flush=True)
    (OUT / "smoke.json").write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "geometry":
        raise SystemExit(mode_geometry())
    if mode == "smoke":
        raise SystemExit(mode_smoke())
    print(__doc__)
