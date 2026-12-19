"""Calibrated matcher (decoder F) without regenerating its detector error model for every trajectory (2026-10-07).

The model circuit of a trajectory is the fixed template plus burst channels in fixed slots; only their probabilities
change from event to event.  Stim's decomposed detector error model is then a FIXED set of lines (one per distinct
symptom, each decomposed into the same graph edges) whose probabilities are XOR-combinations of the mechanisms with
that symptom, and PyMatching merges the lines' components into a FIXED edge set by the same combination.  So

    log(1 - 2 p_line) = log(1 - 2 p_background(line)) + sum over slot Paulis with that symptom of log(1 - 2 p)
    log(1 - 2 p_edge) = sum over lines containing the edge of log(1 - 2 p_line)

Precomputed once per (workload, basis):  the symptom of an X and of a Z error in every slot (frame simulation of the
noiseless template; Y = X xor Z), the reference line table and its decomposition (one stim call on a template with
every slot switched on), the background line probabilities, and the edge list / fault ids (one PyMatching build).
Per trajectory: slot probabilities by array arithmetic (the same formulas as `pacer_continuous.fill_rounds_pair`),
two sparse sums, and `pymatching.Matching.from_check_matrix`.

Equality with the stim route is not assumed: `verify` compares every edge probability and the decoded outcomes.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import scipy.sparse as sp
import stim

from . import pacer_continuous as pc
from . import pacer_readout_model as rm

KEY_SEED = 20261007


def _keys(n_det: int, n_obs: int) -> np.ndarray:
    return np.random.default_rng(KEY_SEED).integers(1, 2 ** 63 - 1, size=n_det + n_obs, dtype=np.int64).astype(np.uint64)


def slot_table(groups, rid, layout, nrow: int) -> dict:
    """Arrays over every slot in template order: kind code, qubit, round, data / ancilla position, kind weight."""
    kw = rm.physical_kind_weight()
    dpos = {int(q): i for i, q in enumerate(layout.data_ids)}
    apos = {int(q): i for i, q in enumerate(layout.ancilla_ids)}
    kind, qubit, rnd, grp, isd, pos, w = [], [], [], [], [], [], []
    for i, g in enumerate(groups):
        r = min(rid[i], nrow)
        for k, qb in g:
            kind.append(0 if k == "anc_meas" else (1 if k == "anc_post_reset" else 2))
            qubit.append(qb); rnd.append(r); grp.append(i)
            d = qb in dpos
            isd.append(d); pos.append(dpos[qb] if d else apos[qb]); w.append(kw.get(k, 0.0))
    return {"kind": np.array(kind, np.int8), "qubit": np.array(qubit, np.int64), "round": np.array(rnd, np.int64), "group": np.array(grp, np.int64),
            "is_data": np.array(isd, bool), "pos": np.array(pos, np.int64), "weight": np.array(w, float)}


def slot_probabilities(T: dict, g_data, q_data, g_anc, q_anc, p_reset, p_meas) -> tuple:
    """(pX, pY, pZ) per slot of the MODEL circuit, exactly as `fill_rounds_pair` writes them."""
    r, pos, d = T["round"], T["pos"], T["is_data"]
    if "_runtime_indices" not in T:
        data, ancilla = np.flatnonzero(d), np.flatnonzero(~d)
        T["_runtime_indices"] = (data, ancilla, r[data], pos[data],
                                  r[ancilla], pos[ancilla], np.where(d, 0, pos),
                                  T["kind"] == 0, T["kind"] == 1, T["kind"] == 2)
    data, ancilla, rd, pd, ra, pa, a, meas, rst, noise = T["_runtime_indices"]
    gd, ga = np.asarray(g_data), np.asarray(g_anc)
    qd, qa = np.asarray(q_data), np.asarray(q_anc)
    g = np.empty(len(r), dtype=np.result_type(gd, ga))
    q = np.empty(len(r), dtype=np.result_type(qd, qa))
    g[data], g[ancilla] = gd[rd, pd], ga[ra, pa]
    q[data], q[ancilla] = qd[rd, pd], qa[ra, pa]
    w = T["weight"]
    gl = 1.0 - (1.0 - g) ** w
    ql = 0.5 * (1.0 - (1.0 - 2.0 * q) ** w)
    px = gl / 4.0
    pz_ad = (2.0 - gl - 2.0 * np.sqrt(np.maximum(1.0 - gl, 0.0))) / 4.0
    pi = 1.0 - 2.0 * px - pz_ad
    pz = pz_ad * (1.0 - ql) + pi * ql
    on = noise & ((g > 0) | (q > 0))
    pX, pY, pZ = disjoint_to_independent(np.where(on, px, 0.0), np.where(on, px, 0.0), np.where(on, pz, 0.0))
    pX = np.where(meas, np.asarray(p_meas)[r, a], pX)
    pX = np.where(rst, np.asarray(p_reset)[r, a], pX)
    return pX, pY, pZ


def disjoint_to_independent(x, y, z) -> tuple:
    """Stim's conversion of a PAULI_CHANNEL_1 (mutually exclusive X, Y, Z with probabilities x, y, z) into independent
    X, Y, Z mechanisms, as used under `approximate_disjoint_errors`:  with u v = 1 - 2 (x + y), v w = 1 - 2 (y + z),
    u w = 1 - 2 (x + z), the independent probabilities are (1 - u) / 2, (1 - v) / 2, (1 - w) / 2 when all three are
    valid; otherwise (and when at most one component is non-zero) stim keeps x, y, z as they are.  Checked against stim
    on 4,500 channels (`tmp/pc3.py`): absolute agreement at the 1e-16 level."""
    x, y, z = np.asarray(x, float), np.asarray(y, float), np.asarray(z, float)
    A, B, C = 1 - 2 * (x + y), 1 - 2 * (y + z), 1 - 2 * (x + z)
    ok = (A > 0) & (B > 0) & (C > 0) & (((x == 0).astype(int) + (y == 0) + (z == 0)) < 2)
    As, Bs, Cs = np.where(ok, A, 1.0), np.where(ok, B, 1.0), np.where(ok, C, 1.0)
    a, b, c = (1 - np.sqrt(As * Cs / Bs)) / 2, (1 - np.sqrt(As * Bs / Cs)) / 2, (1 - np.sqrt(Bs * Cs / As)) / 2
    ok &= (a >= 0) & (b >= 0) & (c >= 0)
    return np.where(ok, a, x), np.where(ok, b, y), np.where(ok, c, z)


def slot_symptoms(clean_chunks, groups, n_det: int, n_obs: int, batch: int = 8192, progress=None) -> tuple:
    """XOR-hash of the detector / observable symptom of an X error and of a Z error in every slot (hash of Y = their xor)."""
    keys = _keys(n_det, n_obs)
    sizes = np.array([len(g) for g in groups])
    start = np.concatenate([[0], np.cumsum(sizes)])
    n_slots = int(start[-1])
    qubit = np.array([qb for g in groups for _k, qb in g], np.int64)
    grp = np.repeat(np.arange(len(groups)), sizes)
    n_q = max(int(qubit.max()) + 1, max(c.num_qubits for c in clean_chunks))
    hx, hz = np.zeros(n_slots, np.uint64), np.zeros(n_slots, np.uint64)
    inst = np.arange(2 * n_slots)                                          # instance 2 s = X in slot s, 2 s + 1 = Z in slot s
    t0 = time.perf_counter()
    for b0 in range(0, len(inst), batch):
        ids = inst[b0:b0 + batch]
        nb = len(ids)
        s = ids // 2
        isz = (ids % 2).astype(bool)
        sim = stim.FlipSimulator(batch_size=nb, disable_stabilizer_randomization=True, num_qubits=n_q, seed=1)
        g_of = grp[s]
        order = np.argsort(g_of, kind="stable")
        lo = np.searchsorted(g_of[order], np.arange(len(groups)), side="left")
        hi = np.searchsorted(g_of[order], np.arange(len(groups)), side="right")
        for i, chunk in enumerate(clean_chunks):
            sim.do(chunk)
            if i < len(groups) and hi[i] > lo[i]:
                sel = order[lo[i]:hi[i]]
                for flag, pauli in ((False, "X"), (True, "Z")):
                    m = sel[isz[sel] == flag]
                    if len(m):
                        mask = np.zeros((n_q, nb), bool)
                        mask[qubit[s[m]], m] = True
                        sim.broadcast_pauli_errors(pauli=pauli, mask=mask)
        dets = sim.get_detector_flips()                                    # [n_det, nb]
        obs = sim.get_observable_flips()
        h = np.zeros(nb, np.uint64)
        di, bi = np.nonzero(dets)
        np.bitwise_xor.at(h, bi, keys[di])
        oi, bi = np.nonzero(obs)
        np.bitwise_xor.at(h, bi, keys[n_det + oi])
        hx[s[~isz]] = h[~isz]
        hz[s[isz]] = h[isz]
        if progress:
            progress(f"symptoms: {min(b0 + nb, len(inst))}/{len(inst)} instances, {time.perf_counter() - t0:.0f} s")
    return hx, hz


def _line_table(dem, n_det: int, n_obs: int):
    """Per error line of a decomposed DEM: its text key (stim keeps one line per DECOMPOSED form, so several lines can
    share a full symptom), probability, hash of the full symptom, and its components as (u, v or -1)."""
    keys = _keys(n_det, n_obs)
    names, prob, hsh, comps = [], [], [], []
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        h = 0
        cur, cc, parts = [], [], []
        for t in inst.targets_copy() + [None]:
            if t is None or t.is_separator():
                if len(cur) > 2:
                    raise ValueError("a component with more than two detectors")
                if cur:
                    cc.append((cur[0], cur[1] if len(cur) == 2 else -1))
                parts.append("^")
                cur = []
            elif t.is_relative_detector_id():
                h ^= int(keys[t.val]); cur.append(t.val); parts.append(f"D{t.val}")
            elif t.is_logical_observable_id():
                h ^= int(keys[n_det + t.val]); parts.append(f"L{t.val}")
        names.append(" ".join(parts)); prob.append(float(inst.args_copy()[0])); hsh.append(h); comps.append(cc)
    return names, np.array(prob), np.array(hsh, np.uint64), comps


def build(P: dict, clean_template, progress=None) -> dict:
    """Everything fixed for one prepared (workload, basis).  `clean_template`: the same slot template WITHOUT background noise.

    Which decomposed line a slot Pauli lands in is read from stim itself: three reference models with only the X, only
    the Y or only the Z part of every slot switched on (plus the background).  In each, the lines whose probability
    exceeds the background's are the ones fed by that Pauli type, and log-probability differences count how many slots
    feed each; the frame-simulated symptom of each slot then selects its line.  Every count is checked."""
    import pymatching
    lay, R = P["layout"], P["R"]
    nd, na = len(lay.data_ids), len(lay.ancilla_ids)
    cch, cgr, crid = pc.split_rounds(clean_template)
    if cgr != P["groups"] or list(crid) != list(P["rid"]):
        raise ValueError("the clean template's slots differ from the prepared template's")
    T = slot_table(P["groups"], P["rid"], lay, R)
    bg = P["background"]
    n_det, n_obs = bg.num_detectors, bg.num_observables
    hx, hz = slot_symptoms(cch, cgr, n_det, n_obs, progress=progress)
    c = 1e-3
    lc = math.log1p(-2.0 * c)
    line_id: dict = {}
    l_bg: list = []
    comps_all: list = []

    def lid(name, comps):
        k = line_id.get(name)
        if k is None:
            k = line_id[name] = len(l_bg)
            l_bg.append(0.0); comps_all.append(comps)
        return k
    bn, bp, _bh, bc = _line_table(bg.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True), n_det, n_obs)
    for name, pr_, cc in zip(bn, bp, bc):
        l_bg[lid(name, cc)] = math.log1p(-2.0 * pr_)
    n_bg = len(l_bg)
    slots = len(T["kind"])
    L = {}
    probe = {"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}
    for name, (ax, ay, az) in probe.items():
        # reference model with only this Pauli of every slot on, written with the same instruction layout as fill_rounds_pair
        ref = stim.Circuit()
        for i, chunk in enumerate(P["chunks"]):
            ref += chunk
            if i < len(P["groups"]):
                parts = []
                for k, qb in P["groups"][i]:
                    if k in ("anc_meas", "anc_post_reset"):
                        if name == "X":
                            parts.append(f"X_ERROR({c!r}) {qb}")
                    else:
                        parts.append(f"PAULI_CHANNEL_1({c * ax!r},{c * ay!r},{c * az!r}) {qb}")
                if parts:
                    ref += stim.Circuit("\n".join(parts))
        rn, rp, rh, rc = _line_table(ref.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True), n_det, n_obs)
        ids = np.array([lid(nm, cc) for nm, cc in zip(rn, rc)])
        lb = np.array([l_bg[k] for k in ids])
        cnt = (np.log1p(-2.0 * rp) - lb) / lc                               # number of slot mechanisms of this type in each line
        n = np.rint(cnt).astype(int)
        if np.abs(cnt - n).max() > 1e-3:
            raise ValueError(f"non-integer slot count in a reference line ({name}): {np.abs(cnt - n).max()}")
        fed = n > 0
        h_fed, id_fed, n_fed = rh[fed], ids[fed], n[fed]
        if len(np.unique(h_fed)) != len(h_fed):
            raise ValueError(f"two {name}-fed lines share a symptom: the line of a slot would be ambiguous")
        order = np.argsort(h_fed)
        sh = h_fed[order]
        h_slot = {"X": hx, "Y": hx ^ hz, "Z": hz}[name]
        active = np.ones(slots, bool) if name == "X" else (T["kind"] == 2)
        k = np.clip(np.searchsorted(sh, h_slot), 0, max(len(sh) - 1, 0))
        ok = (sh[k] == h_slot) if len(sh) else np.zeros(slots, bool)
        Lk = np.where(ok & active, id_fed[order[k]] if len(sh) else -1, -1)
        trivial = active & (h_slot == 0)
        if (active & ~ok & ~trivial).any():
            raise ValueError(f"{int((active & ~ok & ~trivial).sum())} slot {name} symptoms have no fed reference line")
        got = np.bincount(Lk[Lk >= 0], minlength=len(l_bg))
        want = np.zeros(len(l_bg), int)
        want[id_fed] = n_fed
        if not np.array_equal(got, want):
            raise ValueError(f"slot counts per line disagree with stim for {name}: {int((got != want).sum())} lines")
        L[name] = Lk
        if progress:
            progress(f"reference {name}: {len(rn)} lines, {int(fed.sum())} fed by slots")
    n_lines = len(l_bg)
    # the edge set and fault ids: one matcher built from a model with everything on
    _c, full = pc.fill_rounds_pair(P["chunks"], P["groups"], P["rid"], lay, np.full((R + 1, nd), c), np.full((R + 1, nd), c), np.full((R + 1, na), c), np.full((R + 1, na), c),
                                   np.full((R + 1, na), c), np.full((R + 1, na), c))
    m_ref = pymatching.Matching.from_detector_error_model(full.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True))
    edges = m_ref.edges()
    eidx = {(u, -1 if v is None else v): j for j, (u, v, _d) in enumerate(edges)}
    eidx.update({(v, u): j for (u, v), j in list(eidx.items()) if v >= 0})
    ce, cl = [], []
    for li, cc in enumerate(comps_all):
        for u, v in cc:
            ce.append(eidx[(int(u), int(v))]); cl.append(li)
    inc = sp.csr_matrix((np.ones(len(ce)), (ce, cl)), shape=(len(edges), n_lines))
    inc.data = inc.data % 2                                                # an edge listed twice in one line cancels
    inc.eliminate_zeros()
    rows, cols = [], []
    for j, (u, v, _d) in enumerate(edges):
        rows.append(u); cols.append(j)
        if v is not None:
            rows.append(v); cols.append(j)
    H = sp.csc_matrix((np.ones(len(rows), np.uint8), (rows, cols)), shape=(n_det, len(edges)))
    fr, fc_ = [], []
    for j, (_u, _v, d) in enumerate(edges):
        for f in d["fault_ids"]:
            fr.append(f); fc_.append(j)
    F = sp.csc_matrix((np.ones(len(fr), np.uint8), (fr, fc_)), shape=(n_obs, len(edges)))
    return {"T": T, "LX": L["X"], "LY": L["Y"], "LZ": L["Z"], "l_bg": np.array(l_bg), "inc": inc, "H": H, "F": F, "n_lines": n_lines, "n_edges": len(edges), "n_background_lines": n_bg}


def edge_probabilities(C: dict, g_data, q_data, g_anc, q_anc, p_reset, p_meas) -> np.ndarray:
    pX, pY, pZ = slot_probabilities(C["T"], g_data, q_data, g_anc, q_anc, p_reset, p_meas)
    l = C["l_bg"].copy()
    for L, p in ((C["LX"], pX), (C["LY"], pY), (C["LZ"], pZ)):
        m = (L >= 0) & (p > 0)
        l += np.bincount(L[m], weights=np.log1p(-2.0 * p[m]), minlength=C["n_lines"])
    le = C["inc"] @ l
    return 0.5 * (1.0 - np.exp(le))


def matcher(C: dict, g_data, q_data, g_anc, q_anc, p_reset, p_meas) -> Any:
    import pymatching
    p = np.clip(edge_probabilities(C, g_data, q_data, g_anc, q_anc, p_reset, p_meas), 1e-300, 1 - 1e-16)
    return pymatching.Matching.from_check_matrix(C["H"], weights=np.log((1.0 - p) / p), faults_matrix=C["F"])


def verify(C: dict, P: dict, g_data, q_data, g_anc, q_anc, p_reset, p_meas, det=None) -> dict:
    """Compare with the stim route on one trajectory: edge set, edge probabilities, and (if detectors are given) decodes."""
    import pymatching
    _c, model = pc.fill_rounds_pair(P["chunks"], P["groups"], P["rid"], P["layout"], g_data, q_data, g_anc, q_anc, p_reset, p_meas)
    m0 = pymatching.Matching.from_detector_error_model(model.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True))
    p = edge_probabilities(C, g_data, q_data, g_anc, q_anc, p_reset, p_meas)
    e0 = {(u, -1 if v is None else v): d["error_probability"] for u, v, d in m0.edges()}
    cols = C["H"].tocsc()
    mine = {}
    for j in range(C["n_edges"]):
        r = cols.indices[cols.indptr[j]:cols.indptr[j + 1]]
        mine[(int(r[0]), int(r[1]) if len(r) == 2 else -1)] = p[j]
    mine.update({(v, u): x for (u, v), x in list(mine.items()) if v >= 0})
    worst, missing = 0.0, 0
    for k, x in e0.items():
        if k not in mine:
            missing += 1
            continue
        worst = max(worst, abs(mine[k] - x) / max(x, 1e-300))
    extra = sum(1 for j in range(C["n_edges"]) if p[j] > 1e-15) - (len(e0) - missing)
    out = {"stim_edges": len(e0), "missing_from_fast": missing, "fast_edges_with_probability": int((p > 1e-15).sum()), "extra_in_fast": int(extra), "max_relative_difference": worst}
    if det is not None:
        a = m0.decode_batch(det)
        b = matcher(C, g_data, q_data, g_anc, q_anc, p_reset, p_meas).decode_batch(det)
        out["decodes_identical"] = bool((a == b).all())
        out["shots_differing"] = int((a != b).any(1).sum())
    return out
