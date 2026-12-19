"""Exact fast paths for the per-trajectory work of the PACER benchmarks, and a soft-information decoder (2026-10-07).

`fast_fill`      the trajectory circuit of `pacer_continuous.fill_rounds_pair(..., p_meas=None)` assembled from array
                 arithmetic and pre-formatted strings.  Used only where `check_fill` has shown circuit equality.
`SoftDecoder`    matching whose measurement-error weights depend on each REPORTED ancilla bit.  Burst readout errors are
                 strongly one-sided (a 1 is read as 0 far more often than the reverse), so a reported 0 near a burst
                 is unreliable and a reported 1 is not.  For record y of ancilla a in round r, with burst misread
                 rates eps0, eps1 and prior occupancy pi = P(true bit = 1):
                     P(flip | y = 0) = pi eps1 / (pi eps1 + (1 - pi)(1 - eps0))
                     P(flip | y = 1) = (1 - pi) eps0 / ((1 - pi) eps0 + pi (1 - eps1))
                 replaces the state-averaged flip probability of that readout slot; everything else is the calibrated
                 matcher's model.  One matcher per shot (0.1 s with `from_check_matrix`).  The rates are the
                 trajectory's own (oracle, as for F); pi comes from burst-free calibration shots.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import stim

from . import pacer_fast_calibrated as fc


# ------------------------------------------------------------------ circuit assembly
def fill_tables(P: dict, C: dict) -> dict:
    T = C["T"]
    sizes = np.array([len(g) for g in P["groups"]])
    start = np.concatenate([[0], np.cumsum(sizes)])
    return {"start": start, "qs": [str(int(q)) for q in T["qubit"]]}


def fast_fill(P: dict, C: dict, FT: dict, g_data, q_data, g_anc, q_anc, p_reset):
    T = C["T"]
    r, pos, d = T["round"], T["pos"], T["is_data"]
    g = np.where(d, np.asarray(g_data)[r, np.where(d, pos, 0)], np.asarray(g_anc)[r, np.where(d, 0, pos)])
    q = np.where(d, np.asarray(q_data)[r, np.where(d, pos, 0)], np.asarray(q_anc)[r, np.where(d, 0, pos)])
    w = T["weight"]
    gl = 1.0 - (1.0 - g) ** w
    ql = 0.5 * (1.0 - (1.0 - 2.0 * q) ** w)
    px = gl / 4.0
    pz_ad = (2.0 - gl - 2.0 * np.sqrt(np.maximum(1.0 - gl, 0.0))) / 4.0
    pi = 1.0 - 2.0 * px - pz_ad
    pz = pz_ad * (1.0 - ql) + pi * ql
    kind = T["kind"]
    pauli = (kind == 2) & ((g > 0) | (q > 0)) & ((px != 0) | (pz != 0))
    pr = np.asarray(p_reset)[r, np.where(d, 0, pos)]
    reset = (kind == 1) & (pr > 0)
    qs = FT["qs"]
    line = [None] * len(kind)
    ip = np.nonzero(pauli)[0]
    rx, rz = list(map(repr, px[ip].tolist())), list(map(repr, pz[ip].tolist()))
    for i, a, b in zip(ip.tolist(), rx, rz):
        line[i] = "PAULI_CHANNEL_1(" + a + "," + a + "," + b + ") " + qs[i]
    ir = np.nonzero(reset)[0]
    for i, a in zip(ir.tolist(), map(repr, pr[ir].tolist())):
        line[i] = "X_ERROR(" + a + ") " + qs[i]
    out = stim.Circuit()
    st = FT["start"]
    chunks = P["chunks"]
    for i, chunk in enumerate(chunks):
        out += chunk
        if i < len(st) - 1:
            parts = [x for x in line[st[i]:st[i + 1]] if x is not None]
            if parts:
                out += stim.Circuit("\n".join(parts))
    return out


def check_fill(P: dict, C: dict, FT: dict, layout, g_data, q_data, g_anc, q_anc, p_reset) -> bool:
    from . import pacer_continuous as pc
    ref, _none = pc.fill_rounds_pair(P["chunks"], P["groups"], P["rid"], layout, g_data, q_data, g_anc, q_anc, p_reset, None)
    return fast_fill(P, C, FT, g_data, q_data, g_anc, q_anc, p_reset) == ref


# ------------------------------------------------------------------ soft-information decoder
class SoftDecoder:
    def __init__(self, P: dict, C: dict, occupancy: np.ndarray):
        """occupancy[k] = P(reported bit = 1) of ancilla record k in burst-free operation (calibration shots)."""
        T = C["T"]
        self.C = C
        self.m = np.nonzero(T["kind"] == 0)[0]                             # readout slots
        rec, anc, rnd = P["records"]
        key = {(int(a), int(r)): k for k, (a, r) in enumerate(zip(anc, rnd))}
        self.k = np.array([key[(int(a), int(r))] for a, r in zip(T["pos"][self.m], T["round"][self.m])])
        self.pos, self.rnd = T["pos"][self.m], T["round"][self.m]
        L = C["LX"][self.m]
        if (L < 0).any():
            raise ValueError("a readout slot without a line")
        self.A = C["inc"].tocsc()[:, L].tocsr()                             # edges x readout slots
        self.pi = np.clip(np.asarray(occupancy, float)[self.k], 0.02, 0.98)

    def task(self, g_data, q_data, g_anc, q_anc, p_reset, eps0, eps1):
        """Everything of one trajectory that does not depend on the shot."""
        C = self.C
        z = np.zeros_like(np.asarray(eps0))
        pX, pY, pZ = fc.slot_probabilities(C["T"], g_data, q_data, g_anc, q_anc, p_reset, z)   # readout slots contribute nothing here
        l = C["l_bg"].copy()
        for L, p in ((C["LX"], pX), (C["LY"], pY), (C["LZ"], pZ)):
            mk = (L >= 0) & (p > 0)
            l += np.bincount(L[mk], weights=np.log1p(-2.0 * p[mk]), minlength=C["n_lines"])
        return {"le": C["inc"] @ l, "e0": np.asarray(eps0)[self.rnd, self.pos], "e1": np.asarray(eps1)[self.rnd, self.pos], "pi": self.pi}

    def occupancy_from_batch(self, tk: dict, y: np.ndarray) -> None:
        """Oracle variant: occupancy of each record under THIS burst, from the batch mean of the reported bits
        (ybar = pi (1 - eps1) + (1 - pi) eps0).  A real decoder sees one shot, so this is an upper-bound device."""
        ybar = y[:, self.k].mean(0)
        tk["pi"] = np.clip((ybar - tk["e0"]) / np.maximum(1.0 - tk["e1"] - tk["e0"], 1e-9), 0.02, 0.98)

    def weights(self, tk: dict, y_shot: np.ndarray) -> np.ndarray:
        yb = y_shot[self.k].astype(bool)
        e0, e1, pi = tk["e0"], tk["e1"], tk["pi"]
        q0 = pi * e1 / np.maximum(pi * e1 + (1 - pi) * (1 - e0), 1e-300)
        q1 = (1 - pi) * e0 / np.maximum((1 - pi) * e0 + pi * (1 - e1), 1e-300)
        f = 1.0 - 2.0 * np.where(yb, q1, q0)
        le = tk["le"] + self.A @ np.log(np.maximum(np.abs(f), 1e-12))
        par = (self.A @ (f < 0).astype(float)) % 2
        p = np.clip(0.5 * (1.0 - (1.0 - 2.0 * par) * np.exp(le)), 1e-12, 1 - 1e-12)
        return np.log((1.0 - p) / p)

    def decode(self, tk: dict, det: np.ndarray, y: np.ndarray) -> np.ndarray:
        import pymatching
        C = self.C
        out = np.zeros((len(det), C["F"].shape[0]), np.uint8)
        for s in range(len(det)):
            out[s] = pymatching.Matching.from_check_matrix(C["H"], weights=self.weights(tk, y[s]), faults_matrix=C["F"]).decode(det[s])
        return out


def averaged_weights_check(SD: SoftDecoder, tk: dict, C: dict, g_data, q_data, g_anc, q_anc, p_reset, eps0, eps1) -> float:
    """Consistency: with the posterior replaced by the state average the soft weights must equal the calibrated matcher's."""
    f = 1.0 - 2.0 * (0.5 * (tk["e0"] + tk["e1"]))
    le = tk["le"] + SD.A @ np.log(np.maximum(np.abs(f), 1e-300))
    p_soft = 0.5 * (1.0 - np.exp(le))
    p_f = fc.edge_probabilities(C, g_data, q_data, g_anc, q_anc, p_reset, 0.5 * (np.asarray(eps0) + np.asarray(eps1)))
    return float(np.max(np.abs(p_soft - p_f) / np.maximum(p_f, 1e-300)))
