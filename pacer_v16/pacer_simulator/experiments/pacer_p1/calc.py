"""Circuit-derived protection response (Task 1): a deterministic calculation on the burst-weighted error graph.

Setting.  For one event e, mask S and input mode, the trajectory's error model is the calibrated matching graph of
`pacer_fast_calibrated` (edges = DEM components; the readout report channel enters through its state-averaged flip
probability, as in decoder F).  Edge j has probability p_j(S, e) and log-odds lambda_j = log((1 - p_j) / p_j).
Every edge comes from slots of known sites, so the graph is an explicit function of the mask.

Boundary-anchored half-loops.  In a planar code an uncorrected logical error is error + correction = a chain joining
boundaries with odd observable parity.  Let dist_M(v, b) be the M-metric length of the shortest chain from the boundary
node to detector v with observable parity b (Dijkstra on the parity-doubled graph).  An error chain E ending at v with
parity b leaves the single defect v; a matching decoder with metric M joins v to the boundary along its shortest chain,
of parity argmin_b' dist_M(v, b').  The decoder therefore fails on E exactly when

        dist_M(v, b xor 1) < dist_M(v, b)                                                     (failing endpoint)

independently of the route of E.  The most likely such error has probability ~ exp(-dist_T(v, b)), T = the event
metric.  The calculated failure intensity of decoder M is

        Q_M(S, e) = sum over failing (v, b) of exp(-dist_T(v, b)),                             (calc)

and its logarithmic leading term is the mismatch distance  W_M = min over failing (v, b) of dist_T(v, b).
For D0 the decoder metric is the background graph (fixed, burst-independent); for F it is the event metric itself.
Q is not a probability (overlapping chains are counted separately, two-defect errors far from the boundary are
omitted); it is used as a predictor, and its predictions are tested against independent simulation.

Site response.  chi_hat_j(S, e) = Q_M(S with site j strong) - Q_M(S with j weak): every slot of site j changes, which
includes its data-touching propagation (ancilla Pauli -> hook edges) and its report edges.  `factor` arguments switch
burst components off, so the same calculation attributes the response to reports, propagation, reset and data.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

import p1core as p

_G: dict = {}


def graph_struct(C: dict) -> dict:
    """Edge endpoints (boundary = n_det) and observable masks, from the calibrated matcher's check / fault matrices."""
    key = id(C)
    if key in _G:
        return _G[key]
    H = C["H"].tocsc()
    n_det, n_e = H.shape
    u = np.full(n_e, n_det, np.int64)
    v = np.full(n_e, n_det, np.int64)
    for j in range(n_e):
        r = H.indices[H.indptr[j]:H.indptr[j + 1]]
        if len(r) >= 1:
            u[j] = r[0]
        if len(r) == 2:
            v[j] = r[1]
    F = C["F"].tocsc()
    obs = np.zeros((F.shape[0], n_e), bool)
    for j in range(n_e):
        for k in F.indices[F.indptr[j]:F.indptr[j + 1]]:
            obs[k, j] ^= True
    _G[key] = {"u": u, "v": v, "obs": obs, "n": n_det + 1, "boundary": n_det}
    return _G[key]


def logodds(p_edge: np.ndarray) -> np.ndarray:
    p_ = np.clip(p_edge, 1e-300, 0.5 - 1e-12)
    return np.maximum(np.log((1.0 - p_) / p_), 1e-9)


def _doubled_structure(gs: dict, k: int) -> dict:
    """Fixed sparsity of the parity-doubled graph for observable k: edges sorted by (min, max) endpoint so that the
    minimum over parallel edges is one np.minimum.reduceat per call."""
    key = ("dbl", k)
    if key in gs:
        return gs[key]
    n, u, v, o = gs["n"], gs["u"], gs["v"], gs["obs"][k].astype(np.int64)
    rows = np.concatenate([u, u + n])
    cols = np.concatenate([v + o * n, v + (1 - o) * n])
    src = np.concatenate([np.arange(len(u)), np.arange(len(u))])
    keep = rows != cols
    rows, cols, src = rows[keep], cols[keep], src[keep]
    a, b = np.minimum(rows, cols), np.maximum(rows, cols)
    order = np.lexsort((b, a))
    a, b, src = a[order], b[order], src[order]
    start = np.ones(len(a), bool)
    start[1:] = (a[1:] != a[:-1]) | (b[1:] != b[:-1])
    starts = np.nonzero(start)[0]
    ua, ub = a[starts], b[starts]
    M = sp.csr_matrix((np.ones(len(ua)), (ua, ub)), shape=(2 * n, 2 * n))
    M.sort_indices()
    # position of each unique (ua, ub) in M.data
    pos = np.empty(len(ua), np.int64)
    rowptr = M.indptr
    for r in np.unique(ua):
        sel = np.nonzero(ua == r)[0]
        cols_r = M.indices[rowptr[r]:rowptr[r + 1]]
        pos[sel] = rowptr[r] + np.searchsorted(cols_r, ub[sel])
    gs[key] = {"src": src, "starts": starts, "M": M, "pos": pos}
    return gs[key]


def parity_dist(gs: dict, lam: np.ndarray, k: int) -> np.ndarray:
    """dist[b, v] from (boundary, 0) to (v, b) in the parity-doubled graph for observable k (minimum over parallel edges)."""
    st = _doubled_structure(gs, k)
    wmin = np.minimum.reduceat(lam[st["src"]], st["starts"])
    M = st["M"].copy()
    M.data[st["pos"]] = wmin
    d = dijkstra(M, directed=False, indices=gs["boundary"])
    return d.reshape(2, gs["n"])


def _dedupe(r, c, w, N):
    """Undirected graph with the minimum weight on parallel edges (scipy sums duplicates otherwise)."""
    a, b = np.minimum(r, c), np.maximum(r, c)
    key = a * N + b
    order = np.lexsort((w, key))
    key, a, b, w = key[order], a[order], b[order], w[order]
    first = np.ones(len(key), bool)
    first[1:] = key[1:] != key[:-1]
    return sp.csr_matrix((w[first], (a[first], b[first])), shape=(N, N))


def intensity(gs: dict, lam_true: np.ndarray, lam_dec: np.ndarray, *, dec_dist=None, true_dist=None) -> dict:
    """Q (calc) and W for every observable; dec_dist / true_dist may carry cached distances."""
    out = {"Q": [], "W": []}
    for k in range(gs["obs"].shape[0]):
        dt = true_dist[k] if true_dist is not None else parity_dist(gs, lam_true, k)
        dd = dec_dist[k] if dec_dist is not None else (dt if lam_dec is lam_true else parity_dist(gs, lam_dec, k))
        fail = dd[::-1] < dd                                               # fail[b, v]: dist_dec(v, b^1) < dist_dec(v, b)
        fail[:, gs["boundary"]] = False
        x = dt[fail]
        x = x[np.isfinite(x)]
        out["Q"].append(float(np.exp(-x).sum()) if len(x) else 0.0)
        out["W"].append(float(x.min()) if len(x) else np.inf)
    out["Q_any"] = float(sum(out["Q"]))
    return out


class Calculator:
    """Per (mode, d, schedule): the graph, the background (D0) metric and per-event site channel tables."""

    def __init__(self, mode: str, d: int, sch: dict):
        self.P, self.C, self.FT = p.worker_setup(mode, d, sch)
        self.gs = graph_struct(self.C)
        lay = self.P["layout"]
        self.nd, self.na = len(lay.data_ids), len(lay.ancilla_ids)
        R = self.P["R"]
        z = np.zeros((R + 1, self.nd)), np.zeros((R + 1, self.na))
        from src.analysis import pacer_fast_calibrated as fc
        self.p_bg = fc.edge_probabilities(self.C, z[0], z[0], z[1], z[1], z[1], z[1])
        self.lam0 = logodds(self.p_bg)
        self.d0_dist = [parity_dist(self.gs, self.lam0, k) for k in range(self.gs["obs"].shape[0])]
        self.mode, self.d = mode, d

    def event_tables(self, x0, onset: int) -> dict:
        """Channels with every ancilla weak and with every ancilla strong (the channel map is site-local)."""
        n = len(self.P["layout"].site_ids)
        allw = np.zeros(n, bool)
        allw[self.nd:] = True
        return {"weak": p.channels(self.P, x0, allw, onset), "strong": p.channels(self.P, x0, np.zeros(n, bool), onset)}

    def mix(self, tab: dict, weak: np.ndarray, keep: dict | None = None, report_scale: float = 1.0) -> tuple:
        wa = np.asarray(weak, bool)[self.nd:]
        W, S = tab["weak"], tab["strong"]
        ch = (S[0], S[1]) + tuple(np.where(wa[None, :], W[i], S[i]) for i in range(2, 7))
        if keep:
            ch = p.apply_factors(ch, keep)
        if report_scale != 1.0:
            ch = p.scale_reports(ch, report_scale)
        return ch

    def edge_p(self, ch: tuple) -> np.ndarray:
        from src.analysis import pacer_fast_calibrated as fc
        gd, qd, ga, qa, pr, e0, e1 = ch
        return fc.edge_probabilities(self.C, gd, qd, ga, qa, pr, 0.5 * (e0 + e1))

    def evaluate(self, ch: tuple) -> dict:
        lam = logodds(self.edge_p(ch))
        dt = [parity_dist(self.gs, lam, k) for k in range(self.gs["obs"].shape[0])]
        return {"D0": intensity(self.gs, lam, self.lam0, dec_dist=self.d0_dist, true_dist=dt),
                "F": intensity(self.gs, lam, lam, dec_dist=dt, true_dist=dt)}

    def site_response(self, tab: dict, weak: np.ndarray, sites, keep: dict | None = None) -> dict:
        """Q under the base mask and with each listed site flipped (weak <-> strong)."""
        base = self.evaluate(self.mix(tab, weak, keep))
        out = {"base": base, "flip": {}}
        for j in sites:
            w2 = np.asarray(weak, bool).copy()
            w2[j] = ~w2[j]
            out["flip"][int(j)] = self.evaluate(self.mix(tab, w2, keep))
        return out
