"""Pinned PACER December single-chain Bayes-risk lower-bound calculation.

Copied without algorithmic changes from pacer_december/jf/p6_chain.py in
pacer_december.zip. Source archive SHA256 is recorded in the corresponding
freeze file. The bound applies to the declared independent-mechanism DEM.
"""
import heapq
from collections import Counter

import numpy as np


def dem_entries(dem):
    out = []
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = float(inst.args_copy()[0])
        dets, obs = [], []
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets.append(t.val)
            elif t.is_logical_observable_id():
                obs.append(t.val)
        out.append((p, tuple(sorted(dets)), tuple(sorted(obs))))
    return out


def best_chain(entries, obs_index):
    boundary = -1
    adj = {}
    for k, (p, dets, obs) in enumerate(entries):
        if not (1 <= len(dets) <= 2) or p <= 0 or p >= 0.5:
            continue
        a, b = (dets[0], boundary) if len(dets) == 1 else dets
        parity = int(obs_index in obs)
        weight = np.log((1 - p) / p)
        adj.setdefault(a, []).append((b, weight, parity, k))
        adj.setdefault(b, []).append((a, weight, parity, k))
    dist = {(boundary, 0): 0.0}
    prev = {}
    pq = [(0.0, boundary, 0)]
    while pq:
        d, u, s = heapq.heappop(pq)
        if (u, s) == (boundary, 1):
            break
        if d > dist.get((u, s), np.inf):
            continue
        for v, w, par, k in adj.get(u, []):
            state = (v, s ^ par)
            nd = d + w
            if nd < dist.get(state, np.inf):
                dist[state] = nd
                prev[state] = ((u, s), k)
                heapq.heappush(pq, (nd, v, s ^ par))
    if (boundary, 1) not in prev:
        return None
    gamma, state = [], (boundary, 1)
    while state != (boundary, 0):
        state, k = prev[state]
        gamma.append(k)
    counts = Counter(gamma)
    gamma = sorted(k for k, n in counts.items() if n % 2)
    det_par, lpar = Counter(), 0
    for k in gamma:
        for detector in entries[k][1]:
            det_par[detector] ^= 1
        lpar ^= int(obs_index in entries[k][2])
    assert all(v == 0 for v in det_par.values()) and lpar == 1, "chain check failed"
    return gamma


def _chain_bound_mitm(ps):
    ps = np.asarray(ps, float)
    logp = np.log(ps / (1 - ps))
    threshold = logp.sum()
    half = len(ps) // 2

    def enumerate_half(probabilities, log_ratios):
        values = np.zeros(1)
        log_weights = np.zeros(1)
        for p, lr in zip(probabilities, log_ratios):
            values = np.concatenate([values, values + lr])
            log_weights = np.concatenate([log_weights + np.log1p(-p), log_weights + np.log(p)])
        return values, log_weights

    values_a, weights_a = enumerate_half(ps[:half], logp[:half])
    values_b, weights_b = enumerate_half(ps[half:], logp[half:])
    order = np.argsort(values_b)
    values_b, weights_b = values_b[order], np.exp(weights_b[order])
    cumulative = np.concatenate([[0.0], np.cumsum(weights_b)])
    targets = threshold / 2 - values_a
    tolerance = 1e-12 * max(1.0, abs(threshold))
    lo = np.searchsorted(values_b, targets - tolerance, side="left")
    hi = np.searchsorted(values_b, targets + tolerance, side="right")
    return float(np.sum(np.exp(weights_a) * (cumulative[lo] + 0.5 * (cumulative[hi] - cumulative[lo]))))


def chain_bound(ps):
    """Exact lower bound over unordered splits for a selected logical chain."""
    ps = np.asarray(ps, float)
    n = len(ps)
    log_ratio = np.log(ps / (1 - ps))
    base = np.sum(np.log1p(-ps))
    if n <= 24:
        total = 0.0
        for mask in range(1 << n):
            selected = np.array([(mask >> i) & 1 for i in range(n)], bool)
            a = log_ratio[selected].sum()
            b = log_ratio[~selected].sum()
            if a < b or (a == b and mask < ((1 << n) - 1 - mask)):
                total += np.exp(base + a)
        return float(total)
    return _chain_bound_mitm(ps)
