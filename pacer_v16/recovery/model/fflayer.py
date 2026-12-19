"""Layer-at-once free-fermion exact ML decoder (validated against ffdecoder.py and 2^m forward).
A layer of commuting ops exp(theta_j i g_a g_b) on disjoint Majorana pairs maps a pure covariance M to
  M' = A - B (M + D)^{-1} B,   A_ab = D_ab = tanh(2 theta),  B = sech(2 theta) on the pair (1 elsewhere),
and multiplies the norm by prod_j sqrt(cosh 2theta_j) * det(M + D)^{1/4}."""
import numpy as np
from ffdecoder import init_cov, repurify, log_overlap

def layer(M, L, pairs_a, pairs_b, theta):
    # theta: (shots, npairs)
    s, N = M.shape[0], M.shape[1]
    tau = np.tanh(2 * theta); sech = 1 / np.cosh(2 * theta)
    D = np.zeros((s, N, N)); Bv = np.ones((s, N))
    D[:, pairs_a, pairs_b] = tau; D[:, pairs_b, pairs_a] = -tau
    Bv[:, pairs_a] = sech; Bv[:, pairs_b] = sech
    X = M + D
    sign, ld = np.linalg.slogdet(X)
    Xi = np.linalg.inv(X)
    Mn = D - Bv[:, :, None] * Xi * Bv[:, None, :]
    L += 0.5 * np.sum(np.log(np.cosh(2 * theta)), 1) + 0.25 * ld
    return Mn

def simulate_layer(m, b, p, shots, checkpoints, rng, chunk=None, protect=None):
    n_max = len(b); q = (1 - b) / 2
    a = np.arctanh(np.minimum(b, 1 - 1e-12))
    K = np.arctanh(p / (1 - p)) if p > 0 else 0.0
    ea = np.arange(m) * 2; eb = ea + 1
    ta = np.arange(m - 1) * 2 + 1; tb = ta + 1
    x = rng.integers(0, 2, size=(shots, m)); truth = x.sum(1) % 2
    Ms = {s: init_cov(m, s, shots) for s in (+1, -1)}
    M0 = {s: init_cov(m, s, 1)[0] for s in (+1, -1)}
    Ls = {s: np.zeros(shots) for s in (+1, -1)}
    cps = set(checkpoints); out = {}
    emask = np.ones(m - 1) if protect is None else 1.0 - np.asarray(protect, float)
    thK = np.full((shots, m - 1), -K) * emask
    for t in range(n_max):
        r = x ^ (rng.random((shots, m)) < q[t]).astype(int)
        if q[t] < 0.5:
            th = -a[t] * (1 - 2 * r)
            for s in (+1, -1): Ms[s] = layer(Ms[s], Ls[s], ea, eb, th)
        if t + 1 in cps:
            lz = {s: log_overlap(M0[s], Ms[s], Ls[s], m) for s in (+1, -1)}
            podd = 1 / (1 + np.exp(np.clip(lz[+1] - lz[-1], -700, 700)))
            out[t + 1] = (float(np.mean(np.minimum(podd, 1 - podd))), float(np.mean((podd > 0.5) != truth)))
        if t < n_max - 1 and p > 0:
            for s in (+1, -1): Ms[s] = layer(Ms[s], Ls[s], ta, tb, thK)
            fire = (rng.random((shots, m - 1)) < p) & (emask > 0)
            fl = np.zeros((shots, m), int); fl[:, :-1] ^= fire; fl[:, 1:] ^= fire
            x ^= fl
        if (t + 1) % 25 == 0:
            for s in (+1, -1): Ms[s] = repurify(Ms[s])
    return out

if __name__ == "__main__":
    import time
    from core import profile_exp
    from ffdecoder import simulate_ff
    for m in (3, 6):
        b = profile_exp(330, 1000)
        o1 = simulate_ff(m, b, 3e-3, 300, [100, 250, 330], np.random.default_rng(5), validate=True)
        t0 = time.time()
        o2 = simulate_layer(m, b, 3e-3, 300, [100, 250, 330], np.random.default_rng(5))
        print(m, o1, o2, f"{time.time()-t0:.1f}s", flush=True)
    for m in (12, 25):
        t0 = time.time(); simulate_layer(m, profile_exp(100, 1000), 1e-3, 2000, [100], np.random.default_rng(1))
        print("timing m", m, "shots 2000, 100 rounds:", f"{time.time()-t0:.1f}s", flush=True)
