"""NOTE: this per-operator update drifts from a pure state when reports are strong
(bias above about 0.5) and can return NaN; all results in the paper use fflayer.py,
which matches brute-force enumeration to 1e-5 at biases up to 0.9.

Exact ML decoding of m recovering tracks with hidden pair faults, via free fermions.

The forward algorithm over hidden values x in {0,1}^m is a product of
  emission   prod_k exp(h_k Z_k),            h_k = +-a_t from the report,
  transition prod_e exp(K X_e X_{e+1}),     tanh K = p/(1-p),
applied to the all-ones vector.  Pair faults conserve P = prod Z_k, so we evolve the two
parity-projected starting states (1 +- P)|+...+> separately.  Under Jordan-Wigner
  Z_k = -i g_{2k} g_{2k+1},   X_k X_{k+1} = -i g_{2k+1} g_{2k+2},
so every factor is exp(theta * i g_a g_b): a fermionic Gaussian operator.  Each sector is a
pure Gaussian state tracked by its Majorana covariance M_ab = <i g_a g_b> and a log-norm.
The class weight is the overlap <phi_sigma|psi_sigma> (positive: all amplitudes >= 0), with
|<phi|psi>|^2 = 2^-m |Pf(M_phi + M_psi)|.
"""
import numpy as np


def init_cov(m, sigma, shots):
    M = np.zeros((2 * m, 2 * m))
    for k in range(m - 1):
        M[2 * k + 1, 2 * k + 2] = -1.0
        M[2 * k + 2, 2 * k + 1] = 1.0
    M[0, 2 * m - 1] = -sigma
    M[2 * m - 1, 0] = sigma
    return np.broadcast_to(M, (shots, 2 * m, 2 * m)).copy()


def apply_op(M, L, a, b, theta):
    """psi <- exp(theta i g_a g_b) psi (normalised), log-norm accumulated in L. theta: (shots,)"""
    t = np.tanh(theta)
    Mab = M[:, a, b].copy()
    N = 1 + t * t + 2 * t * Mab
    ra = M[:, a, :].copy()
    rb = M[:, b, :].copy()
    T = t[:, None, None]
    Mn = ((1 + T * T) * M + 2 * T * (Mab[:, None, None] * M
                                      - (ra[:, :, None] * rb[:, None, :] - rb[:, :, None] * ra[:, None, :])))
    Mn /= N[:, None, None]
    fac = ((1 - t * t) / N)[:, None]
    Mn[:, a, :] = fac * ra
    Mn[:, b, :] = fac * rb
    Mn[:, :, a] = -Mn[:, a, :]
    Mn[:, :, b] = -Mn[:, b, :]
    v = ((1 + t * t) * Mab + 2 * t) / N
    Mn[:, a, b] = v
    Mn[:, b, a] = -v
    Mn[:, a, a] = 0
    Mn[:, b, b] = 0
    L += np.log(np.cosh(theta)) + 0.5 * np.log(N)
    return Mn


def repurify(M):
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    return 0.5 * (R - np.swapaxes(R, 1, 2))


def log_overlap(M0, M, L, m):
    _, ld = np.linalg.slogdet(M0 + M)
    return L + 0.5 * (-m * np.log(2) + 0.5 * ld)


def simulate_ff(m, b, p, shots, checkpoints, rng, validate=False):
    """b: bias profile of length n_max. Returns dict n -> (soft error, hard error[, max |dpost|])."""
    n_max = len(b)
    q = (1 - b) / 2
    a = np.arctanh(np.minimum(b, 1 - 1e-12))
    K = np.arctanh(p / (1 - p)) if p > 0 else 0.0
    x = rng.integers(0, 2, size=(shots, m))
    truth = x.sum(1) % 2  # 0 = even
    Ms = {s: init_cov(m, s, shots) for s in (+1, -1)}
    M0 = {s: init_cov(m, s, 1)[0] for s in (+1, -1)}
    Ls = {s: np.zeros(shots) for s in (+1, -1)}
    if validate:
        states = np.arange(2 ** m)
        B = ((states[:, None] >> np.arange(m)) & 1).astype(float)
        par = (B.sum(1) % 2).astype(int)
        perms = [states ^ ((1 << j) | (1 << (j + 1))) for j in range(m - 1)]
        logal = np.zeros((shots, 2 ** m))
    out = {}
    cps = set(checkpoints)
    for t in range(n_max):
        r = x ^ (rng.random((shots, m)) < q[t]).astype(int)
        if q[t] < 0.5:
            for k in range(m):
                h = a[t] * (1 - 2 * r[:, k])
                for s in (+1, -1):
                    Ms[s] = apply_op(Ms[s], Ls[s], 2 * k, 2 * k + 1, -h)
            if validate:
                mism = r.sum(1)[:, None] + B.sum(1)[None, :] - 2 * (r @ B.T)
                logal += mism * np.log(q[t] / (1 - q[t]))
        if t + 1 in cps:
            lz = {s: log_overlap(M0[s], Ms[s], Ls[s], m) for s in (+1, -1)}
            podd = 1 / (1 + np.exp(lz[+1] - lz[-1]))
            dec = (podd > 0.5).astype(int)
            res = [np.mean(np.minimum(podd, 1 - podd)), np.mean(dec != truth)]
            if validate:
                mx = logal.max(1, keepdims=True)
                al = np.exp(logal - mx)
                pe = al[:, par == 1].sum(1) / al.sum(1)
                res.append(np.max(np.abs(pe - podd)))
            out[t + 1] = tuple(res)
        if t < n_max - 1 and p > 0:
            th = np.full(shots, -K)
            for e in range(m - 1):
                for s in (+1, -1):
                    Ms[s] = apply_op(Ms[s], Ls[s], 2 * e + 1, 2 * e + 2, th)
            if validate:
                mx = logal.max(1, keepdims=True)
                al = np.exp(logal - mx)
                for pm in perms:
                    al = (1 - p) * al + p * al[:, pm]
                logal = np.log(np.maximum(al, 1e-300)) + mx
            fire = rng.random((shots, m - 1)) < p
            for e in range(m - 1):
                x[fire[:, e], e] ^= 1
                x[fire[:, e], e + 1] ^= 1
        if (t + 1) % 40 == 0:
            for s in (+1, -1):
                Ms[s] = repurify(Ms[s])
    return out


if __name__ == "__main__":
    import time
    from core import profile_exp
    rng = np.random.default_rng(0)
    for m in (2, 4, 6):
        t0 = time.time()
        o = simulate_ff(m, profile_exp(330, 1000), 3e-3, 300, [100, 250, 330], rng, validate=True)
        print(m, {k: tuple(round(float(v), 6) for v in vals) for k, vals in o.items()}, f"{time.time()-t0:.1f}s", flush=True)
