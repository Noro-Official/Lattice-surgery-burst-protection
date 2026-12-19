"""Core exact computations for the PACER recovery theory (Part II checks).

Model (Part I, Sec. 1): track reports flip with probability q_t, t = 0..n-1.
b_t = 1 - 2 q_t, a_t = arctanh b_t.  S = sum_t a_t Z_t with Z_t = +1 w.p. (1+b_t)/2
under the true law; the MAP orientation is wrong iff S < 0 (ties: 1/2).
"""
import numpy as np

H = 2e-3  # grid step for the distribution of S


def profile_exp(n, tau, q0=0.5):
    t = np.arange(n)
    q = q0 * np.exp(-t / tau)
    b = 1 - 2 * q
    return b


def profile_power(n, tau, c=1.0, beta=1.0):
    t = np.arange(n)
    b = np.minimum(c * (t / tau) ** beta, 1 - 1e-15)
    return b


def dist_S(a, pplus, h=H):
    """Distribution of S = sum a_t Z_t, P(Z_t=+1)=pplus_t, on a grid of step h.
    Each atom +/-a_t is split linearly between neighbouring grid points (mean exact)."""
    amax = float(np.sum(np.abs(a)))
    N = int(np.ceil(amax / h)) + 2
    size = 2 * N + 1
    P = np.zeros(size)
    P[N] = 1.0
    for at, pp in zip(a, pplus):
        if at == 0:
            continue
        k = at / h
        k0 = int(np.floor(k))
        f = k - k0
        new = np.zeros(size)
        # +a
        new[k0:] += pp * (1 - f) * P[: size - k0]
        if f > 0:
            new[k0 + 1:] += pp * f * P[: size - k0 - 1]
        # -a
        new[: size - k0] += (1 - pp) * (1 - f) * P[k0:]
        if f > 0:
            new[: size - k0 - 1] += (1 - pp) * f * P[k0 + 1:]
        P = new
    grid = (np.arange(size) - N) * h
    return grid, P


def track_error(b):
    """Exact (to grid accuracy) single-track MAP error e = E[1/(1+exp(2|S|))]."""
    b = np.asarray(b, float)
    if np.any(b >= 1):
        return 0.0
    a = np.arctanh(b)
    g, P = dist_S(a, (1 + b) / 2)
    x = np.exp(-2 * np.abs(g)); return float(np.sum(P * x / (1 + x)))


def track_error_reversed(b, t0):
    """Naive per-track decoder error when the rounds t < t0 are sign-reversed
    (a hidden pair fault between rounds t0-1 and t0). Returns P(decision != shifted value)."""
    b = np.asarray(b, float)
    a = np.arctanh(np.minimum(b, 1 - 1e-15))
    sgn = np.where(np.arange(len(b)) < t0, -1.0, 1.0)
    g, P = dist_S(a, (1 + sgn * b) / 2)
    return float(np.sum(P[g < -H / 2]) + 0.5 * np.sum(P[np.abs(g) <= H / 2]))


def I_of(b):
    b = np.asarray(b, float)
    return float(np.sum(-0.5 * np.log1p(-b * b)))


def parity_risk(e, m):
    return 0.5 * (1 - (1 - 2 * e) ** m)
