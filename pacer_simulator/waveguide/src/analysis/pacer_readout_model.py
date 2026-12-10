"""Physical readout model: burst-induced qubit transitions -> syndrome-bit and reset errors (2026-09-30).

Replaces the single "readout exposure fraction" (rf) of the timed channel
(src/analysis/pacer_timed_channel.py: anc_meas slot weight rf * 600/1100 of a twirled
amplitude-damping channel) by the smallest model that separates the things rf lumps together:

* the qubit follows a two-state telegraph process during the measurement window with rates
  Gamma_down(t) = s_d * Gamma_down_QP(t) + 1/T1_intr + Gamma_MIT_down(t) and
  Gamma_up(t)   = s_u * Gamma_up_QP(t) + Gamma_up_intr + Gamma_MIT_up(t),
  where s_d, s_u rescale the QP rates at the readout operating point (qubit frequency during readout)
  and the measurement-induced-transition (MIT) rates follow the resonator photon number;
* a dispersive resonator (linewidth kappa, dispersive shift chi, drive at the midpoint of the two
  dressed resonances, steady photon number n_bar) rings up from vacuum at t = 0; its field follows
  the qubit state exactly (piecewise-linear ODE, solved in closed form between jumps);
* the homodyne record is dQ = 2 sqrt(eta kappa) Re(u* alpha) dt + dW; a boxcar or matched filter
  integrates it over the window and a threshold classifier (threshold calibrated burst-free, at the
  midpoint of the two no-transition means) reports the bit;
* the measurement efficiency eta is not a free input: it is set so that the burst-free boxcar
  separation SNR (Sank et al., PR Applied 23, 024055 (2025), Eq. 4: SNR = |dmu|^2 / (2 sigma^2),
  separation error Phi(-sqrt(SNR/2))) equals the SNR parameter;
* output: the joint distribution P(reported bit, post-measurement state | pre-measurement state);
* after the measurement an unconditional reset (McEwen et al., Nat. Commun. 12, 1761 (2021)) fails
  with a probability that depends on the post-measurement state, and an excitation during the exposed
  part of the reset window leaves the ancilla in |1> for the next round.

Algorithm (exact for the discretised telegraph process up to `max_jumps` jumps): the Gaussian noise is
independent of the path, so P(bit = 1 | path) = Phi(g (S[path] - thr)) with S the noiseless filtered
signal. Paths with 0..3 jumps on the time grid are enumerated; the path weights factorise over jump
times (also for time-dependent rates), so the sums are (bi/tri)linear forms. The probability mass of
paths with more jumps is returned as `trunc`; above `mc_fallback_trunc` a Rao-Blackwellised Monte Carlo
over the same discretised process is used instead. `quantum_joint` is an independent check: a
qubit + truncated resonator dispersive Lindblad master equation with a homodyne counting field,
inverted with Gil-Pelaez.

The adapter (`ReadoutAdapter`, `anc_readout_errors`, `readout_timed_template`, `fill_timed_readout`)
gives, per ancilla and time bin, the burst EXCESS X_ERROR probability before MR (replacing the anc_meas
twirl slot) and after MR (post-reset), from the same EventChannels that cell_task already computes.
The SI1000 background keeps its own measurement/reset errors; only the burst excess is added.

Units: public parameters in SI-ish units (ns, us, Hz = 1/s); internally time in us, rates in 1/us.
This is a reduced model with literature-anchored ranges, not a device calibration.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import ndtr

try:
    import stim
except Exception:  # pragma: no cover
    stim = None

RATE_CLAMP_HZ = 1e9


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReadoutParameters:
    """One point of the readout parameter space (defaults = central values, see notes for ranges)."""

    t_meas_ns: float = 600.0          # PACER TIMING["meas"] (Willow-class 1.1 us cycle)
    t_int_start_ns: float = 0.0       # integration window start (pulse starts at 0)
    t_int_ns: float = 600.0           # integration length (window must lie inside [0, t_meas])
    inv_kappa_ns: float = 30.0        # 1/kappa (energy decay), Sank 2025: ~20-40 ns
    chi_over_kappa: float = 0.5       # chi/kappa; 2 chi = kappa maximises steady SNR
    n_bar: float = 4.0                # steady resonator photons (enters MIT profile and eta only)
    snr: float = 15.0                 # burst-free boxcar separation SNR (Sank definition)
    filter: str = "boxcar"            # "boxcar" | "matched" (mean-difference mode-matched filter)
    t1_intrinsic_us: float = 68.0     # Willow mean T1
    p_excited_residual: float = 0.0   # intrinsic thermal |1> population -> Gamma_up_intr
    mit_up: float = 0.0               # prob. per measurement of an MIT 0 -> 1 (or -> leaked, read as 1)
    mit_down: float = 0.0             # prob. per measurement of an MIT 1 -> 0
    rate_scale_down: float = 1.0      # QP Gamma_down at the readout operating point / at idle
    rate_scale_up: float = 1.0        # QP Gamma_up at the readout operating point / at idle
    t_reset_ns: float = 290.0         # PACER TIMING["reset"]
    reset_err_from1: float = 1e-3     # P(|1> after reset | |1> before reset), McEwen 2021 ~1e-3
    reset_err_from0: float = 1e-4     # P(|1> after reset | |0> before reset)
    reset_exposure_frac: float = 0.5  # share of the reset window after which a QP excitation survives
    dt_ns: float = 3.0                # time grid
    max_jumps: int = 3                # enumeration depth
    mc_fallback_trunc: float = 1e-4   # truncated mass above which Monte Carlo replaces enumeration
    mc_trajectories: int = 40000

    def with_(self, **kw: Any) -> "ReadoutParameters":
        return replace(self, **kw)

    def key(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Trajectory (telegraph + resonator + filter) model
# ---------------------------------------------------------------------------


class ReadoutModel:
    """Precomputes the resonator/filter geometry; evaluates joint readout probabilities for given rates."""

    def __init__(self, rp: ReadoutParameters):
        if rp.filter not in ("boxcar", "matched"):
            raise ValueError(f"unknown filter {rp.filter!r}")
        if not (0 <= rp.t_int_start_ns and rp.t_int_start_ns + rp.t_int_ns <= rp.t_meas_ns + 1e-9):
            raise ValueError("integration window must lie inside the measurement window")
        if rp.max_jumps not in (1, 2, 3):
            raise ValueError("max_jumps must be 1, 2 or 3")
        self.rp = rp
        n = max(4, int(round(rp.t_meas_ns / rp.dt_ns)))
        self.n = n
        self.T = rp.t_meas_ns * 1e-3                    # us
        self.dt = self.T / n
        kappa = 1e3 / rp.inv_kappa_ns                    # 1/us
        chi = rp.chi_over_kappa * kappa
        self.kappa, self.chi = kappa, chi
        zs = np.array([-1.0, 1.0])                       # qubit |0> -> -1, |1> -> +1
        self.lam = kappa / 2 + 1j * chi * zs             # field decay/rotation per state
        eps = math.sqrt(rp.n_bar) * abs(self.lam[0])
        self.ass = -1j * eps / self.lam                  # steady fields
        d = self.ass[1] - self.ass[0]
        self.u = d / abs(d)                              # discriminating quadrature
        self.rho = np.exp(-self.lam * self.dt)
        self.beta = (1 - self.rho) / self.lam
        self.pw = self.rho[:, None] ** np.arange(n + 1)[None, :]   # [z, m] rho_z^m
        self.proj = np.real(np.conj(self.u) * self.ass)            # [z]
        centers = (np.arange(n) + 0.5) * self.dt
        t0, t1 = rp.t_int_start_ns * 1e-3, (rp.t_int_start_ns + rp.t_int_ns) * 1e-3
        mask = ((centers >= t0) & (centers < t1)).astype(float)
        self.mask = mask
        # no-jump step integrals from vacuum, per state
        k = np.arange(n)
        a_k = self.ass[:, None] * (1 - self.pw[:, :n])                       # field at step start
        abar = self.ass[:, None] * self.dt + (a_k - self.ass[:, None]) * self.beta[:, None]
        self.photons = np.abs(a_k[0]) ** 2                                    # ring-up profile (same for both states)
        if rp.filter == "boxcar":
            w = mask.copy()
        else:
            w = mask * np.real(np.conj(self.u) * (abar[1] - abar[0])) / self.dt
            w = w / np.max(np.abs(w))
        self.w = w
        # eta from the SNR definition with the boxcar reference
        wb = mask
        dSb = float(np.sum(wb * np.real(np.conj(self.u) * (abar[1] - abar[0]))))
        sig2b = float(np.sum(wb ** 2) * self.dt)
        self.eta = rp.snr * 2 * sig2b / (4 * kappa * dSb ** 2)
        self._set_filter_geometry()
        sig = math.sqrt(float(np.sum(w ** 2) * self.dt))
        self.sigma = sig
        self.gain = 2 * math.sqrt(self.eta * kappa) / sig             # z-score per unit S
        self.S_ref = np.array([self._seg(z, 0, n, 0j) for z in (0, 1)]).real
        self.thr = 0.5 * (self.S_ref[0] + self.S_ref[1])
        self.snr_filter = (self.gain * (self.S_ref[1] - self.S_ref[0])) ** 2 / 2
        self._phi = {}
        for s in (0, 1):
            self._phi[s] = self._precompute_paths(s)

    # geometry ---------------------------------------------------------------
    def _set_filter_geometry(self):
        n, w = self.n, self.w
        self.Wc = np.concatenate([[0.0], np.cumsum(w * self.dt)])
        Gs = np.zeros((2, n + 1), complex)
        for z in (0, 1):
            for a in range(n - 1, -1, -1):
                Gs[z, a] = w[a] + self.rho[z] * Gs[z, a + 1]
        self.Gs = Gs

    def _seg(self, z, a, b, alpha_a):
        """Filtered signal of a no-jump segment [a, b) in state z starting with field alpha_a."""
        a = np.asarray(a)
        b = np.asarray(b)
        G = self.Gs[z][a] - self.pw[z][b - a] * self.Gs[z][b]
        return (self.proj[z] * (self.Wc[b] - self.Wc[a])
                + np.real(np.conj(self.u) * (alpha_a - self.ass[z]) * self.beta[z] * G))

    def _field(self, z, a, b, alpha_a):
        return self.ass[z] + (alpha_a - self.ass[z]) * self.pw[z][np.asarray(b) - np.asarray(a)]

    def _Phi(self, S):
        return ndtr(self.gain * (S - self.thr))

    def _precompute_paths(self, s):
        n, o = self.n, 1 - s
        j = np.arange(n)
        A = self._field(s, 0, j, 0j)
        Spre = self._seg(s, 0, j, 0j)
        phi0 = float(self._Phi(self._seg(s, 0, n, 0j)))
        phi1 = self._Phi(Spre + self._seg(o, j, n, A))
        J1, J2 = np.meshgrid(j, j, indexing="ij")
        up = J2 > J1
        J2c = np.where(up, J2, J1)
        S12 = Spre[J1] + self._seg(o, J1, J2c, A[J1])
        B = self._field(o, J1, J2c, A[J1])
        phi2 = np.where(up, self._Phi(S12 + self._seg(s, J2c, n, B)), 0.0)
        return {"A": A, "Spre": Spre, "phi0": phi0, "phi1": phi1, "phi2": phi2, "up": up}

    def _phi3_slice(self, s, j1):
        """Phi over (j2, j3) with j1 < j2 < j3 (zeros elsewhere)."""
        n, o = self.n, 1 - s
        P = self._phi[s]
        j = np.arange(n)
        J2, J3 = np.meshgrid(j, j, indexing="ij")
        ok = (J2 > j1) & (J3 > J2)
        J2c = np.where(ok, J2, n - 1)
        J3c = np.where(ok, J3, n - 1)
        J2c = np.maximum(J2c, j1)
        J3c = np.maximum(J3c, J2c)
        a1 = P["A"][j1]
        S1 = P["Spre"][j1] + self._seg(o, j1, J2c, a1)
        B = self._field(o, j1, J2c, a1)
        S2 = S1 + self._seg(s, J2c, J3c, B)
        C = self._field(s, J2c, J3c, B)
        S3 = S2 + self._seg(o, J3c, n, C)
        return np.where(ok, self._Phi(S3), 0.0), ok

    # rates ------------------------------------------------------------------
    def step_rates(self, gdown_hz, gup_hz):
        """Per-step leave rates [R, 2, n] (1/us): index 0 = leave |0> (up), 1 = leave |1> (down)."""
        rp = self.rp
        gd = np.atleast_1d(np.asarray(gdown_hz, float))
        gu = np.atleast_1d(np.asarray(gup_hz, float))
        if gd.ndim == 1:
            gd = gd[:, None] * np.ones(self.n)
        if gu.ndim == 1:
            gu = gu[:, None] * np.ones(self.n)
        gd = np.clip(gd, 0, RATE_CLAMP_HZ) * 1e-6 * rp.rate_scale_down
        gu = np.clip(gu, 0, RATE_CLAMP_HZ) * 1e-6 * rp.rate_scale_up
        g1 = 1.0 / rp.t1_intrinsic_us
        pe = rp.p_excited_residual
        gd = gd + g1
        gu = gu + g1 * pe / max(1 - pe, 1e-12)
        prof = self.photons / max(np.sum(self.photons) * self.dt, 1e-30)
        if rp.mit_up > 0:
            gu = gu + (-math.log1p(-rp.mit_up)) * prof
        if rp.mit_down > 0:
            gd = gd + (-math.log1p(-rp.mit_down)) * prof
        return np.stack([gu, gd], axis=1)

    # joint distribution -------------------------------------------------------
    def joint(self, gdown_hz, gup_hz, *, method: str = "auto", seed: int = 0) -> dict:
        """P[r, pre, bit, post] and truncated mass trunc[r, pre] for QP rates (Hz).

        gdown_hz/gup_hz: scalars, [R] (constant in the window) or [R, n] (time-dependent)."""
        rates = self.step_rates(gdown_hz, gup_hz)
        if method == "mc":
            return self.joint_mc_rates(rates, seed=seed)
        out = self._joint_enum(rates)
        if method == "auto":
            bad = np.where(out["trunc"].max(axis=1) > self.rp.mc_fallback_trunc)[0]
            if bad.size:
                mc = self.joint_mc_rates(rates[bad], seed=seed)
                out["P"][bad] = mc["P"]
                out["trunc"][bad] = 0.0
                out["mc_rows"] = bad
        return out

    def _joint_enum(self, rates) -> dict:
        R, n = rates.shape[0], self.n
        p = -np.expm1(-rates * self.dt)                              # [R, 2, n] jump prob per step
        logq = np.log1p(-np.minimum(p, 1 - 1e-15))
        C = np.concatenate([np.zeros((R, 2, 1)), np.cumsum(logq, axis=2)], axis=2)   # [R, 2, n+1]
        P = np.zeros((R, 2, 2, 2))
        trunc = np.zeros((R, 2))
        for s in (0, 1):
            o = 1 - s
            ph = self._phi[s]
            Cs, Co, ps, po = C[:, s], C[:, o], p[:, s], p[:, o]
            w0 = np.exp(Cs[:, n])
            w1 = np.exp(Cs[:, :n] + Co[:, n:n + 1] - Co[:, 1:]) * ps           # [R, n]
            a1 = np.exp(Cs[:, :n] - Co[:, 1:]) * ps
            a2 = np.exp(Co[:, :n] - Cs[:, 1:]) * po
            up = ph["up"].astype(float)
            tot = w0 + w1.sum(1)
            b1 = w0 * ph["phi0"]                                        # bit 1, post s
            P[:, s, 1, s] += b1
            P[:, s, 0, s] += w0 - b1
            b1 = w1 @ ph["phi1"]
            P[:, s, 1, o] += b1
            P[:, s, 0, o] += w1.sum(1) - b1
            if self.rp.max_jumps >= 2:
                fac = np.exp(Cs[:, n])
                w2t = np.einsum("rj,jk,rk->r", a1, up, a2) * fac
                b1 = np.einsum("rj,jk,rk->r", a1, ph["phi2"], a2) * fac
                P[:, s, 1, s] += b1
                P[:, s, 0, s] += w2t - b1
                tot = tot + w2t
            if self.rp.max_jumps >= 3:
                fac = np.exp(Co[:, n])
                w3t = np.zeros(R)
                b1 = np.zeros(R)
                for j1 in range(n - 2):
                    phi3, ok = self._phi3_slice(s, j1)
                    b1 += a1[:, j1] * np.sum((a2 @ phi3) * a1, axis=1)
                    w3t += a1[:, j1] * np.sum((a2 @ ok.astype(float)) * a1, axis=1)
                w3t *= fac
                b1 *= fac
                P[:, s, 1, o] += b1
                P[:, s, 0, o] += w3t - b1
                tot = tot + w3t
            trunc[:, s] = np.clip(1.0 - tot, 0.0, 1.0)
        return {"P": P, "trunc": trunc}

    def joint_mc_rates(self, rates, *, seed: int = 0, n_traj: int | None = None) -> dict:
        """Rao-Blackwellised Monte Carlo of the same discretised process (any number of jumps)."""
        n_traj = int(n_traj or self.rp.mc_trajectories)
        rng = np.random.default_rng(seed)
        R, n = rates.shape[0], self.n
        p = -np.expm1(-rates * self.dt)
        P = np.zeros((R, 2, 2, 2))
        se = np.zeros((R, 2))
        for r in range(R):
            for s in (0, 1):
                z = np.full(n_traj, s)
                alpha = np.zeros(n_traj, complex)
                S = np.zeros(n_traj)
                for k in range(n):
                    jump = rng.random(n_traj) < p[r, z, k]
                    z = np.where(jump, 1 - z, z)
                    ass = self.ass[z]
                    S += self.w[k] * np.real(np.conj(self.u) * (ass * self.dt + (alpha - ass) * self.beta[z]))
                    alpha = ass + (alpha - ass) * self.rho[z]
                phi = self._Phi(S)
                for post in (0, 1):
                    m = z == post
                    P[r, s, 1, post] = np.sum(phi * m) / n_traj
                    P[r, s, 0, post] = np.sum((1 - phi) * m) / n_traj
                se[r, s] = np.std(phi) / math.sqrt(n_traj)
        return {"P": P, "trunc": np.zeros((R, 2)), "se_bit1": se}

    # convenience ----------------------------------------------------------------
    def assignment(self, gdown_hz=0.0, gup_hz=0.0, **kw) -> np.ndarray:
        """2x2 assignment matrix M[pre, bit] for one rate set."""
        return self.joint(gdown_hz, gup_hz, **kw)["P"][0].sum(axis=2)

    def noise_only_error(self) -> float:
        return float(ndtr(-math.sqrt(self.snr_filter / 2)))

    def reset_failure(self, P, gup_hz) -> np.ndarray:
        """P(ancilla in |1> at the start of the next round | pre-state) [R, 2] from P[R, pre, bit, post]."""
        rp = self.rp
        post1 = P.sum(axis=2)[..., 1]
        post0 = P.sum(axis=2)[..., 0]
        fail = post0 * rp.reset_err_from0 + post1 * rp.reset_err_from1
        g1 = 1.0 / (rp.t1_intrinsic_us * 1e-6)
        gu = np.asarray(gup_hz, float).reshape(-1, 1) + g1 * rp.p_excited_residual / max(1 - rp.p_excited_residual, 1e-12)
        exc = -np.expm1(-gu * rp.reset_exposure_frac * rp.t_reset_ns * 1e-9)
        return 1.0 - (1.0 - fail) * (1.0 - exc)


# ---------------------------------------------------------------------------
# Quantum check: qubit + truncated resonator dispersive master equation
# ---------------------------------------------------------------------------


def quantum_joint(model: ReadoutModel, gdown_hz: float, gup_hz: float, *, n_levels: int = 16,
                  n_u: int = 500, u_max_sigma: float = 9.0, kerr_per_us: float = 0.0) -> dict:
    """P[pre, bit, post] from a Lindblad dispersive master equation with a homodyne counting field.

    H = chi Z a^dag a + eps (a + a^dag) [+ (K/2) a^dag a^dag a a], Z = |1><1| - |0><0| (drive frame at the
    midpoint), collapse ops sqrt(kappa) a, sqrt(G_down) |0><1|, sqrt(G_up) |1><0|. The generating function of
    Q = int w dQ, dQ = sqrt(eta kappa) <c + c^dag> dt + dW with c = u* a, obeys
    d rho_l/dt = L rho_l + l w sqrt(eta kappa)(c rho_l + rho_l c^dag) + (l w)^2/2 rho_l (l = i u), and
    P(Q < x, post = f) follows by Gil-Pelaez inversion. Boxcar filter only; constant rates; no MIT.
    """
    import scipy.sparse as sp
    from scipy.sparse.linalg import expm_multiply

    rp = model.rp
    if rp.filter != "boxcar":
        raise ValueError("quantum check implemented for the boxcar filter")
    if rp.mit_up or rp.mit_down:
        raise ValueError("quantum check has no MIT term")
    N = int(n_levels)
    a = sp.diags(np.sqrt(np.arange(1, N)), 1, format="csr").astype(complex)
    ad = a.conj().T.tocsr()
    I_c = sp.identity(N, format="csr", dtype=complex)
    Z = sp.diags([-1.0, 1.0]).astype(complex)
    I_q = sp.identity(2, format="csr", dtype=complex)
    sm = sp.csr_matrix(np.array([[0, 1], [0, 0]], complex))       # |0><1|
    spp = sm.T.tocsr()
    A = sp.kron(I_q, a, format="csr")
    Ad = sp.kron(I_q, ad, format="csr")
    eps = math.sqrt(rp.n_bar) * abs(model.lam[0])
    H = model.chi * sp.kron(Z, ad @ a) + eps * (A + Ad)
    if kerr_per_us:
        H = H + 0.5 * kerr_per_us * sp.kron(I_q, ad @ ad @ a @ a)
    g1 = 1.0 / rp.t1_intrinsic_us
    gd = gdown_hz * 1e-6 * rp.rate_scale_down + g1
    gu = gup_hz * 1e-6 * rp.rate_scale_up + g1 * rp.p_excited_residual / max(1 - rp.p_excited_residual, 1e-12)
    cops = [math.sqrt(model.kappa) * A, math.sqrt(gd) * sp.kron(sm, I_c), math.sqrt(gu) * sp.kron(spp, I_c)]
    D = 2 * N
    Id = sp.identity(D, format="csr", dtype=complex)

    def lmul(X):
        return sp.kron(X, Id, format="csr")

    def rmul(X):
        return sp.kron(Id, X.T, format="csr")

    L = -1j * (lmul(H) - rmul(H))
    for c in cops:
        cdc = (c.conj().T @ c).tocsr()
        L = L + sp.kron(c, c.conj(), format="csr") - 0.5 * lmul(cdc) - 0.5 * rmul(cdc)
    c_m = np.conj(model.u) * A
    meas = lmul(c_m) + rmul(c_m.conj().T.tocsr())
    L = L.tocsr()
    meas = meas.tocsr()
    sqek = math.sqrt(model.eta * model.kappa)
    t0 = rp.t_int_start_ns * 1e-3
    t1 = t0 + rp.t_int_ns * 1e-3
    segs = [(0.0, t0, False), (t0, t1, True), (t1, model.T, False)]
    sigma = math.sqrt(t1 - t0)
    x_thr = 2 * sqek * model.thr                  # threshold in physical Q units
    u_grid = (np.arange(n_u) + 0.5) * (u_max_sigma / sigma) / n_u
    du = u_grid[1] - u_grid[0]
    rho0 = np.zeros((D * D, 2), complex)
    for s in (0, 1):
        v = np.zeros(D, complex)
        v[s * N] = 1.0
        rho0[:, s] = np.outer(v, v.conj()).ravel()
    # trace functionals for post-state f
    tr = np.zeros((2, D * D), complex)
    for f in (0, 1):
        for m in range(N):
            i = f * N + m
            tr[f, i * D + i] = 1.0

    def evolve(u):
        vec = rho0.copy()
        for (ta, tb, on) in segs:
            if tb - ta <= 0:
                continue
            G = L + (1j * u * sqek) * meas - (0.5 * u * u) * sp.identity(D * D, format="csr") if on else L
            vec = expm_multiply(G * (tb - ta), vec)
        return tr @ vec                               # [f, s]

    base = np.real(evolve(0.0))                        # P(post = f | s)
    acc = np.zeros((2, 2))
    for u in u_grid:
        phi = evolve(u)
        acc += np.imag(np.exp(-1j * u * x_thr) * phi) / u * du
    cdf = base / 2 - acc / np.pi                      # P(Q < x_thr, post f | s) = P(bit 0, post f | s)
    P = np.zeros((2, 2, 2))
    for s in (0, 1):
        for f in (0, 1):
            P[s, 0, f] = cdf[f, s]
            P[s, 1, f] = base[f, s] - cdf[f, s]
    return {"P": P, "trace": base.sum(axis=0)}


# ---------------------------------------------------------------------------
# QP-rate change at the readout operating point (Bridge tunnelling tables)
# ---------------------------------------------------------------------------


def operating_point_rate_scale(bridge_params, gap_difference_hz: float, times_s, delta_f_hz: float):
    """Gamma_{down,up}(f + delta_f) / Gamma_{down,up}(f) from the Bridge tunnelling tables, per time.

    delta_f: qubit frequency during readout minus idle (ac Stark shift ~ 2 chi n_bar, plus any deliberate
    readout-frequency excursion). The QP density itself is unchanged over a readout window."""
    from src.physics.pacer_qp_bridge_v1 import Platform, tunnelling_rates_for_times

    plat = Platform(f"gap_{gap_difference_hz:.3g}", float(gap_difference_hz), "standard")
    d0, u0 = tunnelling_rates_for_times(np.asarray(times_s, float), bridge_params, plat)
    bp = replace(bridge_params, qubit_frequency_hz=float(bridge_params.qubit_frequency_hz + delta_f_hz))
    d1, u1 = tunnelling_rates_for_times(np.asarray(times_s, float), bp, plat)
    return d1 / np.maximum(d0, 1e-300), u1 / np.maximum(u0, 1e-300)


# ---------------------------------------------------------------------------
# Adapter to PACER
# ---------------------------------------------------------------------------


def _excess(p_tot, p_bg):
    """Burst-excess flip probability e such that p_bg (+) e = p_tot for independent bit flips."""
    # upper clip 1 (not 0.5): a state-conditional flip can exceed 1/2 when Gamma_down * T_int / 2 > ln 2
    return np.clip((p_tot - p_bg) / np.maximum(1.0 - 2.0 * p_bg, 1e-12), 0.0, 1.0)


class ReadoutAdapter:
    """Lookup table over constant-in-window QP rates (log grid), with burst-free baseline.

    Tables (per pre-state s): flip_s = P(bit != s | s), reset_s = P(|1> next round | s).
    Interpolation: bilinear in (log10 Gamma_down, log10 Gamma_up) of log(probability)."""

    def __init__(self, rp: ReadoutParameters | None = None, *, lo_hz: float = 1.0, hi_hz: float = 1e7,
                 per_decade: int = 6, cache_dir: str | Path | None = None):
        self.rp = rp or ReadoutParameters()
        self.model = ReadoutModel(self.rp)
        nd = int(round(math.log10(hi_hz / lo_hz) * per_decade)) + 1
        self.grid = np.linspace(math.log10(lo_hz), math.log10(hi_hz), nd)
        path = None
        if cache_dir is not None:
            path = Path(cache_dir) / f"pacer_readout_table_{self.rp.key()}_{nd}_{lo_hz:g}_{hi_hz:g}.npz"
            if path.exists():
                z = np.load(path)
                self.flip, self.reset, self.base_flip, self.base_reset = z["flip"], z["reset"], z["base_flip"], z["base_reset"]
                self.max_trunc = float(z["max_trunc"])
                return
        gd, gu = np.meshgrid(10 ** self.grid, 10 ** self.grid, indexing="ij")
        res = self.model.joint(gd.ravel(), gu.ravel())
        P = res["P"]
        self.max_trunc = float(res["trunc"].max())
        flip = np.stack([P[:, 0, 1, :].sum(-1), P[:, 1, 0, :].sum(-1)], axis=-1)
        reset = self.model.reset_failure(P, gu.ravel())  # reset: QP rate unscaled (qubit is parked elsewhere)
        self.flip = flip.reshape(nd, nd, 2)
        self.reset = reset.reshape(nd, nd, 2)
        # burst-free baseline = the table floor (QP rates lo_hz, default 1 Hz: <1e-6 from true zero), so that
        # zero QP rates give exactly zero excess
        self.base_flip = self.flip[0, 0].copy()
        self.base_reset = self.reset[0, 0].copy()
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, flip=self.flip, reset=self.reset, base_flip=self.base_flip,
                     base_reset=self.base_reset, max_trunc=self.max_trunc)

    def _interp(self, table, gd, gu):
        x = np.clip(np.log10(np.maximum(gd, 10 ** self.grid[0])), self.grid[0], self.grid[-1])
        y = np.clip(np.log10(np.maximum(gu, 10 ** self.grid[0])), self.grid[0], self.grid[-1])
        h = self.grid[1] - self.grid[0]
        i = np.clip(((x - self.grid[0]) // h).astype(int), 0, len(self.grid) - 2)
        j = np.clip(((y - self.grid[0]) // h).astype(int), 0, len(self.grid) - 2)
        fx = ((x - self.grid[i]) / h)[..., None]
        fy = ((y - self.grid[j]) / h)[..., None]
        lt = np.log(np.maximum(table, 1e-300))
        v = (lt[i, j] * (1 - fx) * (1 - fy) + lt[i + 1, j] * fx * (1 - fy)
             + lt[i, j + 1] * (1 - fx) * fy + lt[i + 1, j + 1] * fx * fy)
        return np.exp(v)

    def probabilities(self, gdown_hz, gup_hz) -> dict:
        """Total and burst-excess probabilities, arrays [..., 2] indexed by the pre-measurement state."""
        gd = np.asarray(gdown_hz, float)
        gu = np.asarray(gup_hz, float)
        if np.any(gd > 10 ** self.grid[-1]) or np.any(gu > 10 ** self.grid[-1]):
            raise ValueError("rate above the adapter table range; rebuild with a larger hi_hz")
        flip = self._interp(self.flip, gd, gu)
        reset = self._interp(self.reset, gd, gu)
        return {"flip": flip, "reset": reset,
                "flip_excess": _excess(flip, self.base_flip), "reset_excess": _excess(reset, self.base_reset)}

    def slot_probabilities(self, gdown_hz, gup_hz, mode: str = "symmetric"):
        """(p_meas, p_post_reset) burst-excess X_ERROR probabilities for stim.

        symmetric: Pauli-twirl of the asymmetric readout channel (mean over pre-states; PACER's Pauli
        convention). given1 / given0: the pre-state-conditional value applied to every measurement (bounds).
        worst: max over pre-states."""
        pr = self.probabilities(gdown_hz, gup_hz)
        fe, re = pr["flip_excess"], pr["reset_excess"]
        if mode == "symmetric":
            return fe.mean(-1), re.mean(-1)
        if mode == "given1":
            return fe[..., 1], re[..., 1]
        if mode == "given0":
            return fe[..., 0], re[..., 0]
        if mode == "worst":
            return fe.max(-1), re.max(-1)
        raise ValueError(f"unknown mode {mode!r}")


def rates_from_event_channels(ch, part, nd: int, cycle_time_s: float):
    """(Gamma_down, Gamma_up) in Hz, [cycles_in_part, n_ancilla], from Bridge EventChannels.

    Gamma_down is stored directly; the total comes from the twirled ancilla channel (pX = g/4,
    g = 1 - exp(-(Gamma_down + Gamma_up) cycle)), exactly inverting twirled_pauli."""
    gdown = np.asarray(ch.gamma_down_hz)[part, nd:]
    g = np.clip(4.0 * np.asarray(ch.pauli_ancilla)[part, nd:, 0], 0.0, 1.0 - 1e-15)
    gtot = -np.log1p(-g) / float(cycle_time_s)
    return gdown, np.maximum(gtot - gdown, 0.0)


def anc_readout_errors(ch, part, nd: int, cycle_time_s: float, adapter: ReadoutAdapter, mode: str = "symmetric"):
    """Per-ancilla (p_meas, p_post_reset) for one time bin: mean over the bin's sampled cycles of the
    per-measurement excess probabilities (each cycle is its own measurement)."""
    gd, gu = rates_from_event_channels(ch, part, nd, cycle_time_s)
    pm, pr = adapter.slot_probabilities(gd, gu, mode=mode)
    return pm.mean(axis=0), pr.mean(axis=0)


# --- stim template / filling (additive to pacer_timed_channel; that module is not modified) -----------

_PHYSICAL_WEIGHT = None


def physical_kind_weight() -> dict:
    """The TIMING-derived slot weights with readout_frac = 1 (independent of the mutable KIND_WEIGHT)."""
    from . import pacer_timed_channel as tc
    T, C = tc.TIMING, tc.CYCLE
    return {"H": T["H"] / C, "CX": T["CX"] / C, "anc_meas": T["meas"] / C,
            "data_idle_readout": (T["meas"] + T["reset"]) / C, "data_final_meas": T["meas"] / C}


def readout_timed_template(basis: str, distance: int, rounds: int, p_bg: float, noise_model: str = "si1000"):
    """tc.timed_template plus one zero-probability "anc_post_reset" slot per ancilla right after each MR."""
    from . import pacer_timed_channel as tc
    base = tc.timed_template(basis, distance, rounds, p_bg, noise_model)
    out = stim.Circuit()
    for inst in base:
        out.append(inst)
        if inst.name == "MR":
            for t in inst.targets_copy():
                out.append(stim.CircuitInstruction("PAULI_CHANNEL_1", [int(t.value)], [0.0, 0.0, 0.0],
                                                   tag="anc_post_reset"))
    return out


def fill_timed_readout(chunks, groups, layout, g_data, q_data, g_anc, q_anc, p_meas_anc, p_reset_anc,
                       kind_weight: dict | None = None):
    """As tc.fill_timed, but anc_meas -> X_ERROR(p_meas) and anc_post_reset -> X_ERROR(p_reset).

    Other kinds keep the duration-spread twirl with the physical (readout_frac = 1) weights unless
    kind_weight is given. p_* are per ancilla in layout.ancilla_ids order."""
    from . import pacer_timed_channel as tc
    kw = kind_weight or physical_kind_weight()
    gq, ro = {}, {}
    for ids, g, q in ((layout.data_ids, g_data, q_data), (layout.ancilla_ids, g_anc, q_anc)):
        for i, qb in enumerate(ids):
            gq[int(qb)] = (float(g[i]), float(q[i]))
    for i, qb in enumerate(layout.ancilla_ids):
        ro[int(qb)] = (float(p_meas_anc[i]), float(p_reset_anc[i]))
    line, blocks = {}, {}
    out = stim.Circuit()
    for i, chunk in enumerate(chunks):
        out += chunk
        if i < len(groups):
            key = tuple(groups[i])
            if key not in blocks:
                parts = []
                for kind, qb in groups[i]:
                    if (kind, qb) not in line:
                        if kind in ("anc_meas", "anc_post_reset"):
                            p = ro.get(qb, (0.0, 0.0))[0 if kind == "anc_meas" else 1]
                            line[(kind, qb)] = f"X_ERROR({p!r}) {qb}" if p > 0 else ""
                        else:
                            g, q = gq[qb]
                            pp = tc.layer_pauli(g, q, kw[kind]) if (g > 0 or q > 0) else (0.0, 0.0, 0.0)
                            line[(kind, qb)] = ("PAULI_CHANNEL_1({!r},{!r},{!r}) {}".format(pp[0], pp[1], pp[2], qb)
                                                if any(pp) else "")
                    if line[(kind, qb)]:
                        parts.append(line[(kind, qb)])
                blocks[key] = stim.Circuit("\n".join(parts))
            out += blocks[key]
    return out


def current_model_flip(gamma_total_hz, readout_frac: float, t_meas_ns: float = 600.0):
    """Syndrome-bit flip of the existing anc_meas twirl slot: pX + pY = g_l / 2, g_l = 1 - exp(-G rf T)."""
    return 0.5 * -np.expm1(-np.asarray(gamma_total_hz, float) * readout_frac * t_meas_ns * 1e-9)


def equivalent_readout_frac(p_flip, gamma_total_hz, t_meas_ns: float = 600.0):
    """rf at which the current twirl slot gives flip probability p_flip."""
    p = np.clip(np.asarray(p_flip, float), 0.0, 0.5 - 1e-12)
    return -np.log1p(-2 * p) / (np.asarray(gamma_total_hz, float) * t_meas_ns * 1e-9)


# --- state-conditioned readout (2026-10-01) ---------------------------------------------------------------------
# Reduction (valid under: Z-diagonal instrument -- the telegraph/dispersive model is population-only and the
# measurement dephasing ~exp(-Gamma_m t) is negligible; no record-controlled operations; reset removes the ancilla
# state up to a post-reset excitation that is applied SYMMETRICALLY -- its pre-state dependence is quantified, not
# simulated): sample the circuit with the burst readout excess REMOVED from the anc_meas slot, then flip each raw
# ancilla MR record with P(y != m | m) = eps_m (burst excess, per ancilla, per bin), then convert measurements ->
# detectors/observables.  Background readout noise stays in the circuit (X_ERROR before MR), as in every arm.

def anc_readout_errors_conditioned(ch, part, nd: int, cycle_time_s: float, adapter: ReadoutAdapter):
    """Per-ancilla (eps0, eps1, p_post_reset_symmetric) burst-excess probabilities for one bin (mean over the bin's
    sampled cycles).  eps_s = P(reported != s | underlying s)."""
    gd, gu = rates_from_event_channels(ch, part, nd, cycle_time_s)
    pr = adapter.probabilities(gd, gu)
    fe, re = pr["flip_excess"], pr["reset_excess"]
    return fe[..., 0].mean(axis=0), fe[..., 1].mean(axis=0), re.mean(-1).mean(axis=0), re[..., 0].mean(axis=0), re[..., 1].mean(axis=0)


def ancilla_records(circuit, ancilla_ids) -> tuple[np.ndarray, np.ndarray]:
    """(record index, position in ancilla_ids) of every MR/M measurement of an ancilla qubit, in record order."""
    pos = {int(q): i for i, q in enumerate(ancilla_ids)}
    rec, anc, k = [], [], 0
    for inst in circuit.flattened():
        if inst.name in ("M", "MR", "MZ", "MRZ", "MX", "MRX", "MY", "MRY", "MPP", "MXX", "MYY", "MZZ", "HERALDED_ERASE",
                         "HERALDED_PAULI_CHANNEL_1"):
            for t in inst.targets_copy():
                q = int(t.value)
                if q in pos:
                    if inst.name not in ("M", "MR", "MZ", "MRZ"):   # ancillas must be read out in Z (data may use MX)
                        raise ValueError(f"unsupported ancilla measurement {inst.name} for state-conditioned readout")
                    rec.append(k); anc.append(pos[q])
                k += 1
    if k != circuit.num_measurements:
        raise ValueError("record count mismatch")
    return np.asarray(rec, int), np.asarray(anc, int)


def sample_conditioned(circuit, shots: int, seed: int, rec_idx, anc_pos, eps0, eps1, weak_mask=None, groups=None):
    """Sample raw records, apply the state-conditioned flip to ancilla records, convert to (det, obs).

    Returns (det, obs, diag): diag = occupancy of the UNDERLYING ancilla records (before the flip) and the
    effective symmetric-equivalent flip, split weak / strong ancillas (weak_mask over ancilla positions)."""
    meas = circuit.compile_sampler(seed=seed).sample(int(shots))
    m = meas[:, rec_idx]                                                   # underlying values [shots, n_rec]
    e0, e1 = np.asarray(eps0, float)[anc_pos], np.asarray(eps1, float)[anc_pos]
    rng = np.random.default_rng([int(seed) % (2 ** 63), 1])
    flip = rng.random(m.shape) < np.where(m, e1, e0)
    meas[:, rec_idx] = m ^ flip
    det, obs = circuit.compile_m2d_converter().convert(measurements=meas, separate_observables=True)
    pi1 = m.mean(0)                                                        # per record
    diag = {}
    if weak_mask is not None:
        wk = np.asarray(weak_mask, bool)[anc_pos]
        n_anc = int(np.max(anc_pos)) + 1 if len(anc_pos) else 0
        first = np.zeros(len(anc_pos), bool)
        seen = set()
        for j, a in enumerate(anc_pos):
            if a not in seen:
                first[j] = True; seen.add(a)
        grp = [("weak", wk), ("strong", ~wk)]
        for gname, gm in (groups or {}).items():          # extra named ancilla subsets (e.g. by stabiliser type)
            gm = np.asarray(gm, bool)[anc_pos]
            grp += [(f"weak_{gname}", wk & gm), (f"strong_{gname}", ~wk & gm)]
        for nm, sel in grp:
            if sel.any():
                diag[nm] = {"pi1": float(pi1[sel].mean()), "pi1_first_round": float(pi1[sel & first].mean()) if (sel & first).any() else None,
                            "pi1_later": float(pi1[sel & ~first].mean()) if (sel & ~first).any() else None,
                            "eps_eff": float(((1 - pi1) * e0 + pi1 * e1)[sel].mean()),
                            "eps_sym": float((0.5 * (e0 + e1))[sel].mean()),
                            "flips": int(flip[:, sel].sum())}
        diag["n_anc"] = n_anc
    return det, obs, diag


def sample_conditioned_shuffled(circuit, shots: int, seed: int, rec_idx, anc_pos, eps0, eps1, perm_seed: int):
    """Matched-history shuffle (mechanism intervention, 2026-10-01).

    Ordinary SC sample exactly as `sample_conditioned` (same records, same flips, same seed), plus a control in which
    the COMPLETE readout-error history of each shot (its flip mask over every ancilla record, all sites and rounds) is
    reassigned to another shot of the same cell (random permutation of shots).  Preserves flip counts, spatial
    structure and run lengths; breaks the association between a shot's flips and its own data-fault trajectory,
    conditional on the shared burst / start time / design.  Returns (det, obs, det_shuffled, obs_shuffled)."""
    meas = circuit.compile_sampler(seed=seed).sample(int(shots))
    m = meas[:, rec_idx]
    e0, e1 = np.asarray(eps0, float)[anc_pos], np.asarray(eps1, float)[anc_pos]
    rng = np.random.default_rng([int(seed) % (2 ** 63), 1])
    flip = rng.random(m.shape) < np.where(m, e1, e0)
    conv = circuit.compile_m2d_converter()
    meas_o = meas.copy()
    meas_o[:, rec_idx] = m ^ flip
    det, obs = conv.convert(measurements=meas_o, separate_observables=True)
    perm = np.random.default_rng([int(perm_seed) % (2 ** 63), 2]).permutation(int(shots))
    meas_s = meas.copy()
    meas_s[:, rec_idx] = m ^ flip[perm]
    det_s, obs_s = conv.convert(measurements=meas_s, separate_observables=True)
    return det, obs, det_s, obs_s


# --- costed random-polarity readout control (2026-10-01) -----------------------------------------------------------
# Each round, every ancilla independently gets a physical X before readout with probability 1/2 (r ~ Bernoulli(1/2),
# known classically) and the reported bit is corrected by r.  Under the state-conditioned readout channel the reported
# error then has probability eps_{m XOR r}.  Costs (circuit side): the X pulse (duration TIMING["H"]) adds one slot
# per round: ancillas get burst exposure "anc_polarity" + SI1000 single-qubit depolarisation p/10; data qubits idle
# for the same time ("data_idle_polarity" burst exposure + SI1000 idle depolarisation p/10).  The X itself is a Pauli
# and commutes with the depolarising channel, so it is not placed in the circuit; its effect is entirely the
# record-level r above.

def polarity_kind_weight() -> dict:
    from . import pacer_timed_channel as tc
    kw = dict(physical_kind_weight())
    kw["anc_polarity"] = tc.TIMING["H"] / tc.CYCLE
    kw["data_idle_polarity"] = tc.TIMING["H"] / tc.CYCLE
    return kw


def polarity_timed_template(basis: str, distance: int, rounds: int, p_bg: float, data_ids, noise_model: str = "si1000"):
    """readout_timed_template plus, before every ancilla MR: tagged burst slots (anc_polarity on the measured ancillas,
    data_idle_polarity on the data qubits) and SI1000 DEPOLARIZE1(p_bg / 10) on all of them (pulse / idle)."""
    base = readout_timed_template(basis, distance, rounds, p_bg, noise_model)
    data = [int(q) for q in data_ids]
    out = stim.Circuit()
    for inst in base:
        if inst.name == "MR":
            anc = [int(t.value) for t in inst.targets_copy()]
            for q in anc:
                out.append(stim.CircuitInstruction("PAULI_CHANNEL_1", [q], [0.0, 0.0, 0.0], tag="anc_polarity"))
            for q in data:
                out.append(stim.CircuitInstruction("PAULI_CHANNEL_1", [q], [0.0, 0.0, 0.0], tag="data_idle_polarity"))
            if p_bg > 0:
                out.append("DEPOLARIZE1", anc + data, p_bg / 10.0)
        out.append(inst)
    return out


def sample_polarity(circuit, shots: int, seed: int, rec_idx, anc_pos, eps0, eps1):
    """Random-polarity state-conditioned readout: reported error w.p. eps_{m XOR r}, r ~ Bernoulli(1/2) per record."""
    meas = circuit.compile_sampler(seed=seed).sample(int(shots))
    m = meas[:, rec_idx]
    e0, e1 = np.asarray(eps0, float)[anc_pos], np.asarray(eps1, float)[anc_pos]
    rng = np.random.default_rng([int(seed) % (2 ** 63), 3])
    r = rng.random(m.shape) < 0.5
    flip = rng.random(m.shape) < np.where(m ^ r, e1, e0)
    meas[:, rec_idx] = m ^ flip
    return circuit.compile_m2d_converter().convert(measurements=meas, separate_observables=True)
