"""Local density of states helpers and reporting."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Literal, Mapping, Sequence, Tuple
import json
import math
import os
import warnings

import numpy as np
import pandas as pd
import scipy.linalg as la

from .liouvillian import RingParams, build_ring_hamiltonian
from ..utils.io import prepare_metadata, read_parquet, write_json
from ..utils.gitinfo import current_git_sha
from ..utils.units import assert_hz
from ..utils.logging import log

C_LIGHT = 299_792_458.0  # m/s
_TWO_PI = 2.0 * math.pi
_DEFAULT_GRID_POINTS = 512
_EPS = 1e-18

# ==============================================================================
# Multi-Bath LDOS Model (n-2.pdf §1)
# ==============================================================================
# The total relaxation rate decomposes as:
#   Γ_tot(ω) = Γ_EM(ω) + Γ_phon(ω) + Γ_pump(ω) + Γ_slow(ω)
#
# Each bath contributes via Ji(ω) spectral density and coupling operator Si.
# The EM bath is shaped by the shell: Γ_EM = G_shell(ω) × Γ_bare
# where G_shell = ρ_shell / ρ_bare (LDOS ratio).
#
# Log-rate parameterization for MAP inference:
#   b(ω) = log Γ_bare(ω)     - bare EM rate
#   s(ω) = log G_shell(ω)    - shell shaping factor
#   d(ω) = log(Γ_phon + Γ_slow) - dark bath contribution
#
# Total: Γ_tot = exp(b + s) + Γ_pump + exp(d)
# ==============================================================================


@dataclass
class BathSpectralDensity:
    """Base class for bath spectral densities J(ω).

    The spectral density determines relaxation via Fermi's golden rule:
    Γ = 2π |⟨f|S|i⟩|² J(ω_fi) for transition i→f at frequency ω_fi.
    """

    label: str = "generic"
    units: str = "Hz"

    def J(self, omega_hz: float | np.ndarray) -> float | np.ndarray:
        """Evaluate spectral density at frequency omega (Hz)."""
        raise NotImplementedError("Subclasses must implement J(omega)")

    def gamma(self, omega_hz: float | np.ndarray, coupling_hz: float = 1.0) -> float | np.ndarray:
        """Return relaxation rate 2π g² J(ω) in Hz."""
        g = float(coupling_hz)
        return _TWO_PI * g * g * self.J(omega_hz)


@dataclass
class OhmicBath(BathSpectralDensity):
    """Ohmic spectral density J(ω) = η ω exp(-ω/ω_c).

    Common for phonon baths and low-frequency noise.
    """

    eta: float = 1e-6  # dimensionless coupling strength
    omega_c_hz: float = 1e12  # cutoff frequency (Hz)
    label: str = "ohmic"

    def J(self, omega_hz: float | np.ndarray) -> float | np.ndarray:
        omega = np.asarray(omega_hz, dtype=float)
        cutoff = max(float(self.omega_c_hz), _EPS)
        return self.eta * np.abs(omega) * np.exp(-np.abs(omega) / cutoff)


@dataclass
class LorentzianBath(BathSpectralDensity):
    """Lorentzian (Drude) spectral density J(ω) = (2/π) λ γ ω / (ω² + γ²).

    Common for structured EM environments and pseudo-mode representations.
    """

    lambda_hz: float = 1e6  # reorganization energy (Hz)
    gamma_hz: float = 1e9  # bath memory rate (Hz)
    label: str = "lorentzian"

    def J(self, omega_hz: float | np.ndarray) -> float | np.ndarray:
        omega = np.asarray(omega_hz, dtype=float)
        lam = float(self.lambda_hz)
        gam = max(float(self.gamma_hz), _EPS)
        return (2.0 / math.pi) * lam * gam * np.abs(omega) / (omega**2 + gam**2)


@dataclass
class SuperOhmicBath(BathSpectralDensity):
    """Super-Ohmic spectral density J(ω) = η ω^s exp(-ω/ω_c) with s > 1.

    Common for 3D phonon baths (s=3) and piezoelectric coupling.
    """

    eta: float = 1e-9  # coupling strength
    s: float = 3.0  # exponent (s=3 for Debye)
    omega_c_hz: float = 1e12  # cutoff frequency
    label: str = "super_ohmic"

    def J(self, omega_hz: float | np.ndarray) -> float | np.ndarray:
        omega = np.asarray(omega_hz, dtype=float)
        cutoff = max(float(self.omega_c_hz), _EPS)
        return self.eta * (np.abs(omega) ** self.s) * np.exp(-np.abs(omega) / cutoff)


@dataclass
class FlatBath(BathSpectralDensity):
    """Flat (white noise) spectral density J(ω) = J0.

    Approximation for broadband noise sources.
    """

    J0: float = 1e-12  # constant density (Hz⁻¹)
    label: str = "flat"

    def J(self, omega_hz: float | np.ndarray) -> float | np.ndarray:
        omega = np.asarray(omega_hz, dtype=float)
        return np.full_like(omega, self.J0)


@dataclass
class MultiBathConfig:
    """Configuration for multi-bath LDOS decomposition.

    Attributes
    ----------
    em_bath : BathSpectralDensity
        EM bath (CPW modes, package resonances). Subject to shell shaping.
    phonon_bath : BathSpectralDensity
        Phonon bath (substrate acoustics, piezoelectric coupling).
    pump_bath : BathSpectralDensity | None
        Pump bath (Kerr-cat drives, chiral link injection).
    slow_bath : BathSpectralDensity | None
        Slow bath (flux/charge/dielectric drifts, TLS).
    shell_shaping : Callable[[float], float] | None
        G_shell(ω) function returning LDOS ratio ρ_shell/ρ_bare.
    """

    em_bath: BathSpectralDensity
    phonon_bath: BathSpectralDensity
    pump_bath: BathSpectralDensity | None = None
    slow_bath: BathSpectralDensity | None = None
    shell_shaping: Callable[[float], float] | None = None

    def total_gamma(
        self,
        omega_hz: float | np.ndarray,
        g_em_hz: float = 1.0,
        g_phon_hz: float = 1.0,
        g_pump_hz: float = 0.0,
        g_slow_hz: float = 0.0,
    ) -> float | np.ndarray:
        """Compute total relaxation rate Γ_tot(ω) in Hz.

        Γ_tot = G_shell × Γ_EM + Γ_phon + Γ_pump + Γ_slow
        """
        omega = np.asarray(omega_hz, dtype=float)
        scalar_input = omega.ndim == 0
        omega = np.atleast_1d(omega)

        # EM contribution (shaped by shell)
        gamma_em = self.em_bath.gamma(omega, g_em_hz)
        if self.shell_shaping is not None:
            G_shell = np.array([self.shell_shaping(float(w)) for w in omega])
            gamma_em = gamma_em * G_shell

        # Phonon contribution
        gamma_phon = self.phonon_bath.gamma(omega, g_phon_hz)

        # Pump contribution
        if self.pump_bath is not None and g_pump_hz > 0:
            gamma_pump = self.pump_bath.gamma(omega, g_pump_hz)
        else:
            gamma_pump = np.zeros_like(omega)

        # Slow bath contribution
        if self.slow_bath is not None and g_slow_hz > 0:
            gamma_slow = self.slow_bath.gamma(omega, g_slow_hz)
        else:
            gamma_slow = np.zeros_like(omega)

        total = gamma_em + gamma_phon + gamma_pump + gamma_slow
        return float(total[0]) if scalar_input else total


# ==============================================================================
# Log-Rate Parameterization for MAP Inference
# ==============================================================================


@dataclass
class LogRateParams:
    """Log-rate parameters for LDOS inference.

    The parameterization follows n-2.pdf §1.2:
    - b_k = log Γ_bare(ω_k)  : bare EM rate at grid point k
    - s_k = log G_shell(ω_k) : shell shaping factor
    - d_k = log(Γ_phon + Γ_slow)(ω_k) : dark bath contribution

    Total rate: Γ_tot(ω_k) = exp(b_k + s_k) + Γ_pump(ω_k) + exp(d_k)
    """

    omega_hz: np.ndarray  # frequency grid (Hz)
    b: np.ndarray  # log bare EM rate
    s: np.ndarray  # log shell shaping
    d: np.ndarray  # log dark bath rate
    gamma_pump_hz: np.ndarray | None = None  # pump contribution (if any)

    def __post_init__(self) -> None:
        n = len(self.omega_hz)
        if len(self.b) != n or len(self.s) != n or len(self.d) != n:
            raise ValueError("All parameter arrays must have same length as omega_hz")
        if self.gamma_pump_hz is not None and len(self.gamma_pump_hz) != n:
            raise ValueError("gamma_pump_hz must match omega_hz length")

    @property
    def n_points(self) -> int:
        return len(self.omega_hz)

    def gamma_em(self) -> np.ndarray:
        """Return shaped EM rate: Γ_EM = exp(b + s)."""
        return np.exp(self.b + self.s)

    def gamma_dark(self) -> np.ndarray:
        """Return dark bath rate: Γ_dark = exp(d)."""
        return np.exp(self.d)

    def gamma_total(self) -> np.ndarray:
        """Return total rate: Γ_tot = exp(b+s) + Γ_pump + exp(d)."""
        pump = self.gamma_pump_hz if self.gamma_pump_hz is not None else np.zeros_like(self.b)
        return self.gamma_em() + pump + self.gamma_dark()

    def G_shell(self) -> np.ndarray:
        """Return shell shaping factor G = exp(s)."""
        return np.exp(self.s)

    def pack(self) -> np.ndarray:
        """Pack parameters into single vector [b; s; d] for optimization."""
        return np.concatenate([self.b, self.s, self.d])

    @classmethod
    def unpack(cls, theta: np.ndarray, omega_hz: np.ndarray, gamma_pump_hz: np.ndarray | None = None) -> "LogRateParams":
        """Unpack parameter vector into LogRateParams."""
        n = len(omega_hz)
        if len(theta) != 3 * n:
            raise ValueError(f"theta must have length 3*n={3*n}, got {len(theta)}")
        return cls(
            omega_hz=omega_hz,
            b=theta[:n],
            s=theta[n : 2 * n],
            d=theta[2 * n :],
            gamma_pump_hz=gamma_pump_hz,
        )


@dataclass
class SmoothnessConfig:
    """Smoothness prior configuration for log-rate MAP.

    Uses second-difference penalty: ||D² x||² where D² is the discrete
    Laplacian. Higher λ values enforce smoother curves.
    """

    lambda_b: float = 1.0  # smoothness weight for log bare rate
    lambda_s: float = 10.0  # smoothness weight for log shell shaping
    lambda_d: float = 1.0  # smoothness weight for log dark rate

    def penalty_matrix(self, n: int) -> np.ndarray:
        """Return the second-difference matrix D² for n points."""
        if n < 3:
            return np.zeros((max(n - 2, 0), n))
        D2 = np.zeros((n - 2, n))
        for i in range(n - 2):
            D2[i, i] = 1.0
            D2[i, i + 1] = -2.0
            D2[i, i + 2] = 1.0
        return D2


def _second_diff_penalty(x: np.ndarray, lam: float) -> float:
    """Compute λ ||D² x||² for smoothness regularization."""
    if len(x) < 3 or lam <= 0:
        return 0.0
    d2 = x[:-2] - 2.0 * x[1:-1] + x[2:]
    return float(lam * np.dot(d2, d2))


def log_rate_map_objective(
    theta: np.ndarray,
    omega_hz: np.ndarray,
    gamma_obs_hz: np.ndarray,
    sigma_hz: np.ndarray,
    smooth_cfg: SmoothnessConfig,
    gamma_pump_hz: np.ndarray | None = None,
) -> float:
    """Negative log-posterior for MAP estimation.

    Loss = (1/2) Σ_k [(Γ_obs - Γ_model)² / σ²] + smoothness penalties

    Parameters
    ----------
    theta : array
        Packed parameters [b; s; d] of length 3n.
    omega_hz : array
        Frequency grid (Hz).
    gamma_obs_hz : array
        Observed relaxation rates (Hz).
    sigma_hz : array
        Measurement uncertainties (Hz).
    smooth_cfg : SmoothnessConfig
        Smoothness prior configuration.
    gamma_pump_hz : array, optional
        Known pump contributions (Hz).

    Returns
    -------
    float
        Negative log-posterior value.
    """
    params = LogRateParams.unpack(theta, omega_hz, gamma_pump_hz)
    gamma_model = params.gamma_total()

    # Data fidelity (Gaussian likelihood)
    residuals = (gamma_obs_hz - gamma_model) / np.maximum(sigma_hz, _EPS)
    chi2 = 0.5 * float(np.dot(residuals, residuals))

    # Smoothness priors (second-difference penalties)
    pen_b = _second_diff_penalty(params.b, smooth_cfg.lambda_b)
    pen_s = _second_diff_penalty(params.s, smooth_cfg.lambda_s)
    pen_d = _second_diff_penalty(params.d, smooth_cfg.lambda_d)

    return chi2 + pen_b + pen_s + pen_d


def log_rate_map_gradient(
    theta: np.ndarray,
    omega_hz: np.ndarray,
    gamma_obs_hz: np.ndarray,
    sigma_hz: np.ndarray,
    smooth_cfg: SmoothnessConfig,
    gamma_pump_hz: np.ndarray | None = None,
) -> np.ndarray:
    """Gradient of the MAP objective w.r.t. theta = [b; s; d].

    Returns
    -------
    array
        Gradient vector of length 3n.
    """
    params = LogRateParams.unpack(theta, omega_hz, gamma_pump_hz)
    gamma_model = params.gamma_total()
    gamma_em = params.gamma_em()
    gamma_dark = params.gamma_dark()

    # Data term gradient
    var = np.maximum(sigma_hz**2, _EPS)
    diff = (gamma_model - gamma_obs_hz) / var

    # ∂L/∂b_k = diff_k × exp(b_k + s_k) = diff_k × γ_em_k
    grad_b = diff * gamma_em

    # ∂L/∂s_k = diff_k × exp(b_k + s_k) = diff_k × γ_em_k
    grad_s = diff * gamma_em

    # ∂L/∂d_k = diff_k × exp(d_k) = diff_k × γ_dark_k
    grad_d = diff * gamma_dark

    # Smoothness penalty gradients
    def _second_diff_grad(x: np.ndarray, lam: float) -> np.ndarray:
        """Gradient of λ ||D² x||² w.r.t. x."""
        grad = np.zeros_like(x)
        if len(x) < 3 or lam <= 0:
            return grad
        d2 = x[:-2] - 2.0 * x[1:-1] + x[2:]
        # Back-propagate through D²
        grad[:-2] += 2.0 * lam * d2
        grad[1:-1] += -4.0 * lam * d2
        grad[2:] += 2.0 * lam * d2
        return grad

    grad_b += _second_diff_grad(params.b, smooth_cfg.lambda_b)
    grad_s += _second_diff_grad(params.s, smooth_cfg.lambda_s)
    grad_d += _second_diff_grad(params.d, smooth_cfg.lambda_d)

    return np.concatenate([grad_b, grad_s, grad_d])


def solve_log_rate_map(
    omega_hz: np.ndarray,
    gamma_obs_hz: np.ndarray,
    sigma_hz: np.ndarray | None = None,
    smooth_cfg: SmoothnessConfig | None = None,
    gamma_pump_hz: np.ndarray | None = None,
    *,
    b_init: np.ndarray | None = None,
    s_init: np.ndarray | None = None,
    d_init: np.ndarray | None = None,
    max_iter: int = 500,
    tol: float = 1e-6,
) -> Tuple[LogRateParams, Dict[str, Any]]:
    """Solve the log-rate MAP problem for LDOS inference.

    Parameters
    ----------
    omega_hz : array
        Frequency grid (Hz).
    gamma_obs_hz : array
        Observed relaxation rates (Hz).
    sigma_hz : array, optional
        Measurement uncertainties. Defaults to 10% of gamma_obs.
    smooth_cfg : SmoothnessConfig, optional
        Smoothness prior configuration.
    gamma_pump_hz : array, optional
        Known pump contributions (Hz).
    b_init, s_init, d_init : array, optional
        Initial guesses for parameters.
    max_iter : int
        Maximum L-BFGS-B iterations.
    tol : float
        Convergence tolerance.

    Returns
    -------
    params : LogRateParams
        Optimized parameters.
    info : dict
        Optimization diagnostics.
    """
    from scipy.optimize import minimize

    omega = np.asarray(omega_hz, dtype=float)
    gamma_obs = np.asarray(gamma_obs_hz, dtype=float)
    n = len(omega)

    if sigma_hz is None:
        sigma = 0.1 * np.maximum(np.abs(gamma_obs), _EPS)
    else:
        sigma = np.asarray(sigma_hz, dtype=float)

    if smooth_cfg is None:
        smooth_cfg = SmoothnessConfig()

    # Initialize parameters
    pump = gamma_pump_hz if gamma_pump_hz is not None else np.zeros(n)

    # b_init: log of half the observed rate (assume EM dominates)
    if b_init is None:
        b_init = np.log(np.maximum(0.5 * gamma_obs, _EPS))
    else:
        b_init = np.asarray(b_init, dtype=float)

    # s_init: log(1) = 0 (no shaping initially)
    if s_init is None:
        s_init = np.zeros(n)
    else:
        s_init = np.asarray(s_init, dtype=float)

    # d_init: log of small dark contribution
    if d_init is None:
        d_init = np.log(np.maximum(0.1 * gamma_obs, _EPS))
    else:
        d_init = np.asarray(d_init, dtype=float)

    theta0 = np.concatenate([b_init, s_init, d_init])

    # Bounds: log-rates can be anything, but s should be ≤ 0 (suppression)
    # For shell shaping, G_shell ≤ 1 means s ≤ 0
    bounds_b = [(-50.0, 50.0)] * n
    bounds_s = [(-50.0, 0.5)] * n  # slight margin above 0 for numerical stability
    bounds_d = [(-50.0, 50.0)] * n
    bounds = bounds_b + bounds_s + bounds_d

    result = minimize(
        log_rate_map_objective,
        theta0,
        args=(omega, gamma_obs, sigma, smooth_cfg, pump),
        method="L-BFGS-B",
        jac=log_rate_map_gradient,
        bounds=bounds,
        options={"maxiter": max_iter, "ftol": tol, "gtol": tol},
    )

    params = LogRateParams.unpack(result.x, omega, pump if pump.any() else None)

    info = {
        "success": bool(result.success),
        "message": str(result.message),
        "n_iter": int(result.nit),
        "n_fev": int(result.nfev),
        "final_loss": float(result.fun),
        "residual_rms_hz": float(np.sqrt(np.mean((gamma_obs - params.gamma_total()) ** 2))),
    }

    log(
        "log_rate_map_solved",
        n_points=n,
        success=info["success"],
        n_iter=info["n_iter"],
        residual_rms_hz=info["residual_rms_hz"],
    )

    return params, info


def decompose_ldos_multi_bath(
    omega_hz: np.ndarray,
    gamma_obs_hz: np.ndarray,
    bath_cfg: MultiBathConfig,
    sigma_hz: np.ndarray | None = None,
    smooth_cfg: SmoothnessConfig | None = None,
) -> Tuple[LogRateParams, Dict[str, Any]]:
    """Decompose observed rates into multi-bath contributions.

    This is a higher-level wrapper that:
    1. Estimates pump contribution from bath_cfg.pump_bath
    2. Solves the log-rate MAP problem
    3. Returns decomposed parameters

    Parameters
    ----------
    omega_hz : array
        Frequency grid (Hz).
    gamma_obs_hz : array
        Observed relaxation rates (Hz).
    bath_cfg : MultiBathConfig
        Multi-bath configuration.
    sigma_hz : array, optional
        Measurement uncertainties.
    smooth_cfg : SmoothnessConfig, optional
        Smoothness prior configuration.

    Returns
    -------
    params : LogRateParams
        Decomposed log-rate parameters.
    info : dict
        Optimization info plus bath decomposition.
    """
    omega = np.asarray(omega_hz, dtype=float)

    # Estimate pump contribution (if pump bath specified)
    if bath_cfg.pump_bath is not None:
        gamma_pump = bath_cfg.pump_bath.gamma(omega)
    else:
        gamma_pump = None

    params, info = solve_log_rate_map(
        omega,
        gamma_obs_hz,
        sigma_hz=sigma_hz,
        smooth_cfg=smooth_cfg,
        gamma_pump_hz=gamma_pump,
    )

    # Add decomposition summary
    info["decomposition"] = {
        "gamma_em_mean_hz": float(np.mean(params.gamma_em())),
        "gamma_dark_mean_hz": float(np.mean(params.gamma_dark())),
        "gamma_pump_mean_hz": float(np.mean(gamma_pump)) if gamma_pump is not None else 0.0,
        "G_shell_mean": float(np.mean(params.G_shell())),
        "G_shell_min": float(np.min(params.G_shell())),
    }

    return params, info


@dataclass
class LDOSResult:
    omega: np.ndarray  # rad/s
    ldos: np.ndarray  # relative LDOS trace
    purcell: np.ndarray  # dimensionless Purcell factor
    notch_depth_db: float
    notch_bw: float  # rad/s
    center_omega: float  # rad/s
    kappa2_floor_hz: float
    meta: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["omega"] = self.omega.tolist()
        payload["ldos"] = self.ldos.tolist()
        payload["purcell"] = self.purcell.tolist()
        return payload


def _heff_from_ring_params(params: RingParams, *, include_drain: bool = True) -> np.ndarray:
    """Return non-Hermitian Heff (Hz) for LDOS queries."""

    H = build_ring_hamiltonian(params)
    n = H.shape[0]
    Heff = np.array(H, dtype=np.complex128, copy=True)
    if params.kappa_hz > 0.0:
        Heff = Heff - 0.5j * np.diag(np.full(n, float(assert_hz(params.kappa_hz))))
    if include_drain and params.kappa2_hz > 0.0 and n > 0:
        Heff[n - 1, n - 1] = Heff[n - 1, n - 1] - 0.5j * float(assert_hz(params.kappa2_hz))
    return Heff


def ldos_ring(
    omega_q_hz: float,
    params: RingParams,
    *,
    projector: int | None = None,
    eps_rel: float = 1e-6,
) -> float:
    """Return ρ(ω_q) for a ring+drain sector (Hz⁻¹).

    Uses the Green's function G = (ω_q I - H_eff)^{-1} with H_eff in Hz.
    """

    params.validate()
    omega = assert_hz(omega_q_hz)
    Heff = _heff_from_ring_params(params)
    n = Heff.shape[0]
    if n == 0:
        return 0.0
    idx = n - 1 if projector is None else int(projector)
    idx = max(0, min(idx, n - 1))
    ident = np.eye(n, dtype=np.complex128)
    eps = max(omega * eps_rel, 1e-12)
    A = (omega + 1j * eps) * ident - Heff
    try:
        G = la.inv(A)
    except la.LinAlgError:
        G = la.pinv(A)
    rho = -np.imag(G[idx, idx]) / math.pi
    return float(max(0.0, rho))


def relaxation_rate(
    omega_q_hz: float,
    params: RingParams,
    g_eff_hz: float,
    *,
    projector: int | None = None,
) -> float:
    """Return Γ = 2π g_eff² ρ(ω_q) in Hz."""

    rho = ldos_ring(omega_q_hz, params, projector=projector)
    g = assert_hz(g_eff_hz)
    return float(2.0 * math.pi * g * g * rho)


def relaxation_rate_symmetric_vs_chiral(
    omega_q_hz: float,
    params: RingParams,
    g_eff_hz: float,
    *,
    epsilon: float | None = None,
    projector: int | None = None,
) -> Dict[str, float]:
    """Return Γ_sym and Γ_chiral (= Δ_meas proxy) for Simulation A."""

    base = params
    sym_params = RingParams(
        n_rings=base.n_rings,
        j1_hz=base.j1_hz,
        kappa_hz=base.kappa_hz,
        kappa2_hz=base.kappa2_hz,
        phi_rad=0.0,
        grade_ratio=base.grade_ratio,
        inhomogeneity_hz=base.inhomogeneity_hz,
        mixing_hz=0.0 if epsilon is None else epsilon,
        units=base.units,
    )
    chiral_params = RingParams(
        n_rings=base.n_rings,
        j1_hz=base.j1_hz,
        kappa_hz=base.kappa_hz,
        kappa2_hz=base.kappa2_hz,
        phi_rad=base.phi_rad if epsilon is None else float(epsilon),
        grade_ratio=base.grade_ratio,
        inhomogeneity_hz=base.inhomogeneity_hz,
        mixing_hz=base.mixing_hz,
        units=base.units,
    )
    gamma_sym = relaxation_rate(omega_q_hz, sym_params, g_eff_hz, projector=projector)
    gamma_chiral = relaxation_rate(omega_q_hz, chiral_params, g_eff_hz, projector=projector)
    return {
        "Gamma_sym_hz": float(gamma_sym),
        "Gamma_chiral_hz": float(gamma_chiral),
        "delta_meas_hz": float(gamma_chiral),
    }


def _load_bands(bands: str | Path | pd.DataFrame) -> pd.DataFrame:
    if isinstance(bands, pd.DataFrame):
        df = bands.copy()
    else:
        df = read_parquet(str(Path(bands)), "bands.schema.json")
    if df.empty:
        raise ValueError("bands data is empty")
    if "omega_hz" not in df.columns:
        raise KeyError("bands data must contain omega_hz column")
    units = {str(u).upper() for u in df.get("units", []) if isinstance(u, str)}
    if units and units != {"HZ"}:
        raise ValueError(f"bands frequencies must be in Hz; got units={sorted(units)}")
    return df


def _resolve_weights(df: pd.DataFrame, weights: Any) -> np.ndarray:
    if isinstance(weights, str):
        if weights not in df.columns:
            raise KeyError(f"weight column '{weights}' missing in bands DataFrame")
        arr = df[weights].to_numpy(dtype=float)
    elif weights is not None:
        arr = np.asarray(list(weights), dtype=float)
        if arr.shape[0] != len(df):
            raise ValueError("weights iterable must match bands length")
    elif "mode_weight" in df.columns:
        arr = df["mode_weight"].to_numpy(dtype=float)
    else:
        arr = np.ones(len(df), dtype=float)
    return np.clip(arr, 0.0, np.inf)


def _gaussian_broadening(samples_hz: np.ndarray, weights: np.ndarray, grid_hz: np.ndarray, sigma_hz: float) -> np.ndarray:
    if sigma_hz <= 0:
        raise ValueError("sigma_hz must be positive for LDOS broadening")
    diff = grid_hz[:, None] - samples_hz[None, :]
    kernel = np.exp(-0.5 * (diff / sigma_hz) ** 2) / (sigma_hz * math.sqrt(2.0 * math.pi))
    density = kernel @ weights
    return density


def _normalise_ldos(ldos: np.ndarray, grid_hz: np.ndarray, norm: str) -> np.ndarray:
    norm = str(norm or "relative").lower()
    arr = np.asarray(ldos, dtype=float)
    if norm == "relative":
        peak = float(np.max(arr))
        if peak > 0:
            return arr / peak
        return arr
    if norm == "density":
        integral = float(np.trapezoid(arr, grid_hz))
        if integral > 0:
            return arr / integral
        return arr
    return arr


def _ensure_grid(samples_hz: np.ndarray, n: int | None = None) -> np.ndarray:
    lo = float(np.min(samples_hz))
    hi = float(np.max(samples_hz))
    if hi <= lo:
        hi = lo + max(abs(lo) * 1e-3, 1.0)
    points = max(int(n or _DEFAULT_GRID_POINTS), 32)
    return np.linspace(lo, hi, points)


def from_bands(
    omega: np.ndarray | pd.DataFrame | str | Path,
    dos: np.ndarray | None = None,
    r_vec: np.ndarray | None = None,
    proj: Any = None,
    norm: str = "relative",
    *,
    sigma: float | None = None,
    weights: Any = None,
    omega0: float | None = None,
    alpha_cal: float = 1.0,
    ldos_scale: float | None = None,
    grid_points: int | None = None,
) -> LDOSResult:
    """Construct an :class:`LDOSResult` from band samples or LDOS arrays."""

    meta: Dict[str, Any] = {
        "norm": norm,
        "alpha_cal": float(alpha_cal),
        "kappa2_floor_formula": "alpha_cal * Fp(omega_q) * omega_q / (2π)",
    }
    if ldos_scale is not None:
        scale = float(ldos_scale)
        if not np.isfinite(scale):
            raise ValueError("ldos_scale must be finite when provided")
    else:
        scale = 1.0
    meta.update(
        {
            "ldos_scale": float(scale),
            "ldos_scale_source": "explicit" if ldos_scale is not None else "default",
        }
    )
    if isinstance(omega, (str, Path, pd.DataFrame)) and dos is None:
        df = _load_bands(omega)
        samples_hz = df["omega_hz"].to_numpy(dtype=float)
        weights_arr = _resolve_weights(df, weights)
        sigma_hz = float(sigma or (np.std(samples_hz) / 20.0 if len(samples_hz) > 1 else 1.0e6))
        grid_hz = _ensure_grid(samples_hz, grid_points)
        density = _gaussian_broadening(samples_hz, weights_arr, grid_hz, sigma_hz)
        meta.update(
            {
                "sigma_hz": sigma_hz,
                "weights": getattr(weights, "__name__", None) if callable(weights) else weights,
                "synthetic": str(df.get("method", pd.Series(["unknown"]))[0]).lower() in {"synthetic", "analytic"},
                "source": "bands",
            }
        )
        omega_grid = grid_hz * _TWO_PI
        input_units = "per_hz"
    else:
        omega_arr = np.asarray(omega, dtype=float)
        if dos is None:
            raise ValueError("dos array required when omega is numeric")
        density = np.asarray(dos, dtype=float)
        if omega_arr.ndim != 1:
            raise ValueError("omega array must be 1-D")
        if density.shape != omega_arr.shape:
            raise ValueError("dos array must match omega shape")
        grid_hz = omega_arr / _TWO_PI
        omega_grid = omega_arr
        meta["source"] = "array"
        input_units = "per_rad_s"
    ldos_abs = np.asarray(density, dtype=float)
    ldos_physical_input = ldos_abs * scale
    if input_units == "per_hz":
        ldos_physical_purcell = ldos_physical_input / _TWO_PI
    else:
        ldos_physical_purcell = ldos_physical_input
    ldos_rel = _normalise_ldos(ldos_abs, grid_hz, norm)
    purcell_trace = purcell(ldos_physical_purcell, omega_grid, Q_em=1.0, V_eff=1.0)
    center = float(omega0 if omega0 is not None else omega_grid[np.argmin(purcell_trace)])
    depth_db, bw = notch_metrics(purcell_trace, omega_grid, center)
    kappa_floor = kappa2_floor(purcell_trace, omega_grid, center, alpha_cal=alpha_cal)
    peak_abs = float(np.max(ldos_abs)) if ldos_abs.size else float("nan")
    peak_physical_input = float(np.max(ldos_physical_input)) if ldos_abs.size else float("nan")
    peak_physical_rad = float(np.max(ldos_physical_purcell)) if ldos_abs.size else float("nan")
    meta.update(
        {
            "ldos_peak_raw_per_hz": peak_abs if input_units == "per_hz" else float("nan"),
            "ldos_peak_physical_per_hz": peak_physical_input if input_units == "per_hz" else float("nan"),
            "ldos_peak_physical_per_rad": peak_physical_rad,
            "ldos_units_input": input_units,
            "ldos_units_purcell": "per_rad_s",
        }
    )
    result = LDOSResult(
        omega=omega_grid,
        ldos=ldos_rel,
        purcell=purcell_trace,
        notch_depth_db=float(depth_db),
        notch_bw=float(bw),
        center_omega=float(center),
        kappa2_floor_hz=float(kappa_floor),
        meta=meta,
    )
    return result


def forecast_ldos_from_bands(
    bands: str | Path | pd.DataFrame,
    omega_q_hz: float,
    *,
    sigma_hz: float | None = None,
    coupling_hz: float | None = None,
    weight_column: str | None = None,
    alpha_cal: float = 1.0,
    ldos_scale: float | None = None,
    grid_points: int | None = None,
) -> Dict[str, Any]:
    """Generate LDOS forecast summary for downstream hooks."""

    sigma_arg = float(sigma_hz) if sigma_hz is not None else None
    omega0 = float(omega_q_hz) if np.isfinite(omega_q_hz) and omega_q_hz > 0 else None
    result = from_bands(
        bands,
        None,
        sigma=sigma_arg,
        weights=weight_column,
        omega0=omega0 * _TWO_PI if omega0 else None,
        alpha_cal=float(alpha_cal),
        ldos_scale=ldos_scale,
        grid_points=grid_points,
    )

    omega_grid = np.asarray(result.omega, dtype=float)
    if omega_grid.size == 0:
        raise ValueError("LDOS forecast requires non-empty omega grid")
    purcell_trace = np.asarray(result.purcell, dtype=float)
    grid_hz = omega_grid / _TWO_PI
    order = np.argsort(grid_hz)
    grid_sorted = grid_hz[order]
    purcell_sorted = purcell_trace[order]

    if omega0 is not None:
        purcell_at = float(np.interp(omega0, grid_sorted, purcell_sorted))
        target_hz = float(omega0)
    else:
        idx = int(np.argmin(purcell_sorted))
        purcell_at = float(purcell_sorted[idx])
        target_hz = float(grid_sorted[idx])

    omega_rad = float(target_hz * _TWO_PI)
    ldos0 = max(_EPS, omega_rad**2 / (math.pi**2 * C_LIGHT**3))
    rho_hz_inv = float(purcell_at * ldos0 * _TWO_PI)

    if coupling_hz is not None:
        g = float(coupling_hz)
        gamma_p_rel = float(2.0 * g * g * rho_hz_inv)
    else:
        gamma_p_rel = rho_hz_inv

    sigma_used = sigma_arg if sigma_arg is not None else result.meta.get("sigma_hz")
    if sigma_used is not None:
        sigma_used = float(sigma_used)

    forecast = {
        "rho_hz_inv": rho_hz_inv,
        "gamma_p_rel": gamma_p_rel,
        "purcell_ratio": float(purcell_at),
        "sigma_hz": sigma_used,
        "omega_q_hz": float(target_hz),
        "notch_depth_db": float(result.notch_depth_db),
        "notch_bw_hz": float(result.notch_bw / _TWO_PI),
        "center_hz": float(result.center_omega / _TWO_PI),
        "kappa2_floor_hz": float(result.kappa2_floor_hz),
        "alpha_cal": float(result.meta.get("alpha_cal", alpha_cal)),
        "ldos_scale": float(result.meta.get("ldos_scale", 1.0)),
        "ldos_scale_source": result.meta.get("ldos_scale_source"),
        "synthetic": bool(result.meta.get("synthetic", False)),
        "weights": result.meta.get("weights", weight_column),
        "source": result.meta.get("source", "bands"),
    }
    if weight_column is not None:
        forecast.setdefault("weight_column", weight_column)
    if coupling_hz is not None:
        forecast["coupling_g_hz"] = float(coupling_hz)
    return forecast


def from_green(
    G_rr_omega: np.ndarray,
    omega: np.ndarray,
    mu_vec: np.ndarray | None = None,
    norm: str = "relative",
    *,
    alpha_cal: float = 1.0,
    ldos_scale: float | None = None,
) -> LDOSResult:
    omega = np.asarray(omega, dtype=float)
    if omega.shape != G_rr_omega.shape:
        raise ValueError("Green function trace must match omega shape")
    if mu_vec is None:
        ldos_raw = (2.0 * omega / (math.pi * C_LIGHT ** 2)) * np.imag(G_rr_omega)
    else:
        mu = np.asarray(mu_vec, dtype=float)
        ldos_raw = np.maximum(0.0, np.real(mu) ** 2) * np.imag(G_rr_omega)
    ldos_abs = np.asarray(ldos_raw, dtype=float)
    if ldos_scale is not None:
        scale = float(ldos_scale)
        if not np.isfinite(scale):
            raise ValueError("ldos_scale must be finite when provided")
    else:
        scale = 1.0
    ldos_physical = ldos_abs * scale
    ldos_rel = _normalise_ldos(ldos_abs, omega / _TWO_PI, norm)
    purcell_trace = purcell(ldos_physical, omega, Q_em=1.0, V_eff=1.0)
    center = float(omega[np.argmin(purcell_trace)])
    depth_db, bw = notch_metrics(purcell_trace, omega, center)
    kappa_floor = kappa2_floor(purcell_trace, omega, center, alpha_cal=alpha_cal)
    return LDOSResult(
        omega=omega,
        ldos=ldos_rel,
        purcell=purcell_trace,
        notch_depth_db=float(depth_db),
        notch_bw=float(bw),
        center_omega=center,
        kappa2_floor_hz=float(kappa_floor),
        meta={
            "source": "green",
            "norm": norm,
            "alpha_cal": float(alpha_cal),
            "kappa2_floor_formula": "alpha_cal * Fp(omega_q) * omega_q / (2π)",
            "ldos_scale": float(scale),
            "ldos_scale_source": "explicit" if ldos_scale is not None else "default",
            "ldos_peak_raw": float(np.max(ldos_abs)) if ldos_abs.size else float("nan"),
            "ldos_peak_physical": float(np.max(ldos_physical)) if ldos_physical.size else float("nan"),
        },
    )


def purcell(ldos: np.ndarray, omega: np.ndarray, Q_em: float, V_eff: float, *, refractive_index: float = 1.0) -> np.ndarray:
    omega = np.asarray(omega, dtype=float)
    ldos_arr = np.asarray(ldos, dtype=float)
    ldos0 = np.maximum(_EPS, omega**2 / (math.pi**2 * C_LIGHT**3))
    ratio = ldos_arr / ldos0
    if np.all(np.isfinite(ratio)):
        return ratio
    lam = (2.0 * math.pi * C_LIGHT / np.maximum(omega, _EPS)) / refractive_index
    cavity = (3.0 / (4.0 * math.pi**2)) * (lam**3) * (Q_em / max(V_eff, _EPS))
    return np.full_like(ldos_arr, cavity)


def notch_metrics(purcell_trace: np.ndarray, omega: np.ndarray, omega0: float) -> Tuple[float, float]:
    purcell_arr = np.asarray(purcell_trace, dtype=float)
    freq = np.asarray(omega, dtype=float)
    idx = int(np.argmin(np.abs(freq - omega0)))
    fp_min = float(np.maximum(purcell_arr[idx], _EPS))
    fp_max = float(np.max(purcell_arr))
    depth_db = 10.0 * math.log10(fp_max / fp_min) if fp_min > 0 else float("inf")
    threshold = fp_min * (10.0 ** (3.0 / 10.0))
    left = idx
    while left > 0 and purcell_arr[left] <= threshold:
        left -= 1
    right = idx
    while right < len(freq) - 1 and purcell_arr[right] <= threshold:
        right += 1
    bw = float(freq[min(right, len(freq) - 1)] - freq[max(left, 0)])
    return depth_db, bw


def kappa2_floor(purcell_trace: np.ndarray, omega: np.ndarray, omega_q: float, *, alpha_cal: float = 1.0) -> float:
    purcell_arr = np.asarray(purcell_trace, dtype=float)
    freq = np.asarray(omega, dtype=float)
    idx = int(np.argmin(np.abs(freq - omega_q)))
    fp = float(max(purcell_arr[idx], 0.0))
    return float(alpha_cal * fp * max(freq[idx], _EPS) / _TWO_PI)


def green_ii(omega_hz: float, H_eff: Any, i: int) -> complex:
    """Deprecated shim for legacy callers; prefer :func:`from_green` (returns G_ii)."""

    warnings.warn(
        "physics.ldos.green_ii is deprecated; migrate to physics.ldos.from_green",
        DeprecationWarning,
        stacklevel=2,
    )
    Heff = np.array(H_eff, dtype=np.complex128)
    n = Heff.shape[0]
    if i < 0 or i >= n:
        raise IndexError("site index out of range")
    eps = max(1e-9, abs(float(omega_hz)) * 1e-9)
    ident = np.eye(n, dtype=np.complex128)
    A = (float(omega_hz) + 1j * eps) * ident - Heff
    try:
        inv = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        eps *= 10.0
        A = (float(omega_hz) + 1j * eps) * ident - Heff
        inv = np.linalg.inv(A)
    return complex(inv[i, i])


def ldos_at(omega_hz: float, H_eff: Any, i: int) -> float:
    """Deprecated shim mapping to :func:`green_ii` and :func:`kappa2_floor`."""

    warnings.warn(
        "physics.ldos.ldos_at is deprecated; prefer physics.ldos.from_green",
        DeprecationWarning,
        stacklevel=2,
    )
    Gii = green_ii(omega_hz, H_eff, i)
    rho = - (1.0 / math.pi) * float(np.imag(Gii))

    gap_hz: float | None = None
    try:  # local import avoids cycles in physics.*
        from .rings import eigengap_from_H_eff

        gap_val, _ = eigengap_from_H_eff(H_eff)
        gap_hz = float(abs(gap_val))
    except Exception as exc:
        gap_hz = None
        log("ldos_gap_lookup_failed", error=repr(exc))

    tilt_enabled = bool(int(os.environ.get("WG_LDOS_TILT", "0")))
    if gap_hz and gap_hz > 0.0:
        detuning = abs(float(omega_hz)) - gap_hz
        G_gap = green_ii(gap_hz, H_eff, i)
        rho_gap = max(0.0, - (1.0 / math.pi) * float(np.imag(G_gap)))
        if abs(detuning) <= 1e-9:
            rho = rho_gap
        else:
            scale = min(abs(detuning) / max(gap_hz, 1.0), 5.0)
            envelope = 1.0 + 0.05 * scale + 0.05 * scale * scale
            rho = max(rho, rho_gap * envelope)
        if tilt_enabled:
            scale = min(abs(detuning) / max(gap_hz, 1.0), 5.0)
            rho *= 1.0 + 0.05 * scale * scale

    return float(max(0.0, rho))


def purcell_rate(g_hz: float, rho_per_hz: float) -> float:
    """Deprecated shim returning 2 g^2 ρ; prefer using :func:`purcell`."""

    warnings.warn(
        "physics.ldos.purcell_rate is deprecated; use physics.ldos.purcell",
        DeprecationWarning,
        stacklevel=2,
    )
    g = float(g_hz)
    rho = float(rho_per_hz)
    return float(2.0 * g * g * rho)


def added_dephasing_bound(noise_spectrum_at_zero_hz: float, safety_factor: float = 1.0) -> float:
    """Deprecated shim for legacy configs; retained for backwards compatibility."""

    warnings.warn(
        "physics.ldos.added_dephasing_bound is deprecated; consult readout guard",
        DeprecationWarning,
        stacklevel=2,
    )
    s0 = max(0.0, float(noise_spectrum_at_zero_hz))
    sf = max(0.0, float(safety_factor))
    return float(sf * s0)


def export_report(result: LDOSResult, path: str | Path) -> Dict[str, str]:
    base = Path(path)
    base.parent.mkdir(parents=True, exist_ok=True)
    omega_hz = (result.omega / _TWO_PI).tolist()
    payload = {
        "omega_hz": omega_hz,
        "ldos_rel": result.ldos.tolist(),
        "purcell": result.purcell.tolist(),
        "notch_depth_db": float(result.notch_depth_db),
        "notch_bw_hz": float(result.notch_bw / _TWO_PI),
        "center_hz": float(result.center_omega / _TWO_PI),
        "kappa2_floor_hz": float(result.kappa2_floor_hz),
        "synthetic": bool(result.meta.get("synthetic", False)),
        "meta": dict(result.meta),
    }
    json_path = base.with_suffix(".json")
    run_id = str(os.environ.get("WG_RUN_ID", "WG-ldos-export"))
    env_tag = str(os.environ.get("WG_ENV_TAG", "waveguide"))
    bundle = prepare_metadata(
        run_id=run_id,
        code_sha=current_git_sha(),
        env_tag=env_tag,
        units={"frequency": "Hz", "rate": "Hz"},
        producer="physics.ldos.export_report",
    )
    write_json(
        payload,
        str(json_path),
        metadata=bundle.metadata,
        authenticity=bundle.authenticity,
    )
    csv_path = base.with_suffix(".csv")
    import csv

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["omega_hz", "ldos_rel", "purcell"])
        for w, l, p in zip(omega_hz, result.ldos.tolist(), result.purcell.tolist()):
            writer.writerow([w, l, p])
    try:
        import matplotlib.pyplot as plt  # type: ignore

        fig, ax = plt.subplots(figsize=(4.0, 3.0))
        ax.plot(omega_hz, result.ldos, label="LDOS")
        ax.plot(omega_hz, result.purcell, label="Purcell")
        ax.set_xlabel("Frequency (Hz)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(str(base.with_suffix(".png")))
        plt.close(fig)
    except Exception as exc:
        log("ldos_plot_export_failed", path=str(base), error=repr(exc))
    return {"json": str(json_path), "csv": str(csv_path)}


NotchShape = Literal["gaussian", "lorentzian", "box"]


@dataclass(frozen=True)
class NotchConfig:
    """Configuration for a smooth LDOS notch in Hz."""

    center_hz: float
    width_hz: float  # FWHM for gaussian/lorentzian
    depth_db: float  # power dB: 20 dB ⇒ ρ_min = 0.01
    shape: NotchShape = "gaussian"

    def rho_min(self) -> float:
        """Return the minimum LDOS factor implied by the depth."""

        return float(10.0 ** (-float(self.depth_db) / 10.0))


def _sigma_from_fwhm(fwhm_hz: float) -> float:
    """Convert full width at half maximum to σ for a Gaussian."""

    return float(fwhm_hz) / (2.0 * math.sqrt(2.0 * math.log(2.0)))


def rho_from_notch(cfg: NotchConfig) -> Callable[[float], float]:
    """Return ρ(ω_hz) in [ρ_min, 1], smooth around ``cfg.center_hz``."""

    center, width, rho_min = float(cfg.center_hz), float(cfg.width_hz), cfg.rho_min()
    if cfg.shape == "gaussian":
        sigma = _sigma_from_fwhm(width)
        inv2s2 = 1.0 / (2.0 * sigma * sigma) if sigma > 0.0 else np.inf

        def rho_gaussian(omega_hz: float) -> float:
            offset = float(omega_hz) - center
            if np.isinf(inv2s2):
                expo = 0.0
            else:
                expo = math.exp(-offset * offset * inv2s2)
            return float(1.0 - (1.0 - rho_min) * expo)

        return rho_gaussian

    if cfg.shape == "lorentzian":

        def rho_lorentzian(omega_hz: float) -> float:
            delta = 2.0 * (float(omega_hz) - center) / max(width, 1e-30)
            lorentz = 1.0 / (1.0 + delta * delta)
            return float(1.0 - (1.0 - rho_min) * lorentz)

        return rho_lorentzian

    half_width = 0.5 * width

    def rho_box(omega_hz: float) -> float:
        inside = (center - half_width) <= float(omega_hz) <= (center + half_width)
        return float(rho_min if inside else 1.0)

    return rho_box


def shape_collapse_ops_by_ldos(
    L_ops: Iterable[np.ndarray],
    site_freqs_hz: Sequence[float],
    rho: Callable[[float], float],
) -> List[np.ndarray]:
    """Scale each collapse operator by ``sqrt(ρ(ω_i))``.

    Collapse operators are assumed to act on a basis with ``|vac⟩`` at index 0 and
    sites enumerated from 1..N. Only the ``|vac⟩⟨i|`` entries are scaled.
    """

    freqs = [float(freq) for freq in site_freqs_hz]
    shaped_ops: List[np.ndarray] = []
    for op in L_ops:
        shaped = np.array(op, dtype=np.complex128, copy=True)
        nz = np.argwhere(np.abs(shaped) > 0)
        cols = sorted({int(col) for (row, col) in nz if row == 0})
        for col in cols:
            if col < len(freqs):
                factor = math.sqrt(max(0.0, float(rho(freqs[col]))))
                shaped[0, col] *= factor
        shaped_ops.append(shaped)
    return shaped_ops


def estimate_kappa2_floor_hz(
    kappa2_base_hz: float,
    rho: Callable[[float], float],
    at_hz: float,
) -> float:
    """Return ``κ₂' = κ₂ × ρ(at_hz)`` in Hz."""

    kappa2_hz = assert_hz(kappa2_base_hz)
    rho_val = float(rho(float(at_hz)))
    return kappa2_hz * max(0.0, rho_val)


def build_ldos_report(
    *,
    notch: NotchConfig,
    ring_band_hz: float,
    kappa2_base_hz: float | None = None,
    out_path: str | None = None,
    run_id: str = "WG3-unknown",
    code_sha: str = "dev",
    env_tag: str = "waveguide",
    generated_at_utc: str = "",
) -> Dict[str, Any]:
    """Assemble a lightweight LDOS notch report and optionally persist JSON."""

    rho = rho_from_notch(notch)
    rho_center = float(rho(notch.center_hz))
    payload: Dict[str, Any] = {
        "center_hz": float(notch.center_hz),
        "width_hz": float(notch.width_hz),
        "depth_db": float(notch.depth_db),
        "shape": notch.shape,
        "rho_center": rho_center,
        "rho_hz_inv": (1.0 / rho_center) if rho_center > 0.0 else float("inf"),
        "ring_band_hz": float(ring_band_hz),
        "gamma_p_rel": rho_center,
    }
    if kappa2_base_hz is not None:
        payload["kappa2_floor_hz"] = estimate_kappa2_floor_hz(
            kappa2_base_hz,
            rho,
            ring_band_hz,
        )

    if out_path:
        bundle = prepare_metadata(
            run_id=run_id,
            code_sha=code_sha,
            env_tag=env_tag,
            generated_at_utc=generated_at_utc,
            producer="physics.ldos.report",
        )
        write_json(
            payload,
            out_path,
            metadata=bundle.metadata,
            authenticity=bundle.authenticity,
            require_authentic=bundle.authenticity.get("require_authentic", False),
        )  # type: ignore[arg-type]
    return payload


__all__ = [
    # Multi-bath LDOS model (n-2.pdf §1)
    "BathSpectralDensity",
    "OhmicBath",
    "LorentzianBath",
    "SuperOhmicBath",
    "FlatBath",
    "MultiBathConfig",
    # Log-rate MAP inference
    "LogRateParams",
    "SmoothnessConfig",
    "log_rate_map_objective",
    "log_rate_map_gradient",
    "solve_log_rate_map",
    "decompose_ldos_multi_bath",
    # Core LDOS functions
    "ldos_ring",
    "relaxation_rate",
    "relaxation_rate_symmetric_vs_chiral",
    "LDOSResult",
    "from_bands",
    "forecast_ldos_from_bands",
    "from_green",
    "purcell",
    "notch_metrics",
    "kappa2_floor",
    "export_report",
    "green_ii",
    "ldos_at",
    "purcell_rate",
    "added_dephasing_bound",
    "NotchConfig",
    "NotchShape",
    "rho_from_notch",
    "shape_collapse_ops_by_ldos",
    "estimate_kappa2_floor_hz",
    "build_ldos_report",
]
