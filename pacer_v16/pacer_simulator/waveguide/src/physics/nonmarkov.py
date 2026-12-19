"""Non-Markovian spectral density helpers and kernels."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, Literal, MutableMapping, Sequence, Tuple, Mapping
import math

import numpy as np
import warnings

# Compatibility shim: prefer numpy.trapezoid when available.  Do not pass
# ``np.trapz`` as getattr's default because evaluating that default fails on
# NumPy 2.0+ where the alias was removed.
try:
    _TRAPZ = np.trapezoid
except AttributeError:  # pragma: no cover - legacy NumPy
    _TRAPZ = np.trapz

Spectral = Callable[[np.ndarray], np.ndarray]
HBAR = 1.054_571_817e-34  # J·s
KB = 1.380_649e-23        # J/K
_TWO_PI = 2.0 * math.pi


@dataclass
class KernelResult:
    t: np.ndarray
    C: np.ndarray
    K: np.ndarray
    tau_c: float
    gamma_rad_s: float
    lambda_shift_rad_s: float
    rates_hz: Dict[str, float]
    meta: Dict[str, float | int | str | bool]


def ohmic(eta: float, wc: float, s: float = 1.0) -> Spectral:
    eta = float(eta)
    wc = max(float(wc), 1e-30)
    s = float(s)

    def _J(omega: np.ndarray) -> np.ndarray:
        om = np.asarray(omega, dtype=float)
        return eta * (om ** s) * np.exp(-om / wc)

    setattr(_J, "cutoff", wc * 10.0)
    return _J


def lorentz(eta: float, wc: float) -> Spectral:
    eta = float(eta)
    wc = max(float(wc), 1e-30)

    def _J(omega: np.ndarray) -> np.ndarray:
        om = np.asarray(omega, dtype=float)
        return eta * (wc ** 2) / ((om - wc) ** 2 + wc ** 2)

    setattr(_J, "cutoff", wc * 10.0)
    return _J


def drude_lorentz(eta: float, wc: float) -> Spectral:
    eta = float(eta)
    wc = max(float(wc), 1e-30)

    def _J(omega: np.ndarray) -> np.ndarray:
        om = np.asarray(omega, dtype=float)
        return 2.0 * eta * wc * om / (om ** 2 + wc ** 2)

    setattr(_J, "cutoff", wc * 10.0)
    return _J


def from_ldos(ldos_omega: np.ndarray, omega: np.ndarray, coupling: float) -> Spectral:
    omega = np.asarray(omega, dtype=float)
    ldos = np.asarray(ldos_omega, dtype=float)
    coupling = float(coupling)
    if omega.shape != ldos.shape:
        raise ValueError("omega and ldos arrays must match")
    sort_idx = np.argsort(omega)
    omega_sorted = omega[sort_idx]
    ldos_sorted = ldos[sort_idx]

    def _J(om: np.ndarray) -> np.ndarray:
        vals = np.interp(np.asarray(om, dtype=float), omega_sorted, ldos_sorted, left=0.0, right=0.0)
        return coupling * vals

    setattr(_J, "cutoff", float(np.max(omega_sorted)))
    return _J


def _coth(x: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        y = 1.0 / np.tanh(x)
    # When x -> 0 numerical cancellation drives coth(x) -> inf. We clamp those
    # events to 1.0 which matches the separate high-temperature branch above and
    # avoids spurious NaNs when the ratio gate estimates correlation times.
    y = np.where(np.isfinite(y), y, 1.0)
    return y


def _resolve_quadrature_params(J: Spectral) -> tuple[int, float, int, str]:
    requested_points = getattr(J, "quadrature_points", None)
    if requested_points is None:
        points = 4000
        source = "default"
    else:
        points = max(int(requested_points), 64)
        source = "spectral_attr"
    tol_attr = getattr(J, "quadrature_tol", None)
    tol = max(float(tol_attr), 0.0) if tol_attr is not None else 5e-4
    max_iter_attr = getattr(J, "quadrature_max_iter", None)
    max_iter = max(int(max_iter_attr), 0) if max_iter_attr is not None else 5
    return points, tol, max_iter, source


def _relative_max_norm(new: np.ndarray, old: np.ndarray) -> float:
    diff = float(np.max(np.abs(new - old)))
    scale = float(np.max(np.abs(new)))
    if not np.isfinite(diff):
        return math.inf
    if scale <= 0.0 or not np.isfinite(scale):
        scale = 1.0
    return diff / scale


def correlation(
    J: Spectral,
    T: float,
    t: np.ndarray,
    *,
    metadata: MutableMapping[str, float | int | str | bool] | None = None,
) -> np.ndarray:
    t = np.asarray(t, dtype=float)
    if t.ndim != 1:
        raise ValueError("time grid must be 1-D")
    omega_max = getattr(J, "cutoff", None)
    if omega_max is None or not np.isfinite(omega_max):
        t_span = float(np.max(t)) if t.size else 0.0
        omega_max = max(10.0 / max(t_span, 1.0e-9), 1.0e3)
    omega_attr = getattr(J, "quadrature_max_omega", None)
    if omega_attr is not None:
        omega_max = max(float(omega_attr), float(omega_max))
    omega_max = float(omega_max)
    points, tol, max_iter, source = _resolve_quadrature_params(J)
    beta = math.inf if T <= 0 else 1.0 / (KB * T)

    def _eval(grid: np.ndarray) -> np.ndarray:
        grid = np.asarray(grid, dtype=float)
        J_vals = J(grid)
        x = 0.5 * HBAR * grid * (beta if not math.isinf(beta) else 0.0)
        coth = _coth(x) if not math.isinf(beta) else np.ones_like(grid)
        cos_term = np.cos(np.outer(grid, t))
        sin_term = np.sin(np.outer(grid, t))
        integrand = (J_vals[:, None] * coth[:, None]) * cos_term - 1j * (
            J_vals[:, None] * sin_term
        )
        return _TRAPZ(integrand, grid, axis=0)

    grid = np.linspace(0.0, omega_max, points)
    C = _eval(grid)
    refinements = 0
    relative_error = 0.0
    converged = True

    if tol > 0.0 and max_iter > 0:
        converged = False
        for _ in range(max_iter):
            new_points = grid.size * 2
            new_grid = np.linspace(0.0, omega_max, new_points)
            new_C = _eval(new_grid)
            relative_error = _relative_max_norm(new_C, C)
            refinements += 1
            grid = new_grid
            C = new_C
            if relative_error <= tol:
                converged = True
                break
        else:
            converged = relative_error <= tol

    spacing = omega_max / max(grid.size - 1, 1)
    if metadata is not None:
        metadata.update(
            {
                "quadrature_rule": "uniform_trapz",
                "quadrature_initial_points": points,
                "quadrature_points": int(grid.size),
                "quadrature_spacing_rad_s": float(spacing),
                "quadrature_max_omega_rad_s": float(omega_max),
                "quadrature_tol": float(tol),
                "quadrature_relative_error": float(relative_error),
                "quadrature_refinements": int(refinements),
                "quadrature_converged": bool(converged),
                "quadrature_source": source,
                "quadrature_convergence_criterion": "max |ΔC|/|C| <= tol",
            }
        )
    return C


def tcl2_kernel(J: Spectral, Delta: float, T: float, t: np.ndarray) -> KernelResult:
    t = np.asarray(t, dtype=float)
    corr_meta: Dict[str, float | int | str | bool] = {}
    C = correlation(J, T, t, metadata=corr_meta)
    phase = np.exp(1j * float(Delta) * t)
    kernel = C * phase
    kernel_real = np.real(kernel)
    kernel_imag = np.imag(kernel)
    gamma_rad = float(_TRAPZ(kernel_real, t))
    lambda_rad = float(_TRAPZ(kernel_imag, t))
    if gamma_rad < 0.0:
        warnings.warn(
            (
                "TCL-2 dissipative rate became negative (gamma_rad_s="
                f"{gamma_rad:.3e}). Consider refining the quadrature grid or "
                "checking the spectral density."
            ),
            RuntimeWarning,
            stacklevel=2,
        )
    tau_c = estimate_tau_c(C, t)
    gamma_hz = gamma_rad / _TWO_PI
    rates = {
        "gamma_hz": gamma_hz,
        "lambda_shift_rad_s": lambda_rad,
        "tcl2": gamma_hz,
    }
    meta: Dict[str, float | int | str | bool] = {
        "Delta_rad_s": float(Delta),
        "temperature_K": float(T),
        "gamma_rad_s": gamma_rad,
        "lambda_shift_rad_s": lambda_rad,
        "kernel_phase_reference": "exp(i Δ t)",
    }
    meta.update(corr_meta)
    return KernelResult(
        t=t,
        C=C,
        K=kernel,
        tau_c=float(tau_c),
        gamma_rad_s=gamma_rad,
        lambda_shift_rad_s=lambda_rad,
        rates_hz=rates,
        meta=meta,
    )


def estimate_tau_c(C: np.ndarray, t: np.ndarray, frac: float = 1.0 / math.e) -> float:
    C = np.asarray(C)
    t = np.asarray(t, dtype=float)
    if t.ndim != 1:
        raise ValueError("time grid must be 1-D")
    if C.shape != t.shape:
        raise ValueError("correlation array must match time grid")
    mag0 = float(np.abs(C[0]))
    if mag0 <= 0:
        return 0.0
    threshold = mag0 * float(frac)
    mask = np.where(np.abs(C) <= threshold)[0]
    if mask.size == 0:
        return float(t[-1])
    idx = int(mask[0])
    return float(t[idx])


def tcl2_dressing_factor(
    S: Callable[[float], float],
    omega_hz: float,
    t_window_s: float,
    *,
    kind: Literal["flat", "linear"] = "flat",
    alpha: float = 0.2,
) -> float:
    """Return a conservative TCL-2 dressing multiplier for rate-like quantities."""

    spectral_val = max(0.0, float(S(float(omega_hz))))
    if kind == "flat":
        return 1.0
    return max(0.0, 1.0 + alpha * (spectral_val - 1.0))


# ============================
# Correlated burst processes
# ============================


_DEFAULT_SEVERITY_BINS = (0.25, 1.0, 3.0, 10.0)


@dataclass(frozen=True)
class BurstRealization:
    """One burst draw emitted by :class:`BurstProcess`."""

    burst_id: int
    magnitude: float
    affected: Tuple[int, ...]
    patch_loaded: bool
    severity_bin: str


@dataclass
class BurstState:
    """Mutable state tracked by the compound-Poisson burst process."""

    active: bool = False
    burst_id: int = 0
    magnitude: float = 0.0
    severity_bin: str = "none"
    affected: Tuple[int, ...] = field(default_factory=tuple)
    patch_loaded: bool = False
    age_s: float = 0.0
    recovery_tau_s: float = 1e-3

    def reset(self) -> None:
        self.active = False
        self.magnitude = 0.0
        self.severity_bin = "none"
        self.affected = ()
        self.patch_loaded = False
        self.age_s = 0.0


def _nb_overdispersed_count(mean: float, zeta: float, rng: np.random.Generator) -> int:
    """Negative-binomial count with mean ``mean`` and overdispersion ``zeta``."""
    if mean <= 0.0:
        return 0
    if zeta <= 1.0 + 1e-9:
        return int(rng.poisson(mean))
    shape = 1.0 / max(zeta - 1.0, 1e-9)
    scale = max(mean * (zeta - 1.0), 1e-18)
    lam = rng.gamma(shape, scale)
    return int(rng.poisson(lam))


def _sample_magnitude(dist: Mapping[str, float], rng: np.random.Generator) -> float:
    kind = str(dist.get("type", "lognormal")).lower()
    if kind == "pareto":
        alpha = float(dist.get("alpha", 1.5))
        xm = max(float(dist.get("xm", 1.0)), 1e-9)
        return float(rng.pareto(alpha) * xm)
    if kind == "gamma":
        shape = max(float(dist.get("k", dist.get("shape", 1.0))), 1e-9)
        scale = max(float(dist.get("theta", dist.get("scale", 1.0))), 1e-9)
        return float(rng.gamma(shape, scale))
    if kind == "fixed":
        return float(dist.get("value", 1.0))
    mu = float(dist.get("mu", 0.0))
    sigma = max(float(dist.get("sigma", dist.get("sigma_ln", 1.0))), 1e-9)
    return float(np.exp(rng.normal(mu, sigma)))


def _sample_targets(
    n_qubits: int,
    size_distribution: Mapping[str, float],
    rng: np.random.Generator,
) -> Tuple[int, ...]:
    size_kind = str(size_distribution.get("type", "lognormal")).lower()
    if size_kind == "fixed":
        size = int(max(1, round(size_distribution.get("value", 1))))
    elif size_kind == "pareto":
        alpha = max(float(size_distribution.get("alpha", 1.5)), 1e-9)
        xm = max(float(size_distribution.get("xm", 1.0)), 1.0)
        size = int(max(1, round(rng.pareto(alpha) * xm)))
    else:
        mu = float(size_distribution.get("mu", 0.0))
        sigma = max(float(size_distribution.get("sigma", 0.6)), 1e-9)
        draw = float(np.exp(rng.normal(mu, sigma)))
        size = int(max(1, round(draw)))

    if n_qubits <= 0:
        return ()
    size = int(min(size, n_qubits))
    chosen = rng.choice(np.arange(n_qubits), size=size, replace=False)
    return tuple(int(x) for x in np.sort(chosen))


@dataclass(slots=True)
class BurstProcess:
    """Compound-Poisson burst generator with recovery dynamics."""

    lambda_b_hz: float
    overdispersion_zeta: float
    size_distribution: Mapping[str, float]
    recovery_tau_s: float
    epsilon_patch: float = 0.0
    severity_bins: Sequence[float] = field(default_factory=lambda: _DEFAULT_SEVERITY_BINS)
    magnitude_distribution: Mapping[str, float] = field(default_factory=dict)
    t1_halving_window_s: float = 1e-3
    burst_counter: int = 0

    def __post_init__(self) -> None:
        if self.lambda_b_hz < 0.0:
            raise ValueError("lambda_b_hz must be non-negative")
        if self.recovery_tau_s <= 0.0:
            raise ValueError("recovery_tau_s must be positive")
        if self.t1_halving_window_s <= 0.0:
            raise ValueError("t1_halving_window_s must be positive")
        self.epsilon_patch = float(np.clip(self.epsilon_patch, 0.0, 1.0))

    def update_burst_state(
        self,
        state: BurstState,
        dt: float,
        *,
        n_qubits: int,
        rng: np.random.Generator,
    ) -> tuple[BurstState, BurstRealization | None]:
        """Evolve burst state forward by ``dt`` seconds."""

        dt = float(dt)
        if dt <= 0.0:
            return state, None

        # Age existing burst
        realization: BurstRealization | None = None
        if state.active:
            state.age_s += dt
            decay = math.exp(-state.age_s / max(self.recovery_tau_s, 1e-12))
            if decay < 1e-3:
                state.reset()
            else:
                state.magnitude *= decay

        # Sample new burst
        mean = self.lambda_b_hz * dt
        count = _nb_overdispersed_count(mean, self.overdispersion_zeta, rng)
        if count > 0:
            mag = _sample_magnitude(self.magnitude_distribution, rng)
            affected = _sample_targets(n_qubits, self.size_distribution, rng)
            patch = bool(rng.random() < self.epsilon_patch)
            self.burst_counter += 1
            severity_bin = self._severity_bin(mag)
            state.active = True
            state.burst_id = self.burst_counter
            state.magnitude = mag
            state.affected = affected
            state.patch_loaded = patch
            state.age_s = 0.0
            state.recovery_tau_s = self.recovery_tau_s
            state.severity_bin = severity_bin
            realization = BurstRealization(
                burst_id=self.burst_counter,
                magnitude=mag,
                affected=affected,
                patch_loaded=patch,
                severity_bin=severity_bin,
            )

        return state, realization

    def _severity_bin(self, magnitude: float) -> str:
        edges = tuple(float(b) for b in self.severity_bins)
        for idx, edge in enumerate(edges):
            if magnitude <= edge:
                return f"bin{idx}"
        return f"bin{len(edges)}"

    def burst_to_rates(
        self,
        state: BurstState,
        *,
        base_gamma1_hz: Iterable[float] | float,
        base_gamma_phi_hz: Iterable[float] | float,
    ) -> Dict[str, np.ndarray]:
        """Map burst state to per-qubit rates (Γ1, Γphi) with recovery dynamics."""

        g1_base = np.atleast_1d(np.asarray(base_gamma1_hz, dtype=float))
        gphi_base = np.atleast_1d(np.asarray(base_gamma_phi_hz, dtype=float))
        if g1_base.shape != gphi_base.shape:
            raise ValueError("base_gamma1_hz and base_gamma_phi_hz must have the same shape")

        g1 = g1_base.copy()
        gphi = gphi_base.copy()
        if state.active:
            decay = math.exp(-state.age_s / max(self.recovery_tau_s, 1e-12))
            boost = 1.0 + state.magnitude * decay
            # T1 cut in half immediately after burst with its own window; recover exponentially.
            fast_halving = math.exp(-state.age_s / max(self.t1_halving_window_s, 1e-12))
            hazard_scale = 1.0 + fast_halving
            g1_scale = hazard_scale * boost
            gphi_scale = 1.0 + 0.5 * state.magnitude * decay
            g1 *= g1_scale
            gphi *= gphi_scale
            if state.affected:
                mask = np.zeros_like(g1, dtype=bool)
                for idx in state.affected:
                    if 0 <= idx < mask.size:
                        mask[idx] = True
                g1[mask] = g1_base[mask] * g1_scale
                gphi[mask] = gphi_base[mask] * gphi_scale

        return {
            "Gamma_1_hz": g1,
            "Gamma_phi_hz": gphi,
            "burst_active": bool(state.active),
            "burst_id": int(state.burst_id) if state.active else -1,
            "burst_severity_bin": state.severity_bin,
        }


__all__ = [
    "KernelResult",
    "Spectral",
    "ohmic",
    "lorentz",
    "drude_lorentz",
    "from_ldos",
    "correlation",
    "tcl2_kernel",
    "estimate_tau_c",
    "tcl2_dressing_factor",
    "HBAR",
    "KB",
    "BurstProcess",
    "BurstState",
    "BurstRealization",
]
