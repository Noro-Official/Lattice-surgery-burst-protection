"""Cat Liouvillian builder and bias diagnostics for stabilized cat qubits.

Extended with multi-mode calibration and biased Pauli channel exports
following n-2.pdf §4 (Kerr-cat drain model):

- Cat escape rate: Γ_escape = κ₁ exp(-2n̄) where n̄ = |α|²
- Phase-flip rate: Γ_Z = (κ₁/2) × 2n̄ = κ₁ × |α|²
- Bit-flip rate: Γ_X ∝ κ₁ exp(-2n̄) (exponentially suppressed)
- Bias ratio: η = Γ_Z/Γ_X ∝ n̄ × exp(2n̄)

Multi-mode calibration handles:
- Mode frequency calibration from measured spectra
- Cross-Kerr coupling corrections
- Thermal population effects
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import scipy.sparse as sp

from .liouvillian import liouvillian_ops, spectral_gap
from ..utils.units import assert_hz


@dataclass(frozen=True)
class CatParams:
    """Parameters for a single-mode stabilized cat (Hz discipline)."""

    kappa1_hz: float
    kappa2_hz: float
    epsilon2_hz: float
    K_hz: float
    delta_hz: float = 0.0
    k3_hz: float = 0.0
    n_levels: int = 18
    alpha_override: float | complex | None = None

    @classmethod
    def from_mapping(cls, payload: Mapping[str, object]) -> "CatParams":
        data = dict(payload)
        return cls(
            kappa1_hz=float(data.get("kappa1_hz", data.get("kappa1", 0.0) or 0.0)),
            kappa2_hz=float(data.get("kappa2_hz", data.get("kappa2", 0.0) or 0.0)),
            epsilon2_hz=float(data.get("epsilon2_hz", data.get("epsilon2", 0.0) or 0.0)),
            K_hz=float(data.get("K_hz", data.get("K", 0.0) or 0.0)),
            delta_hz=float(data.get("delta_hz", data.get("delta", 0.0) or 0.0)),
            k3_hz=float(data.get("k3_hz", data.get("K3_hz", data.get("kerr3_hz", 0.0)) or 0.0)),
            n_levels=int(data.get("n_levels", data.get("dim", 18) or 18)),
            alpha_override=data.get("alpha_override", data.get("alpha")),
        )

    def validate(self) -> None:
        if self.n_levels < 4:
            raise ValueError("n_levels must be >= 4 for a meaningful cat subspace")
        if self.kappa1_hz < 0.0 or self.kappa2_hz < 0.0:
            raise ValueError("kappa1_hz and kappa2_hz must be non-negative")
        if self.kappa1_hz == 0.0 and self.kappa2_hz == 0.0:
            raise ValueError("at least one dissipator (kappa1_hz or kappa2_hz) must be positive")

    def steady_alpha(self) -> complex:
        """Return stabilized amplitude from two-photon balance or override."""

        if self.alpha_override is not None:
            return complex(self.alpha_override)
        eps = max(self.epsilon2_hz, 0.0)
        k2 = max(self.kappa2_hz, 1e-12)
        magnitude = np.sqrt(eps / k2)
        phase = 0.0 if self.epsilon2_hz >= 0 else np.pi / 2.0
        return magnitude * np.exp(1j * phase)


@dataclass(frozen=True)
class CatBiasRates:
    gamma_x_hz: float
    gamma_z_hz: float
    gamma_y_hz: float
    bias: float
    alpha: complex
    n_photons: float
    gap_hz: float
    n_levels: int

    def as_dict(self) -> dict[str, float | int | complex]:
        return {
            "Gamma_X_hz": self.gamma_x_hz,
            "Gamma_Z_hz": self.gamma_z_hz,
            "Gamma_Y_hz": self.gamma_y_hz,
            "bias": self.bias,
            "alpha_real": float(np.real(self.alpha)),
            "alpha_imag": float(np.imag(self.alpha)),
            "alpha_abs": float(abs(self.alpha)),
            "n_photons": self.n_photons,
            "gap_hz": self.gap_hz,
            "n_levels": self.n_levels,
        }


def _ladder_ops(dim: int) -> tuple[np.ndarray, np.ndarray]:
    a = np.zeros((dim, dim), dtype=np.complex128)
    for n in range(1, dim):
        a[n - 1, n] = np.sqrt(n)
    adag = a.conjugate().T
    return a, adag


def _cat_hamiltonian(params: CatParams) -> np.ndarray:
    params.validate()
    dim = int(params.n_levels)
    a, adag = _ladder_ops(dim)
    n_op = adag @ a
    Kerr = 0.5 * float(params.K_hz) * (adag @ adag @ a @ a)
    two_photon_drive = 0.5 * float(params.epsilon2_hz) * (a @ a + adag @ adag)
    detune = float(params.delta_hz) * n_op
    H = Kerr + two_photon_drive + detune
    if params.k3_hz != 0.0:
        # Weak chiral term: cubic Kerr-like nonlinearity to bias cat lobes
        n3 = n_op @ n_op @ n_op
        H = H + (float(params.k3_hz) / 6.0) * n3
    return H


def _cat_collapse_ops(params: CatParams) -> list[np.ndarray]:
    dim = int(params.n_levels)
    a, _ = _ladder_ops(dim)
    ops: list[np.ndarray] = []
    if params.kappa1_hz > 0.0:
        ops.append(np.sqrt(assert_hz(params.kappa1_hz)) * a)
    if params.kappa2_hz > 0.0:
        ops.append(np.sqrt(assert_hz(params.kappa2_hz)) * (a @ a))
    return ops


def build_cat_liouvillian(params: CatParams) -> sp.csr_matrix:
    """Return sparse Liouvillian ℒ_cat (Hz) for the stabilized cat."""

    H = _cat_hamiltonian(params)
    L_ops = _cat_collapse_ops(params)
    return liouvillian_ops(H, L_ops)


def _coherent_state(alpha: complex, n_levels: int) -> np.ndarray:
    alpha = complex(alpha)
    vec = np.zeros(n_levels, dtype=np.complex128)
    norm = np.exp(-0.5 * (abs(alpha) ** 2))
    for n in range(n_levels):
        vec[n] = norm * (alpha ** n) / np.sqrt(np.math.factorial(n))
    return vec


def _logical_cat_states(alpha: complex, n_levels: int) -> tuple[np.ndarray, np.ndarray]:
    ket_p = _coherent_state(alpha, n_levels)
    ket_m = _coherent_state(-alpha, n_levels)
    even = ket_p + ket_m
    odd = ket_p - ket_m
    even = even / np.linalg.norm(even)
    odd = odd / np.linalg.norm(odd)
    return even, odd


def _pauli_ops(cat_even: np.ndarray, cat_odd: np.ndarray) -> dict[str, np.ndarray]:
    rho0 = np.outer(cat_even, cat_even.conjugate())
    rho1 = np.outer(cat_odd, cat_odd.conjugate())
    coh01 = np.outer(cat_even, cat_odd.conjugate())
    coh10 = np.outer(cat_odd, cat_even.conjugate())
    I = rho0 + rho1
    X = coh01 + coh10
    Y = -1j * coh01 + 1j * coh10
    Z = rho0 - rho1
    return {"I": I, "X": X, "Y": Y, "Z": Z}


def _hs_decay_rate(liouvillian: np.ndarray, op: np.ndarray) -> float:
    """Hilbert–Schmidt decay rate: -Re(<O, ℒ(O)> / <O, O>)."""

    vec = np.asarray(op, dtype=np.complex128).reshape(op.size, order="F")
    Lop = liouvillian @ vec
    numer = np.vdot(vec, Lop)
    denom = np.vdot(vec, vec)
    if denom == 0:
        return 0.0
    rate = -np.real(numer / denom)
    return float(max(rate, 0.0))


def estimate_cat_bias(params: CatParams) -> CatBiasRates:
    """Estimate Pauli rates (Γ_X, Γ_Z, Γ_Y) from the cat Liouvillian."""

    alpha = params.steady_alpha()
    even, odd = _logical_cat_states(alpha, params.n_levels)
    paulis = _pauli_ops(even, odd)
    L = build_cat_liouvillian(params).toarray()
    gamma_x = _hs_decay_rate(L, paulis["X"])
    gamma_z = _hs_decay_rate(L, paulis["Z"])
    gamma_y = _hs_decay_rate(L, paulis["Y"])
    bias = gamma_z / max(gamma_x, 1e-12)
    gap = spectral_gap(L)
    return CatBiasRates(
        gamma_x_hz=gamma_x,
        gamma_z_hz=gamma_z,
        gamma_y_hz=gamma_y,
        bias=bias,
        alpha=alpha,
        n_photons=float(abs(alpha) ** 2),
        gap_hz=gap,
        n_levels=int(params.n_levels),
    )


_BIAS_PRESERVING = {"CZ", "CPHASE", "ZZ", "ECR_ZZ", "RZZ", "CZ90"}
_NON_PRESERVING = {"CNOT", "CX", "CY", "ISWAP", "SQISWAP", "XX", "YY", "XY", "RXX", "RYY"}


def is_bias_preserving_gate(label: str, *, bias_axis: str = "Z") -> bool:
    """Return True when the gate preserves Z-bias (heuristic catalogue)."""

    gate = str(label or "").strip().upper()
    if not gate:
        return False
    if gate in _BIAS_PRESERVING:
        return True
    if gate in _NON_PRESERVING:
        return False
    if bias_axis.upper() != "Z":
        return False
    if gate.startswith("CZ") or gate.endswith("ZZ"):
        return True
    return False


# ==============================================================================
# Cat Escape and Phase-Flip Rates (n-2.pdf §4.1)
# ==============================================================================
# For a stabilized cat qubit with n̄ = |α|² photons:
#
# Bit-flip (escape) rate: Γ_X = κ₁ exp(-2n̄)
# Phase-flip rate: Γ_Z = κ₁ n̄
#
# The exponential suppression of bit-flips creates the noise bias:
#   η = Γ_Z / Γ_X = n̄ exp(2n̄)
#
# For n̄ = 4: η ≈ 1200, for n̄ = 8: η ≈ 7×10⁶
# ==============================================================================


def cat_escape_rate(kappa1_hz: float, n_bar: float) -> float:
    """Compute bit-flip (escape) rate Γ_X = κ₁ exp(-2n̄) in Hz.

    Parameters
    ----------
    kappa1_hz : float
        Single-photon loss rate (Hz).
    n_bar : float
        Mean photon number |α|².

    Returns
    -------
    gamma_x_hz : float
        Bit-flip rate (Hz).
    """
    kappa1 = max(0.0, float(kappa1_hz))
    nbar = max(0.0, float(n_bar))
    return kappa1 * np.exp(-2.0 * nbar)


def cat_phase_flip_rate(kappa1_hz: float, n_bar: float) -> float:
    """Compute phase-flip rate Γ_Z = κ₁ n̄ in Hz.

    Parameters
    ----------
    kappa1_hz : float
        Single-photon loss rate (Hz).
    n_bar : float
        Mean photon number |α|².

    Returns
    -------
    gamma_z_hz : float
        Phase-flip rate (Hz).
    """
    kappa1 = max(0.0, float(kappa1_hz))
    nbar = max(0.0, float(n_bar))
    return kappa1 * nbar


def cat_bias_ratio(n_bar: float) -> float:
    """Compute bias ratio η = Γ_Z/Γ_X = n̄ exp(2n̄).

    Parameters
    ----------
    n_bar : float
        Mean photon number |α|².

    Returns
    -------
    eta : float
        Bias ratio (dimensionless).
    """
    nbar = max(0.0, float(n_bar))
    if nbar <= 0:
        return 1.0
    return nbar * np.exp(2.0 * nbar)


def optimal_n_bar_for_bias(target_bias: float) -> float:
    """Find n̄ that achieves target bias ratio.

    Solves η = n̄ exp(2n̄) = target for n̄ using Newton's method.

    Parameters
    ----------
    target_bias : float
        Desired bias ratio.

    Returns
    -------
    n_bar : float
        Required mean photon number.
    """
    eta = max(1.0, float(target_bias))

    # Initial guess using Lambert W approximation
    # n̄ exp(2n̄) = η => 2n̄ exp(2n̄) = 2η => 2n̄ = W(2η)
    # Approximation: W(x) ≈ ln(x) - ln(ln(x)) for large x
    ln_eta = np.log(eta)
    nbar = 0.5 * ln_eta  # starting point

    # Newton's method: f(n) = n exp(2n) - η, f'(n) = (1 + 2n) exp(2n)
    for _ in range(20):
        exp_2n = np.exp(2.0 * nbar)
        f = nbar * exp_2n - eta
        fp = (1.0 + 2.0 * nbar) * exp_2n
        if abs(fp) < 1e-30:
            break
        delta = f / fp
        nbar = nbar - delta
        if abs(delta) < 1e-12:
            break

    return max(0.0, float(nbar))


# ==============================================================================
# Multi-Mode Cat Calibration (n-2.pdf §4.2)
# ==============================================================================
# Real cat qubits have multiple modes that must be calibrated:
# - Storage mode (cat qubit)
# - Readout mode (dispersively coupled)
# - Buffer mode (for gates)
#
# Cross-Kerr couplings χ_ij cause frequency shifts and dephasing.
# Thermal population n_th adds heating and reduces bias.
# ==============================================================================


@dataclass
class MultiModeCatConfig:
    """Configuration for multi-mode cat calibration.

    Attributes
    ----------
    n_modes : int
        Number of modes in the system.
    mode_freqs_hz : Sequence[float]
        Mode frequencies ω_j (Hz).
    self_kerrs_hz : Sequence[float]
        Self-Kerr coefficients K_j (Hz).
    cross_kerrs_hz : np.ndarray
        Cross-Kerr matrix χ_ij (Hz), shape (n_modes, n_modes).
    kappa1_hz : Sequence[float]
        Single-photon loss rates κ₁ for each mode (Hz).
    kappa2_hz : Sequence[float]
        Two-photon loss rates κ₂ for each mode (Hz).
    n_thermal : Sequence[float]
        Thermal populations for each mode.
    cat_mode_idx : int
        Index of the cat (storage) mode.
    """

    n_modes: int
    mode_freqs_hz: Sequence[float]
    self_kerrs_hz: Sequence[float]
    cross_kerrs_hz: np.ndarray
    kappa1_hz: Sequence[float]
    kappa2_hz: Sequence[float]
    n_thermal: Sequence[float]
    cat_mode_idx: int = 0

    def __post_init__(self) -> None:
        n = int(self.n_modes)
        if len(self.mode_freqs_hz) != n:
            raise ValueError("mode_freqs_hz must have length n_modes")
        if len(self.self_kerrs_hz) != n:
            raise ValueError("self_kerrs_hz must have length n_modes")
        if len(self.kappa1_hz) != n:
            raise ValueError("kappa1_hz must have length n_modes")
        if len(self.kappa2_hz) != n:
            raise ValueError("kappa2_hz must have length n_modes")
        if len(self.n_thermal) != n:
            raise ValueError("n_thermal must have length n_modes")
        chi = np.asarray(self.cross_kerrs_hz)
        if chi.shape != (n, n):
            raise ValueError(f"cross_kerrs_hz must have shape ({n}, {n})")

    def effective_freq_shift(self, mode_idx: int, populations: Sequence[float]) -> float:
        """Compute frequency shift on mode_idx from cross-Kerr with other modes.

        δω_j = Σ_{k≠j} χ_jk n_k

        Parameters
        ----------
        mode_idx : int
            Mode whose frequency shift to compute.
        populations : Sequence[float]
            Mean photon numbers in each mode.

        Returns
        -------
        delta_omega_hz : float
            Frequency shift (Hz).
        """
        chi = np.asarray(self.cross_kerrs_hz)
        n = np.asarray(populations, dtype=float)
        shift = 0.0
        for k in range(self.n_modes):
            if k != mode_idx:
                shift += chi[mode_idx, k] * n[k]
        return float(shift)

    def cross_kerr_dephasing(self, mode_idx: int, other_idx: int) -> float:
        """Compute dephasing rate from cross-Kerr with mode other_idx.

        Γ_φ = χ_jk² n_k / κ_k (dispersive dephasing)

        Parameters
        ----------
        mode_idx : int
            Mode experiencing dephasing.
        other_idx : int
            Mode causing dephasing via cross-Kerr.

        Returns
        -------
        gamma_phi_hz : float
            Dephasing rate (Hz).
        """
        chi = np.asarray(self.cross_kerrs_hz)
        chi_jk = float(chi[mode_idx, other_idx])
        n_k = float(self.n_thermal[other_idx])
        kappa_k = max(float(self.kappa1_hz[other_idx]), 1e-12)
        return (chi_jk ** 2) * n_k / kappa_k


@dataclass
class MultiModeCalibrationResult:
    """Result of multi-mode cat calibration.

    Attributes
    ----------
    effective_freqs_hz : np.ndarray
        Calibrated effective mode frequencies.
    frequency_shifts_hz : np.ndarray
        Cross-Kerr induced frequency shifts.
    dephasing_rates_hz : np.ndarray
        Cross-Kerr induced dephasing rates.
    cat_n_bar : float
        Effective mean photon number for cat mode.
    cat_bias : float
        Effective bias ratio for cat mode.
    thermal_correction : float
        Bias reduction factor from thermal effects.
    """

    effective_freqs_hz: np.ndarray
    frequency_shifts_hz: np.ndarray
    dephasing_rates_hz: np.ndarray
    cat_n_bar: float
    cat_bias: float
    thermal_correction: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "effective_freqs_hz": self.effective_freqs_hz.tolist(),
            "frequency_shifts_hz": self.frequency_shifts_hz.tolist(),
            "dephasing_rates_hz": self.dephasing_rates_hz.tolist(),
            "cat_n_bar": float(self.cat_n_bar),
            "cat_bias": float(self.cat_bias),
            "thermal_correction": float(self.thermal_correction),
        }


def calibrate_multi_mode_cat(
    cfg: MultiModeCatConfig,
    cat_alpha: complex,
) -> MultiModeCalibrationResult:
    """Calibrate multi-mode cat system.

    Parameters
    ----------
    cfg : MultiModeCatConfig
        Multi-mode configuration.
    cat_alpha : complex
        Cat qubit amplitude.

    Returns
    -------
    MultiModeCalibrationResult
        Calibration results including effective frequencies and bias.
    """
    n = int(cfg.n_modes)
    cat_idx = int(cfg.cat_mode_idx)

    # Mean photon number in cat mode
    n_bar = float(abs(cat_alpha) ** 2)

    # Build population vector (cat mode + thermal in others)
    populations = np.array(cfg.n_thermal, dtype=float)
    populations[cat_idx] = n_bar

    # Compute frequency shifts from cross-Kerr
    shifts = np.zeros(n)
    for j in range(n):
        shifts[j] = cfg.effective_freq_shift(j, populations)

    # Effective frequencies
    eff_freqs = np.array(cfg.mode_freqs_hz, dtype=float) + shifts

    # Compute dephasing rates from cross-Kerr
    dephasing = np.zeros(n)
    for j in range(n):
        for k in range(n):
            if k != j:
                dephasing[j] += cfg.cross_kerr_dephasing(j, k)

    # Thermal correction to bias
    # n_th adds to effective n_bar, reducing bias
    n_th_cat = float(cfg.n_thermal[cat_idx])
    thermal_factor = 1.0 / (1.0 + n_th_cat / max(n_bar, 1e-12))

    # Effective bias with thermal correction
    ideal_bias = cat_bias_ratio(n_bar)
    effective_bias = ideal_bias * thermal_factor

    return MultiModeCalibrationResult(
        effective_freqs_hz=eff_freqs,
        frequency_shifts_hz=shifts,
        dephasing_rates_hz=dephasing,
        cat_n_bar=n_bar,
        cat_bias=effective_bias,
        thermal_correction=thermal_factor,
    )


# ==============================================================================
# Biased Pauli Channel Export (n-2.pdf §4.3)
# ==============================================================================
# For error correction simulation, export cat errors as a biased Pauli channel:
#
# ε(ρ) = (1-p_x-p_y-p_z)ρ + p_x XρX + p_y YρY + p_z ZρZ
#
# where p_x ≈ Γ_X t, p_z ≈ Γ_Z t, p_y ≈ 0 (Y errors from X·Z correlations).
# ==============================================================================


@dataclass
class BiasedPauliChannel:
    """Biased Pauli channel representation for error correction.

    Attributes
    ----------
    p_x : float
        Probability of X (bit-flip) error.
    p_y : float
        Probability of Y error.
    p_z : float
        Probability of Z (phase-flip) error.
    p_i : float
        Probability of no error (identity).
    gate_time_s : float
        Gate time used for rate-to-probability conversion.
    bias : float
        Bias ratio p_z / p_x.
    """

    p_x: float
    p_y: float
    p_z: float
    p_i: float
    gate_time_s: float
    bias: float

    def __post_init__(self) -> None:
        total = self.p_i + self.p_x + self.p_y + self.p_z
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"Pauli probabilities must sum to 1, got {total}")

    def to_dict(self) -> Dict[str, float]:
        return {
            "p_I": float(self.p_i),
            "p_X": float(self.p_x),
            "p_Y": float(self.p_y),
            "p_Z": float(self.p_z),
            "gate_time_s": float(self.gate_time_s),
            "bias": float(self.bias),
            "total_error_prob": float(self.p_x + self.p_y + self.p_z),
        }

    def to_stim_channel(self) -> str:
        """Export as Stim PAULI_CHANNEL_1 instruction.

        Returns
        -------
        stim_str : str
            Stim instruction string.
        """
        return f"PAULI_CHANNEL_1({self.p_x}, {self.p_y}, {self.p_z})"

    def to_qiskit_error(self) -> Dict[str, object]:
        """Export as Qiskit noise model parameters.

        Returns
        -------
        qiskit_params : dict
            Parameters for qiskit.providers.aer.noise.pauli_error.
        """
        return {
            "noise_ops": [
                (["I"], self.p_i),
                (["X"], self.p_x),
                (["Y"], self.p_y),
                (["Z"], self.p_z),
            ]
        }


def export_biased_pauli_channel(
    gamma_x_hz: float,
    gamma_z_hz: float,
    gate_time_s: float,
    *,
    gamma_y_hz: float = 0.0,
    max_error_prob: float = 0.5,
) -> BiasedPauliChannel:
    """Convert error rates to biased Pauli channel probabilities.

    Uses first-order approximation: p_j ≈ Γ_j × t for small Γt.
    Clamps total error probability to max_error_prob.

    Parameters
    ----------
    gamma_x_hz : float
        Bit-flip rate (Hz).
    gamma_z_hz : float
        Phase-flip rate (Hz).
    gate_time_s : float
        Gate duration (seconds).
    gamma_y_hz : float
        Y-error rate (Hz), usually negligible.
    max_error_prob : float
        Maximum allowed total error probability.

    Returns
    -------
    BiasedPauliChannel
        Channel with computed probabilities.
    """
    t = float(gate_time_s)
    gx = max(0.0, float(gamma_x_hz))
    gz = max(0.0, float(gamma_z_hz))
    gy = max(0.0, float(gamma_y_hz))

    # First-order: p = Γt
    p_x_raw = gx * t
    p_y_raw = gy * t
    p_z_raw = gz * t

    total_raw = p_x_raw + p_y_raw + p_z_raw

    # Clamp if necessary
    if total_raw > max_error_prob:
        scale = max_error_prob / total_raw
        p_x = p_x_raw * scale
        p_y = p_y_raw * scale
        p_z = p_z_raw * scale
    else:
        p_x = p_x_raw
        p_y = p_y_raw
        p_z = p_z_raw

    p_i = 1.0 - p_x - p_y - p_z
    bias = p_z / max(p_x, 1e-30)

    return BiasedPauliChannel(
        p_x=p_x,
        p_y=p_y,
        p_z=p_z,
        p_i=p_i,
        gate_time_s=t,
        bias=bias,
    )


def cat_to_biased_channel(
    params: CatParams,
    gate_time_s: float,
    *,
    use_analytic: bool = True,
) -> BiasedPauliChannel:
    """Convert cat parameters directly to biased Pauli channel.

    Parameters
    ----------
    params : CatParams
        Cat qubit parameters.
    gate_time_s : float
        Gate duration (seconds).
    use_analytic : bool
        If True, use analytic formulas. If False, use Liouvillian estimate.

    Returns
    -------
    BiasedPauliChannel
        Biased Pauli channel for error correction.
    """
    alpha = params.steady_alpha()
    n_bar = float(abs(alpha) ** 2)

    if use_analytic:
        gamma_x = cat_escape_rate(params.kappa1_hz, n_bar)
        gamma_z = cat_phase_flip_rate(params.kappa1_hz, n_bar)
        gamma_y = 0.0
    else:
        bias_rates = estimate_cat_bias(params)
        gamma_x = bias_rates.gamma_x_hz
        gamma_z = bias_rates.gamma_z_hz
        gamma_y = bias_rates.gamma_y_hz

    return export_biased_pauli_channel(
        gamma_x,
        gamma_z,
        gate_time_s,
        gamma_y_hz=gamma_y,
    )


# ==============================================================================
# Cat Qubit Figure of Merit (n-2.pdf §4.4)
# ==============================================================================


@dataclass
class CatFigureOfMerit:
    """Comprehensive figure of merit for cat qubit quality.

    Attributes
    ----------
    n_bar : float
        Mean photon number.
    bias : float
        Z/X error bias ratio.
    t1_logical_s : float
        Logical T1 (limited by bit-flip).
    t2_logical_s : float
        Logical T2 (limited by phase-flip).
    gate_fidelity : float
        Single-gate fidelity estimate.
    qec_threshold_distance : int
        Minimum code distance for below-threshold operation.
    """

    n_bar: float
    bias: float
    t1_logical_s: float
    t2_logical_s: float
    gate_fidelity: float
    qec_threshold_distance: int

    def to_dict(self) -> Dict[str, float | int]:
        return {
            "n_bar": float(self.n_bar),
            "bias": float(self.bias),
            "t1_logical_s": float(self.t1_logical_s),
            "t2_logical_s": float(self.t2_logical_s),
            "gate_fidelity": float(self.gate_fidelity),
            "qec_threshold_distance": int(self.qec_threshold_distance),
        }


def compute_cat_figure_of_merit(
    params: CatParams,
    gate_time_s: float = 1e-6,
    qec_threshold: float = 0.01,
) -> CatFigureOfMerit:
    """Compute comprehensive figure of merit for cat qubit.

    Parameters
    ----------
    params : CatParams
        Cat qubit parameters.
    gate_time_s : float
        Typical gate time (s).
    qec_threshold : float
        QEC threshold error rate.

    Returns
    -------
    CatFigureOfMerit
        Figure of merit metrics.
    """
    alpha = params.steady_alpha()
    n_bar = float(abs(alpha) ** 2)

    gamma_x = cat_escape_rate(params.kappa1_hz, n_bar)
    gamma_z = cat_phase_flip_rate(params.kappa1_hz, n_bar)
    bias = cat_bias_ratio(n_bar)

    # Logical coherence times
    t1_logical = 1.0 / max(gamma_x, 1e-30)
    t2_logical = 1.0 / max(gamma_z, 1e-30)

    # Gate fidelity (dominant error during gate)
    p_error = (gamma_x + gamma_z) * gate_time_s
    gate_fidelity = max(0.0, 1.0 - p_error)

    # Minimum distance for below-threshold operation
    # With biased noise, distance d handles d//2 X errors
    # Need p_x < threshold => d such that p_x^(d//2) < threshold
    p_x_gate = gamma_x * gate_time_s
    if p_x_gate > 0 and p_x_gate < qec_threshold:
        # Already below threshold at d=1
        min_distance = 3
    elif p_x_gate > 0:
        # d//2 * log(p_x) < log(threshold)
        log_ratio = np.log(qec_threshold) / np.log(p_x_gate)
        min_distance = max(3, int(np.ceil(2 * log_ratio)))
        # Round up to odd
        if min_distance % 2 == 0:
            min_distance += 1
    else:
        min_distance = 3

    return CatFigureOfMerit(
        n_bar=n_bar,
        bias=bias,
        t1_logical_s=t1_logical,
        t2_logical_s=t2_logical,
        gate_fidelity=gate_fidelity,
        qec_threshold_distance=min_distance,
    )


__all__ = [
    "CatParams",
    "CatBiasRates",
    "build_cat_liouvillian",
    "estimate_cat_bias",
    "is_bias_preserving_gate",
    # Cat escape and phase-flip rates (n-2.pdf §4.1)
    "cat_escape_rate",
    "cat_phase_flip_rate",
    "cat_bias_ratio",
    "optimal_n_bar_for_bias",
    # Multi-mode calibration (n-2.pdf §4.2)
    "MultiModeCatConfig",
    "MultiModeCalibrationResult",
    "calibrate_multi_mode_cat",
    # Biased Pauli channel export (n-2.pdf §4.3)
    "BiasedPauliChannel",
    "export_biased_pauli_channel",
    "cat_to_biased_channel",
    # Figure of merit (n-2.pdf §4.4)
    "CatFigureOfMerit",
    "compute_cat_figure_of_merit",
]
