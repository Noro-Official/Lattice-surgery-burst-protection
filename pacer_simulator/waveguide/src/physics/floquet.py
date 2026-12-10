"""Floquet (mini-gap) helpers for programmable bus sections.

Extended with Magnus Hamiltonian expansion and Floquet sideband dissipators
following n-2.pdf §3.

The Magnus expansion gives an effective time-independent Hamiltonian for
periodically driven systems:
    H_eff = H̄ + Ω₁ + Ω₂ + ...

where H̄ is the time-averaged Hamiltonian and Ω_k are corrections of order
(1/ω_d)^k in the drive frequency.

For chiral hopping in ring arrays, the drive creates effective directional
couplings that break time-reversal symmetry.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence, Tuple

import numpy as np


def mini_gap_first_order(deltaJ_hz: float, participation: float = 1.0) -> float:
    """Return the first-order estimate of the induced mini-gap (Hz).

    The expression follows the leading-order Magnus/Floquet expansion for a
    single-harmonic modulation applied to a localized coupling element.  We
    assume the modulation depth is small (``|deltaJ| << J``) and that the mode
    participation ``participation`` captures how strongly the targeted Bloch
    mode samples the modulated element.  The helper is intentionally lightweight
    and free of heavy dependencies so it can be used inside guards and tests.
    """

    return 2.0 * float(abs(deltaJ_hz)) * float(participation)


def spur_levels_dBc(deltaJ_over_J: float, Q_loaded: float) -> float:
    """Estimate spur level at the modulation sidebands in dBc.

    We employ a conservative small-modulation model in which the fractional
    modulation depth ``m = deltaJ_over_J`` sets the sideband amplitude and the
    loaded quality factor suppresses the response.  The scaling captures the
    qualitative ``20 log10(m)`` behaviour as well as the ``-10 log10(Q)`` roll
    off for resonant structures.  The result is expressed as a negative number
    (dBc).
    """

    m = float(deltaJ_over_J)
    q = max(float(Q_loaded), 1.0)
    magnitude = max(abs(m), 1e-9)
    return 20.0 * np.log10(magnitude) - 10.0 * np.log10(q)


# ==============================================================================
# Magnus Expansion for Periodically Driven Systems (n-2.pdf §3.1)
# ==============================================================================
# For H(t) = H_0 + V(t) with V(t+T) = V(t) and period T = 2π/ω_d:
#
# Magnus expansion: U(T) = exp(-i H_eff T) where
#   H_eff = Ω₀ + Ω₁ + Ω₂ + ...
#
# Ω₀ = H̄ = (1/T) ∫₀ᵀ H(t) dt  (time-averaged)
# Ω₁ = (1/2iT) ∫₀ᵀ dt₁ ∫₀^t₁ dt₂ [H(t₁), H(t₂)]
# Ω₂ = higher-order nested commutators
#
# For harmonic drive: V(t) = V cos(ω_d t + φ)
# H_eff ≈ H_0 - (V²/4ω_d)[V, [V, H_0]]/ω_d² + ...
# ==============================================================================


@dataclass
class MagnusResult:
    """Result of Magnus expansion computation.

    Attributes
    ----------
    H_eff : np.ndarray
        Effective Hamiltonian (Hz) to the specified order.
    H_avg : np.ndarray
        Time-averaged Hamiltonian (zeroth order).
    corrections : list[np.ndarray]
        Magnus corrections [Ω₁, Ω₂, ...] up to requested order.
    omega_d_hz : float
        Drive frequency (Hz).
    convergence_bound : float
        Upper bound ||H(t)||T for convergence (should be < π).
    """

    H_eff: np.ndarray
    H_avg: np.ndarray
    corrections: list
    omega_d_hz: float
    convergence_bound: float

    def to_dict(self) -> dict:
        return {
            "omega_d_hz": float(self.omega_d_hz),
            "convergence_bound": float(self.convergence_bound),
            "n_corrections": len(self.corrections),
            "correction_norms": [float(np.linalg.norm(c, "fro")) for c in self.corrections],
        }


def _commutator(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Compute [A, B] = AB - BA."""
    return A @ B - B @ A


def magnus_harmonic_drive(
    H0: np.ndarray,
    V: np.ndarray,
    omega_d_hz: float,
    *,
    order: int = 2,
    phase_rad: float = 0.0,
) -> MagnusResult:
    """Compute Magnus expansion for harmonic drive V(t) = V cos(ω_d t + φ).

    Parameters
    ----------
    H0 : array
        Time-independent Hamiltonian (Hz).
    V : array
        Drive amplitude operator (Hz).
    omega_d_hz : float
        Drive frequency (Hz).
    order : int
        Expansion order (1 or 2).
    phase_rad : float
        Drive phase (radians).

    Returns
    -------
    MagnusResult
        Effective Hamiltonian and diagnostics.

    Notes
    -----
    For a cos drive, the time average vanishes: ⟨V cos(ωt)⟩ = 0.
    First-order correction Ω₁ involves commutators [V, H₀].
    Second-order Ω₂ involves [V, [V, H₀]] and higher terms.
    """
    H0 = np.asarray(H0, dtype=np.complex128)
    V = np.asarray(V, dtype=np.complex128)

    if H0.shape != V.shape:
        raise ValueError("H0 and V must have same shape")

    omega = float(omega_d_hz)
    if omega <= 0:
        raise ValueError("Drive frequency must be positive")

    T = 1.0 / omega  # period in seconds
    corrections = []

    # Zeroth order: time-averaged Hamiltonian
    # For cos drive, ⟨V cos(ωt)⟩ = 0, so H̄ = H₀
    H_avg = H0.copy()

    # First-order Magnus correction
    # Ω₁ = (i/4ω_d) [V, H₀] (for harmonic drive)
    if order >= 1:
        comm_VH = _commutator(V, H0)
        Omega1 = (1j / (4.0 * omega)) * comm_VH
        corrections.append(Omega1)

    # Second-order Magnus correction
    # Ω₂ ∝ [V, [V, H₀]] / ω_d²
    if order >= 2:
        comm_VVH = _commutator(V, comm_VH)
        Omega2 = -(1.0 / (12.0 * omega * omega)) * comm_VVH
        corrections.append(Omega2)

    # Sum up effective Hamiltonian
    H_eff = H_avg.copy()
    for corr in corrections:
        H_eff = H_eff + corr

    # Convergence bound: ||H||T should be << π
    H_norm = np.linalg.norm(H0, "fro") + np.linalg.norm(V, "fro")
    convergence_bound = H_norm * T

    return MagnusResult(
        H_eff=H_eff,
        H_avg=H_avg,
        corrections=corrections,
        omega_d_hz=omega,
        convergence_bound=convergence_bound,
    )


def magnus_multi_tone(
    H0: np.ndarray,
    drives: Sequence[Tuple[np.ndarray, float, float]],
    *,
    order: int = 1,
) -> MagnusResult:
    """Compute Magnus expansion for multi-tone drive.

    Parameters
    ----------
    H0 : array
        Time-independent Hamiltonian (Hz).
    drives : sequence of (V, omega, phase)
        Each drive has amplitude V (Hz), frequency omega (Hz), and phase (rad).
    order : int
        Expansion order (1 or 2).

    Returns
    -------
    MagnusResult
        Effective Hamiltonian and diagnostics.
    """
    H0 = np.asarray(H0, dtype=np.complex128)

    H_eff = H0.copy()
    corrections = []
    min_omega = float("inf")

    for V, omega, phase in drives:
        V = np.asarray(V, dtype=np.complex128)
        result = magnus_harmonic_drive(H0, V, omega, order=order, phase_rad=phase)

        # Add corrections (first-order commutators add linearly)
        for i, corr in enumerate(result.corrections):
            if i >= len(corrections):
                corrections.append(corr.copy())
            else:
                corrections[i] = corrections[i] + corr

        min_omega = min(min_omega, omega)

    # Sum corrections
    H_avg = H0.copy()
    H_eff = H_avg.copy()
    for corr in corrections:
        H_eff = H_eff + corr

    # Convergence bound using smallest frequency
    T_max = 1.0 / max(min_omega, 1e-9)
    total_norm = np.linalg.norm(H0, "fro")
    for V, omega, phase in drives:
        total_norm += np.linalg.norm(np.asarray(V), "fro")

    return MagnusResult(
        H_eff=H_eff,
        H_avg=H_avg,
        corrections=corrections,
        omega_d_hz=min_omega,
        convergence_bound=total_norm * T_max,
    )


# ==============================================================================
# Floquet Sideband Dissipators (n-2.pdf §3.2)
# ==============================================================================
# Under periodic driving, dissipation develops sidebands at ω₀ ± n ω_d.
# The effective dissipator in the Floquet frame includes:
#
# D_eff[ρ] = Σₙ γₙ D[Lₙ]ρ
#
# where Lₙ are Fourier components of the collapse operator and γₙ are
# sideband rates modulated by the bath spectral density.
# ==============================================================================


@dataclass
class SidebandDissipator:
    """Floquet sideband dissipator configuration.

    Attributes
    ----------
    L_base : np.ndarray
        Base collapse operator.
    omega_0_hz : float
        Central frequency (Hz).
    omega_d_hz : float
        Drive frequency (Hz).
    sideband_amplitudes : np.ndarray
        Amplitudes for sidebands [..., n=-1, n=0, n=+1, ...].
    gamma_0_hz : float
        Base dissipation rate (Hz).
    """

    L_base: np.ndarray
    omega_0_hz: float
    omega_d_hz: float
    sideband_amplitudes: np.ndarray
    gamma_0_hz: float

    def effective_rates(self, bath_spectral_density: Callable[[float], float] | None = None) -> np.ndarray:
        """Compute effective rates for each sideband.

        Parameters
        ----------
        bath_spectral_density : callable, optional
            J(ω) returning spectral density at frequency ω (Hz).
            If None, uses flat (white) bath.

        Returns
        -------
        rates : array
            Effective rate for each sideband (Hz).
        """
        n_sidebands = len(self.sideband_amplitudes)
        n_center = n_sidebands // 2
        rates = np.zeros(n_sidebands)

        for i, amp in enumerate(self.sideband_amplitudes):
            n = i - n_center
            omega_n = self.omega_0_hz + n * self.omega_d_hz

            if bath_spectral_density is not None and omega_n > 0:
                J_n = bath_spectral_density(omega_n)
            else:
                J_n = 1.0

            # Rate includes amplitude squared and bath density
            rates[i] = self.gamma_0_hz * (np.abs(amp) ** 2) * J_n

        return rates

    def collapse_operators(self) -> list:
        """Return collapse operators for each sideband."""
        ops = []
        for i, amp in enumerate(self.sideband_amplitudes):
            if np.abs(amp) > 1e-15:
                ops.append(amp * self.L_base)
            else:
                ops.append(np.zeros_like(self.L_base))

        return ops


def compute_sideband_amplitudes(
    modulation_depth: float,
    n_sidebands: int = 5,
) -> np.ndarray:
    """Compute sideband amplitudes for sinusoidal modulation.

    For modulation V(t) = V₀ cos(ω_d t), the Fourier components are
    Bessel functions: aₙ = Jₙ(m) where m is the modulation index.

    Parameters
    ----------
    modulation_depth : float
        Modulation index m = V₀/ω_d.
    n_sidebands : int
        Total number of sidebands (should be odd).

    Returns
    -------
    amplitudes : array
        Sideband amplitudes [..., J₋₁, J₀, J₊₁, ...].
    """
    from scipy.special import jv

    m = float(modulation_depth)
    n_half = n_sidebands // 2

    amplitudes = np.zeros(n_sidebands)
    for i in range(n_sidebands):
        n = i - n_half
        amplitudes[i] = float(jv(n, m))

    return amplitudes


def floquet_dissipator(
    L_base: np.ndarray,
    gamma_0_hz: float,
    omega_0_hz: float,
    omega_d_hz: float,
    modulation_depth: float,
    n_sidebands: int = 5,
    bath_spectral_density: Callable[[float], float] | None = None,
) -> SidebandDissipator:
    """Create a Floquet sideband dissipator.

    Parameters
    ----------
    L_base : array
        Base collapse operator.
    gamma_0_hz : float
        Base dissipation rate (Hz).
    omega_0_hz : float
        Central frequency (Hz).
    omega_d_hz : float
        Drive frequency (Hz).
    modulation_depth : float
        Modulation index V₀/ω_d.
    n_sidebands : int
        Number of sidebands to include.
    bath_spectral_density : callable, optional
        J(ω) spectral density function.

    Returns
    -------
    SidebandDissipator
        Configured dissipator with sideband structure.
    """
    amplitudes = compute_sideband_amplitudes(modulation_depth, n_sidebands)

    return SidebandDissipator(
        L_base=np.asarray(L_base, dtype=np.complex128),
        omega_0_hz=float(omega_0_hz),
        omega_d_hz=float(omega_d_hz),
        sideband_amplitudes=amplitudes,
        gamma_0_hz=float(gamma_0_hz),
    )


# ==============================================================================
# Chiral Hopping from Floquet Engineering (n-2.pdf §3.3)
# ==============================================================================
# Chiral (non-reciprocal) hopping can be engineered by:
# 1. Spatially varying phase modulation
# 2. Synthetic gauge fields from circulator topology
#
# The effective hopping becomes J_eff = J₀ exp(±i φ) where φ is the
# accumulated Peierls phase.
# ==============================================================================


def chiral_hopping_from_modulation(
    J_base_hz: float,
    omega_d_hz: float,
    modulation_amplitude_hz: float,
    phase_gradient_rad: float,
) -> complex:
    """Compute effective chiral hopping from Floquet modulation.

    For phase-modulated couplings J(t) = J₀ exp(i m sin(ω_d t + φ)),
    the time-averaged hopping acquires a phase.

    Parameters
    ----------
    J_base_hz : float
        Base hopping strength (Hz).
    omega_d_hz : float
        Drive frequency (Hz).
    modulation_amplitude_hz : float
        Modulation amplitude (Hz).
    phase_gradient_rad : float
        Phase gradient across the link (radians).

    Returns
    -------
    J_eff : complex
        Effective chiral hopping (Hz).
    """
    from scipy.special import jv

    m = modulation_amplitude_hz / max(omega_d_hz, 1e-9)

    # Bessel function gives the amplitude
    J0_bessel = float(jv(0, m))

    # Phase from gradient
    phase = np.exp(1j * phase_gradient_rad)

    return complex(J_base_hz * J0_bessel) * phase


def effective_flux_per_plaquette(
    phase_gradient_rad: float,
    n_links: int,
) -> float:
    """Compute effective magnetic flux per plaquette.

    For a closed path with n_links, the total accumulated phase
    gives the effective flux Φ/Φ₀ in units of flux quantum.

    Parameters
    ----------
    phase_gradient_rad : float
        Phase per link (radians).
    n_links : int
        Number of links in the plaquette.

    Returns
    -------
    flux_ratio : float
        Φ/Φ₀ = (n_links × phase) / (2π).
    """
    total_phase = float(phase_gradient_rad) * int(n_links)
    return total_phase / (2.0 * np.pi)


__all__ = [
    "mini_gap_first_order",
    "spur_levels_dBc",
    # Magnus expansion (n-2.pdf §3.1)
    "MagnusResult",
    "magnus_harmonic_drive",
    "magnus_multi_tone",
    # Floquet sideband dissipators (n-2.pdf §3.2)
    "SidebandDissipator",
    "compute_sideband_amplitudes",
    "floquet_dissipator",
    # Chiral engineering (n-2.pdf §3.3)
    "chiral_hopping_from_modulation",
    "effective_flux_per_plaquette",
]
