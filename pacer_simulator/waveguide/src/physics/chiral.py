"""Sparse chirality: Peierls phases (Hermitian) and one-way dissipative links (Lindblad).

Terminology
- "Peierls" link: multiply an existing H[i,j] by e^{+i phi} and H[j,i] by e^{-i phi}.
  This is *reciprocal* but adds synthetic flux (biasing group velocities).
- "Dissipative" link: add L = sqrt(gamma_hz) |j><i|, which produces a one-way,
  cascaded flow from site i -> site j. This is the robust knob to increase the
  measured relaxation to the terminal drain.

Extended with pump penalty calculations following n-2.pdf §3.4:
- Pump power costs for maintaining chiral links
- Heating rates from off-resonant drives
- Optimal pump allocation under power constraints

Conventions
- Hz everywhere. Phases in radians. Vacuum is index 0; ring sites are 1..N.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, List, Literal, Sequence

import numpy as np  # type: ignore

ChiralKind = Literal["peierls", "dissipative"]


@dataclass(frozen=True)
class ChiralLink:
    i: int  # source site index in 1..N
    j: int  # target site index in 1..N
    kind: ChiralKind  # "peierls" or "dissipative"
    phi_rad: float = 0.0  # only for "peierls"
    gamma_hz: float = 0.0  # only for "dissipative"


@dataclass(frozen=True)
class ChiralConfig:
    links: Sequence[ChiralLink]


def _apply_peierls_on_edge(H: np.ndarray, i: int, j: int, phi_rad: float) -> None:
    """Imprint +/-phi on an existing symmetric coupling between sites i,j."""

    # Magnitude from current element (fall back to |Hij| if asymmetric due to numeric noise)
    hij = H[i, j]
    hji = H[j, i]
    mag = 0.5 * (abs(hij) + abs(hji))
    if mag == 0.0:
        return
    H[i, j] = mag * np.exp(1j * phi_rad)
    H[j, i] = mag * np.exp(-1j * phi_rad)


def _add_dissipative_link(
    L_ops: List[np.ndarray], dim: int, i: int, j: int, gamma_hz: float
) -> None:
    """Append L = sqrt(gamma) |j><i| (note: |vac> is 0; sites start at 1)."""

    if gamma_hz <= 0.0:
        return
    L = np.zeros((dim, dim), dtype=np.complex128)
    L[j, i] = np.sqrt(float(gamma_hz))
    L_ops.append(L)


def apply_chiral_links(
    H_hz: np.ndarray,
    L_ops: Iterable[np.ndarray],
    cfg: ChiralConfig,
    *,
    enforce_hermitian_after_peierls: bool = True,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Return (H2_hz, L2_ops) with sparse chirality applied.

    - Peierls: multiplies existing H couplings by phases (keeps Hermitian).
    - Dissipative: adds one-way jump ops |j><i| with rate gamma_hz.

    Note: indices in ChiralLink refer to ring sites (1..N). We do not touch vacuum (0).
    """

    H = np.array(H_hz, dtype=np.complex128, copy=True)
    D = H.shape[0]
    Ls = [np.array(L, dtype=np.complex128, copy=True) for L in L_ops]

    for link in cfg.links:
        i, j = int(link.i), int(link.j)
        if not (1 <= i < D and 1 <= j < D and i != j):
            continue
        if link.kind == "peierls":
            _apply_peierls_on_edge(H, i, j, float(link.phi_rad))
        elif link.kind == "dissipative":
            _add_dissipative_link(Ls, D, i, j, float(link.gamma_hz))

    if enforce_hermitian_after_peierls:
        # Numerical hygiene: zero out tiny asymmetries
        H = 0.5 * (H + H.conj().T)

    return H, Ls


def directional_link_ops(
    n_sites: int,
    *,
    i: int,
    j: int,
    J_hz: float,
    theta_rad: float,
    Gamma_hz: float,
    phi_rad: float,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Return (H_add, collapse ops) for a directional emitter between bus sites.

    Adds the coherent exchange term ``J_hz e^{i	heta} a_i^\dagger a_j + h.c.`` and
    a nonlocal jump operator ``L = sqrt(Gamma_hz) (a_i - e^{i\phi} a_j)`` expressed
    in the single-excitation site basis. Indices are 0-based.
    """
    n = int(n_sites)
    if n <= 1:
        raise ValueError("n_sites must be >= 2 for directional coupling")
    idx_i = int(i)
    idx_j = int(j)
    if idx_i == idx_j:
        raise ValueError("directional link requires distinct sites")
    if not (0 <= idx_i < n and 0 <= idx_j < n):
        raise IndexError("site indices must lie within [0, n_sites)")

    H_add = np.zeros((n, n), dtype=np.complex128)
    J = float(J_hz)
    if J != 0.0:
        phase = np.exp(1j * float(theta_rad))
        H_add[idx_i, idx_j] += J * phase
        H_add[idx_j, idx_i] += J * phase.conjugate()

    L_ops: list[np.ndarray] = []
    Gamma = float(Gamma_hz)
    if Gamma > 0.0:
        amp = np.sqrt(Gamma)
        vec = np.zeros((n,), dtype=np.complex128)
        vec[idx_i] = amp
        vec[idx_j] = -amp * np.exp(1j * float(phi_rad))
        L_ops.append(vec.reshape(1, n))

    return H_add, L_ops


# ==============================================================================
# Pump Penalty Calculations (n-2.pdf §3.4)
# ==============================================================================
# Chiral links require active pumping to maintain non-reciprocal flow.
# Each pump introduces:
# 1. Power cost P_pump = ℏω_d × (photon flux)
# 2. Heating rate from off-resonant absorption
# 3. Added dephasing from pump fluctuations
#
# The total pump penalty trades off chiral enhancement against these costs.
# ==============================================================================


@dataclass
class PumpPenaltyConfig:
    """Configuration for pump penalty calculations.

    Attributes
    ----------
    omega_d_hz : float
        Drive frequency (Hz).
    pump_power_watts : float
        Total available pump power (W).
    coupling_efficiency : float
        Fraction of pump power that couples to system (0-1).
    thermal_bath_temp_K : float
        Bath temperature for heating calculations (K).
    dephasing_coefficient : float
        Coefficient relating pump fluctuations to dephasing (Hz/W).
    off_resonant_detuning_hz : float
        Typical detuning from resonance (Hz).
    """

    omega_d_hz: float = 6e9  # typical qubit frequency
    pump_power_watts: float = 1e-12  # picoWatt-level pumps
    coupling_efficiency: float = 0.1
    thermal_bath_temp_K: float = 0.020  # 20 mK
    dephasing_coefficient: float = 1e6  # Hz per Watt
    off_resonant_detuning_hz: float = 100e6  # 100 MHz detuning


@dataclass
class PumpPenaltyResult:
    """Result of pump penalty calculation.

    Attributes
    ----------
    power_cost_watts : float
        Power required to maintain chirality (W).
    heating_rate_hz : float
        Induced heating rate (Hz).
    dephasing_rate_hz : float
        Added dephasing from pump noise (Hz).
    total_penalty_hz : float
        Combined penalty rate (Hz).
    chiral_gain_hz : float
        Achieved chiral enhancement (Hz).
    net_benefit_hz : float
        Chiral gain minus total penalty (Hz).
    efficiency : float
        Ratio of chiral gain to power cost (Hz/W).
    """

    power_cost_watts: float
    heating_rate_hz: float
    dephasing_rate_hz: float
    total_penalty_hz: float
    chiral_gain_hz: float
    net_benefit_hz: float
    efficiency: float

    def to_dict(self) -> dict:
        return {
            "power_cost_watts": float(self.power_cost_watts),
            "heating_rate_hz": float(self.heating_rate_hz),
            "dephasing_rate_hz": float(self.dephasing_rate_hz),
            "total_penalty_hz": float(self.total_penalty_hz),
            "chiral_gain_hz": float(self.chiral_gain_hz),
            "net_benefit_hz": float(self.net_benefit_hz),
            "efficiency": float(self.efficiency),
        }


_HBAR = 1.054571817e-34  # J·s
_KB = 1.380649e-23  # J/K


def pump_power_for_chiral_rate(
    gamma_chiral_hz: float,
    omega_d_hz: float,
    coupling_efficiency: float = 0.1,
) -> float:
    """Estimate pump power needed to achieve a given chiral rate.

    The chiral dissipation rate γ requires a photon flux of γ/η where
    η is coupling efficiency. Power = ℏω_d × flux.

    Parameters
    ----------
    gamma_chiral_hz : float
        Target chiral dissipation rate (Hz).
    omega_d_hz : float
        Drive frequency (Hz).
    coupling_efficiency : float
        Coupling efficiency η (0-1).

    Returns
    -------
    power_watts : float
        Required pump power (W).
    """
    gamma = max(0.0, float(gamma_chiral_hz))
    omega = float(omega_d_hz)
    eta = max(1e-6, float(coupling_efficiency))

    # Photon flux = γ / η
    flux = gamma / eta

    # Power = ℏω × flux
    return _HBAR * omega * flux


def heating_rate_from_pump(
    pump_power_watts: float,
    off_resonant_detuning_hz: float,
    linewidth_hz: float = 1e6,
) -> float:
    """Estimate heating rate from off-resonant pump absorption.

    Off-resonant absorption follows a Lorentzian profile scaled by power.
    Heating rate ~ P × (γ²/(Δ² + γ²)) where Δ is detuning.

    Parameters
    ----------
    pump_power_watts : float
        Pump power (W).
    off_resonant_detuning_hz : float
        Detuning from nearest resonance (Hz).
    linewidth_hz : float
        Resonance linewidth (Hz).

    Returns
    -------
    heating_rate_hz : float
        Induced heating rate (Hz).
    """
    P = max(0.0, float(pump_power_watts))
    Delta = float(off_resonant_detuning_hz)
    gamma = max(1.0, float(linewidth_hz))

    # Lorentzian absorption profile
    absorption = (gamma ** 2) / (Delta ** 2 + gamma ** 2)

    # Heating rate (phenomenological scaling)
    # Convert power to rate: P / ℏω ≈ P / (ℏ × 6 GHz) ~ P × 1e25 Hz
    rate_scale = P / (_HBAR * 6e9)

    return rate_scale * absorption


def dephasing_from_pump_noise(
    pump_power_watts: float,
    dephasing_coefficient: float = 1e6,
) -> float:
    """Estimate added dephasing from pump amplitude fluctuations.

    Classical pump noise causes parametric dephasing proportional to power.

    Parameters
    ----------
    pump_power_watts : float
        Pump power (W).
    dephasing_coefficient : float
        Coefficient relating power to dephasing (Hz/W).

    Returns
    -------
    dephasing_rate_hz : float
        Added dephasing rate (Hz).
    """
    P = max(0.0, float(pump_power_watts))
    coeff = float(dephasing_coefficient)

    return coeff * P


def compute_pump_penalty(
    gamma_chiral_hz: float,
    cfg: PumpPenaltyConfig,
    linewidth_hz: float = 1e6,
) -> PumpPenaltyResult:
    """Compute total pump penalty for achieving a chiral rate.

    Parameters
    ----------
    gamma_chiral_hz : float
        Target chiral dissipation rate (Hz).
    cfg : PumpPenaltyConfig
        Pump configuration parameters.
    linewidth_hz : float
        System linewidth for heating calculation (Hz).

    Returns
    -------
    PumpPenaltyResult
        Comprehensive penalty analysis.
    """
    gamma = float(gamma_chiral_hz)

    # Power required
    power = pump_power_for_chiral_rate(
        gamma, cfg.omega_d_hz, cfg.coupling_efficiency
    )

    # Heating rate
    heating = heating_rate_from_pump(
        power, cfg.off_resonant_detuning_hz, linewidth_hz
    )

    # Dephasing from pump noise
    dephasing = dephasing_from_pump_noise(
        power, cfg.dephasing_coefficient
    )

    # Total penalty
    total_penalty = heating + dephasing

    # Net benefit
    net_benefit = gamma - total_penalty

    # Efficiency (Hz per Watt)
    efficiency = gamma / max(power, 1e-30) if power > 0 else 0.0

    return PumpPenaltyResult(
        power_cost_watts=power,
        heating_rate_hz=heating,
        dephasing_rate_hz=dephasing,
        total_penalty_hz=total_penalty,
        chiral_gain_hz=gamma,
        net_benefit_hz=net_benefit,
        efficiency=efficiency,
    )


def optimal_chiral_allocation(
    n_links: int,
    total_power_watts: float,
    cfg: PumpPenaltyConfig,
    *,
    linewidth_hz: float = 1e6,
    weights: Sequence[float] | None = None,
) -> tuple[np.ndarray, float]:
    """Allocate pump power optimally across multiple chiral links.

    For uniform weights, equal allocation is optimal. For non-uniform weights
    (e.g., based on participation), allocation is proportional to weight.

    Parameters
    ----------
    n_links : int
        Number of chiral links to power.
    total_power_watts : float
        Total available pump power (W).
    cfg : PumpPenaltyConfig
        Pump configuration.
    linewidth_hz : float
        System linewidth (Hz).
    weights : sequence of float, optional
        Relative importance weights for each link.

    Returns
    -------
    powers : array
        Power allocated to each link (W).
    total_chiral_rate : float
        Sum of achieved chiral rates (Hz).
    """
    n = max(1, int(n_links))
    P_total = max(0.0, float(total_power_watts))

    if weights is None:
        w = np.ones(n)
    else:
        w = np.asarray(weights, dtype=float)
        if len(w) != n:
            raise ValueError("weights must have length n_links")
        w = np.maximum(w, 0.0)

    w_sum = float(np.sum(w))
    if w_sum <= 0:
        return np.zeros(n), 0.0

    # Allocate proportionally
    powers = P_total * (w / w_sum)

    # Compute achieved rates
    eta = max(1e-6, cfg.coupling_efficiency)
    omega = float(cfg.omega_d_hz)

    # γ = η × P / (ℏω)
    rates = eta * powers / (_HBAR * omega)

    return powers, float(np.sum(rates))


def chiral_figure_of_merit(
    chiral_rate_hz: float,
    heating_rate_hz: float,
    dephasing_rate_hz: float,
    target_gate_time_s: float = 1e-6,
) -> float:
    """Compute figure of merit for chiral link quality.

    FoM = γ_chiral × T_gate / (γ_heat + γ_φ) × T_gate
        = γ_chiral / (γ_heat + γ_φ)

    Higher FoM indicates better chiral operation with less penalty.

    Parameters
    ----------
    chiral_rate_hz : float
        Achieved chiral rate (Hz).
    heating_rate_hz : float
        Induced heating rate (Hz).
    dephasing_rate_hz : float
        Added dephasing rate (Hz).
    target_gate_time_s : float
        Target gate duration for normalization (s).

    Returns
    -------
    fom : float
        Figure of merit (dimensionless).
    """
    gamma_chi = max(0.0, float(chiral_rate_hz))
    gamma_bad = float(heating_rate_hz) + float(dephasing_rate_hz)

    if gamma_bad <= 0:
        return float("inf") if gamma_chi > 0 else 0.0

    return gamma_chi / gamma_bad


__all__ = [
    "ChiralLink",
    "ChiralConfig",
    "ChiralKind",
    "apply_chiral_links",
    "directional_link_ops",
    # Pump penalty calculations (n-2.pdf §3.4)
    "PumpPenaltyConfig",
    "PumpPenaltyResult",
    "pump_power_for_chiral_rate",
    "heating_rate_from_pump",
    "dephasing_from_pump_noise",
    "compute_pump_penalty",
    "optimal_chiral_allocation",
    "chiral_figure_of_merit",
]
