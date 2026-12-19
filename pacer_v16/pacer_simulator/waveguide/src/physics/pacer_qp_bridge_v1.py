"""PACER Physical Bridge V1: impact -> phonons -> quasiparticles -> Pauli channel.

The bridge replaces the synthetic log-link surrogate with a declared reduced
physical chain whose functional forms and coefficient ranges come from
published work:

* Substrate phonons follow boundary-limited diffusion ``D = c_s * t_sub``
  with local loss (Iaia et al., arXiv:2203.06586).  Backside normal-metal
  islands add a local downconversion loss ``kappa_Cu = alpha * c_s / (2 t_sub)``
  (one absorption chance per round trip through the substrate).
* Quasiparticle density at each junction obeys
  ``dx/dt = g - r x^2 - s x`` (McEwen et al., PRL 133, 240601 (2024), Eq. S3;
  Kurilovich et al., arXiv:2506.18228, Eq. 2).
* Relaxation and excitation follow the gap-engineered tunnelling integral of
  McEwen et al. (2024), Eq. 1, with a hot-QP characteristic energy decaying as
  ``t^(-2/9)`` (Kurilovich et al., App. F).
* Frequency shifts follow ``delta_f / f = -a x_qp`` with ``a`` from
  Kurilovich et al., Eq. G1.
* Quasi-static shifts become per-cycle phase errors through declared
  unrefocused exposure windows calibrated to the Kurilovich et al. frequency
  injection experiment.

Every quantity is in SI-derived units: lengths in mm, times in s, rates and
frequencies in Hz.  Energies are expressed as frequencies (``E/h``).  The model
is a reduced, literature-anchored computational bridge.  It is not a device
calibration and it does not by itself support a hardware claim.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any, Mapping, Sequence

import numpy as np

try:  # NumPy 2.x renamed trapz; keep the bridge runnable on older NumPy too.
    _TRAPEZOID = np.trapezoid
except AttributeError:  # pragma: no cover - legacy NumPy
    _TRAPEZOID = np.trapz

try:  # SciPy is required for the sparse phonon solver.
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
except ImportError:  # pragma: no cover
    sp = None  # type: ignore
    spla = None  # type: ignore

BRIDGE_VERSION = "PACER_PHYSICAL_BRIDGE_V1"
STRING_FIELDS = frozenset({"echo_model", "cooling_model", "excitation_threshold"})
COOLING_MODELS = ("power_law", "exponential", "cutoff_distribution")
K_B_OVER_H_HZ_PER_K = 2.083661912e10


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BridgeParameters:
    """One point in the declared parameter space of the bridge.

    Fields marked *calibrated* are solved for by :func:`calibrate_bridge`
    against published observables; the remaining fields are prior draws.
    """

    substrate_sound_speed_mm_s: float = 6.0e6
    substrate_thickness_mm: float = 0.525
    cu_transmission: float = 0.3
    recombination_hz: float = 1.0 / 88e-9
    trapping_hz: float = 300.0
    qubit_frequency_hz: float = 6.0e9
    gap_mean_hz: float = 52.0e9
    broadening_hz: float = 2.0e8
    tunnelling_prefactor: float = 1.0
    cold_qp_energy_hz: float = 0.8e9
    hot_energy_fraction: float = 0.25
    weak_gap_shift_coefficient: float = 0.5
    rep_code_baseline_detection: float = 0.10
    cycle_time_s: float = 1.1e-6
    # calibrated
    flipchip_loss_hz: float = 3.0e6
    generation_scale: float = 1.0
    hot_cooling_time_s: float = 35e-6
    tau_anc_standard_s: float = 86e-9
    tau_data_standard_s: float = 60e-9
    tau_residual_echo_s: float = 10e-9
    # V1.1 amendment: empirical echo residual q = c * (|df| / 1 MHz)^k
    echo_model: str = "phase_exposure"
    echo_residual_coefficient: float = 0.01
    echo_residual_exponent: float = 1.0
    # V1.3 bracket: "power_law" (t^-2/9, Kurilovich App. F) or "exponential";
    # V2: "cutoff_distribution" replaces the single effective temperature by an
    # energy-resolved hot population with a cooling upper cutoff.
    cooling_model: str = "power_law"
    # Excitation threshold convention (energy measured above the low gap):
    # "paper" uses E > dDelta as stated in Kurilovich et al. App. F / Fig. 11,
    # which is the convention behind their (dDelta/(dDelta-hf))^(9/2) estimate;
    # "energy_conserving" uses E > dDelta + hf, from requiring the tunnelled QP
    # to clear the high gap after donating hf to the qubit.
    excitation_threshold: str = "paper"
    spectral_index: float = 0.25
    initial_cutoff_hz: float = 60.0e9
    hot_fraction: float = 0.15

    @property
    def diffusivity_mm2_s(self) -> float:
        return float(self.substrate_sound_speed_mm_s * self.substrate_thickness_mm)

    @property
    def cu_loss_hz(self) -> float:
        return float(
            self.cu_transmission
            * self.substrate_sound_speed_mm_s
            / (2.0 * self.substrate_thickness_mm)
        )

    @property
    def phonon_lifetime_s(self) -> float:
        return float(1.0 / max(self.flipchip_loss_hz, 1e-30))

    def as_dict(self) -> dict[str, Any]:
        return {
            name: (
                getattr(self, name)
                if name in STRING_FIELDS
                else float(getattr(self, name))
            )
            for name in self.__dataclass_fields__
        }


@dataclass(frozen=True)
class Platform:
    """Junction gap engineering plus QEC-circuit dynamical-decoupling quality."""

    platform_id: str
    gap_difference_hz: float
    decoupling: str  # "standard" or "echo"

    def __post_init__(self) -> None:
        if self.decoupling not in {"standard", "echo"}:
            raise ValueError("decoupling must be 'standard' or 'echo'")
        if self.gap_difference_hz < 0.0:
            raise ValueError("gap_difference_hz must be nonnegative")


@dataclass(frozen=True)
class ChipGeometry:
    """Square chip discretised on a uniform grid with reflecting edges."""

    size_mm: float
    cell_mm: float

    @property
    def n(self) -> int:
        return int(round(self.size_mm / self.cell_mm))

    def cell_index(self, xy_mm: Sequence[float]) -> int:
        n = self.n
        i = min(n - 1, max(0, int(float(xy_mm[0]) / self.cell_mm)))
        j = min(n - 1, max(0, int(float(xy_mm[1]) / self.cell_mm)))
        return j * n + i


@dataclass(frozen=True)
class AbsorberDesign:
    """Backside normal-metal coverage mask with an explicit area ledger."""

    design_id: str
    mask: np.ndarray = field(repr=False)
    description: str = ""

    def area_mm2(self, geometry: ChipGeometry) -> float:
        return float(np.count_nonzero(self.mask)) * geometry.cell_mm**2


# ---------------------------------------------------------------------------
# Phonon transport
# ---------------------------------------------------------------------------


def _laplacian(n: int) -> Any:
    one = np.ones(n)
    lap1 = sp.diags([one[:-1], -2.0 * one, one[:-1]], [-1, 0, 1], format="lil")
    lap1[0, 0] = -1.0  # reflecting (Neumann) boundaries
    lap1[n - 1, n - 1] = -1.0
    lap1 = lap1.tocsr()
    eye = sp.identity(n, format="csr")
    return sp.kron(eye, lap1) + sp.kron(lap1, eye)


@lru_cache(maxsize=32)
def _laplacian_cached(n: int) -> Any:
    return _laplacian(n).tocsc()


def loss_field_hz(
    geometry: ChipGeometry,
    params: BridgeParameters,
    design: AbsorberDesign | None,
    *,
    base_loss_hz: float,
) -> np.ndarray:
    loss = np.full(geometry.n * geometry.n, float(base_loss_hz))
    if design is not None:
        mask = np.asarray(design.mask, dtype=bool).reshape(-1)
        if mask.size != loss.size:
            raise ValueError("absorber mask does not match the chip grid")
        loss[mask] += params.cu_loss_hz
    return loss


def integrated_phonon_delivery(
    geometry: ChipGeometry,
    params: BridgeParameters,
    design: AbsorberDesign | None,
    sources_mm: np.ndarray,
    sites_mm: np.ndarray,
    *,
    base_loss_hz: float,
) -> np.ndarray:
    """Time-integrated phonon density at each site for unit deposited energy.

    Solves ``(kappa(r) - D lap) U = delta(r - r0)``.  The result has shape
    ``[source, site]`` and units of s/mm^2.  With the loss already scaled by
    ``params.generation_scale`` downstream this gives the initial QP density
    under instantaneous generation, valid when ``1/kappa`` is far below the
    QEC cycle (checked by the caller).
    """

    if sp is None:
        raise RuntimeError("SciPy is required for the phonon solver")
    n = geometry.n
    h = geometry.cell_mm
    loss = loss_field_hz(geometry, params, design, base_loss_hz=base_loss_hz)
    operator = sp.diags(loss) - (params.diffusivity_mm2_s / h**2) * _laplacian_cached(n)
    solver = spla.splu(operator.tocsc())
    sources = np.atleast_2d(np.asarray(sources_mm, dtype=float))
    rhs = np.zeros((n * n, sources.shape[0]))
    for column, source in enumerate(sources):
        rhs[geometry.cell_index(source), column] = 1.0 / h**2
    solution = solver.solve(rhs)
    site_cells = [geometry.cell_index(site) for site in np.atleast_2d(sites_mm)]
    return np.asarray(solution[site_cells, :].T, dtype=float)


def time_resolved_phonon_density(
    geometry: ChipGeometry,
    params: BridgeParameters,
    design: AbsorberDesign | None,
    source_mm: Sequence[float],
    sites_mm: np.ndarray,
    *,
    base_loss_hz: float,
    stages: Sequence[tuple[float, int]] = (
        (0.2e-6, 25),
        (1.0e-6, 25),
        (4.0e-6, 25),
        (10.0e-6, 30),
    ),
) -> tuple[np.ndarray, np.ndarray]:
    """Implicit-Euler phonon density at sites for a unit impulse.

    Returns ``(times_s, density[time, site])``; used for the bare-chip
    backside-metal reproduction check where phonon lifetimes are ~60 us.
    """

    if sp is None:
        raise RuntimeError("SciPy is required for the phonon solver")
    n = geometry.n
    h = geometry.cell_mm
    loss = loss_field_hz(geometry, params, design, base_loss_hz=base_loss_hz)
    generator = sp.diags(loss) - (params.diffusivity_mm2_s / h**2) * _laplacian_cached(n)
    state = np.zeros(n * n)
    state[geometry.cell_index(source_mm)] = 1.0 / h**2
    site_cells = [geometry.cell_index(site) for site in np.atleast_2d(sites_mm)]
    times = [0.0]
    trace = [state[site_cells].copy()]
    now = 0.0
    identity = sp.identity(n * n, format="csc")
    for dt, steps in stages:
        solver = spla.splu((identity + float(dt) * generator).tocsc())
        for _ in range(int(steps)):
            state = solver.solve(state)
            now += float(dt)
            times.append(now)
            trace.append(state[site_cells].copy())
    return np.asarray(times), np.asarray(trace)


# ---------------------------------------------------------------------------
# Quasiparticle kinetics and qubit rates
# ---------------------------------------------------------------------------


def qp_density_after_impulse(
    x0: np.ndarray, times_s: np.ndarray, *, recombination_hz: float, trapping_hz: float
) -> np.ndarray:
    """Exact solution of ``dx/dt = -r x^2 - s x`` for every initial density.

    Returns an array with shape ``times.shape + x0.shape``.
    """

    x0 = np.asarray(x0, dtype=float)
    t = np.asarray(times_s, dtype=float).reshape((-1,) + (1,) * x0.ndim)
    r = float(recombination_hz)
    s = np.asarray(trapping_hz, dtype=float)
    if s.ndim == 0 and s <= 0.0:
        return x0 / (1.0 + r * x0 * t)
    s = np.maximum(s, 1e-12)
    decay = np.exp(-s * t)
    return s * x0 * decay / (s + r * x0 * (1.0 - decay))


def qp_density_with_generation(
    x0: np.ndarray,
    times_s: np.ndarray,
    params: BridgeParameters,
    trapping_hz: np.ndarray | float | None = None,
) -> np.ndarray:
    """QP density with finite phonon delivery time.

    Phonon energy reaches the films with the flip-chip lifetime ``1/kappa``;
    recombination is negligible on that sub-microsecond scale, so the
    delivered density is ramped as ``1 - exp(-t/tau_ph)`` on top of the exact
    impulse solution.
    """

    x = qp_density_after_impulse(
        x0, times_s, recombination_hz=params.recombination_hz,
        trapping_hz=params.trapping_hz if trapping_hz is None else trapping_hz,
    )
    ramp = 1.0 - np.exp(-np.asarray(times_s, dtype=float) / params.phonon_lifetime_s)
    return x * ramp.reshape((-1,) + (1,) * np.asarray(x0).ndim)


def qp_energy_scale_hz(
    times_s: np.ndarray, params: BridgeParameters, platform: Platform
) -> np.ndarray:
    """Characteristic QP energy above the low gap edge (Hz).

    Hot QPs cool by phonon emission as ``t^(-2/9)`` (Kurilovich et al. App. F).
    ``hot_cooling_time_s`` is the time at which the hot energy scale equals
    ``hot_energy_fraction`` of the strong-gap-engineering barrier used for
    calibration; the cold floor is ``cold_qp_energy_hz``.
    """

    del platform
    barrier = STRONG_GAP_DIFFERENCE_HZ - params.qubit_frequency_hz
    t = np.maximum(np.asarray(times_s, dtype=float), 1e-9)
    if params.cooling_model == "exponential":
        # Bracketing alternative: exponential relaxation of the hot energy
        # scale from the hot value at 1 us.  Not derived from App. F; used to
        # bracket the heavy t^(-2/9) tail that fails the Kurilovich shape check.
        start = params.hot_energy_fraction * barrier * (1e-6 / 35e-6) ** (-2.0 / 9.0)
        hot = start * np.exp(-t / max(params.hot_cooling_time_s, 1e-12))
        return np.maximum(hot, params.cold_qp_energy_hz)
    hot = (
        params.hot_energy_fraction
        * barrier
        * (t / max(params.hot_cooling_time_s, 1e-12)) ** (-2.0 / 9.0)
    )
    return np.maximum(hot, params.cold_qp_energy_hz)


STRONG_GAP_DIFFERENCE_HZ = 12.0e9
WEAK_GAP_DIFFERENCE_HZ = 5.0e9


def _tunnelling_integral(
    energy_scale_hz: np.ndarray,
    *,
    photon_hz: float,
    gap_difference_hz: float,
    broadening_hz: float,
    gap_mean_hz: float,
    nodes: int = 400,
) -> np.ndarray:
    """Dimensionless integral of McEwen et al. (2024) Eq. 1.

    ``I(kT) = sqrt(Delta/(2 pi kT)) * int_0^inf dE E^{-1/2}
    Re[(E + photon - dDelta + i w)^{-1/2}] exp(-E/kT)``; the substitution
    ``E=u^2`` removes the endpoint singularity.  ``photon_hz`` is ``+f`` for
    relaxation and ``-f`` for excitation.
    """

    kt = np.atleast_1d(np.asarray(energy_scale_hz, dtype=float))
    u_max = np.sqrt(kt * 40.0 + abs(photon_hz - gap_difference_hz) + 10.0 * broadening_hz)
    frac = np.linspace(0.0, 1.0, int(nodes))
    u = u_max[:, None] * frac[None, :]
    detuning = u**2 + photon_hz - gap_difference_hz
    complex_term = (detuning + 1j * broadening_hz) ** -0.5
    # The broadening only regularises the square-root divergence at the
    # threshold.  Its Lorentzian tail must not open sub-barrier tunnelling,
    # which would contradict the absence of T1 bursts in strongly gap
    # engineered qubits (McEwen et al. 2024).
    integrand = (
        2.0 * np.where(detuning > 0.0, np.real(complex_term), 0.0) * np.exp(-(u**2) / kt[:, None])
    )
    integral = _TRAPEZOID(integrand, u, axis=1)
    return integral * np.sqrt(gap_mean_hz / (2.0 * math.pi * kt))


def excitation_photon_hz(params: BridgeParameters) -> float:
    """Kernel offset giving the declared excitation threshold.

    The relaxation kernel uses ``+f`` (threshold ``dDelta - hf``).  For
    excitation, ``0`` reproduces the threshold ``dDelta`` stated by Kurilovich
    et al., while ``-f`` reproduces ``dDelta + hf``.
    """

    return 0.0 if params.excitation_threshold == "paper" else -params.qubit_frequency_hz


def cutoff_cutoff_hz(times_s: np.ndarray, params: BridgeParameters) -> np.ndarray:
    """Upper cutoff of the hot-QP energy distribution, cooling as ``t^(-2/9)``.

    Phonon-emission cooling of the hot population (Kurilovich et al. App. F).
    Unlike a Boltzmann tail at one effective temperature, a cutoff removes the
    population above a threshold outright, which is what produces both the
    P1/T1 timescale separation and a sharp end to the T1 burst.
    """

    t = np.maximum(np.asarray(times_s, dtype=float), 1e-12)
    return params.initial_cutoff_hz * (1.0 + t / max(params.hot_cooling_time_s, 1e-12)) ** (-2.0 / 9.0)


def _cutoff_integral(
    cutoff_hz: np.ndarray,
    *,
    photon_hz: float,
    gap_difference_hz: float,
    broadening_hz: float,
    gap_mean_hz: float,
    spectral_index: float,
    nodes: int = 600,
) -> np.ndarray:
    """McEwen Eq. 1 integral with a normalised power-law-with-cutoff population.

    The QP energy density is ``n(E) = C E^(-1/2-p) E_c^p`` on ``[0, E_c]`` with
    ``C = (1/2 - p) / sqrt(E_c)``, replacing the BCS-times-Boltzmann density.
    """

    p = float(np.clip(spectral_index, 0.0, 0.45))
    cutoff = np.atleast_1d(np.asarray(cutoff_hz, dtype=float))
    frac = (np.arange(nodes) + 0.5) / nodes
    # u = sqrt(E) removes the E^{-1/2} endpoint singularity.
    u = np.sqrt(cutoff)[:, None] * frac[None, :]
    energy = u**2
    detuning = energy + photon_hz - gap_difference_hz
    kernel = np.where(detuning > 0.0, np.real((detuning + 1j * broadening_hz) ** -0.5), 0.0)
    weight = (energy / np.maximum(cutoff[:, None], 1e-300)) ** (-p)
    integrand = 2.0 * kernel * weight
    integral = _TRAPEZOID(integrand, u, axis=1)
    normalisation = (0.5 - p) * np.sqrt(gap_mean_hz / np.maximum(cutoff, 1e-300))
    return integral * normalisation


def tunnelling_rate_tables(
    energy_scale_hz: np.ndarray, params: BridgeParameters, platform: Platform
) -> tuple[np.ndarray, np.ndarray]:
    """Per-unit-``x_qp`` relaxation and excitation rates (Hz) at each energy."""

    f = params.qubit_frequency_hz
    energy = np.asarray(energy_scale_hz, dtype=float)
    if params.cooling_model == "cutoff_distribution":
        raise ValueError("use tunnelling_rates_for_times for the cutoff-distribution model")
    lower = max(float(np.min(energy)), 1.0)
    upper = max(float(np.max(energy)), lower * (1.0 + 1e-9))
    # Evaluate on a log grid and interpolate log-rates: the integrand is
    # smooth in log(kT) and direct evaluation per cycle would be wasteful.
    grid = np.geomspace(lower, upper, 192) if upper > lower * 1.000001 else np.array([lower])
    tables = []
    for photon in (f, excitation_photon_hz(params)):
        values = _tunnelling_integral(
            grid,
            photon_hz=photon,
            gap_difference_hz=platform.gap_difference_hz,
            broadening_hz=params.broadening_hz,
            gap_mean_hz=params.gap_mean_hz,
            nodes=4000,
        )
        values = np.maximum(values, 1e-300)
        if grid.size == 1:
            tables.append(np.full(energy.shape, values[0]))
        else:
            tables.append(np.exp(np.interp(np.log(energy), np.log(grid), np.log(values))))
    scale = params.tunnelling_prefactor * 2.0 * f
    return scale * tables[0], scale * tables[1]


def frequency_shift_coefficient(params: BridgeParameters, platform: Platform) -> float:
    """``a`` in ``delta_f/f = -a x_qp`` (Kurilovich et al. Eq. G1).

    Eq. G1 requires ``dDelta > hf``; for weakly engineered junctions the
    declared order-unity prior ``weak_gap_shift_coefficient`` is used.
    """

    f = params.qubit_frequency_hz
    dgap = platform.gap_difference_hz
    if dgap <= f:
        return float(params.weak_gap_shift_coefficient)
    two_delta = 2.0 * params.gap_mean_hz
    return float(
        0.25 + (math.sqrt(two_delta / (dgap - f)) + math.sqrt(two_delta / (dgap + f))) / (4 * math.pi)
    )


def exposure_windows_s(params: BridgeParameters, platform: Platform) -> tuple[float, float]:
    """Unrefocused phase exposure per cycle for (data, ancilla) qubits."""

    if platform.decoupling == "standard":
        return params.tau_data_standard_s, params.tau_anc_standard_s
    return params.tau_residual_echo_s, params.tau_residual_echo_s


def phase_flip_probabilities(
    delta_f_hz: np.ndarray, params: BridgeParameters, platform: Platform
) -> tuple[np.ndarray, np.ndarray]:
    """Per-cycle phase-flip probability for data and ancilla qubits."""

    if platform.decoupling == "echo" and params.echo_model == "power_law":
        q = np.clip(
            params.echo_residual_coefficient
            * (np.abs(np.asarray(delta_f_hz, dtype=float)) / 1.0e6)
            ** params.echo_residual_exponent,
            0.0,
            0.5,
        )
        return q, q
    tau_data, tau_anc = exposure_windows_s(params, platform)
    return (
        coherent_flip_probability(delta_f_hz, tau_data),
        coherent_flip_probability(delta_f_hz, tau_anc),
    )


# ---------------------------------------------------------------------------
# Pauli mapping
# ---------------------------------------------------------------------------


def twirled_pauli(
    gamma_total_hz: np.ndarray, phase_flip_probability: np.ndarray, cycle_time_s: float
) -> np.ndarray:
    """Pauli twirl of amplitude damping composed with a Z flip.

    Returns ``[..., 3]`` probabilities ``(pX, pY, pZ)``.
    """

    g = 1.0 - np.exp(-np.maximum(np.asarray(gamma_total_hz, dtype=float), 0.0) * cycle_time_s)
    px = g / 4.0
    pz_ad = (2.0 - g - 2.0 * np.sqrt(np.clip(1.0 - g, 0.0, 1.0))) / 4.0
    q = np.clip(np.asarray(phase_flip_probability, dtype=float), 0.0, 0.5)
    pi = 1.0 - 2.0 * px - pz_ad
    out_x = px * (1.0 - q) + px * q
    out_y = out_x
    out_z = pz_ad * (1.0 - q) + pi * q
    stacked = np.stack([out_x, out_y, out_z], axis=-1)
    return np.clip(stacked, 0.0, 1.0)


def coherent_flip_probability(delta_f_hz: np.ndarray, exposure_s: float) -> np.ndarray:
    return np.sin(math.pi * np.asarray(delta_f_hz, dtype=float) * float(exposure_s)) ** 2


# These rates are a pure function of (times, params, platform): they do NOT depend on
# the impact position, the gap mask or the traps.  A campaign therefore recomputes the
# same two tables once per design per event -- 7168 identical evaluations for a 28-design,
# 128-event, 2-basis run, at ~0.3 s each.  Memoising returns the same numbers bit for bit
# (callers get copies, so no caller can alias or mutate a cached table).
_RATE_TABLE_CACHE: dict[Any, tuple[np.ndarray, np.ndarray]] = {}
_RATE_TABLE_CACHE_LIMIT = 64
_RATE_TABLE_GRID_CYCLES = 0


def configure_rate_table_cache(max_cycles: int = 0, *, max_entries: int = 64) -> None:
    """Size a process-local exact cache for a fixed-cycle campaign.

    Only cutoff-distribution tables can share prefixes: their quadrature is
    independent for every time. Other cooling models retain their original
    interpolation domain. Arbitrary time grids also retain their original path.
    """
    global _RATE_TABLE_CACHE_LIMIT, _RATE_TABLE_GRID_CYCLES
    if max_cycles < 0 or max_entries < 1:
        raise ValueError("Cache cycles must be nonnegative and entries positive")
    _RATE_TABLE_GRID_CYCLES = int(max_cycles)
    _RATE_TABLE_CACHE_LIMIT = int(max_entries)
    _RATE_TABLE_CACHE.clear()


def _rate_cache_key(times_s: Any, params: BridgeParameters, platform: Platform) -> Any:
    arr = np.ascontiguousarray(np.asarray(times_s, dtype=float))
    return (arr.shape, arr.tobytes(), params, platform)


def tunnelling_rates_for_times(
    times_s: np.ndarray, params: BridgeParameters, platform: Platform
) -> tuple[np.ndarray, np.ndarray]:
    """Per-unit-``x_qp`` relaxation and excitation rates at each time.

    For the V1 models this is the effective-temperature table; for V2 the hot
    population uses the cutoff distribution and the remaining cold population
    keeps the Boltzmann floor.

    Memoised on ``(times_s, params, platform)``; configured cutoff campaigns
    share exactly matching prefixes of a full cycle grid. The returned arrays
    never alias the cache, so callers cannot change subsequent results.
    """

    requested_times = np.asarray(times_s, dtype=float)
    prefix_length = None
    if (params.cooling_model == "cutoff_distribution"
            and requested_times.ndim == 1
            and 0 < requested_times.size <= _RATE_TABLE_GRID_CYCLES):
        full_grid = cycle_grid(_RATE_TABLE_GRID_CYCLES, params.cycle_time_s)
        if np.array_equal(requested_times, full_grid[:requested_times.size]):
            prefix_length = requested_times.size
            times_s = full_grid
    try:
        key = _rate_cache_key(times_s, params, platform)
    except TypeError:  # pragma: no cover - unhashable params/platform
        key = None
    if key is not None:
        hit = _RATE_TABLE_CACHE.get(key)
        if hit is not None:
            return hit[0][:prefix_length].copy(), hit[1][:prefix_length].copy()

    down, up = _tunnelling_rates_for_times_uncached(times_s, params, platform)

    if key is not None:
        if len(_RATE_TABLE_CACHE) >= _RATE_TABLE_CACHE_LIMIT:
            _RATE_TABLE_CACHE.clear()
        _RATE_TABLE_CACHE[key] = (np.array(down, copy=True), np.array(up, copy=True))
    return down[:prefix_length], up[:prefix_length]


def _tunnelling_rates_for_times_uncached(
    times_s: np.ndarray, params: BridgeParameters, platform: Platform
) -> tuple[np.ndarray, np.ndarray]:
    if params.cooling_model != "cutoff_distribution":
        energy = qp_energy_scale_hz(times_s, params, platform)
        return tunnelling_rate_tables(energy, params, platform)
    f = params.qubit_frequency_hz
    scale = params.tunnelling_prefactor * 2.0 * f
    cutoff = cutoff_cutoff_hz(times_s, params)
    cold = np.full(np.shape(times_s), float(params.cold_qp_energy_hz))
    hot = float(np.clip(params.hot_fraction, 0.0, 1.0))
    out = []
    for photon in (f, excitation_photon_hz(params)):
        hot_part = _cutoff_integral(
            cutoff, photon_hz=photon, gap_difference_hz=platform.gap_difference_hz,
            broadening_hz=params.broadening_hz, gap_mean_hz=params.gap_mean_hz,
            spectral_index=params.spectral_index,
        )
        cold_part = _tunnelling_integral(
            cold, photon_hz=photon, gap_difference_hz=platform.gap_difference_hz,
            broadening_hz=params.broadening_hz, gap_mean_hz=params.gap_mean_hz, nodes=1200,
        )
        out.append(scale * (hot * np.maximum(hot_part, 0.0) + (1.0 - hot) * np.maximum(cold_part, 0.0)))
    return out[0], out[1]


@dataclass(frozen=True)
class EventChannels:
    """Per-cycle channels for one impact: data/ancilla ``[cycle, site, 3]``."""

    cycle_times_s: np.ndarray
    x_qp: np.ndarray  # [cycle, site]
    delta_f_hz: np.ndarray  # [cycle, site]
    gamma_down_hz: np.ndarray  # [cycle, site]
    pauli_data: np.ndarray  # [cycle, site, 3]
    pauli_ancilla: np.ndarray  # [cycle, site, 3]


def cycle_grid(max_cycles: int, cycle_time_s: float) -> np.ndarray:
    return (np.arange(int(max_cycles), dtype=float) + 0.5) * float(cycle_time_s)


def channels_from_initial_density(
    x0: np.ndarray,
    times_s: np.ndarray,
    params: BridgeParameters,
    platform: Platform,
) -> EventChannels:
    """Map initial per-site QP density to per-cycle Pauli channels."""

    x = qp_density_with_generation(x0, times_s, params)
    down_per_x, up_per_x = tunnelling_rates_for_times(times_s, params, platform)
    gamma_down = x * down_per_x[:, None]
    gamma_up = x * up_per_x[:, None]
    shift = -frequency_shift_coefficient(params, platform) * params.qubit_frequency_hz * x
    total = gamma_down + gamma_up
    q_data, q_anc = phase_flip_probabilities(shift, params, platform)
    data = twirled_pauli(total, q_data, params.cycle_time_s)
    anc = twirled_pauli(total, q_anc, params.cycle_time_s)
    return EventChannels(
        cycle_times_s=np.asarray(times_s, dtype=float),
        x_qp=x,
        delta_f_hz=shift,
        gamma_down_hz=gamma_down,
        pauli_data=data,
        pauli_ancilla=anc,
    )


def channels_from_site_design(
    x0: np.ndarray,
    times_s: np.ndarray,
    params: BridgeParameters,
    *,
    gap_difference_hz: np.ndarray,
    trapping_hz: np.ndarray,
    decoupling: str = "standard",
) -> EventChannels:
    """Channels when gap engineering and quasiparticle traps vary across the patch.

    ``gap_difference_hz`` and ``trapping_hz`` are per-site arrays.  Gap
    engineering sets the tunnelling thresholds (and hence the relaxation and
    excitation rates) and enters the frequency-shift coefficient through
    Eq. (G1); traps set the local quasiparticle decay.  The two act on different
    parts of the channel, which is what lets this actuator rotate the Pauli
    structure instead of only rescaling it.
    """

    gaps = np.asarray(gap_difference_hz, dtype=float)
    traps = np.asarray(trapping_hz, dtype=float)
    x = qp_density_with_generation(x0, times_s, params, trapping_hz=traps)
    down = np.zeros_like(x)
    up = np.zeros_like(x)
    shift_coefficients = np.zeros(gaps.shape, dtype=float)
    for value in np.unique(gaps):
        platform = Platform(f"gap_{value:.3g}", float(value), decoupling)
        down_per_x, up_per_x = tunnelling_rates_for_times(times_s, params, platform)
        mask = gaps == value
        down[:, mask] = x[:, mask] * down_per_x[:, None]
        up[:, mask] = x[:, mask] * up_per_x[:, None]
        shift_coefficients[mask] = frequency_shift_coefficient(params, platform)
    shift = -shift_coefficients[None, :] * params.qubit_frequency_hz * x
    total = down + up
    probe = Platform("probe", float(np.max(gaps)), decoupling)
    q_data, q_anc = phase_flip_probabilities(shift, params, probe)
    return EventChannels(
        cycle_times_s=np.asarray(times_s, dtype=float),
        x_qp=x,
        delta_f_hz=shift,
        gamma_down_hz=down,
        pauli_data=twirled_pauli(total, q_data, params.cycle_time_s),
        pauli_ancilla=twirled_pauli(total, q_anc, params.cycle_time_s),
    )


# ---------------------------------------------------------------------------
# Repetition-code injection response (calibration of decoupling windows)
# ---------------------------------------------------------------------------


def rep_code_detection(
    shift_hz: float, *, tau_data_s: float, tau_anc_s: float, baseline: float
) -> float:
    """Bulk X-basis repetition-code detection probability under a uniform shift.

    A detector compares consecutive ancilla outcomes: it flips on an odd number
    of phase flips on its two data qubits during the cycle and on the ancilla
    readout in each of the two rounds.
    """

    pd = float(coherent_flip_probability(shift_hz, tau_data_s))
    pa = float(coherent_flip_probability(shift_hz, tau_anc_s))
    parity = (1.0 - 2.0 * baseline) * (1.0 - 2.0 * pd) ** 2 * (1.0 - 2.0 * pa) ** 2
    return 0.5 * (1.0 - parity)


def rep_code_detection_from_flips(pd: float, pa: float, baseline: float) -> float:
    parity = (1.0 - 2.0 * baseline) * (1.0 - 2.0 * pd) ** 2 * (1.0 - 2.0 * pa) ** 2
    return 0.5 * (1.0 - parity)


def echo_rise(shift_hz: float, params: BridgeParameters) -> float:
    platform = Platform("echo_probe", STRONG_GAP_DIFFERENCE_HZ, "echo")
    qd, qa = phase_flip_probabilities(np.array(shift_hz), params, platform)
    base = params.rep_code_baseline_detection
    return rep_code_detection_from_flips(float(qd), float(qa), base) - base


def _bisect(func, lower: float, upper: float, *, iterations: int = 80) -> float:
    f_lower = func(lower)
    f_upper = func(upper)
    if f_lower * f_upper > 0.0:
        raise ValueError("calibration target not bracketed")
    for _ in range(int(iterations)):
        middle = 0.5 * (lower + upper)
        f_middle = func(middle)
        if f_lower * f_middle <= 0.0:
            upper, f_upper = middle, f_middle
        else:
            lower, f_lower = middle, f_middle
    return 0.5 * (lower + upper)


def calibrate_decoupling(
    params: BridgeParameters, targets: Mapping[str, Any]
) -> BridgeParameters:
    """Solve decoupling windows from the Kurilovich injection experiment.

    * ancilla window from the circuit (ii) detection maximum at ``|df|``
      (``p_a = 1/2``  =>  ``tau = 1/(4 df)``);
    * data window from the circuit (i) rise at 1 MHz;
    * residual echo window from the circuit (iii) rise at 1 MHz.
    """

    peak_shift = float(targets["circuit_ii_detection_maximum_shift_hz"])
    tau_anc = 1.0 / (4.0 * peak_shift)
    base = params.rep_code_baseline_detection
    shift = float(targets["injection_shift_hz"])
    rise_standard = float(targets["circuit_i_rise"])
    rise_echo = float(targets["circuit_iii_rise"])

    def standard(tau_data: float) -> float:
        return (
            rep_code_detection(shift, tau_data_s=tau_data, tau_anc_s=tau_anc, baseline=base)
            - base
            - rise_standard
        )

    def echo(tau: float) -> float:
        return (
            rep_code_detection(shift, tau_data_s=tau, tau_anc_s=tau, baseline=base)
            - base
            - rise_echo
        )

    upper = 1.0 / (4.0 * shift)
    tau_data = _bisect(standard, 0.0, upper)
    tau_echo = _bisect(echo, 0.0, upper)
    calibrated = replace(
        params,
        tau_anc_standard_s=float(tau_anc),
        tau_data_standard_s=float(tau_data),
        tau_residual_echo_s=float(tau_echo),
    )
    if params.echo_model != "power_law":
        return calibrated
    second_shift = float(targets["second_injection_shift_hz"])
    second_rise = float(targets["circuit_iii_second_rise"])

    def coefficient_for(exponent: float) -> float:
        trial = replace(calibrated, echo_residual_exponent=exponent)
        return _bisect(
            lambda c: echo_rise(shift, replace(trial, echo_residual_coefficient=c)) - rise_echo,
            0.0,
            0.5 / max((shift / 1.0e6) ** exponent, 1e-12),
        )

    def mismatch(exponent: float) -> float:
        trial = replace(
            calibrated,
            echo_residual_exponent=exponent,
            echo_residual_coefficient=coefficient_for(exponent),
        )
        return echo_rise(second_shift, trial) - second_rise

    exponent = _bisect(mismatch, 0.1, 4.0)
    return replace(
        calibrated,
        echo_residual_exponent=float(exponent),
        echo_residual_coefficient=float(coefficient_for(exponent)),
    )


__all__ = [
    "AbsorberDesign",
    "BRIDGE_VERSION",
    "BridgeParameters",
    "ChipGeometry",
    "EventChannels",
    "K_B_OVER_H_HZ_PER_K",
    "Platform",
    "STRONG_GAP_DIFFERENCE_HZ",
    "WEAK_GAP_DIFFERENCE_HZ",
    "calibrate_decoupling",
    "channels_from_initial_density",
    "channels_from_site_design",
    "coherent_flip_probability",
    "cycle_grid",
    "exposure_windows_s",
    "frequency_shift_coefficient",
    "integrated_phonon_delivery",
    "loss_field_hz",
    "echo_rise",
    "phase_flip_probabilities",
    "cutoff_cutoff_hz",
    "qp_density_after_impulse",
    "qp_density_with_generation",
    "qp_energy_scale_hz",
    "rep_code_detection",
    "time_resolved_phonon_density",
    "tunnelling_rate_tables",
    "tunnelling_rates_for_times",
    "twirled_pauli",
]
