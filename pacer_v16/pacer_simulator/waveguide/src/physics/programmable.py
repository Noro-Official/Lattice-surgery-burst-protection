"""Programmable bus primitives (SQUID cells + Floquet modulation)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Mapping, Sequence

import numpy as np

from .bus import CROWBus
from .floquet import mini_gap_first_order


def _validate_non_negative(name: str, value: float) -> None:
    if value < 0.0:
        raise ValueError(f"{name} must be non-negative; got {value!r}")


@dataclass(slots=True)
class SquidCell:
    """SQUID-loaded resonator/coupler with flux-programmable response."""

    J0_hz: float
    omega0_hz: float
    phi_bias: float
    kappa_int_hz: float

    def __post_init__(self) -> None:  # pragma: no cover - dataclass hook
        for name, value in (
            ("J0_hz", self.J0_hz),
            ("omega0_hz", self.omega0_hz),
            ("phi_bias", self.phi_bias),
            ("kappa_int_hz", self.kappa_int_hz),
        ):
            if name == "phi_bias":
                continue
            _validate_non_negative(name, float(value))
        if not np.isfinite(self.phi_bias):
            raise ValueError("phi_bias must be finite")

    def _cos_term(self) -> float:
        cos_val = np.cos(np.pi * float(self.phi_bias))
        return float(np.sqrt(abs(cos_val)))

    def J_hz(self) -> float:
        """Return the programmed coupling rate (Hz)."""

        return float(self.J0_hz) * self._cos_term()

    def omega_hz(self) -> float:
        """Return the programmed on-site frequency (Hz)."""

        return float(self.omega0_hz) * self._cos_term()


@dataclass(slots=True)
class FloquetSection:
    """Floquet modulation limits for a programmable section."""

    deltaJ_hz_max: float
    Omega_hz_grid: Sequence[float]
    duty_cycle: float = 1.0

    def __post_init__(self) -> None:  # pragma: no cover - dataclass hook
        _validate_non_negative("deltaJ_hz_max", float(self.deltaJ_hz_max))
        if self.duty_cycle <= 0 or self.duty_cycle > 1.0:
            raise ValueError("duty_cycle must lie in (0, 1]")
        if not self.Omega_hz_grid:
            raise ValueError("Omega_hz_grid must be non-empty")
        for omega in self.Omega_hz_grid:
            if omega <= 0:
                raise ValueError("Floquet frequency grid must be positive")


@dataclass(slots=True)
class ProgrammableSection:
    """Configuration for a contiguous programmable region on the bus."""

    section_id: str
    start_site: int
    n_cells: int
    kind: str
    J0_hz: float
    omega0_hz: float
    phi_limits: Sequence[float]
    kappa_int_hz: float
    floquet: FloquetSection | None = None
    _phi_min: float = field(init=False, repr=False)
    _phi_max: float = field(init=False, repr=False)

    def __post_init__(self) -> None:  # pragma: no cover - dataclass hook
        if not self.section_id:
            raise ValueError("section_id must be a non-empty string")
        if self.start_site < 0:
            raise ValueError("start_site must be non-negative")
        if self.n_cells <= 0:
            raise ValueError("n_cells must be positive")
        _validate_non_negative("J0_hz", float(self.J0_hz))
        _validate_non_negative("omega0_hz", float(self.omega0_hz))
        _validate_non_negative("kappa_int_hz", float(self.kappa_int_hz))
        if len(self.phi_limits) != 2:
            raise ValueError("phi_limits must be a [min, max] pair")
        self._phi_min = float(min(self.phi_limits))
        self._phi_max = float(max(self.phi_limits))
        if self._phi_min < 0.0:
            raise ValueError("phi limits must be >= 0")
        if self._phi_max <= self._phi_min:
            raise ValueError("phi_max must exceed phi_min")

    @property
    def phi_min(self) -> float:
        return self._phi_min

    @property
    def phi_max(self) -> float:
        return self._phi_max

    def clamp_phi(self, value: float) -> float:
        return float(np.clip(value, self._phi_min, self._phi_max))

    def make_cell(self, phi: float) -> SquidCell:
        return SquidCell(
            J0_hz=self.J0_hz,
            omega0_hz=self.omega0_hz,
            phi_bias=float(phi),
            kappa_int_hz=self.kappa_int_hz,
        )


class ProgBus:
    """Piecewise programmable bus built on top of a :class:`CROWBus`."""

    def __init__(self, base: CROWBus, sections: Sequence[ProgrammableSection]):
        if not isinstance(base, CROWBus):
            raise TypeError("base must be a CROWBus instance")
        self._base = base
        self._sections: Dict[str, ProgrammableSection] = {}
        self._phi_state: Dict[str, float] = {}
        self._floquet_state: Dict[str, tuple[float, float | None]] = {}
        occupied: set[int] = set()
        for section in sections:
            if section.section_id in self._sections:
                raise ValueError(f"duplicate programmable section {section.section_id!r}")
            end = section.start_site + section.n_cells
            if end > base.n:
                raise ValueError(
                    f"section {section.section_id} exceeds bus length ({end} > {base.n})"
                )
            for idx in range(section.start_site, end):
                if idx in occupied:
                    raise ValueError("programmable sections may not overlap")
                occupied.add(idx)
            self._sections[section.section_id] = section
            self._phi_state[section.section_id] = section.phi_min
            self._floquet_state[section.section_id] = (0.0, None)

    # ------------------------------------------------------------------
    # Accessors / state management
    # ------------------------------------------------------------------
    @property
    def base(self) -> CROWBus:
        return self._base

    @property
    def section_ids(self) -> Sequence[str]:
        return tuple(sorted(self._sections))

    def section_config(self, section_id: str) -> ProgrammableSection:
        return self._sections[section_id]

    def phi_biases(self) -> Dict[str, float]:
        return {key: float(val) for key, val in self._phi_state.items()}

    def set_phi(self, section_id: str, value: float) -> None:
        section = self._sections[section_id]
        clamped = section.clamp_phi(float(value))
        self._phi_state[section_id] = clamped

    def set_floquet(self, section_id: str, deltaJ_hz: float, Omega_hz: float | None) -> None:
        section = self._sections[section_id]
        if section.floquet is None:
            if deltaJ_hz not in (0.0, -0.0) or Omega_hz not in (None, 0.0):
                raise ValueError(f"section {section_id} does not support Floquet modulation")
            self._floquet_state[section_id] = (0.0, None)
            return
        if abs(deltaJ_hz) > section.floquet.deltaJ_hz_max + 1e-9:
            raise ValueError("deltaJ exceeds configured maximum")
        if Omega_hz is not None and Omega_hz <= 0:
            raise ValueError("Omega_hz must be positive when provided")
        self._floquet_state[section_id] = (float(deltaJ_hz), float(Omega_hz) if Omega_hz is not None else None)

    def floquet_settings(self) -> Dict[str, tuple[float, float | None]]:
        return {key: val for key, val in self._floquet_state.items()}

    # ------------------------------------------------------------------
    # Hamiltonian assembly helpers
    # ------------------------------------------------------------------
    def _section_slice(self, section: ProgrammableSection) -> slice:
        start = section.start_site
        return slice(start, start + section.n_cells)

    def _site_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        base = self._base
        n = base.n
        omega = np.full(n, base.omega0_hz, dtype=float)
        kappa = np.full(n, base.kappa_int_hz, dtype=float)
        bonds = np.full(n - 1, base.Jb_hz, dtype=float)
        for section_id, section in self._sections.items():
            phi = self._phi_state[section_id]
            cell = section.make_cell(phi)
            sl = self._section_slice(section)
            omega[sl] = cell.omega_hz()
            kappa[sl] = section.kappa_int_hz
            bond_val = cell.J_hz()
            # Update bonds adjacent to the section.  We keep things simple and
            # apply the same programmed coupling to internal bonds.
            start = section.start_site
            end = start + section.n_cells
            for idx in range(start, min(end, n - 1)):
                bonds[idx] = bond_val
            if start > 0:
                bonds[start - 1] = bond_val
            if end - 1 < n - 1:
                bonds[end - 1] = bond_val
            deltaJ, _ = self._floquet_state.get(section_id, (0.0, None))
            if section.floquet is not None and deltaJ:
                duty = section.floquet.duty_cycle
                bonds[start : min(end, n - 1)] += duty * deltaJ
                if start > 0:
                    bonds[start - 1] += duty * deltaJ
                if end - 1 < n - 1:
                    bonds[end - 1] += duty * deltaJ
        return omega, kappa, bonds

    def tight_binding_h(self) -> np.ndarray:
        base = self._base
        n = base.n
        omega, kappa, bonds = self._site_arrays()
        h = np.zeros((n, n), dtype=np.complex128)
        onsite = omega - 0.5j * kappa
        np.fill_diagonal(h, onsite)
        for idx in range(n - 1):
            j_val = bonds[idx]
            h[idx, idx + 1] = j_val
            h[idx + 1, idx] = j_val
        h[0, 0] -= 0.5j * base.kappa_c_left_hz
        h[-1, -1] -= 0.5j * base.kappa_c_right_hz
        return h

    def green(self, omega_hz: float) -> np.ndarray:
        if not np.isfinite(omega_hz):
            raise ValueError("omega_hz must be finite")
        h = self.tight_binding_h()
        eye = np.eye(h.shape[0], dtype=np.complex128)
        z = (omega_hz + 0.0j) * eye - h
        return np.linalg.inv(z)

    def s21(self, omega_hz: float) -> complex:
        g = self.green(omega_hz)
        coupling = np.sqrt(self._base.kappa_c_left_hz * self._base.kappa_c_right_hz)
        return coupling * g[-1, 0]

    def green_jacobian_phi(self, section_id: str, omega_hz: float, step: float = 1e-4) -> np.ndarray:
        phi0 = self._phi_state[section_id]
        section = self._sections[section_id]
        step = float(step)
        if step <= 0:
            raise ValueError("step must be positive")
        hi = section.clamp_phi(phi0 + step)
        lo = section.clamp_phi(phi0 - step)
        self._phi_state[section_id] = hi
        g_hi = self.green(omega_hz)
        self._phi_state[section_id] = lo
        g_lo = self.green(omega_hz)
        self._phi_state[section_id] = phi0
        delta = hi - lo
        if delta == 0:
            return np.zeros_like(g_hi)
        return (g_hi - g_lo) / delta

    def mini_gap_estimate(self, section_id: str, participation: float = 1.0) -> float:
        deltaJ, _ = self._floquet_state.get(section_id, (0.0, None))
        return mini_gap_first_order(deltaJ, participation=participation)


def _parse_base_config(base_cfg: Mapping[str, object]) -> CROWBus:
    ports = (base_cfg.get("ports", {}) or {}) if isinstance(base_cfg.get("ports"), Mapping) else {}
    left = (ports.get("left", {}) or {}) if isinstance(ports, Mapping) else {}
    right = (ports.get("right", {}) or {}) if isinstance(ports, Mapping) else {}
    return CROWBus(
        omega0_hz=float(base_cfg.get("omega0_hz", 5.0e9)),
        Jb_hz=float(base_cfg.get("Jb_hz", 50e6)),
        n_cells=int(base_cfg.get("n_cells", base_cfg.get("cells", 32))),
        kappa_int_hz=float(base_cfg.get("kappa_int_hz", 0.0)),
        kappa_c_left_hz=float((left or {}).get("kappa_c_hz", 0.0)),
        kappa_c_right_hz=float((right or {}).get("kappa_c_hz", 0.0)),
        d_omega_rms_hz=float((base_cfg.get("disorder", {}) or {}).get("d_omega_rms_hz", 0.0)),
        d_Jb_rms_hz=float((base_cfg.get("disorder", {}) or {}).get("d_Jb_rms_hz", 0.0)),
        seed=int((base_cfg.get("debug", {}) or {}).get("seed", 0)),
    )


def _parse_section_config(section_cfg: Mapping[str, object]) -> ProgrammableSection:
    floquet_cfg = section_cfg.get("floquet")
    floquet = None
    if isinstance(floquet_cfg, Mapping):
        floquet = FloquetSection(
            deltaJ_hz_max=float(floquet_cfg.get("deltaJ_hz_max", 0.0)),
            Omega_hz_grid=list(floquet_cfg.get("Omega_hz_grid", []) or []),
            duty_cycle=float(floquet_cfg.get("duty_cycle", 1.0)),
        )
    return ProgrammableSection(
        section_id=str(section_cfg.get("id")),
        start_site=int(section_cfg.get("start_site", 0)),
        n_cells=int(section_cfg.get("n_cells", 1)),
        kind=str(section_cfg.get("kind", "squid_coupler")),
        J0_hz=float(section_cfg.get("J0_hz", section_cfg.get("Jb_hz", 0.0))),
        omega0_hz=float(section_cfg.get("omega0_hz", 0.0)),
        phi_limits=list(section_cfg.get("phi_limits", [0.0, 0.0]) or [0.0, 0.0]),
        kappa_int_hz=float(section_cfg.get("kappa_int_hz", 0.0)),
        floquet=floquet,
    )


def assemble_prog_bus(base: CROWBus | Mapping[str, object], sections: Iterable[Mapping[str, object] | ProgrammableSection]) -> ProgBus:
    """Build a :class:`ProgBus` from config dictionaries or structured objects."""

    if isinstance(base, CROWBus):
        bus = base
    elif isinstance(base, Mapping):
        bus = _parse_base_config(base)
    else:  # pragma: no cover - defensive branch
        raise TypeError("base must be a CROWBus or mapping")

    parsed_sections = []
    for section in sections:
        if isinstance(section, ProgrammableSection):
            parsed_sections.append(section)
        elif isinstance(section, Mapping):
            parsed_sections.append(_parse_section_config(section))
        else:
            raise TypeError("sections must contain mappings or ProgrammableSection objects")
    return ProgBus(bus, parsed_sections)


__all__ = [
    "SquidCell",
    "FloquetSection",
    "ProgrammableSection",
    "ProgBus",
    "assemble_prog_bus",
]
