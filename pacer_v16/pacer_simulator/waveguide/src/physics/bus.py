"""Metamaterial bus (CROW/PCW) tight-binding helpers."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Mapping, Sequence

import numpy as np

from .chiral import directional_link_ops


def _validate_positive(name: str, value: float) -> None:
    if value < 0:
        raise ValueError(f"{name} must be non-negative; got {value!r}")


@dataclass(frozen=True)
class CROWBus:
    """Finite CROW/PCW chain with optional weak disorder."""

    omega0_hz: float
    Jb_hz: float
    n_cells: int
    kappa_int_hz: float
    kappa_c_left_hz: float
    kappa_c_right_hz: float
    d_omega_rms_hz: float = 0.0
    d_Jb_rms_hz: float = 0.0
    seed: int | None = None

    def __post_init__(self) -> None:  # pragma: no cover - dataclass hook
        if self.n_cells <= 0:
            raise ValueError("n_cells must be positive")
        for name in (
            "omega0_hz",
            "Jb_hz",
            "kappa_int_hz",
            "kappa_c_left_hz",
            "kappa_c_right_hz",
            "d_omega_rms_hz",
            "d_Jb_rms_hz",
        ):
            _validate_positive(name, getattr(self, name))

    @property
    def n(self) -> int:
        """Return the number of resonator cells."""

        return self.n_cells

    def _rng(self) -> np.random.Generator:
        seed = self.seed if self.seed is not None else 0
        return np.random.default_rng(seed)

    @lru_cache(maxsize=None)
    def _site_disorder(self) -> np.ndarray:
        if self.d_omega_rms_hz <= 0:
            return np.zeros(self.n, dtype=float)
        rng = self._rng()
        return rng.normal(scale=self.d_omega_rms_hz, size=self.n)

    @lru_cache(maxsize=None)
    def _bond_disorder(self) -> np.ndarray:
        if self.d_Jb_rms_hz <= 0:
            return np.zeros(self.n - 1, dtype=float)
        rng = self._rng()
        return rng.normal(scale=self.d_Jb_rms_hz, size=self.n - 1)

    def site_frequencies(self) -> np.ndarray:
        """Return on-site frequencies (including internal loss)."""

        return self.omega0_hz + self._site_disorder()

    def tight_binding_h(self) -> np.ndarray:
        """Return non-Hermitian tight-binding generator for the bus."""

        n = self.n
        h = np.zeros((n, n), dtype=np.complex128)
        onsite = self.site_frequencies() - 1j * self.kappa_int_hz / 2.0
        np.fill_diagonal(h, onsite)
        bonds = self.Jb_hz + self._bond_disorder()
        for i in range(n - 1):
            j_val = bonds[i]
            h[i, i + 1] = j_val
            h[i + 1, i] = j_val
        h[0, 0] -= 1j * self.kappa_c_left_hz / 2.0
        h[-1, -1] -= 1j * self.kappa_c_right_hz / 2.0
        return h

    def green(self, omega_hz: float) -> np.ndarray:
        """Return (omega * I - H)^-1 for the bus."""

        if not np.isfinite(omega_hz):
            raise ValueError("omega_hz must be finite")
        h = self.tight_binding_h()
        eye = np.eye(self.n, dtype=np.complex128)
        z = (omega_hz + 0.0j) * eye - h
        return np.linalg.inv(z)

    def dispersion(self) -> np.ndarray:
        """Return eigenfrequencies of the closed bus (no ports)."""

        h = self.tight_binding_h().copy()
        h[0, 0] += 1j * self.kappa_c_left_hz / 2.0
        h[-1, -1] += 1j * self.kappa_c_right_hz / 2.0
        evals = np.linalg.eigvals(h)
        idx = np.argsort(evals.real)
        return evals[idx]

    def analytic_band(self, m_values: Iterable[int] | None = None) -> np.ndarray:
        """Return analytic tight-binding band for comparison."""

        if m_values is None:
            m_values = range(1, self.n + 1)
        m_arr = np.array(list(m_values), dtype=float)
        return self.omega0_hz + 2.0 * self.Jb_hz * np.cos(m_arr * np.pi / (self.n + 1))


@dataclass(frozen=True)
class BusQubit:
    """Qubit coupled to a specific bus site."""

    qubit_id: str
    site: int
    g_hz: float
    omega_q_hz: float

    def __post_init__(self) -> None:  # pragma: no cover - dataclass hook
        if not isinstance(self.qubit_id, str) or not self.qubit_id:
            raise ValueError("qubit_id must be non-empty string")
        if self.site < 0:
            raise ValueError("site must be non-negative")
        _validate_positive("g_hz", self.g_hz)
        _validate_positive("omega_q_hz", self.omega_q_hz)

    def dispersive_shift(self, omega_site_hz: float) -> float:
        """Return dispersive chi = g^2 / (omega_q - omega_site)."""

        delta = self.omega_q_hz - omega_site_hz
        if delta == 0:
            raise ValueError("qubit and site must be detuned (delta cannot be zero)")
        return (self.g_hz ** 2) / delta



def add_directional_taps(
    H_bus: np.ndarray,
    collapse_ops: Iterable[np.ndarray],
    taps: Sequence[Mapping[str, object]] | None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Apply directional tap configurations to a bus Hamiltonian.

    Parameters
    ----------
    H_bus
        Base tight-binding generator in Hz (square array).
    collapse_ops
        Existing collapse operators (copied before augmentation).
    taps
        Sequence of mappings with keys ``i``, ``j``, ``J_hz``, ``theta_rad``,
        ``Gamma_hz``, ``phi_rad`` describing each tap. Indices are 0-based.
    """

    H = np.array(H_bus, dtype=np.complex128, copy=True)
    ops = [np.array(L, dtype=np.complex128, copy=True) for L in collapse_ops]
    if not taps:
        return H, ops

    n, m = H.shape
    if n != m:
        raise ValueError("H_bus must be square")

    for entry in taps:
        if entry is None:
            continue
        if not isinstance(entry, Mapping):
            raise TypeError("tap entries must be mappings")
        try:
            idx_i = int(entry["i"])
            idx_j = int(entry["j"])
        except KeyError as exc:
            raise KeyError(f"directional tap missing index key: {exc.args[0]}") from exc
        H_add, new_ops = directional_link_ops(
            n,
            i=idx_i,
            j=idx_j,
            J_hz=float(entry.get("J_hz", entry.get("J", 0.0))),
            theta_rad=float(entry.get("theta_rad", 0.0)),
            Gamma_hz=float(entry.get("Gamma_hz", entry.get("Gamma", 0.0))),
            phi_rad=float(entry.get("phi_rad", 0.0)),
        )
        H = H + H_add
        ops.extend(new_ops)
    return H, ops
