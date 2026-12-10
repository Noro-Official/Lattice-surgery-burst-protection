"""Open-system helpers enforcing Hz-only conventions for generators.

Purpose
- Provide a single, auditable conversion from effective Hamiltonians (Hz) to
  time-evolution generators (1/s) while keeping loss rates in Hz.
- Avoid accidental 2π scaling of decay rates when H_eff encodes loss on its diagonal.
"""

from __future__ import annotations

from typing import Tuple
import math

import numpy as np  # type: ignore

_TWO_PI = 2.0 * math.pi


def generator_from_heff_hz(Heff_hz: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (G, gamma_diag_hz) for H_eff expressed in Hz.

    Assumptions
    ----------
    - ``Heff_hz`` uses Hz units for coherent terms.
    - Diagonal imaginary entries encode losses as ``-i * (gamma/2)`` in Hz.
    - Off-diagonal anti-Hermitian components are treated as part of coherent dynamics.

    Returns
    -------
    G : np.ndarray
        Generator in 1/s: ``G = -i 2π H_coherent - 0.5 Γ``.
    gamma_diag_hz : np.ndarray
        Inferred diagonal loss rates in Hz (length N).
    """
    Heff = np.asarray(Heff_hz, dtype=np.complex128)
    if Heff.ndim != 2 or Heff.shape[0] != Heff.shape[1]:
        raise ValueError("Heff_hz must be a square matrix")

    diag_im = np.imag(np.diag(Heff))
    gamma_diag = -2.0 * diag_im
    gamma_diag = np.where(np.isfinite(gamma_diag), gamma_diag, 0.0)
    gamma_diag = np.maximum(gamma_diag, 0.0)
    gamma = np.diag(gamma_diag.astype(float))

    H_coherent = Heff + 0.5j * gamma
    G = (-1j * _TWO_PI * H_coherent) - 0.5 * gamma
    return G, gamma_diag.astype(float)


__all__ = ["generator_from_heff_hz"]
