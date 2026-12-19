"""Directional emitter node (DEN) primitives.

The model here is intentionally lightweight: a two-qubit molecule coupled to a
single bus tap that supports left- and right-propagating continua.  We restrict
ourselves to the single-excitation manifold (|eg>, |ge>) so downstream engines
can stitch the DEN into larger Lindblad simulations without inflating the local
Hilbert space.  All frequencies/rates are expressed in Hz as per repository
conventions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence, Tuple, Union

import math

try:  # Optional dependency
    import numpy as _np  # type: ignore
except ModuleNotFoundError:  # pragma: no cover - exercised in lite envs
    _np = None

ComplexPair = Tuple[complex, complex]
RatePair = Tuple[float, float]
ArrayLike = Union[ComplexPair, "_np.ndarray"]  # type: ignore[name-defined]


@dataclass(frozen=True)
class DEN:
    """Compact description of a directional emitter node.

    Parameters
    ----------
    kd_rad:
        Electrical phase delay ``k d`` between the two qubit couplers into the
        shared bus.  The phase controls which collective decay channel is
        suppressed for a given preparation phase.
    gamma_bus_hz:
        Radiative rate from an individual qubit into the bus.  Both qubits are
        assumed to have the same coupling for now; slight asymmetries can be
        modelled by tweaking the collapse coefficients in downstream engines if
        needed.
    gamma_nr_hz_1 / gamma_nr_hz_2:
        Local non-radiative losses for the first and second qubit respectively.
    Delta1_hz / Delta2_hz:
        Detunings from the rotating frame for each qubit.  These shift the
        effective bright/dark splitting inside the molecule and are exposed so
        engines can study robustness.
    J_mol_hz:
        Exchange rate between the two qubits in the molecule.  Defaults to zero
        (no coherent exchange beyond the bus-mediated interaction).
    """

    kd_rad: float
    gamma_bus_hz: float
    gamma_nr_hz_1: float
    gamma_nr_hz_2: float
    Delta1_hz: float
    Delta2_hz: float
    J_mol_hz: float = 0.0

    def collapse_ops(self) -> Dict[str, Dict[str, Union[ArrayLike, RatePair]]]:
        """Return dictionaries describing collapse operators.

        ``R`` and ``L`` correspond to decay into the right-/left-propagating bus
        continua.  ``NR`` captures local non-radiative channels for each qubit.
        The coefficient vectors are arranged in the ``[|eg>, |ge>]`` single
        excitation basis so engines can form amplitudes by taking inner
        products with state vectors.
        """

        kd = float(self.kd_rad)
        gamma_bus = float(max(self.gamma_bus_hz, 0.0))
        amp = math.sqrt(gamma_bus)
        phase = complex(math.cos(kd), math.sin(kd))
        coeff_right: ComplexPair = (amp, amp * phase)
        coeff_left: ComplexPair = (amp, amp * phase.conjugate())
        nr_rates: RatePair = (
            float(max(self.gamma_nr_hz_1, 0.0)),
            float(max(self.gamma_nr_hz_2, 0.0)),
        )
        if _np is not None:
            coeff_right = _np.asarray(coeff_right, dtype=_np.complex128)
            coeff_left = _np.asarray(coeff_left, dtype=_np.complex128)
            nr_rates = _np.asarray(nr_rates, dtype=float)
        return {"R": {"coeffs": coeff_right}, "L": {"coeffs": coeff_left}, "NR": {"rates": nr_rates}}

    def h_molecule(self) -> Union[ArrayLike, Sequence[Sequence[complex]]]:
        """Return the 2×2 Hamiltonian in the ``{|eg>, |ge>}`` basis.

        Downstream engines can embed this block into larger Liouvillians.  The
        Hamiltonian is expressed in the interaction picture (rotating frame of
        the bus) so ``Delta1_hz`` and ``Delta2_hz`` correspond to local detuning
        offsets in Hz.  The matrix is returned as a complex array even though it
        is Hermitian for real parameters; this keeps dtype management simple.
        """

        det1 = float(self.Delta1_hz)
        det2 = float(self.Delta2_hz)
        exchange = float(self.J_mol_hz)
        matrix = ((0.5 * det1, exchange), (exchange, -0.5 * det2))
        if _np is not None:
            return _np.asarray(matrix, dtype=_np.complex128)
        return matrix


__all__ = ["DEN"]
