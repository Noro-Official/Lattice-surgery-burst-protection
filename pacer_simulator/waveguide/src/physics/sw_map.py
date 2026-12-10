"""Schrieffer–Wolff helpers for effective Hamiltonians and LDOS traces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, Mapping, Sequence

import numpy as np

from .ldos import relaxation_rate_symmetric_vs_chiral
from .liouvillian import RingParams
from ..utils.units import assert_hz


def _as_complex(value: object) -> np.complex128:
    """Return ``value`` coerced to a complex scalar."""

    if isinstance(value, np.ndarray):
        if value.size != 1:
            raise TypeError("Array-valued entries must be scalars")
        return np.complex128(value.astype(np.complex128).item())
    if isinstance(value, (complex, np.complexfloating)):
        return np.complex128(value)
    if isinstance(value, (float, int, np.floating, np.integer)):
        return np.complex128(complex(float(value), 0.0))
    if isinstance(value, Mapping):
        real = float(value.get("re", value.get("real", 0.0)))
        imag = float(value.get("im", value.get("imag", 0.0)))
        return np.complex128(complex(real, imag))
    if isinstance(value, (list, tuple)):
        if not value:
            return np.complex128(0.0j)
        if len(value) == 1:
            return _as_complex(value[0])
        real = float(value[0])
        imag = float(value[1])
        return np.complex128(complex(real, imag))
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            return np.complex128(0.0j)
        return np.complex128(complex(cleaned))
    raise TypeError(f"Unsupported entry type for complex coercion: {type(value)!r}")


def _matrix_from_rows(rows: Iterable[Iterable[object]]) -> np.ndarray:
    """Return a dense matrix from *rows* coercing entries to complex128."""

    materialized = [list(row) for row in rows]
    if not materialized:
        raise ValueError("Matrix data must contain at least one row")
    width = len(materialized[0])
    if width == 0:
        raise ValueError("Matrix rows must be non-empty")
    matrix = np.empty((len(materialized), width), dtype=np.complex128)
    for i, row in enumerate(materialized):
        if len(row) != width:
            raise ValueError("All matrix rows must have the same length")
        for j, value in enumerate(row):
            matrix[i, j] = _as_complex(value)
    return matrix


@dataclass(slots=True)
class SWBlocks:
    """Block-partitioned Hamiltonian used in the Schrieffer–Wolff map.

    Parameters are expressed in Hz and may be complex-valued to capture
    phenomenological damping. The matrix layout matches the conventional
    ``P``/``Q`` partitioning::

        H = [[H_pp, H_pq],
             [H_qp, H_qq]]

    Attributes
    ----------
    H_pp:
        Low-energy block (``P`` sector) in Hz.
    H_pq:
        Coupling block from ``P`` to ``Q``.
    H_qp:
        Coupling block from ``Q`` to ``P``. When omitted, ``H_qp`` defaults to
        ``H_pq.conj().T``.
    H_qq:
        High-energy block (``Q`` sector) in Hz.
    """

    H_pp: np.ndarray
    H_pq: np.ndarray
    H_qp: np.ndarray
    H_qq: np.ndarray

    def __post_init__(self) -> None:
        self.H_pp = np.asarray(self.H_pp, dtype=np.complex128)
        self.H_pq = np.asarray(self.H_pq, dtype=np.complex128)
        self.H_qp = np.asarray(self.H_qp, dtype=np.complex128)
        self.H_qq = np.asarray(self.H_qq, dtype=np.complex128)
        self._validate()

    @classmethod
    def from_config(
        cls,
        *,
        H_pp: Iterable[Iterable[object]],
        H_pq: Iterable[Iterable[object]],
        H_qq: Iterable[Iterable[object]],
        H_qp: Iterable[Iterable[object]] | None = None,
    ) -> "SWBlocks":
        """Instantiate :class:`SWBlocks` from YAML-friendly iterables."""

        mat_pp = _matrix_from_rows(H_pp)
        mat_pq = _matrix_from_rows(H_pq)
        mat_qq = _matrix_from_rows(H_qq)
        if H_qp is None:
            mat_qp = mat_pq.conj().T
        else:
            mat_qp = _matrix_from_rows(H_qp)
        return cls(H_pp=mat_pp, H_pq=mat_pq, H_qp=mat_qp, H_qq=mat_qq)

    def _validate(self) -> None:
        if self.H_pp.ndim != 2 or self.H_pp.shape[0] != self.H_pp.shape[1]:
            raise ValueError("H_pp must be a square matrix")
        if self.H_qq.ndim != 2 or self.H_qq.shape[0] != self.H_qq.shape[1]:
            raise ValueError("H_qq must be a square matrix")
        if self.H_pq.shape[0] != self.H_pp.shape[0]:
            raise ValueError("H_pq row dimension must match H_pp")
        if self.H_qp.shape[1] != self.H_pp.shape[0]:
            raise ValueError("H_qp column dimension must match H_pp")
        if self.H_pq.shape[1] != self.H_qq.shape[0]:
            raise ValueError("H_pq column dimension must match H_qq")
        if self.H_qp.shape[0] != self.H_qq.shape[0]:
            raise ValueError("H_qp row dimension must match H_qq")

    @property
    def dim_p(self) -> int:
        return int(self.H_pp.shape[0])

    @property
    def dim_q(self) -> int:
        return int(self.H_qq.shape[0])


def sw_second_order(blocks: SWBlocks, omega_hz: float, *, damping_hz: float = 0.0) -> np.ndarray:
    """Return the second-order Schrieffer–Wolff effective Hamiltonian.

    Parameters
    ----------
    blocks:
        Block-partitioned Hamiltonian expressed in Hz.
    omega_hz:
        Frequency at which to evaluate the energy-dependent correction (Hz).
    damping_hz:
        Optional positive broadening applied to the ``Q``-sector resolvent.

    Returns
    -------
    np.ndarray
        Effective ``P``-sector Hamiltonian ``H_eff`` evaluated at ``omega_hz``.
    """

    freq = complex(float(omega_hz), 0.0)
    gamma = float(damping_hz)
    if gamma < 0.0:
        raise ValueError("damping_hz must be non-negative")
    shift = freq + 0.5j * gamma
    ident_q = np.eye(blocks.dim_q, dtype=np.complex128)
    resolvent_arg = shift * ident_q - blocks.H_qq
    try:
        correction = blocks.H_pq @ np.linalg.solve(resolvent_arg, blocks.H_qp)
    except np.linalg.LinAlgError:
        inv = np.linalg.pinv(resolvent_arg)
        correction = blocks.H_pq @ (inv @ blocks.H_qp)
    return blocks.H_pp + correction


def ldos_from_green(G: np.ndarray, projector: np.ndarray | None = None) -> float:
    """Return the local density of states extracted from ``G``.

    Parameters
    ----------
    G:
        Green's function of the ``P`` sector evaluated at a fixed frequency.
    projector:
        Optional state vector or projector selecting the local observable. When
        ``None`` the trace over ``G`` is used.

    Returns
    -------
    float
        The LDOS in Hz⁻¹. The result is clipped to be non-negative.
    """

    mat = np.asarray(G, dtype=np.complex128)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError("Green's function must be a square matrix")
    if projector is None:
        scalar = np.trace(mat)
    else:
        vec = np.asarray(projector, dtype=np.complex128)
        if vec.ndim == 1:
            vec = vec.reshape((-1, 1))
        if vec.shape[0] != mat.shape[0] or vec.shape[1] != 1:
            raise ValueError("Projector vector must align with Green's function dimensions")
        scalar = (vec.conj().T @ mat @ vec).item()
    value = -np.imag(scalar) / np.pi
    if value < 0.0:
        return 0.0
    return float(value)


@dataclass
class EffectiveErrorModel:
    """Channels derived from SW for Monte Carlo noise models."""

    gamma_1_hz: Sequence[float]
    gamma_phi_add_hz: Sequence[float]
    correlated_jumps: Sequence[Mapping[str, Any]]
    noise_model: Mapping[str, float]
    meta: Mapping[str, Any]

    def to_noise_model(self) -> Dict[str, float]:
        return dict(self.noise_model)


def derive_effective_channels(
    patch_params: Mapping[str, Any],
    ring_params: RingParams | Mapping[str, Any],
) -> EffectiveErrorModel:
    """Return SW-derived amplitude/phase channels compatible with QJMC noise models."""

    rp = ring_params if isinstance(ring_params, RingParams) else RingParams.from_mapping(ring_params)
    rp.validate()
    omega_q = float(patch_params.get("omega_q_hz", rp.j1_hz))
    g_raw = patch_params.get("g_eff_hz", patch_params.get("g_eff"))
    if g_raw is None:
        g_list = [patch_params.get("g_hz", 0.0)]
    elif isinstance(g_raw, (list, tuple, np.ndarray)):
        g_list = list(g_raw)
    else:
        g_list = [g_raw]
    g_eff = [float(assert_hz(g)) for g in g_list]
    projector = int(patch_params.get("projector_idx", rp.n_rings - 1))
    epsilon = patch_params.get("epsilon")

    gamma_1: list[float] = []
    gamma_phi_add: list[float] = []
    gamma_sym_all: list[float] = []
    gamma_chiral_all: list[float] = []
    for g in g_eff:
        rates = relaxation_rate_symmetric_vs_chiral(omega_q, rp, g, epsilon=epsilon, projector=projector)
        gamma_sym_all.append(float(rates["Gamma_sym_hz"]))
        gamma_chiral_all.append(float(rates["Gamma_chiral_hz"]))
        gamma_1.append(float(rates["Gamma_chiral_hz"]))
        gamma_phi_add.append(float(patch_params.get("gamma_phi_base_hz", 0.0)))

    # Map to Pauli-channel proxy used by Monte Carlo stack (bias-aware)
    gamma1_total = float(np.sum(gamma_1)) if gamma_1 else 0.0
    gamma_phi_total = float(np.sum(gamma_phi_add)) if gamma_phi_add else 0.0
    bias = float(patch_params.get("xz_bias", 1.0))
    gamma_z = gamma_phi_total
    gamma_x = 0.5 * gamma1_total
    gamma_y = 0.5 * gamma1_total
    if bias > 0:
        gamma_z *= bias

    correlated_cfg = patch_params.get("correlated_pairs", [])
    correlated: list[dict[str, Any]] = []
    for entry in correlated_cfg if isinstance(correlated_cfg, Sequence) else []:
        try:
            q1, q2 = int(entry[0]), int(entry[1])
            rate = float(entry[2]) if len(entry) > 2 else float(np.sqrt(gamma1_total * gamma1_total))
        except Exception:
            continue
        correlated.append({"pair": (q1, q2), "rate_hz": assert_hz(abs(rate)), "operator": "sigma_minus_sum"})

    noise_model = {
        "Gamma_X_hz": gamma_x,
        "Gamma_Y_hz": gamma_y,
        "Gamma_Z_hz": gamma_z,
        "Gamma_1_hz": gamma1_total,
        "Gamma_phi_add_hz": gamma_phi_total,
    }
    meta = {
        "omega_q_hz": float(omega_q),
        "g_eff_hz": g_eff,
        "Gamma_sym_hz": gamma_sym_all,
        "Gamma_chiral_hz": gamma_chiral_all,
        "epsilon": epsilon,
        "projector_idx": int(projector),
    }
    return EffectiveErrorModel(
        gamma_1_hz=gamma_1,
        gamma_phi_add_hz=gamma_phi_add,
        correlated_jumps=correlated,
        noise_model=noise_model,
        meta=meta,
    )


__all__ = [
    "SWBlocks",
    "sw_second_order",
    "ldos_from_green",
    "EffectiveErrorModel",
    "derive_effective_channels",
]
