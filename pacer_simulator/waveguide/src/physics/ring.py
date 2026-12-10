# src/physics/ring.py
"""Ring + drain primitives (Hz-only, no I/O).

Model
- Single-excitation tight-binding ring/chain (N sites) around a qubit patch.
- A (N+1)-dim Hilbert space including an explicit |vac> state at index 0.
- Hamiltonian H_hz is in *Hz*; master equation uses 2π to convert to rad/s.
- Collapse ops L_i = sqrt(kappa_i) |vac><i| implement amplitude drain from site i.

Conventions
- All rates/couplings in Hz (s^-1).
- Site indices: 1..N are ring sites; 0 is the vacuum (decoupled in H).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal

import numpy as np  # type: ignore

GradeKind = Literal["geometric", "linear", "flat"]


@dataclass(frozen=True)
class RingConfig:
    n: int  # number of ring sites
    J1_hz: float  # innermost link coupling (Hz)
    grade: GradeKind = "geometric"  # how couplings decay outward
    grade_param: float = 0.7  # r for geometric (0<r<=1), slope for linear
    kappa_hz: float = 0.0  # uniform bulk loss (Hz) on sites 1..N-1
    gamma_phi_hz: float = 0.0  # optional bulk dephasing (Hz) on sites 1..N only
    kappa2_hz: float = 0.0  # terminal drain loss (Hz) on site N
    onsite_hz: float = 0.0  # optional detuning per site (constant)
    periodic: bool = False  # False = open chain, True = closed ring
    disorder_hz: float = 0.0  # ± box disorder on onsite
    seed: int | None = None


def _graded_links(n: int, J1_hz: float, kind: GradeKind, p: float) -> np.ndarray:
    """Return array of length (n-1) (open) of link couplings (Hz) from inner→outer."""

    if n < 2:
        return np.array([], dtype=float)
    if kind == "geometric":
        r = float(p)
        r = 1.0 if r <= 0.0 or r > 1.0 else r
        return J1_hz * r ** np.arange(0, n - 1, dtype=float)
    if kind == "linear":
        # linearly decreasing from J1 to JN ≡ max(J1 - (n-2)*p, 0)
        base = np.array([J1_hz - i * p for i in range(n - 1)], dtype=float)
        return np.clip(base, 0.0, None)
    # flat
    return np.full(n - 1, float(J1_hz), dtype=float)


def build_hamiltonian(cfg: RingConfig) -> np.ndarray:
    """Build Hermitian H_hz on (N+1)x(N+1) including |vac> at index 0 (Hz units).

    H couples only among sites 1..N. |vac> is decoupled (all zeros in row/col 0).
    """

    N = int(cfg.n)
    if N <= 0:
        raise ValueError("n must be >= 1")
    dim = N + 1
    H = np.zeros((dim, dim), dtype=np.complex128)

    # Onsite energies (Hz) with optional disorder (same on all sites if onsite_hz given)
    rng = np.random.default_rng(cfg.seed)
    onsite = np.full(N, float(cfg.onsite_hz), dtype=float)
    if cfg.disorder_hz > 0.0:
        onsite += rng.uniform(-cfg.disorder_hz, cfg.disorder_hz, size=N)

    # Fill onsite (skip vacuum index 0)
    for i in range(1, N + 1):
        H[i, i] = onsite[i - 1]

    # Links
    links = _graded_links(N, float(cfg.J1_hz), cfg.grade, float(cfg.grade_param))
    # Open chain by default
    for i in range(1, N):  # link between i and i+1 uses links[i-1]
        J = links[i - 1]
        if J != 0.0:
            H[i, i + 1] = J
            H[i + 1, i] = J

    # Periodic (close the ring) if requested
    if cfg.periodic and N > 2:
        J_edge = links[-1] if len(links) > 0 else float(cfg.J1_hz)
        H[1, N] = J_edge
        H[N, 1] = J_edge

    return H


def drain_collapse_ops(cfg: RingConfig) -> List[np.ndarray]:
    """Return collapse operators [L_i] of shape (N+1,N+1) with L_i = sqrt(k_i) |vac><i| (Hz^1/2).

    k_i = kappa_hz for sites 1..N-1, and k_N = kappa2_hz (terminal drain).
    gamma_phi_hz, when > 0, adds pure-dephasing collapse operators on sites 1..N (no patch decoherence).
    """

    N = int(cfg.n)
    dim = N + 1
    Ls: List[np.ndarray] = []
    k_bulk = max(0.0, float(cfg.kappa_hz))
    k_term = max(0.0, float(cfg.kappa2_hz))
    gamma_phi = max(0.0, float(cfg.gamma_phi_hz))

    for i in range(1, N + 1):
        k = k_term if i == N else k_bulk
        if k <= 0.0:
            continue
        Li = np.zeros((dim, dim), dtype=np.complex128)
        Li[0, i] = np.sqrt(k)  # |vac><i|
        Ls.append(Li)
    if gamma_phi > 0.0:
        sqrt_phi = np.sqrt(gamma_phi)
        for i in range(1, N + 1):
            Lphi = np.zeros((dim, dim), dtype=np.complex128)
            # Pure dephasing on ring sites only; vacuum (patch) unaffected.
            Lphi[i, i] = sqrt_phi
            Ls.append(Lphi)
    return Ls


def analytic_gap_bound_hz(
    n: int,
    J1_hz: float,
    kappa_hz: float,
    kappa2_hz: float,
    *,
    open_chain: bool = True,
    grade_ratio: float | None = None,
    grade_kind: GradeKind | None = None,
) -> float:
    """Conservative Δ_L floor (Hz) for graded open chain with end drain.

    Heuristic floor used in Waveguide papers:
      Δ_L  ≳  (kappa2) / (1 + kappa / J1) * sin^2(pi/(N+1))    (open chain)
    This captures the slowest mode's leakage to the terminal drain through the graded ladder.
    For geometric grading (grade_ratio < 1), an optional attenuation factor r^(N-2) is applied
    to reflect weaker coupling to the drain on the outer links. For N<=4, a 1/2 edge factor is
    applied to match the small-chain decay rates implied by H_eff = -i kappa2/2.
    """

    if n <= 0:
        return 0.0
    denom = 1.0 + (kappa_hz / max(J1_hz, 1e-30))
    s2 = np.sin(np.pi / (n + 1)) ** 2 if open_chain else np.sin(np.pi / n) ** 2
    attenuation = 1.0
    edge_factor = 0.5 if int(n) <= 4 else 1.0
    if grade_ratio is not None and open_chain:
        ratio = float(grade_ratio)
        if ratio > 0.0 and ratio < 1.0 and (grade_kind is None or grade_kind == "geometric"):
            attenuation = ratio ** max(n - 2, 0)
    return float(kappa2_hz) * s2 * attenuation * edge_factor / denom


__all__ = [
    "RingConfig",
    "GradeKind",
    "build_hamiltonian",
    "drain_collapse_ops",
    "analytic_gap_bound_hz",
]
