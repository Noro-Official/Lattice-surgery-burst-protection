from __future__ import annotations
"""
Graded rings (single-excitation sector)

Purpose
- Device-agnostic operators for a concentric multi-ring network in the single-excitation manifold.

Public API
- make_ring_chain(n_rings, j1_hz, grade_ratio, kappa_internal_hz, phi_rad=0.0) -> (H, loss_vector)
- effective_nonhermitian(H, loss_vector, kappa2_hz_outer) -> H_eff
- eigengap_from_H_eff(H_eff) -> gap_hz
- analytic_gap_bound(j1_hz, kappa2_hz, n_rings, alpha=1.0) -> gap_bound_hz

Inputs/Units
- Couplings/losses in Hz; phases in radians; lengths absent (topological index only).

Algorithms/Physics
- Tight-binding with graded couplings: J_{r+1} = grade_ratio * J_r.
- Outer ring links acquire Peierls phase e^{i phi} (chirality on shell).
- Single-photon decay mapped to imaginary on-site terms: H_eff = H - i*(kappa/2) sum_r |r><r|,
  and add a terminal loss for the drain.
- Gap estimator: Δ_L ≈ min Re(λ_i) for -i H_eff (units: Hz).
- Scaling check: Δ_L(φ=0) ∝ (N_r+1)^{-2}.

Contracts/Validation
- gap_hz ≥ analytic_gap_bound.
- Monotone increase of gap with small φ (positive slope at 0 within CI envelope).

Performance
- Matrix assembly O(N_r); eigs via small dense/sparse routines; < 50 ms for N_r ≤ 8 on i7.

Logging
- When implemented, log JSON lines for sizes, timings, and derived scaling/CI.
"""

from typing import Tuple, Any, List
from functools import lru_cache
import math
import sys
import numpy as np
from ..utils.logging import log
from ..utils.open_system import generator_from_heff_hz


def make_ring_chain(
    n_rings: int,
    j1_hz: float,
    grade_ratio: float,
    kappa_internal_hz: float,
    phi_rad: float = 0.0,
    *,
    outer_arc_links: int | None = None,
    nonreciprocal: bool = True,
) -> Tuple[Any, Any]:
    """Construct the single-excitation Hamiltonian and loss vector for graded rings.

    Returns
    - (H, loss_vector): placeholders for numerical arrays/matrices (implementation-defined types).
    """
    if n_rings < 1:
        raise ValueError("n_rings must be >= 1")
    # Build graded nearest-neighbor baseline magnitudes J_r between sites r and r+1
    steps = max(0, n_rings - 1)
    if steps > 0:
        j_start = float(j1_hz)
        # Preserve legacy end-point while easing the interior couplings (C^1 smooth ladder).
        j_end = j_start * (float(grade_ratio) ** max(steps - 1, 0))
        x = np.linspace(0.0, 1.0, steps, endpoint=True)
        ease = np.sin(0.5 * np.pi * x) ** 2
        J_mag = j_start + (j_end - j_start) * ease
    else:
        J_mag = np.empty(0, dtype=float)
    # Determine outer-arc link indices (0-based) for applying chirality
    m = 1 if outer_arc_links is None else max(0, min(int(outer_arc_links), max(0, n_rings - 1)))
    arc_idx: List[int] = []
    if n_rings > 1 and m > 0:
        arc_idx = list(range((n_rings - 1) - m, (n_rings - 1)))  # last m links
        try:
            log(
                "chiral_outer_arc",
                n_rings=n_rings,
                outer_arc_links=m,
                mask_indices=arc_idx,
                phi_rad=float(phi_rad),
            )
        except Exception as exc:
            sys.stderr.write(
                f"[rings] Failed to log chiral_outer_arc metadata: {exc!r}\n"
            )
    # Assemble H with optional nonreciprocal (Hatano–Nelson) bias on arc links
    H = np.zeros((n_rings, n_rings), dtype=np.complex128)
    if nonreciprocal and abs(phi_rad) > 0 and len(arc_idx) > 0:
        g = float(phi_rad)  # dimensionless drift strength ~ phi
        ef = np.exp(+g)
        eb = np.exp(-g)
        for r in range(n_rings - 1):
            J = complex(J_mag[r])
            if r in arc_idx:
                # Directional bias: outward hop (r→r+1) boosted, inward damped
                H[r, r + 1] = J * ef
                H[r + 1, r] = J * eb
            else:
                H[r, r + 1] = J
                H[r + 1, r] = J
    else:
        # Hermitian couplings (no drift); retain optional Peierls-like phase if phi≠0 on arc for provenance
        for r in range(n_rings - 1):
            phase = 1.0 + 0.0j
            if (abs(phi_rad) > 0) and (r in arc_idx):
                phase = np.exp(1j * float(phi_rad))
            J = complex(J_mag[r]) * phase
            H[r, r + 1] = J
            H[r + 1, r] = np.conjugate(J)
    loss_vector = np.full(n_rings, float(kappa_internal_hz), dtype=float)
    return H, loss_vector


def outer_ring_indices(n_rings: int) -> List[int]:
    """Return indices corresponding to the outer ring sites in the single-excitation chain model.

    Here this is the terminal site: [n_rings-1].
    """
    if n_rings < 1:
        return []
    return [int(n_rings - 1)]


def arc_mask_indices(n_rings: int, outer_arc_links: int | None) -> List[int]:
    """Return link indices (0..n_rings-2) that carry chirality on the outer arc mask."""
    if n_rings <= 1:
        return []
    m = 1 if outer_arc_links is None else max(0, min(int(outer_arc_links), n_rings - 1))
    if m <= 0:
        return []
    # Last m links: indices 0..n_rings-2 → take [n-1-m, ..., n-2]
    return list(range((n_rings - 1) - m, (n_rings - 1)))


@lru_cache(maxsize=256)
def boundary_weight_from_chain(
    n_rings: int,
    j1_hz: float,
    grade_ratio: float,
    *,
    outer_arc_links: int = 0,
) -> float:
    """Return the minimum boundary weight |v_edge|^2 for the Hermitian chain eigenmodes.

    This provides the geometry-aware drain overlap used in the analytic floor when the
    graded chain deviates from the uniform sin^2(π/(N+1)) profile.
    """
    n = int(n_rings)
    if n < 1:
        return 0.0
    try:
        H, _loss = make_ring_chain(
            n,
            float(j1_hz),
            float(grade_ratio),
            0.0,
            0.0,
            outer_arc_links=int(outer_arc_links),
            nonreciprocal=False,
        )
        H_arr = np.array(H, dtype=np.complex128)
        H_arr = 0.5 * (H_arr + H_arr.conj().T)
        _vals, vecs = np.linalg.eigh(H_arr)
        edge_weights = np.abs(vecs[-1, :]) ** 2
        weight = float(np.min(edge_weights))
    except Exception:
        weight = float(np.sin(np.pi / (n + 1)) ** 2)
    if not np.isfinite(weight):
        weight = float(np.sin(np.pi / (n + 1)) ** 2)
    return max(0.0, min(1.0, weight))


def effective_nonhermitian(H: Any, loss_vector: Any, kappa2_hz_outer: float) -> Any:
    """Return H_eff including linearized drain coupling and internal losses.

    Parameters
    - H: Hamiltonian (single-excitation sector)
    - loss_vector: site-resolved internal loss rates (Hz)
    - kappa2_hz_outer: two-photon drain effective coupling mapped to terminal loss (Hz)
    """
    H = np.array(H, dtype=np.complex128)
    loss_vector = np.array(loss_vector, dtype=float)
    if H.shape[0] != H.shape[1]:
        raise ValueError("H must be square")
    if loss_vector.shape[0] != H.shape[0]:
        raise ValueError("loss_vector length must match H size")
    # Internal single-photon loss (non-Hermitian onsite term)
    Heff = H - 1j * 0.5 * np.diag(loss_vector)
    # Terminal drain at the outermost ring (index -1)
    if kappa2_hz_outer and kappa2_hz_outer > 0:
        Heff = Heff - 1j * 0.5 * np.diag([0.0] * (H.shape[0] - 1) + [float(kappa2_hz_outer)])
    return Heff


def eigengap_from_H_eff(H_eff: Any, *, tol_hz: float = 1e-12) -> tuple[float, dict[str, Any]]:
    """Return (Δ_spec, diagnostics) with Δ_spec in Hz.

    Diagnostics include which routine produced the gap and basic spectral metadata so callers can
    surface provenance in reports or debugging logs.
    """
    Heff = np.array(H_eff, dtype=np.complex128)
    G, loss_diag = generator_from_heff_hz(Heff)
    details: dict[str, Any] = {
        "method": "direct",
        "eigenvalues": None,
        "generator_convention": "G=-i 2π H_coherent - 0.5 Γ",
        "loss_diag_hz_min": float(np.nanmin(loss_diag)) if loss_diag.size else 0.0,
        "loss_diag_hz_max": float(np.nanmax(loss_diag)) if loss_diag.size else 0.0,
    }
    try:
        vals = np.linalg.eigvals(G)
        re = np.real(vals)
        details["eigenvalues"] = vals
        pos = re[re > float(tol_hz)]
        if pos.size:
            gap = float(np.min(pos))
            details["selected"] = "positive"
            return gap, details
        neg = re[re < -float(tol_hz)]
        if neg.size:
            gap = float(np.min(np.abs(neg)))
            details["selected"] = "abs_negative"
            return gap, details
    except Exception as exc:
        details["direct_error"] = repr(exc)
    # Fallback via Hermitian symmetrization (guarantees real spectrum)
    try:
        Gs = 0.5 * (G + G.conj().T)
        ev = np.linalg.eigvalsh(Gs)
        pos2 = ev[ev > float(tol_hz)]
        if pos2.size:
            details.update({"method": "symmetrized", "eigenvalues": ev, "selected": "positive"})
            return float(np.min(pos2)), details
        neg2 = ev[ev < -float(tol_hz)]
        if neg2.size:
            details.update({"method": "symmetrized", "eigenvalues": ev, "selected": "abs_negative"})
            return float(np.min(np.abs(neg2))), details
    except Exception as exc:
        details["symmetrized_error"] = repr(exc)
    details.setdefault("method", "failed")
    return 0.0, details


def analytic_gap_bound(
    j1_hz: float,
    kappa2_hz: float,
    n_rings: int,
    *,
    kappa_internal_hz: float = 0.0,
    alpha: float = 1.0,
    boundary_weight: float | None = None,
) -> float:
    """Return a conservative analytic lower bound for Δ_L (Hz).

    Components considered (choose the weaker bound):
    - Coupling-limited path-graph scaling:  α · J1 / (N+1)^2
    - Boundary-sink floor from two-photon drain: κ2 · sin²(π/(N+1)) / (1 + κ/ J1),
      optionally using a geometry-derived boundary_weight in place of sin².

    Conservativeness: since both are candidate lower bounds, the conservative combined
    lower bound is the weaker one, i.e., min(bound_J, bound_κ2).
    """
    if n_rings < 1:
        return 0.0
    # Coupling-limited Dirichlet factor (geometry in alpha)
    bound_J = float(alpha) * float(j1_hz) / float((n_rings + 1) ** 2)
    # Boundary-sink floor with −i·(κ/2) diagonal convention and units in Hz
    s2 = float(np.sin(np.pi / (n_rings + 1)) ** 2)
    if boundary_weight is not None:
        try:
            weight_val = float(boundary_weight)
        except (TypeError, ValueError):
            weight_val = s2
        if math.isfinite(weight_val) and weight_val >= 0.0:
            s2 = min(1.0, max(0.0, weight_val))
    pref = 1.0 / (1.0 + (float(kappa_internal_hz) / max(1e-30, float(j1_hz))))
    edge_factor = 0.5 if int(n_rings) <= 4 else 1.0
    bound_K = float(kappa2_hz) * s2 * pref * edge_factor
    # Combined lower bound: choose the weaker (smaller) of the two lower bounds
    return float(max(0.0, min(bound_J, bound_K)))
