"""Skin-effect and bulk-dephasing scaling diagnostics for asymmetric Liouvillians.

Focus
- Provide the OBC vs PBC Liouvillian gap story with explicit J_left/J_right asymmetry.
- Extract the right-eigenoperator profile of the slowest Liouvillian mode and fit a
  localization length xi (sites) to quantify the skin effect.
- Sweep chain length with and without bulk dephasing on the ring only (no patch
  decoherence) to reproduce the L^{-3}→L^{0} collapse described in the runbook.

All rates/couplings are in Hz. Matrix assembly is deterministic and thread-light
for N≤12; larger systems should stay sparse.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable, Literal, Sequence

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .liouvillian import (
    AsymmetricChainParams,
    build_asymmetric_chain_liouvillian,
)
from .liouvillian import _to_csr  # reuse validated CSR helper


@dataclass(frozen=True)
class SkinModeProfile:
    """Localization + gap report for the slowest Liouvillian mode."""

    length: int
    boundary: Literal["obc", "pbc"]
    gap_hz: float
    eigval: complex
    xi: float
    edge: Literal["left", "right", "flat"]
    tau_skin_s: float
    profile: np.ndarray
    localization_residual: float
    bulk_dephasing_hz: float


def hatano_hoppings(j_ref_hz: float, bias_phi: float) -> tuple[float, float]:
    """Map CPW ring chirality knob (phi) to asymmetric hoppings."""

    j = float(j_ref_hz)
    g = float(bias_phi)
    return j * np.exp(-g), j * np.exp(+g)


def _select_slowest(vals: np.ndarray, tol: float) -> int | None:
    """Index of eigenvalue with smallest |Re| away from the steady state."""

    if vals.size == 0:
        return None
    real = np.real(vals)
    mask = np.abs(real) > tol
    if not np.any(mask):
        return None
    candidates = np.where(mask)[0]
    neg = np.where(real[candidates] < 0)[0]
    if neg.size:
        local = neg[np.argmax(real[candidates][neg])]
        return int(candidates[local])
    return int(candidates[np.argmin(np.abs(real[candidates]))])


def _fit_localization(profile: np.ndarray) -> tuple[float, float, Literal["left", "right", "flat"]]:
    """Return (xi, rms_resid, edge) from a normalized profile."""

    if profile.size == 0:
        return float("inf"), 0.0, "flat"
    norm = np.max(profile)
    if norm <= 0.0 or not np.isfinite(norm):
        return float("inf"), 0.0, "flat"
    p = np.asarray(profile / norm, dtype=float)
    # Choose decay direction by whichever edge is larger
    flip = p[-1] > p[0]
    x = np.arange(p.size, dtype=float)
    y = np.log(np.clip(p[::-1] if flip else p, 1e-18, 1.0))
    A = np.vstack([x, np.ones_like(x)]).T
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    slope = float(sol[0])
    xi = float("inf") if slope == 0.0 else 1.0 / abs(slope)
    resid = float(np.linalg.norm(A @ sol - y) / np.sqrt(y.size))
    edge = "right" if flip else "left"
    if np.allclose(p, p[0]):
        edge = "flat"
        xi = float("inf")
    return xi, resid, edge


def _slow_mode_profile(L: sp.spmatrix | np.ndarray, n_sites: int, *, steady_tol: float = 1e-12) -> tuple[complex, np.ndarray]:
    """Return (eigval, normalized diagonal profile) for the slowest decay mode."""

    L_csr = _to_csr(L)
    dim = L_csr.shape[0]
    if dim <= 1:
        return 0.0 + 0.0j, np.zeros(n_sites, dtype=float)
    k = min(max(2, n_sites + 1), max(1, dim - 1))
    try:
        vals, vecs = spla.eigs(L_csr, k=k, sigma=1e-9, which="LM")
    except spla.ArpackNoConvergence:
        dense = L_csr.toarray()
        vals, vecs = np.linalg.eig(dense)
    idx = _select_slowest(vals, steady_tol)
    if idx is None:
        return 0.0 + 0.0j, np.zeros(n_sites, dtype=float)
    eigval = complex(vals[idx])
    v = np.asarray(vecs[:, idx])
    if v.size != dim:
        return eigval, np.zeros(n_sites, dtype=float)
    # Column-stacking inverse reshape; drop vacuum index 0
    side = int(round(np.sqrt(v.size)))
    if side * side != v.size or side == 0:
        return eigval, np.zeros(n_sites, dtype=float)
    rho = v.reshape(side, side, order="F")
    diag = np.abs(np.real(np.diag(rho)))
    profile = diag[-n_sites:] if diag.size >= n_sites else np.zeros(n_sites, dtype=float)
    return eigval, profile


def analyze_skin_mode(
    params: AsymmetricChainParams,
    *,
    steady_tol: float = 1e-12,
) -> SkinModeProfile:
    """Analyze the slowest Liouvillian mode and return localization metadata."""

    L = build_asymmetric_chain_liouvillian(params)
    eigval, profile = _slow_mode_profile(L, int(params.n_sites), steady_tol=steady_tol)
    gap_hz = max(0.0, -float(np.real(eigval)))
    xi, resid, edge = _fit_localization(profile)
    tau_s = float("inf") if gap_hz <= 0.0 else 1.0 / gap_hz
    tau_skin_s = tau_s
    if np.isfinite(xi) and xi > 0.0 and params.n_sites > 0:
        tau_skin_s = tau_s * (1.0 + (params.n_sites / xi))
    return SkinModeProfile(
        length=int(params.n_sites),
        boundary=params.boundary,
        gap_hz=float(gap_hz),
        eigval=eigval,
        xi=float(xi),
        edge=edge,
        tau_skin_s=float(tau_skin_s),
        profile=np.asarray(profile, dtype=float),
        localization_residual=float(resid),
        bulk_dephasing_hz=float(params.bulk_dephasing_hz),
    )


def gap_scaling_with_dephasing(
    lengths: Sequence[int],
    base: AsymmetricChainParams,
    *,
    steady_tol: float = 1e-12,
) -> list[SkinModeProfile]:
    """Return skin-mode scaling rows vs length for a fixed asymmetry/dephasing."""

    rows: list[SkinModeProfile] = []
    for L in lengths:
        params = replace(base, n_sites=int(L))
        rows.append(analyze_skin_mode(params, steady_tol=steady_tol))
    return rows


def compare_boundary_vs_bulk(
    lengths: Iterable[int],
    *,
    asymmetry: tuple[float, float],
    boundary_loss_hz: float,
    bulk_dephasing_hz: float,
    bulk_loss_hz: float = 0.0,
    periodic: bool = False,
    steady_tol: float = 1e-12,
) -> dict[str, list[SkinModeProfile]]:
    """Convenience helper to contrast boundary-only vs bulk-dephasing scaling."""

    j_left, j_right = asymmetry
    lengths_list = [int(L) for L in lengths]
    base = AsymmetricChainParams(
        n_sites=lengths_list[0] if lengths_list else 0,
        j_left_hz=j_left,
        j_right_hz=j_right,
        kappa_left_hz=boundary_loss_hz,
        kappa_right_hz=boundary_loss_hz,
        bulk_loss_hz=bulk_loss_hz,
        bulk_dephasing_hz=0.0,
        periodic=periodic,
    )
    boundary_only = gap_scaling_with_dephasing(lengths_list, base, steady_tol=steady_tol)
    with_deph = gap_scaling_with_dephasing(
        lengths_list,
        replace(base, bulk_dephasing_hz=bulk_dephasing_hz),
        steady_tol=steady_tol,
    )
    return {"boundary_only": boundary_only, "bulk_dephasing": with_deph}


def skin_scaling_table(
    lengths: Iterable[int],
    *,
    asymmetry: tuple[float, float],
    boundary_loss_hz: float,
    bulk_dephasing_hz: float,
    bulk_loss_hz: float = 0.0,
    periodic: bool = False,
    steady_tol: float = 1e-12,
) -> list[dict[str, float | int | str | bool]]:
    """Tabulate Δ(L), xi(L) and τ_skin for boundary-only vs bulk-dephased chains."""

    results = compare_boundary_vs_bulk(
        lengths,
        asymmetry=asymmetry,
        boundary_loss_hz=boundary_loss_hz,
        bulk_dephasing_hz=bulk_dephasing_hz,
        bulk_loss_hz=bulk_loss_hz,
        periodic=periodic,
        steady_tol=steady_tol,
    )
    rows: list[dict[str, float | int | str | bool]] = []
    for label, profiles in results.items():
        for prof in profiles:
            rows.append(
                {
                    "case": label,
                    "boundary": prof.boundary,
                    "n_sites": prof.length,
                    "gap_hz": prof.gap_hz,
                    "xi": prof.xi,
                    "edge": prof.edge,
                    "tau_skin_s": prof.tau_skin_s,
                    "bulk_dephasing_hz": prof.bulk_dephasing_hz,
                    "j_left_hz": asymmetry[0],
                    "j_right_hz": asymmetry[1],
                    "boundary_loss_hz": boundary_loss_hz,
                    "bulk_loss_hz": bulk_loss_hz,
                    "periodic": periodic,
                }
            )
    return rows


__all__ = [
    "SkinModeProfile",
    "hatano_hoppings",
    "analyze_skin_mode",
    "gap_scaling_with_dephasing",
    "compare_boundary_vs_bulk",
    "skin_scaling_table",
]
