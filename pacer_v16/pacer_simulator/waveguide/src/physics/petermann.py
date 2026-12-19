# src/physics/petermann.py
"""Petermann sensitivity factors for non-normal generators.

For a non-Hermitian matrix A with right/left eigenvectors A v = λ v, w† A = λ w†,
the Petermann factor for mode k is:
    K_k = ||v_k|| · ||w_k|| / |⟨w_k, v_k⟩|

This measures eigenvalue sensitivity to perturbations (n-2.pdf §2.3).
For normal matrices (A A† = A† A), K_k = 1 for all modes.
Large K indicates pseudospectral sensitivity.

Extended diagnostics include:
- Condition numbers for individual eigenvalues
- Pseudospectral radius estimates
- Non-normality metrics
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np  # type: ignore


def petermann_factor(A: np.ndarray, k: int) -> Tuple[float, complex]:
    """Compute Petermann K_k for the k-th eigenpair of A (dense).

    Returns (K_k, overlap) where overlap = w_k† v_k after biorthonormal rescale.
    """

    v_vals, VR = np.linalg.eig(A)  # right eigenvectors
    w_vals, VL = np.linalg.eig(A.T.conj())  # left eigenvectors as right-eigs of A†
    if k < 0 or k >= VR.shape[1]:
        raise IndexError("petermann_factor index out of range")
    vk = VR[:, k]
    lam = v_vals[k]
    # match left eigenvector by eigenvalue proximity
    match = int(np.argmin(np.abs(w_vals.conjugate() - lam)))
    wk = VL[:, match]
    # biorthonormal scale: enforce wk† vk = 1
    overlap = np.vdot(wk, vk)
    if overlap == 0:
        return float("inf"), 0.0 + 0.0j
    wk_scaled = wk / overlap
    overlap_new = np.vdot(wk_scaled, vk)
    K = 1.0 / (abs(overlap_new) ** 2)
    return float(K), overlap_new


def petermann_K(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return eigenvalues and Petermann factors for all modes of ``A``.

    Parameters
    ----------
    A
        Square non-Hermitian generator (typically H_eff in Hz).
    """

    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("petermann_K expects a square matrix")

    evals_r, vecs_r = np.linalg.eig(A)
    evals_l, vecs_l = np.linalg.eig(A.conjugate().T)

    K = np.empty(evals_r.shape, dtype=float)
    for idx, lam in enumerate(evals_r):
        v = vecs_r[:, idx]
        match = int(np.argmin(np.abs(evals_l.conjugate() - lam)))
        w = vecs_l[:, match]
        overlap = np.vdot(w, v)
        if overlap == 0:
            K[idx] = float('inf')
            continue
        norm = np.linalg.norm(v) * np.linalg.norm(w)
        if norm == 0:
            K[idx] = float('inf')
            continue
        K[idx] = float((norm ** 2) / (abs(overlap) ** 2))
    return evals_r, K


# ==============================================================================
# Enhanced Petermann Diagnostics (n-2.pdf §2.3)
# ==============================================================================


@dataclass
class PetermannDiagnostics:
    """Comprehensive Petermann factor diagnostics for non-normal generators.

    Attributes
    ----------
    eigenvalues : np.ndarray
        Eigenvalues of the generator.
    K_factors : np.ndarray
        Petermann factors for each eigenvalue.
    K_max : float
        Maximum Petermann factor (worst-case sensitivity).
    K_mean : float
        Geometric mean of Petermann factors.
    condition_numbers : np.ndarray
        Eigenvalue condition numbers κ(λ_k).
    normality_departure : float
        ||A A† - A† A||_F / ||A||_F² measuring non-normality.
    pseudospectral_radius : float
        Estimate of ε-pseudospectral radius for ε = max(K)/||A||.
    """

    eigenvalues: np.ndarray
    K_factors: np.ndarray
    K_max: float
    K_mean: float
    condition_numbers: np.ndarray
    normality_departure: float
    pseudospectral_radius: float

    def to_dict(self) -> dict:
        return {
            "K_max": float(self.K_max),
            "K_mean": float(self.K_mean),
            "K_min": float(np.min(self.K_factors)) if len(self.K_factors) > 0 else 1.0,
            "normality_departure": float(self.normality_departure),
            "pseudospectral_radius": float(self.pseudospectral_radius),
            "n_modes": int(len(self.eigenvalues)),
            "n_sensitive_modes": int(np.sum(self.K_factors > 10.0)),
        }


def eigenvalue_condition_numbers(A: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute eigenvalue condition numbers for each mode.

    The condition number κ(λ_k) = ||v_k|| · ||w_k|| / |⟨w_k, v_k⟩|
    bounds the eigenvalue perturbation: |δλ_k| ≤ κ(λ_k) ||δA||.

    Returns
    -------
    eigenvalues : array
        Eigenvalues of A.
    condition_numbers : array
        Condition number for each eigenvalue.
    overlaps : array
        Biorthogonal overlaps ⟨w_k, v_k⟩.
    """
    A = np.asarray(A, dtype=np.complex128)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be square")

    n = A.shape[0]
    if n == 0:
        return np.array([]), np.array([]), np.array([])

    # Right eigenvectors
    evals_r, vecs_r = np.linalg.eig(A)

    # Left eigenvectors (via A†)
    evals_l, vecs_l = np.linalg.eig(A.conj().T)

    # Match left to right eigenvectors
    kappa = np.empty(n, dtype=float)
    overlaps = np.empty(n, dtype=np.complex128)

    for i in range(n):
        v = vecs_r[:, i]
        lam = evals_r[i]

        # Find matching left eigenvector
        match_idx = int(np.argmin(np.abs(evals_l.conj() - lam)))
        w = vecs_l[:, match_idx]

        overlap = np.vdot(w, v)
        overlaps[i] = overlap

        norm_v = np.linalg.norm(v)
        norm_w = np.linalg.norm(w)

        if np.abs(overlap) < 1e-15:
            kappa[i] = float("inf")
        else:
            kappa[i] = (norm_v * norm_w) / np.abs(overlap)

    return evals_r, kappa, overlaps


def normality_departure(A: np.ndarray) -> float:
    """Compute normality departure ||[A, A†]||_F / ||A||_F².

    For normal matrices this is zero. Large values indicate
    strong non-normality and potential pseudospectral effects.
    """
    A = np.asarray(A, dtype=np.complex128)
    if A.size == 0:
        return 0.0

    A_dag = A.conj().T
    commutator = A @ A_dag - A_dag @ A
    norm_A = np.linalg.norm(A, "fro")

    if norm_A < 1e-15:
        return 0.0

    return float(np.linalg.norm(commutator, "fro") / (norm_A ** 2))


def pseudospectral_radius_estimate(A: np.ndarray, epsilon: float) -> float:
    """Estimate the ε-pseudospectral radius.

    The ε-pseudospectrum is the set of z where ||(zI - A)⁻¹|| > 1/ε.
    This estimates max|z| over the ε-pseudospectrum.

    For non-normal A, this can be much larger than spectral radius.
    """
    A = np.asarray(A, dtype=np.complex128)
    if A.size == 0:
        return 0.0

    evals = np.linalg.eigvals(A)
    spectral_radius = float(np.max(np.abs(evals)))

    # Use Petermann factors to estimate expansion
    _, K = petermann_K(A)
    K_max = float(np.max(K)) if len(K) > 0 else 1.0

    # Rough bound: pseudospectral radius ≤ spectral_radius + ε × K_max
    return spectral_radius + epsilon * K_max


def petermann_diagnostics(A: np.ndarray) -> PetermannDiagnostics:
    """Compute comprehensive Petermann diagnostics for generator A.

    Parameters
    ----------
    A : array
        Square non-Hermitian generator.

    Returns
    -------
    PetermannDiagnostics
        Full diagnostic bundle.
    """
    A = np.asarray(A, dtype=np.complex128)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be square")

    n = A.shape[0]
    if n == 0:
        return PetermannDiagnostics(
            eigenvalues=np.array([], dtype=np.complex128),
            K_factors=np.array([], dtype=float),
            K_max=1.0,
            K_mean=1.0,
            condition_numbers=np.array([], dtype=float),
            normality_departure=0.0,
            pseudospectral_radius=0.0,
        )

    # Get Petermann factors
    evals, K = petermann_K(A)

    # Get condition numbers
    _, kappa, _ = eigenvalue_condition_numbers(A)

    # Compute normality departure
    norm_dep = normality_departure(A)

    # Pseudospectral estimate
    norm_A = np.linalg.norm(A, "fro")
    if norm_A > 0:
        eps = float(np.max(K)) / norm_A
    else:
        eps = 1e-6
    psr = pseudospectral_radius_estimate(A, eps)

    # Statistics
    K_finite = K[np.isfinite(K)]
    K_max = float(np.max(K_finite)) if len(K_finite) > 0 else float("inf")
    K_mean = float(np.exp(np.mean(np.log(K_finite)))) if len(K_finite) > 0 else 1.0

    return PetermannDiagnostics(
        eigenvalues=evals,
        K_factors=K,
        K_max=K_max,
        K_mean=K_mean,
        condition_numbers=kappa,
        normality_departure=norm_dep,
        pseudospectral_radius=psr,
    )


def spectral_sensitivity_matrix(A: np.ndarray) -> np.ndarray:
    """Compute the spectral sensitivity matrix S_ij = |⟨w_i, v_j⟩|⁻¹.

    For biorthogonal eigensystems, the diagonal entries are Petermann factors.
    Off-diagonal entries measure mode coupling under perturbations.
    """
    A = np.asarray(A, dtype=np.complex128)
    n = A.shape[0]

    if n == 0:
        return np.array([[]], dtype=float)

    # Right eigenvectors
    _, vecs_r = np.linalg.eig(A)

    # Left eigenvectors
    _, vecs_l = np.linalg.eig(A.conj().T)

    # Overlap matrix
    S = np.empty((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            overlap = np.abs(np.vdot(vecs_l[:, i], vecs_r[:, j]))
            if overlap < 1e-15:
                S[i, j] = float("inf")
            else:
                S[i, j] = 1.0 / overlap

    return S


def perturbation_bound(
    diagnostics: PetermannDiagnostics,
    perturbation_norm: float,
    mode_index: int | None = None,
) -> tuple[float, float]:
    """Bound eigenvalue shift under perturbation δA.

    Parameters
    ----------
    diagnostics : PetermannDiagnostics
        Pre-computed diagnostics.
    perturbation_norm : float
        ||δA|| in appropriate norm.
    mode_index : int, optional
        Index of specific mode. If None, uses worst-case K_max.

    Returns
    -------
    (shift_bound, relative_bound) : tuple
        Absolute and relative bounds on eigenvalue shift.
    """
    if mode_index is not None and mode_index < len(diagnostics.K_factors):
        K = diagnostics.K_factors[mode_index]
        lam = diagnostics.eigenvalues[mode_index]
    else:
        K = diagnostics.K_max
        # Use eigenvalue with largest decay rate
        if len(diagnostics.eigenvalues) > 0:
            idx = int(np.argmin(np.real(diagnostics.eigenvalues)))
            lam = diagnostics.eigenvalues[idx]
        else:
            lam = 0.0

    shift_bound = K * float(perturbation_norm)
    abs_lam = max(np.abs(lam), 1e-15)
    relative_bound = shift_bound / abs_lam

    return (shift_bound, relative_bound)


__all__ = [
    "petermann_factor",
    "petermann_K",
    # Enhanced diagnostics (n-2.pdf §2.3)
    "PetermannDiagnostics",
    "eigenvalue_condition_numbers",
    "normality_departure",
    "pseudospectral_radius_estimate",
    "petermann_diagnostics",
    "spectral_sensitivity_matrix",
    "perturbation_bound",
]
