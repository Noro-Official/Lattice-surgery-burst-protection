"""Non-Hermitian spectral utilities (Petermann instrumentation, pseudospectrum).

The helpers here are intentionally dependency-light so they can run inside unit
and contract tests without pulling in SciPy.  All routines operate on dense
NumPy matrices expressed in Hz.  The focus is on keeping the biorthogonal
normalization numerically well behaved: we work with the right-eigenvector
matrix directly and derive left eigenvectors via its inverse, falling back to a
pseudo-inverse when the spectrum becomes nearly defective.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Iterable, Tuple

import hashlib
import numpy as np


@dataclass(slots=True)
class SpectralReport:
    """Container holding the spectral diagnostics for a single generator."""

    lambdas: np.ndarray
    """Eigenvalues (complex Hz)."""

    K: np.ndarray
    """Petermann factor per eigenmode (dimensionless)."""

    sigma_min: float
    """Symmetrized gap ``σ_min(M)`` (Hz)."""

    delta_eig: float
    """Eigengap ``min_{n≠0} -Re(λ_n)`` (Hz)."""


_CACHE_SIZE = 16
_SPECTRAL_CACHE: "OrderedDict[tuple[Tuple[int, int], str], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]]" = OrderedDict()


def _cache_key(matrix: np.ndarray) -> tuple[Tuple[int, int], str]:
    shape = (int(matrix.shape[0]), int(matrix.shape[1]))
    digest = hashlib.blake2b(matrix.view(np.float64).tobytes(), digest_size=16).hexdigest()
    return shape, digest


def _cache_get(key: tuple[Tuple[int, int], str]):
    try:
        lambdas, R, L, K, sigma_min, delta_eig_val = _SPECTRAL_CACHE.pop(key)
    except KeyError:
        return None
    _SPECTRAL_CACHE[key] = (
        lambdas,
        R,
        L,
        K,
        sigma_min,
        delta_eig_val,
    )
    if lambdas.size == 0 and R.size == 0:
        return None
    return (
        lambdas.copy(),
        R.copy(),
        L.copy(),
        K.copy(),
        float(sigma_min),
        float(delta_eig_val),
    )


def _cache_set(
    key: tuple[Tuple[int, int], str],
    lambdas: np.ndarray,
    R: np.ndarray,
    L: np.ndarray,
    K: np.ndarray,
    sigma_min: float,
    delta_eig_val: float,
) -> None:
    _SPECTRAL_CACHE[key] = (
        np.array(lambdas, copy=True),
        np.array(R, copy=True),
        np.array(L, copy=True),
        np.array(K, copy=True),
        float(sigma_min),
        float(delta_eig_val),
    )
    while len(_SPECTRAL_CACHE) > _CACHE_SIZE:
        _SPECTRAL_CACHE.popitem(last=False)


def _prepare_matrix(M: np.ndarray) -> tuple[np.ndarray, tuple[Tuple[int, int], str]]:
    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError("non-Hermitian routines expect a square matrix")
    matrix = np.array(M, dtype=np.complex128, copy=True, order="C")
    key = _cache_key(matrix)
    return matrix, key


def _compute_invariants(
    matrix: np.ndarray, key: tuple[Tuple[int, int], str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    cached = _cache_get(key)
    if cached is not None:
        return cached
    lambdas, R = np.linalg.eig(matrix)
    R_bi, L_bi = _biorthogonalize(R.copy())
    K = petermann_factors(R_bi, L_bi)
    sigma_min = float(np.linalg.svd(matrix, compute_uv=False).min().real)
    delta_eig_val = eigengap(lambdas)
    _cache_set(key, lambdas, R_bi, L_bi, K, sigma_min, delta_eig_val)
    return (
        np.array(lambdas, copy=True),
        np.array(R_bi, copy=True),
        np.array(L_bi, copy=True),
        np.array(K, copy=True),
        float(sigma_min),
        float(delta_eig_val),
    )


def _biorthogonalize(R: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (R, L) with ``L^† R = I`` given the right-eigenvector matrix ``R``.

    The routine guards against singular or nearly-singular eigenvector matrices
    by falling back to a Moore–Penrose pseudo-inverse.  The output ``R`` is a
    copy whose columns are rescaled to enforce biorthonormality.
    """

    if R.ndim != 2 or R.shape[0] != R.shape[1]:
        raise ValueError("R must be a square matrix of eigenvectors")

    cond = np.linalg.cond(R)
    use_pinv = not np.isfinite(cond) or cond > 1e12
    if use_pinv:
        R_inv = np.linalg.pinv(R)
    else:
        try:
            R_inv = np.linalg.inv(R)
        except np.linalg.LinAlgError:
            R_inv = np.linalg.pinv(R)
    # Columns of L are the conjugate rows of R^{-1}.
    L = R_inv.T.conj()
    # Biorthogonal normalization: enforce diag(L^† R) = 1 mode-by-mode.
    overlaps = np.einsum("ij,ij->j", L.conj(), R)
    safe_overlaps = np.where(np.abs(overlaps) < 1e-12, 1e-12, overlaps)
    scale = np.sqrt(safe_overlaps)
    R_scaled = R / scale
    L_scaled = L / scale.conj()
    return R_scaled, L_scaled


def biorthogonal_eigs(M: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return eigenvalues and biorthonormal eigenvectors of ``M``.

    ``np.linalg.eig`` returns the right eigenvectors by columns.  We construct
    the left eigenvectors from the inverse eigenvector matrix so that the
    biorthogonality condition ``L^† R = I`` holds by construction.  For
    defective matrices the pseudo-inverse path keeps the routine finite (the
    reported Petermann factors will consequently flag the ill-conditioning).
    """

    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError("biorthogonal_eigs expects a square matrix")

    matrix, key = _prepare_matrix(M)
    lambdas, R_bi, L_bi, _, _, _ = _compute_invariants(matrix, key)
    return lambdas, R_bi, L_bi


def petermann_factors(R: np.ndarray, L: np.ndarray) -> np.ndarray:
    """Return Petermann factors ``K_n = ||L_n||^2 · ||R_n||^2`` for all modes."""

    if R.shape != L.shape:
        raise ValueError("R and L must have the same shape")
    KL = np.sum(np.abs(L) ** 2, axis=0)
    KR = np.sum(np.abs(R) ** 2, axis=0)
    return (KL * KR).astype(float)


def symmetrized_gap(M: np.ndarray) -> float:
    """Return the smallest singular value of ``M`` in Hz."""

    if M.size == 0:
        return 0.0
    matrix, key = _prepare_matrix(M)
    cached = _cache_get(key)
    if cached is not None:
        return float(cached[4])
    singvals = np.linalg.svd(matrix, compute_uv=False)
    return float(np.min(singvals).real)


def eigengap(lambdas: Iterable[complex]) -> float:
    """Return the slowest decay rate excluding the neutral mode near zero."""

    values = np.asarray(list(lambdas), dtype=complex)
    if values.size == 0:
        return 0.0
    rates = -np.real(values)
    mask = rates > 1e-9
    if not np.any(mask):
        return 0.0
    return float(np.min(rates[mask]))


def spectral_report(M: np.ndarray) -> SpectralReport:
    """Compute the non-Hermitian diagnostics for ``M``."""

    matrix, key = _prepare_matrix(M)
    lambdas, _, _, K, sigma_min, delta_eig_val = _compute_invariants(matrix, key)
    return SpectralReport(
        lambdas=lambdas,
        K=K,
        sigma_min=float(sigma_min),
        delta_eig=float(delta_eig_val),
    )


__all__ = [
    "SpectralReport",
    "biorthogonal_eigs",
    "petermann_factors",
    "symmetrized_gap",
    "eigengap",
    "spectral_report",
]
