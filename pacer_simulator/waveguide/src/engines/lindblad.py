"""
Liouvillian and non-Hermitian generators (gaps & transients)

Purpose
- Build sparse Liouvillians and compute spectral/symmetrized gaps; provide short-time propagators
  (sparse) for operational transients using the linear generator G = -i H_eff.

Public API
- liouvillian_from_cutout(H, L_ops) -> L_sparse
- spectral_gap(L_sparse, k=4, ...) -> (gap_hz, diagnostics)
- symmetrized_gap_from_G(G) -> gap_sym_hz
- propagate_transient(H, L_ops, rho0, t_grid) -> obs_t              [legacy, tiny systems]
- propagate_mode_amplitude(H_eff, t_grid, initial_site=0) -> signal  [sparse, operational]

Contracts
- Return residuals/diagnostics where applicable; use sparse paths by default for scalability.
"""

from typing import Any, Dict, Tuple, List
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.linalg as la

from ..utils.open_system import generator_from_heff_hz

_TWO_PI = 2.0 * np.pi


# --------------------------------------------------------------------------------------
# Liouvillian construction (sparse-by-default)
# --------------------------------------------------------------------------------------
def liouvillian_from_cutout(H: Any, L_ops: List[Any]) -> sp.csr_matrix:
    """Return a sparse Liouvillian built from Hamiltonian and Lindblad operators.

    Args
    ----
    H : (N,N) array-like
        Hamiltonian (Hermitian, in units of Hz).
    L_ops : list of (N,N) array-like or str
        Lindblad jump operators. String placeholders are treated as zeros.

    Returns
    -------
    csr_matrix
        Liouvillian in column-stacked (vec) convention.

    Notes
    -----
    L[ρ] = -i [H, ρ] + Σ_j (L_j ρ L_j† - 1/2{L_j† L_j, ρ})
    """
    Hm = sp.csr_matrix(np.asarray(H, dtype=np.complex128))
    N = Hm.shape[0]
    I = sp.identity(N, dtype=np.complex128, format="csr")

    # Dense placeholders -> sparse zeros
    Lop: List[sp.csr_matrix] = []
    for L in (L_ops or []):
        if isinstance(L, str):
            Lop.append(sp.csr_matrix(Hm.shape, dtype=np.complex128))
        else:
            Lop.append(sp.csr_matrix(np.asarray(L, dtype=np.complex128)))

    # Coherent part: -i 2π (H ⊗ I - I ⊗ H*)
    left = (-1j * _TWO_PI) * sp.kron(Hm, I, format="csr")
    right = (1j * _TWO_PI) * sp.kron(I, Hm.conj(), format="csr")
    L_mat = left + right

    # Dissipators
    for L in Lop:
        LdL = (L.conj().T @ L)                                   # (N,N)
        L_term = sp.kron(L, L.conj(), format="csr")              # L ⊗ L*
        d_term = 0.5 * (sp.kron(I, LdL.T, format="csr") + sp.kron(LdL, I, format="csr"))
        L_mat = L_mat + L_term - d_term

    return L_mat.tocsr()


# --------------------------------------------------------------------------------------
# Spectral gaps
# --------------------------------------------------------------------------------------
def spectral_gap(
    L_sparse: Any,
    k: int = 4,
    tol: float | None = None,
    maxiter: int | None = None,
    *,
    eps: float = 1e-16,
) -> Tuple[float, Dict[str, Any]]:
    """Compute the Liouvillian spectral gap Δ = min_{λ≠0} (-Re λ) in Hz.

    Parameters
    ----------
    L_sparse : sparse or dense linear operator
        Liouvillian matrix (eigs have Re λ ≤ 0, with a zero steady-state).
    k : int
        Number of Ritz values to compute near 0 via shift-invert (σ=0).
    tol, maxiter : optional
        ARPACK controls.
    eps : float
        Threshold to treat eigenvalues as zero (steadystate band).

    Returns
    -------
    gap_hz : float
        Smallest positive decay rate in Hz.
    diagnostics : dict
        {'eigs': list, 'residuals': list, 'k': int, 'elapsed_s': float,
         'converged': bool, 'fallback': bool, 'fallback_reason': str|None,
         'n_converged': int, 'solver': str}
    """
    L = L_sparse if sp.issparse(L_sparse) else sp.csr_matrix(np.asarray(L_sparse, dtype=np.complex128))
    dim = L.shape[0]
    k_eff = max(1, min(k, max(1, dim - 1)))

    t0 = time.perf_counter()
    converged = True
    fallback = False
    fallback_reason: str | None = None
    solver = "scipy.sparse.linalg.eigs"
    n_converged = 0
    vecs = None

    # Check if we need dense fallback (k >= dim - 1)
    if k_eff >= dim - 1:
        # Dense fallback for small/degenerate systems
        fallback = True
        fallback_reason = f"dense_fallback:k={k_eff}>=dim-1={dim-1}"
        solver = "numpy.linalg.eig"
        try:
            vals, vecs = np.linalg.eig(L.toarray())
            n_converged = int(vals.size)
        except Exception as exc:  # pragma: no cover
            vals = np.array([], dtype=np.complex128)
            converged = False
            fallback_reason = f"dense_eig_failed:{exc}"
            n_converged = 0
    else:
        try:
            vals, vecs = spla.eigs(L, k=k_eff, sigma=0.0, tol=(tol or 0.0), maxiter=maxiter)
            n_converged = int(vals.size)
        except spla.ArpackNoConvergence as e:  # pragma: no cover
            vals = e.eigenvalues if e.eigenvalues is not None else np.array([], dtype=np.complex128)
            vecs = e.eigenvectors
            converged = False
            fallback = True
            n_converged = int(vals.size) if vals is not None else 0
            fallback_reason = f"arpack_no_convergence:n_converged={n_converged}/{k_eff}"
        except RuntimeError as e:  # pragma: no cover - singular matrix in shift-invert
            # Fall back to dense eigensolve when ARPACK shift-invert fails (singular L)
            fallback = True
            fallback_reason = f"arpack_singular_matrix:{e}"
            solver = "numpy.linalg.eig"
            try:
                vals, vecs = np.linalg.eig(L.toarray())
                n_converged = int(vals.size)
            except Exception as exc2:
                vals = np.array([], dtype=np.complex128)
                converged = False
                fallback_reason = f"arpack_singular_then_dense_failed:{e};{exc2}"
                n_converged = 0

    re = np.real(vals)
    neg = re[re < -eps]  # dissipative modes have negative real parts
    gap = float(np.min(-neg)) if neg.size else 0.0

    # residuals for returned Ritz pairs
    residuals: List[float] = []
    if vals.size and vecs is not None:
        for i in range(min(vals.size, vecs.shape[1] if vecs.ndim == 2 else 0)):
            v = vecs[:, i]
            r = L @ v - vals[i] * v
            denom = np.linalg.norm(L @ v) + 1e-30
            residuals.append(float(np.linalg.norm(r) / denom))

    diags: Dict[str, Any] = {
        "eigs": vals.tolist() if vals.size else [],
        "residuals": residuals,
        "k": int(k_eff),
        "elapsed_s": float(time.perf_counter() - t0),
        "converged": converged,
        "fallback": fallback,
        "fallback_reason": fallback_reason,
        "n_converged": n_converged,
        "solver": solver,
    }
    return gap, diags


def symmetrized_gap_from_G(
    G: Any,
    project: Any | None = None,
    *,
    return_diagnostics: bool = False,
) -> float | Tuple[float, Dict[str, Any]]:
    """Return Δ_sym from the Hermitian part of the generator G.

    Definition: Δ_sym = max(0, -λ_max((G + G†)/2)), which upper-bounds decay from the symmetric part.
    Units: Hz.

    Parameters
    ----------
    G : array-like
        Generator matrix (non-Hermitian effective Hamiltonian).
    project : array-like, optional
        Indices to project onto before computing gap.
    return_diagnostics : bool
        If True, return (gap, diagnostics) tuple instead of just gap.

    Returns
    -------
    float or (float, dict)
        Gap in Hz, optionally with diagnostics dict containing:
        {'solver': str, 'fallback': bool, 'fallback_reason': str|None, 'dim': int}
    """
    Gm = np.asarray(G, dtype=np.complex128)
    S = 0.5 * (Gm + Gm.conj().T)

    if project is not None:
        if isinstance(project, (list, tuple, np.ndarray)):
            idx = np.asarray(project)
            S = S[np.ix_(idx, idx)]

    dim = S.shape[0]
    fallback = False
    fallback_reason: str | None = None
    solver = "numpy.linalg.eigvalsh"

    try:
        lam_max = float(np.max(np.linalg.eigvalsh(S)))  # Hermitian eigenvalues are real
    except Exception as exc:  # pragma: no cover
        fallback = True
        fallback_reason = f"eigvalsh_failed:{exc};sparse_fallback"
        solver = "scipy.sparse.linalg.eigs"
        try:
            vals = spla.eigs(sp.csr_matrix(S), k=1, which="LR")[0]
            lam_max = float(np.real(vals[0]))
        except Exception as exc2:
            fallback_reason = f"eigvalsh_and_sparse_failed:{exc};{exc2}"
            lam_max = 0.0

    gap = max(0.0, -lam_max)

    if return_diagnostics:
        diags: Dict[str, Any] = {
            "solver": solver,
            "fallback": fallback,
            "fallback_reason": fallback_reason,
            "dim": dim,
            "lam_max": lam_max,
        }
        return gap, diags
    return gap


# --------------------------------------------------------------------------------------
# Transient propagators (legacy dense & sparse operational)
# --------------------------------------------------------------------------------------
def propagate_transient(H: Any, L_ops: List[Any], rho0: Any, t_grid: List[float] | Any) -> np.ndarray:
    """Propagate short-time transient and return trace(ρ(t)) on t_grid (seconds).
    Dense path; suitable only for tiny systems.
    """
    L = liouvillian_from_cutout(H, L_ops)
    rho_vec0 = np.asarray(rho0, dtype=np.complex128).reshape(-1)

    N = np.asarray(H).shape[0]
    if rho_vec0.size != N * N:
        rho_vec0 = np.zeros(N * N, dtype=np.complex128)
        rho_vec0[0] = 1.0  # |0⟩⟨0|

    out: List[float] = []
    for t in t_grid:
        M = la.expm(L.toarray() * float(t))
        rho_t = M @ rho_vec0
        # trace via diagonal selection in column-stacked vec: indices i + i*N
        tr = float(np.real(np.sum(rho_t[np.arange(N) * (N + 1)])))
        out.append(tr)
    return np.asarray(out, dtype=float)


def propagate_transient_projected(
    H: Any,
    L_ops: List[Any],
    rho0: Any,
    t_grid: List[float] | Any,
    *,
    project_idx: List[int] | np.ndarray,
) -> np.ndarray:
    """Propagate transient and return trace over a subspace of the density matrix.

    Parameters
    ----------
    H : array-like
        Hamiltonian (Hz).
    L_ops : list
        Lindblad operators (same dimension as H).
    rho0 : array-like or None
        Initial density matrix (vectorized). If None/shape mismatch, uses |0><0|.
    t_grid : list or array
        Time samples in seconds.
    project_idx : list or array
        Indices of the subspace to trace (e.g., ring sites excluding a sink).
    """
    L = liouvillian_from_cutout(H, L_ops)
    rho_vec0 = np.asarray(rho0, dtype=np.complex128).reshape(-1)

    N = np.asarray(H).shape[0]
    if rho_vec0.size != N * N:
        rho_vec0 = np.zeros(N * N, dtype=np.complex128)
        rho_vec0[0] = 1.0  # |0><0|

    proj = np.asarray(project_idx, dtype=int)
    proj = proj[(proj >= 0) & (proj < N)]
    if proj.size == 0:
        return np.zeros(len(t_grid), dtype=float)

    diag_idx = proj * (N + 1)
    out: List[float] = []
    for t in t_grid:
        M = la.expm(L.toarray() * float(t))
        rho_t = M @ rho_vec0
        tr = float(np.real(np.sum(rho_t[diag_idx])))
        out.append(tr)
    return np.asarray(out, dtype=float)


def propagate_mode_amplitude(
    H_eff: Any,
    t_grid: List[float] | Any,
    initial_site: int = 0,
    *,
    max_nnz: int | None = None,
) -> np.ndarray:
    """Propagate amplitude under G = -i·2π·H_coherent - 0.5·Γ and return ||ψ(t)||^2.

    Assumes losses appear as -i (κ/2) on the diagonal of H_eff (Hz units). Uses sparse expm_multiply.

    Returns
    -------
    np.ndarray[float] of shape (len(t_grid),)
    """
    Heff = np.asarray(H_eff, dtype=np.complex128)
    n = Heff.shape[0]
    if initial_site < 0 or initial_site >= n:
        initial_site = 0

    G, _ = generator_from_heff_hz(Heff)
    Gs = sp.csr_matrix(G)
    if max_nnz is not None and Gs.nnz > int(max_nnz):
        raise RuntimeError(f"Generator too dense: nnz={Gs.nnz} > max_nnz={max_nnz}; reduce n_rings or adjust numerics")

    psi0 = np.zeros(n, dtype=np.complex128)
    psi0[initial_site] = 1.0

    t_arr = np.asarray(list(t_grid), dtype=float)
    out: List[float] = []
    try:
        Y = spla.expm_multiply(Gs, psi0, start=t_arr.min(), stop=t_arr.max(), num=len(t_arr), endpoint=True)
        for k in range(Y.shape[0]):
            out.append(float(np.vdot(Y[k], Y[k]).real))
    except Exception:  # pragma: no cover
        for t in t_arr:
            psi_t = la.expm(G * float(t)) @ psi0
            out.append(float(np.vdot(psi_t, psi_t).real))
    return np.asarray(out, dtype=float)


def propagate_transient_sparse(
    H_eff: Any,
    t_grid: List[float] | Any,
    *,
    mode: str = "m0",
    max_nnz: int | None = None,
) -> np.ndarray:
    """Mode-selective transient under G=-i·2π·H_coherent - 0.5·Γ.

    - mode='m0': pump site 0
    - mode='dominant': initialize with right eigenvector of G having smallest |Re(λ)|>0 (slowest decay)
    """
    Heff = np.asarray(H_eff, dtype=np.complex128)
    if mode == "dominant":
        G, _ = generator_from_heff_hz(Heff)
        vals, vecs = np.linalg.eig(G)
        re = np.real(vals)
        # Select slowest decaying (largest real part among negatives)
        eps = 1e-18
        candidates = np.where(re < -eps)[0]
        if candidates.size == 0:
            sel = int(np.argmax(re))  # fallback: closest to zero
        else:
            sel = int(candidates[np.argmax(re[candidates])])

        v = vecs[:, sel]
        v = v / (np.linalg.norm(v) + 1e-30)

        Gs = sp.csr_matrix(G)
        if max_nnz is not None and Gs.nnz > int(max_nnz):
            raise RuntimeError(f"Generator too dense: nnz={Gs.nnz} > max_nnz={max_nnz}")

        t_arr = np.asarray(list(t_grid), dtype=float)
        out: List[float] = []
        try:
            Y = spla.expm_multiply(Gs, v, start=t_arr.min(), stop=t_arr.max(), num=len(t_arr), endpoint=True)
            for k in range(Y.shape[0]):
                out.append(float(np.vdot(Y[k], Y[k]).real))
        except Exception:  # pragma: no cover
            for t in t_arr:
                psi_t = la.expm(G * float(t)) @ v
                out.append(float(np.vdot(psi_t, psi_t).real))
        return np.asarray(out, dtype=float)

    # default: site-0 pump
    return propagate_mode_amplitude(Heff, t_grid, initial_site=0, max_nnz=max_nnz)


# --------------------------------------------------------------------------------------
# Non-orthogonality (Petermann) & pseudospectrum probes
# --------------------------------------------------------------------------------------
def petermann_for_slowest(G: Any) -> Tuple[float, int | None, complex | None]:
    """Return (K, idx, λ) for the slowest decaying mode of G (largest Re(λ) among Re(λ)<0).

    K is the Petermann factor from ..physics.petermann.petermann_factor.
    """
    # Local import avoids a circular dependency between engines and physics packages.
    from ..physics.petermann import petermann_factor

    Gm = np.asarray(G, dtype=np.complex128)
    vals, _ = np.linalg.eig(Gm)
    re = np.real(vals)

    eps = 1e-18
    candidates = np.where(re < -eps)[0]
    if candidates.size == 0:
        idx = int(np.argmax(re))  # fallback (closest to zero on real axis)
    else:
        idx = int(candidates[np.argmax(re[candidates])])

    K, _ = petermann_factor(Gm, idx)
    return float(K), idx, complex(vals[idx])


def pseudospectrum_probe(
    G: Any,
    *,
    eps: float = 1e-3,
    halfwidth: float | None = None,
    n: int = 50,
) -> Dict[str, float]:
    """Probe ε-pseudospectrum along the real axis near the slowest decay rate.

    Returns
    -------
    dict with {'pseudo_peak_norm', 'pseudo_width_eps', 'eps'}.
    """
    _np = np
    Gm = _np.asarray(G, dtype=_np.complex128)
    vals = _np.linalg.eigvals(Gm)
    re = _np.real(vals)

    neg = re[re < -1e-18]
    if neg.size == 0:
        return {"pseudo_peak_norm": 0.0, "pseudo_width_eps": 0.0, "eps": float(eps)}

    # Slowest decay rate (positive): γ* = min(-Re λ)
    lam_pos = float(_np.min(-neg))
    hw = float(halfwidth if halfwidth is not None else max(1e-9, lam_pos * 2.0))

    grid = _np.linspace(lam_pos - hw, lam_pos + hw, int(max(5, n)))
    peak = 0.0
    crossing_lo = None
    crossing_hi = None

    N = Gm.shape[0]
    I = _np.eye(N, dtype=_np.complex128)

    for z in grid:
        # Probe ||(G - z I)^{-1}||_2 ≈ 1 / σ_min(G - z I) at real z ~ decay rate
        M = Gm - (z + 0.0j) * I
        try:
            svals = _np.linalg.svd(M, compute_uv=False)
            sigma_min = float(_np.min(_np.abs(svals)))
            norm_inv = float(1.0 / max(1e-30, sigma_min))
        except Exception:  # pragma: no cover
            norm_inv = float("inf")
        peak = max(peak, norm_inv)
        if norm_inv >= 1.0 / float(eps):
            if crossing_lo is None:
                crossing_lo = z
            crossing_hi = z

    width = 0.0 if (crossing_lo is None or crossing_hi is None) else float(crossing_hi - crossing_lo)
    return {"pseudo_peak_norm": float(peak), "pseudo_width_eps": float(width), "eps": float(eps)}
