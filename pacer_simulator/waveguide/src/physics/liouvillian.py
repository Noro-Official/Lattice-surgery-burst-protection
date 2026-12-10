"""Liouvillian assembly and gap utilities (physics layer)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal, Mapping, Sequence

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .petermann import petermann_factor as _petermann_factor
from ..utils.units import assert_hz, ensure_hz

_TWO_PI = 2.0 * np.pi


@dataclass(frozen=True)
class RingParams:
    """Minimal ring specification for Liouvillian assembly (Hz-only)."""

    n_rings: int
    j1_hz: float
    kappa_hz: float
    kappa2_hz: float
    phi_rad: float = 0.0
    grade_ratio: float = 1.0
    bulk_dephasing_hz: float = 0.0
    inhomogeneity_hz: Sequence[float] | float | None = None
    mixing_hz: float | None = None
    units: str = "hz"

    @classmethod
    def from_mapping(cls, payload: Mapping[str, object]) -> "RingParams":
        """Instantiate from a loose mapping (YAML-friendly)."""

        data = dict(payload)
        return cls(
            n_rings=int(data.get("n_rings", data.get("Nr", data.get("N", 0)) or 0)),
            j1_hz=float(data.get("j1_hz", data.get("J_r", data.get("J1_hz", 0.0)) or 0.0)),
            kappa_hz=float(data.get("kappa_hz", data.get("kappa", 0.0) or 0.0)),
            kappa2_hz=float(data.get("kappa2_hz", data.get("kappa2", 0.0) or 0.0)),
            phi_rad=float(data.get("phi_rad", data.get("phi", 0.0) or 0.0)),
            grade_ratio=float(data.get("grade_ratio", data.get("grade", 1.0) or 1.0)),
            bulk_dephasing_hz=float(data.get("bulk_dephasing_hz", data.get("gamma_phi_hz", 0.0) or 0.0)),
            inhomogeneity_hz=data.get("inhomogeneity_hz", data.get("inhomogeneity")),
            mixing_hz=data.get("mixing_hz"),
            units=str(data.get("units", "hz")),
        )

    def validate(self) -> None:
        """Ensure Hz-only contract and finite parameters."""

        if str(self.units).lower() != "hz":
            raise ValueError("RingParams requires units='hz' to enforce Hz-only discipline")
        if self.n_rings < 1:
            raise ValueError("n_rings must be >= 1")
        ensure_hz(self.j1_hz, max(0.0, self.kappa_hz), max(0.0, self.kappa2_hz))
        if self.grade_ratio <= 0.0:
            raise ValueError("grade_ratio must be positive")
        if self.bulk_dephasing_hz < 0.0:
            raise ValueError("bulk_dephasing_hz must be non-negative")

    def couplings(self) -> np.ndarray:
        """Return graded nearest-neighbour couplings J_r (Hz)."""

        self.validate()
        steps = max(0, int(self.n_rings) - 1)
        if steps == 0:
            return np.empty(0, dtype=float)
        j_start = float(self.j1_hz)
        # Smooth easing to outer edge; preserves inner coupling
        j_end = j_start * (float(self.grade_ratio) ** max(steps - 1, 0))
        x = np.linspace(0.0, 1.0, steps, endpoint=True)
        ease = np.sin(0.5 * np.pi * x) ** 2
        return np.asarray(j_start + (j_end - j_start) * ease, dtype=float)

    def inhomogeneity_vector(self) -> np.ndarray:
        """Return onsite inhomogeneity offsets in Hz (length N)."""

        if self.inhomogeneity_hz is None:
            return np.zeros(self.n_rings, dtype=float)
        if isinstance(self.inhomogeneity_hz, (int, float, np.floating)):
            return np.full(self.n_rings, float(self.inhomogeneity_hz), dtype=float)
        arr = np.asarray(list(self.inhomogeneity_hz), dtype=float)
        if arr.shape[0] != int(self.n_rings):
            raise ValueError("inhomogeneity_hz length must match n_rings")
        return arr


def _ring_hamiltonian(params: RingParams) -> np.ndarray:
    """Return coherent single-excitation Hamiltonian (Hz) for one azimuthal sector."""

    params.validate()
    N = int(params.n_rings)
    H = np.zeros((N, N), dtype=np.complex128)
    couplings = params.couplings()
    eps = float(params.mixing_hz or 0.0)
    inh = params.inhomogeneity_vector()
    for r in range(N - 1):
        phase = np.exp(1j * float(params.phi_rad)) if params.phi_rad else 1.0 + 0.0j
        J = complex(couplings[r]) * phase
        H[r, r + 1] = J
        H[r + 1, r] = np.conjugate(J)
        if eps != 0.0:
            # Light inter-ring mixing between next-nearest neighbours; optional
            if r + 2 < N:
                H[r, r + 2] += complex(eps)
                H[r + 2, r] += complex(eps)
    if np.any(inh):
        H = H + np.diag(inh.astype(np.complex128))
    return H


def build_ring_hamiltonian(params: RingParams) -> np.ndarray:
    """Public wrapper for coherent ring Hamiltonian (Hz)."""

    return _ring_hamiltonian(params)


def build_ring_liouvillian(params: RingParams) -> sp.csr_matrix:
    """Assemble sparse Liouvillian (Hz) including drain collapse ops."""

    H = _ring_hamiltonian(params)
    N = H.shape[0]
    dim = N + 1  # include |vac>
    H_ext = np.zeros((dim, dim), dtype=np.complex128)
    H_ext[1:, 1:] = H
    collapse_ops: list[np.ndarray] = []
    # Internal single-photon loss on ring sites
    phi_rate = max(0.0, float(params.bulk_dephasing_hz))
    for idx in range(N):
        rate = max(0.0, float(params.kappa_hz))
        if rate > 0.0:
            Lop = np.zeros((dim, dim), dtype=np.complex128)
            Lop[0, idx + 1] = np.sqrt(assert_hz(rate))
            collapse_ops.append(Lop)
        if phi_rate > 0.0:
            # Pure dephasing jump acting only on ring site (excludes vacuum/drain)
            P = np.zeros((dim, dim), dtype=np.complex128)
            P[idx + 1, idx + 1] = 1.0
            collapse_ops.append(np.sqrt(assert_hz(phi_rate)) * P)
    # Drain on outermost ring
    if params.kappa2_hz > 0.0:
        Lop = np.zeros((dim, dim), dtype=np.complex128)
        Lop[0, dim - 1] = np.sqrt(assert_hz(params.kappa2_hz))
        collapse_ops.append(Lop)
    return liouvillian_ops(H_ext, collapse_ops)


@dataclass(frozen=True)
class AsymmetricChainParams:
    """Hatano–Nelson style single-excitation chain with explicit asymmetry (Hz)."""

    n_sites: int
    j_left_hz: float
    j_right_hz: float
    kappa_left_hz: float = 0.0
    kappa_right_hz: float = 0.0
    bulk_loss_hz: float = 0.0
    bulk_dephasing_hz: float = 0.0
    periodic: bool = False
    include_vacuum: bool = True
    units: str = "hz"

    def validate(self) -> None:
        if str(self.units).lower() != "hz":
            raise ValueError("AsymmetricChainParams enforces Hz units")
        if self.n_sites < 1:
            raise ValueError("n_sites must be >= 1")
        ensure_hz(
            self.j_left_hz,
            self.j_right_hz,
            max(0.0, self.kappa_left_hz),
            max(0.0, self.kappa_right_hz),
            max(0.0, self.bulk_loss_hz),
            max(0.0, self.bulk_dephasing_hz),
        )

    @property
    def boundary(self) -> Literal["obc", "pbc"]:
        return "pbc" if self.periodic else "obc"


def build_asymmetric_chain_hamiltonian(params: AsymmetricChainParams) -> np.ndarray:
    """Return non-Hermitian H_hz for left/right-asymmetric chain."""

    params.validate()
    n = int(params.n_sites)
    offset = 1 if params.include_vacuum else 0
    dim = n + offset
    H = np.zeros((dim, dim), dtype=np.complex128)
    j_l = complex(params.j_left_hz)
    j_r = complex(params.j_right_hz)
    # Open chain links
    for i in range(n - 1):
        a = offset + i
        b = a + 1
        H[a, b] = j_r
        H[b, a] = j_l
    # Periodic wrap if requested
    if params.periodic and n > 1:
        first = offset
        last = offset + n - 1
        H[first, last] = j_l
        H[last, first] = j_r
    return H


def build_asymmetric_chain_liouvillian(params: AsymmetricChainParams) -> sp.csr_matrix:
    """Assemble Liouvillian for asymmetric chain with boundary vs bulk dissipation knobs."""

    H = build_asymmetric_chain_hamiltonian(params)
    n = int(params.n_sites)
    offset = 1 if params.include_vacuum else 0
    dim = H.shape[0]
    collapse_ops: list[np.ndarray] = []

    if not params.include_vacuum:
        if any(rate > 0.0 for rate in (params.kappa_left_hz, params.kappa_right_hz, params.bulk_loss_hz)):
            raise ValueError("include_vacuum=False cannot support amplitude loss; set include_vacuum=True or zero losses")

    def _add_sink(site_idx: int, rate_hz: float) -> None:
        rate = max(0.0, float(rate_hz))
        if rate <= 0.0:
            return
        Lop = np.zeros((dim, dim), dtype=np.complex128)
        Lop[0, site_idx] = np.sqrt(assert_hz(rate))
        collapse_ops.append(Lop)

    if params.include_vacuum:
        # Boundary drains (default boundary-driven OBC chain)
        _add_sink(offset, params.kappa_left_hz)
        _add_sink(offset + n - 1, params.kappa_right_hz)
        # Optional uniform bulk amplitude loss
        bulk = max(0.0, float(params.bulk_loss_hz))
        if bulk > 0.0:
            sqrt_bulk = np.sqrt(assert_hz(bulk))
            for idx in range(n):
                Lop = np.zeros((dim, dim), dtype=np.complex128)
                Lop[0, offset + idx] = sqrt_bulk
                collapse_ops.append(Lop)

    # Pure dephasing on ring sites only (vacuum untouched)
    gamma_phi = max(0.0, float(params.bulk_dephasing_hz))
    if gamma_phi > 0.0:
        sqrt_phi = np.sqrt(assert_hz(gamma_phi))
        for idx in range(n):
            Lop = np.zeros((dim, dim), dtype=np.complex128)
            Lop[offset + idx, offset + idx] = sqrt_phi
            collapse_ops.append(Lop)

    return liouvillian_ops(H, collapse_ops)


def spectral_gap(L: sp.spmatrix | np.ndarray, *, steady_tol: float = 1e-12) -> float:
    """Return Δ_L = min -Re(λ) excluding the steady subspace (Hz)."""

    result = liouvillian_gap(L, steady_tol=steady_tol)
    return float(result.get("gap_hz", 0.0)) if isinstance(result, dict) else float(result)


def symmetrized_gap(L: sp.spmatrix | np.ndarray) -> float:
    """Return Δ_sym = min eig((L+L†)/2) in Hz."""

    L_csr = _to_csr(L)
    sym = 0.5 * (L_csr + L_csr.getH())
    if sym.shape[0] <= 1:
        return 0.0
    vals = spla.eigsh(sym, k=1, which="SR", return_eigenvectors=False)
    return float(max(0.0, -np.real(vals[0])))


def petermann_factor(L: sp.spmatrix | np.ndarray) -> float:
    """Return Petermann factor K_max near slowest Liouvillian mode."""

    L_csr = _to_csr(L)
    dim = L_csr.shape[0]
    if dim == 0:
        return 1.0
    k = min(max(1, dim - 1), 6)
    # ARPACK refuses ``k >= N-1`` and attempts an invalid sparse-to-dense
    # fallback.  Tiny rings are common in smoke/first-passage runs, so use the
    # exact dense spectrum whenever the requested neighborhood would exhaust
    # the matrix; this also avoids an avoidable warning for N=2..7.
    if k >= dim - 1 or dim <= 8:
        vals = np.linalg.eigvals(L_csr.toarray())
    else:
        vals, _ = spla.eigs(L_csr, k=k, sigma=1e-9, which="LM")
    idx = _select_slowest_eval(vals, 1e-12)
    if idx is None:
        return 1.0
    K, _ = _petermann_factor(L_csr.toarray(), idx)
    if not np.isfinite(K) or K <= 0.0:
        return float("inf")
    return float(K)


def _dense_liouvillian_ops(H_hz: np.ndarray, L_ops: Iterable[np.ndarray]) -> np.ndarray:
    """Return dense Liouvillian superoperator (Hz) using column-stacking."""

    H = np.asarray(H_hz, dtype=np.complex128)
    D = H.shape[0]
    I = np.eye(D, dtype=np.complex128)
    L_dense = (-1j * _TWO_PI) * (np.kron(I, H) - np.kron(H.T, I))
    for op in L_ops:
        L = np.asarray(op, dtype=np.complex128)
        LdL = L.conj().T @ L
        term = (
            np.kron(L, L.conj())
            - 0.5 * np.kron(I, LdL)
            - 0.5 * np.kron(LdL.T, I)
        )
        L_dense = L_dense + term
    return L_dense


def liouvillian_gap_hz(H_hz: np.ndarray, L_ops: Iterable[np.ndarray]) -> float:
    """Smallest nonzero decay rate of ℒ (Hz)."""

    L = _dense_liouvillian_ops(H_hz, L_ops)
    eigs = np.linalg.eigvals(L)
    decay = -np.real(eigs)
    mask = decay > 1e-9
    if not np.any(mask):
        return 0.0
    return float(np.min(decay[mask]))


def heff_ops_ang(H_hz: np.ndarray, L_ops: Iterable[np.ndarray]) -> np.ndarray:
    """Effective non-Hermitian Hamiltonian (rad/s)."""

    H = (2.0 * np.pi) * np.asarray(H_hz, dtype=np.complex128)
    D = H.shape[0]
    Gamma = np.zeros((D, D), dtype=np.complex128)
    for op in L_ops:
        L = np.asarray(op, dtype=np.complex128)
        Gamma += L.conj().T @ L
    return H - 0.5j * Gamma


def heff_transient_gap_hz(H_hz: np.ndarray, L_ops: Iterable[np.ndarray]) -> float:
    """Minimum positive decay rate from H_eff eigenvalues (Hz)."""

    Heff = heff_ops_ang(H_hz, L_ops)
    lam = np.linalg.eigvals(Heff)
    rates = (-np.imag(lam)) / (2.0 * np.pi)
    rates = rates[rates > 1e-12]
    if rates.size == 0:
        return 0.0
    return float(np.min(rates))


def _to_csr(matrix: sp.spmatrix | np.ndarray) -> sp.csr_matrix:
    """Return ``matrix`` as a CSR sparse matrix with complex128 dtype."""

    if sp.issparse(matrix):
        return matrix.tocsr().astype(np.complex128)
    arr = np.asarray(matrix, dtype=np.complex128)
    return sp.csr_matrix(arr)


def liouvillian_ops(H: sp.spmatrix | np.ndarray, c_ops: Sequence[sp.spmatrix | np.ndarray]) -> sp.csr_matrix:
    """Return the sparse Liouvillian super-operator for ``H`` and ``c_ops``.

    Parameters
    ----------
    H
        Hamiltonian matrix (Hz) in the system Hilbert space.
    c_ops
        Iterable of collapse operators defining Lindblad dissipators.

    Notes
    -----
    Uses the column-stacking/vectorization convention such that
    ``vec(A X B) = (B^T ⊗ A) vec(X)``.
    """

    H_csr = _to_csr(H)
    n, m = H_csr.shape
    if n != m:
        raise ValueError("Hamiltonian must be square to assemble Liouvillian")
    ident = sp.identity(n, dtype=np.complex128, format="csr")
    liouv = (-1j * _TWO_PI) * (sp.kron(ident, H_csr) - sp.kron(H_csr.T, ident))

    for op in c_ops:
        C = _to_csr(op)
        if C.shape != (n, n):
            raise ValueError("Collapse operator dimension mismatch with Hamiltonian")
        CdC = C.getH() @ C
        jump = sp.kron(C.conjugate(), C)
        dissip = 0.5 * (sp.kron(ident, CdC) + sp.kron(CdC.T, ident))
        liouv = liouv + jump - dissip

    return liouv.tocsr()


@dataclass
class _SolverResult:
    eigvals: np.ndarray
    eigvecs: np.ndarray | None
    residuals: np.ndarray
    mode: str
    solver: str
    converged: bool
    iterations: int | None
    fallback: bool
    n_converged: int


def _select_slowest_eval(vals: np.ndarray, steady_tol: float) -> int | None:
    """Return index of eigenvalue with smallest |Re| away from steady subspace."""

    if vals.size == 0:
        return None
    real = np.real(vals)
    mask = np.abs(real) > steady_tol
    candidates = np.where(mask)[0]
    if candidates.size == 0:
        return None
    neg = np.where(real[candidates] < 0)[0]
    if neg.size:
        idx_local = neg[np.argmax(real[candidates][neg])]
        return int(candidates[idx_local])
    idx = candidates[np.argmin(np.abs(real[candidates]))]
    return int(idx)


def _compute_residuals(L: sp.csr_matrix, vals: np.ndarray, vecs: np.ndarray | None) -> np.ndarray:
    if vecs is None or vals.size == 0:
        return np.zeros((0,), dtype=float)
    if vecs.ndim != 2:
        raise ValueError("Eigenvector array must be 2-D")
    res: list[float] = []
    for col in range(min(vecs.shape[1], vals.size)):
        v = np.asarray(vecs[:, col])
        norm_v = np.linalg.norm(v)
        if norm_v == 0:
            res.append(float("nan"))
            continue
        r = L @ v - vals[col] * v
        res.append(float(np.linalg.norm(r) / norm_v))
    return np.asarray(res, dtype=float)


def _run_eigs(
    L: sp.csr_matrix,
    k: int,
    tol: float,
    sigma: complex,
    maxiter: int | None,
) -> _SolverResult:
    dim = L.shape[0]
    if k >= dim - 1:
        dense = L.toarray()
        vals, vecs = np.linalg.eig(dense)
        residuals = _compute_residuals(L, vals, vecs)
        return _SolverResult(
            eigvals=vals,
            eigvecs=vecs,
            residuals=residuals,
            mode="dense",
            solver="numpy.linalg.eig",
            converged=True,
            iterations=None,
            fallback=True,
            n_converged=int(vals.size),
        )

    try:
        vals, vecs = spla.eigs(
            L,
            k=k,
            sigma=sigma,
            which="LM",
            tol=tol,
            maxiter=maxiter,
        )
        residuals = _compute_residuals(L, vals, vecs)
        return _SolverResult(
            eigvals=vals,
            eigvecs=vecs,
            residuals=residuals,
            mode="arpack_shift_invert",
            solver="scipy.sparse.linalg.eigs",
            converged=True,
            iterations=None,
            fallback=False,
            n_converged=int(vals.size),
        )
    except spla.ArpackNoConvergence as exc:  # pragma: no cover - rare failure path
        vals = exc.eigenvalues if exc.eigenvalues is not None else np.array([], dtype=np.complex128)
        vecs = exc.eigenvectors
        residuals = _compute_residuals(L, vals, vecs)
        return _SolverResult(
            eigvals=vals,
            eigvecs=vecs,
            residuals=residuals,
            mode="arpack_shift_invert",
            solver="scipy.sparse.linalg.eigs",
            converged=False,
            iterations=getattr(exc, "iterations", None),
            fallback=True,
            n_converged=int(vals.size),
        )


def liouvillian_gap(
    L: sp.spmatrix | np.ndarray,
    *,
    k: int = 8,
    tol: float = 1e-10,
    sigma: complex | float | None = None,
    maxiter: int | None = None,
    steady_tol: float = 1e-12,
    ci_level: float = 0.95,
) -> dict[str, object]:
    """Return Liouvillian spectral gap diagnostics.

    Parameters
    ----------
    L
        Liouvillian super-operator (sparse/dense) using column-stacking convention.
    k
        Number of eigenvalues to request from ARPACK (min 1, max ``dim-1``).
    tol
        Solver tolerance passed to ``scipy.sparse.linalg.eigs``.
    sigma
        Shift for shift-invert mode. Defaults to ``1e-9`` when ``None``.
    maxiter
        Optional cap on ARPACK iterations.
    steady_tol
        Absolute tolerance for identifying the steady-state eigenvalue.
    ci_level
        Confidence interval level reported using residual norm heuristic.
    """

    L_csr = _to_csr(L)
    dim = L_csr.shape[0]
    if dim <= 1:
        return {
            "gap_hz": 0.0,
            "eigs": np.zeros((0,), dtype=np.complex128),
            "residuals": np.zeros((0,), dtype=float),
            "selected_index": None,
            "selected_eig": None,
            "selected_residual": None,
            "steady_tol": float(steady_tol),
            "sigma": float(0.0),
            "k": int(0),
            "tol": float(tol),
            "maxiter": None if maxiter is None else int(maxiter),
            "mode": "degenerate",
            "solver": "scipy.sparse.linalg.eigs",
            "converged": True,
            "fallback": False,
            "iterations": None,
            "n_converged": 0,
            "ci": (0.0, 0.0),
            "ci_method": "degenerate",
            "ci_level": float(ci_level),
        }

    k_eff = int(max(1, min(int(k), dim - 1)))
    shift = complex(1e-9 if sigma is None else sigma)
    solver_out = _run_eigs(L_csr, k_eff, float(tol), shift, None if maxiter is None else int(maxiter))

    vals = solver_out.eigvals
    idx = _select_slowest_eval(vals, float(steady_tol))
    selected_eig = None if idx is None else complex(vals[idx])
    residuals = solver_out.residuals
    selected_res = None
    if idx is not None and idx < residuals.size:
        selected_res = float(residuals[idx])
    gap = 0.0
    if selected_eig is not None:
        gap = max(0.0, -float(np.real(selected_eig)))

    if not np.isfinite(selected_res if selected_res is not None else np.nan):
        selected_res = None

    halfwidth = float(selected_res) if selected_res is not None else 0.0
    if not np.isfinite(halfwidth) or halfwidth < 0.0:
        halfwidth = 0.0
    ci = (max(0.0, gap - halfwidth), gap + halfwidth)

    return {
        "gap_hz": float(gap),
        "eigs": vals,
        "residuals": residuals,
        "selected_index": None if idx is None else int(idx),
        "selected_eig": selected_eig,
        "selected_residual": selected_res,
        "steady_tol": float(steady_tol),
        "sigma": shift,
        "k": int(k_eff),
        "tol": float(tol),
        "maxiter": None if maxiter is None else int(maxiter),
        "mode": solver_out.mode,
        "solver": solver_out.solver,
        "converged": bool(solver_out.converged),
        "fallback": bool(solver_out.fallback),
        "iterations": None if solver_out.iterations is None else int(solver_out.iterations),
        "n_converged": int(solver_out.n_converged),
        "ci": (float(ci[0]), float(ci[1])),
        "ci_method": "residual" if idx is not None else "degenerate",
        "ci_level": float(ci_level),
    }


# ==============================================================================
# Enhanced Liouvillian Diagnostics (n-2.pdf §2)
# ==============================================================================
# The Liouvillian L generates density matrix evolution: ∂ρ/∂t = L[ρ]
#
# Key diagnostics:
# - Spectral gap ∆_L = -max_{j≠0} Re(λ_j)  : slowest decay mode
# - Symmetrized generator L_sym = ½(L + L♯) where L♯ is the adjoint
# - Symmetrized gap ∆_sym = -ν₁ : smallest eigenvalue of L_sym on traceless subspace
# - Petermann factor K_j = ||R_j||·||L_j||/|⟨L_j,R_j⟩| for biorthogonal eigenvectors
#
# The ratio ∆_sym/∆_L ≥ 1 and equality holds for normal generators.
# Large K indicates sensitivity to perturbations (non-orthogonal modes).
# ==============================================================================


@dataclass
class LiouvillianDiagnostics:
    """Comprehensive Liouvillian spectral diagnostics.

    Attributes
    ----------
    delta_L_hz : float
        Spectral gap ∆_L = -max_{j≠0} Re(λ_j) in Hz.
    delta_sym_hz : float
        Symmetrized gap ∆_sym = -ν₁ in Hz.
    petermann_K : float
        Petermann factor for the slowest mode.
    petermann_max : float
        Maximum Petermann factor across computed modes.
    normality_ratio : float
        Ratio ∆_sym/∆_L (≥1, =1 for normal L).
    eigs : np.ndarray
        Computed eigenvalues of L.
    sym_eigs : np.ndarray
        Computed eigenvalues of L_sym.
    is_normal : bool
        Whether L is approximately normal (ratio ≈ 1).
    trace_distance : float
        ||L - L♯||_F / ||L||_F measuring non-normality.
    """

    delta_L_hz: float
    delta_sym_hz: float
    petermann_K: float
    petermann_max: float
    normality_ratio: float
    eigs: np.ndarray
    sym_eigs: np.ndarray
    is_normal: bool
    trace_distance: float

    def to_dict(self) -> dict:
        return {
            "delta_L_hz": float(self.delta_L_hz),
            "delta_sym_hz": float(self.delta_sym_hz),
            "petermann_K": float(self.petermann_K),
            "petermann_max": float(self.petermann_max),
            "normality_ratio": float(self.normality_ratio),
            "is_normal": bool(self.is_normal),
            "trace_distance": float(self.trace_distance),
            "n_eigs": int(len(self.eigs)),
        }


def symmetrized_liouvillian(L: sp.spmatrix | np.ndarray) -> sp.csr_matrix | np.ndarray:
    """Return the symmetrized Liouvillian L_sym = ½(L + L♯).

    The adjoint L♯ satisfies Tr(A† L[B]) = Tr((L♯[A])† B).
    For superoperators in column-stacking form, L♯ = L†.
    """
    if sp.issparse(L):
        L_csr = _to_csr(L)
        return 0.5 * (L_csr + L_csr.getH())
    else:
        L_arr = np.asarray(L, dtype=np.complex128)
        return 0.5 * (L_arr + L_arr.conj().T)


def _extract_traceless_subspace(L_sym: sp.csr_matrix | np.ndarray, dim: int) -> np.ndarray:
    """Project L_sym onto the traceless subspace and return eigenvalues.

    For density matrices, the steady state has trace 1. We want eigenvalues
    in the orthogonal complement (traceless operators).
    """
    if sp.issparse(L_sym):
        L_dense = L_sym.toarray()
    else:
        L_dense = np.asarray(L_sym, dtype=np.complex128)

    n = L_dense.shape[0]
    if n == 0:
        return np.array([], dtype=float)

    # The identity (trace) direction in vec(ρ) basis
    # For an n×n density matrix, vec(I) = [1,0,...,0,1,0,...,0,1,...] pattern
    # In column-stacking, vec(I)_k = 1 if k = i*(dim+1) for i=0..dim-1
    sqrt_dim = int(np.sqrt(n) + 0.5)
    if sqrt_dim * sqrt_dim != n:
        # Not a square superoperator, use full spectrum
        eigs = np.linalg.eigvalsh(0.5 * (L_dense + L_dense.conj().T))
        return np.sort(np.real(eigs))

    # Project out the trace component
    trace_vec = np.zeros(n, dtype=np.complex128)
    for i in range(sqrt_dim):
        trace_vec[i * (sqrt_dim + 1)] = 1.0 / np.sqrt(sqrt_dim)

    # Projector onto traceless subspace: P = I - |tr⟩⟨tr|
    P = np.eye(n, dtype=np.complex128) - np.outer(trace_vec, trace_vec.conj())

    # Project L_sym
    L_proj = P @ L_dense @ P

    # Eigenvalues of projected operator
    eigs = np.linalg.eigvalsh(0.5 * (L_proj + L_proj.conj().T))

    # Filter out near-zero eigenvalues (from projection)
    mask = np.abs(eigs) > 1e-14
    return np.sort(np.real(eigs[mask]))


def compute_petermann_factors(L: sp.spmatrix | np.ndarray, k: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Compute Petermann factors for the k slowest modes.

    Returns
    -------
    K_factors : array
        Petermann factors for each mode.
    indices : array
        Indices of the modes in the eigenvalue array.
    """
    L_csr = _to_csr(L)
    dim = L_csr.shape[0]

    if dim <= 1:
        return np.array([1.0]), np.array([0])

    # Get eigenvalues and eigenvectors
    k_eff = min(k, dim - 1)
    try:
        vals, vecs_R = spla.eigs(L_csr, k=k_eff, sigma=1e-9, which="LM")
    except Exception:
        # Fallback to dense
        L_dense = L_csr.toarray()
        vals, vecs_R = np.linalg.eig(L_dense)
        # Sort by closeness to zero real part
        order = np.argsort(np.abs(np.real(vals)))
        vals = vals[order[:k_eff]]
        vecs_R = vecs_R[:, order[:k_eff]]

    # Get left eigenvectors (L†)
    try:
        _, vecs_L = spla.eigs(L_csr.getH(), k=k_eff, sigma=np.conj(1e-9), which="LM")
    except Exception:
        L_dense = L_csr.toarray()
        _, vecs_L = np.linalg.eig(L_dense.conj().T)
        order = np.argsort(np.abs(np.real(vals)))
        vecs_L = vecs_L[:, order[:k_eff]]

    K_factors = []
    for i in range(min(len(vals), vecs_R.shape[1], vecs_L.shape[1])):
        R = vecs_R[:, i]
        L_vec = vecs_L[:, i]
        norm_R = np.linalg.norm(R)
        norm_L = np.linalg.norm(L_vec)
        inner = np.abs(np.vdot(L_vec, R))
        if inner > 1e-15:
            K = (norm_R * norm_L) / inner
        else:
            K = float("inf")
        K_factors.append(float(K))

    return np.array(K_factors), np.arange(len(K_factors))


def liouvillian_diagnostics(
    L: sp.spmatrix | np.ndarray,
    *,
    k: int = 8,
    steady_tol: float = 1e-12,
    normality_tol: float = 0.1,
) -> LiouvillianDiagnostics:
    """Compute comprehensive Liouvillian diagnostics.

    Parameters
    ----------
    L : sparse or dense array
        Liouvillian superoperator.
    k : int
        Number of eigenvalues to compute.
    steady_tol : float
        Tolerance for identifying steady-state eigenvalues.
    normality_tol : float
        Threshold for ∆_sym/∆_L ratio to be considered "normal".

    Returns
    -------
    LiouvillianDiagnostics
        Comprehensive diagnostics including ∆_L, ∆_sym, Petermann factors.
    """
    L_csr = _to_csr(L)
    dim = L_csr.shape[0]

    if dim <= 1:
        return LiouvillianDiagnostics(
            delta_L_hz=0.0,
            delta_sym_hz=0.0,
            petermann_K=1.0,
            petermann_max=1.0,
            normality_ratio=1.0,
            eigs=np.array([], dtype=np.complex128),
            sym_eigs=np.array([], dtype=float),
            is_normal=True,
            trace_distance=0.0,
        )

    # Compute spectral gap ∆_L
    gap_result = liouvillian_gap(L_csr, k=k, steady_tol=steady_tol)
    delta_L = float(gap_result.get("gap_hz", 0.0))
    eigs = gap_result.get("eigs", np.array([], dtype=np.complex128))

    # Compute symmetrized Liouvillian and its gap
    L_sym = symmetrized_liouvillian(L_csr)
    sym_eigs = _extract_traceless_subspace(L_sym, dim)

    # ∆_sym = -min(eigenvalue) on traceless subspace
    if len(sym_eigs) > 0:
        delta_sym = float(-np.min(sym_eigs))
    else:
        delta_sym = delta_L

    # Ensure delta_sym >= delta_L (theoretical bound)
    delta_sym = max(delta_sym, delta_L)

    # Normality ratio
    if delta_L > 1e-15:
        normality_ratio = delta_sym / delta_L
    else:
        normality_ratio = 1.0

    # Compute Petermann factors
    K_factors, _ = compute_petermann_factors(L_csr, k=k)
    petermann_K = float(K_factors[0]) if len(K_factors) > 0 else 1.0
    petermann_max = float(np.max(K_factors)) if len(K_factors) > 0 else 1.0

    # Trace distance measuring non-normality: ||L - L♯||_F / ||L||_F
    L_adj = L_csr.getH()
    diff = L_csr - L_adj
    if sp.issparse(diff):
        norm_diff = spla.norm(diff, "fro")
        norm_L = spla.norm(L_csr, "fro")
    else:
        norm_diff = np.linalg.norm(diff, "fro")
        norm_L = np.linalg.norm(L_csr.toarray(), "fro")

    trace_distance = float(norm_diff / max(norm_L, 1e-15))

    is_normal = (abs(normality_ratio - 1.0) < normality_tol) and (trace_distance < normality_tol)

    return LiouvillianDiagnostics(
        delta_L_hz=delta_L,
        delta_sym_hz=delta_sym,
        petermann_K=petermann_K,
        petermann_max=petermann_max,
        normality_ratio=normality_ratio,
        eigs=eigs,
        sym_eigs=sym_eigs,
        is_normal=is_normal,
        trace_distance=trace_distance,
    )


def gap_sensitivity_bound(diagnostics: LiouvillianDiagnostics, perturbation_norm: float) -> tuple[float, float]:
    """Bound on spectral gap shift under perturbation.

    For non-normal Liouvillians, the spectral gap can shift by up to
    K × ||δL|| where K is the Petermann factor.

    Parameters
    ----------
    diagnostics : LiouvillianDiagnostics
        Pre-computed Liouvillian diagnostics.
    perturbation_norm : float
        Frobenius norm of the perturbation δL.

    Returns
    -------
    (lower, upper) : tuple[float, float]
        Bounds on the perturbed spectral gap.
    """
    delta_L = diagnostics.delta_L_hz
    K = diagnostics.petermann_K
    shift = K * float(perturbation_norm)

    lower = max(0.0, delta_L - shift)
    upper = delta_L + shift

    return (lower, upper)


__all__ = [
    "RingParams",
    "AsymmetricChainParams",
    "build_ring_hamiltonian",
    "build_ring_liouvillian",
    "build_asymmetric_chain_hamiltonian",
    "build_asymmetric_chain_liouvillian",
    "spectral_gap",
    "symmetrized_gap",
    "petermann_factor",
    "liouvillian_ops",
    "liouvillian_gap",
    "liouvillian_gap_hz",
    "heff_ops_ang",
    "heff_transient_gap_hz",
    # Enhanced diagnostics (n-2.pdf §2)
    "LiouvillianDiagnostics",
    "symmetrized_liouvillian",
    "compute_petermann_factors",
    "liouvillian_diagnostics",
    "gap_sensitivity_bound",
]
