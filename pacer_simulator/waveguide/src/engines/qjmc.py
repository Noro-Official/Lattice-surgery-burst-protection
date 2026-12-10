"""Quantum-jump Monte Carlo (first-passage) utilities and estimators.

Purpose
- Generate censoring-aware first-passage shards for ring+drain using a minimal CTQJ
  approximation consistent with an effective non-Hermitian model ``H_eff``.
- Provide Kaplan–Meier survival and Nelson–Aalen cumulative hazard with Greenwood CIs.

Public API
- ``Engine.first_passage(cfg) -> FirstPassageResult`` (batch FP with hazard-flatness gates)
- ``first_passage_times(H, L_ops, obs_window_s, n_traj, seed, *, run_id, shard_id, dt_s, solver_options)``
  (streaming FP rows for shard writers)
- ``km_from_shards(shards) -> survival_table``
- ``first_passage_identity_check(shards, tolerance=...) -> (pass, details)``
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


def _pav_nonincreasing(values: np.ndarray) -> np.ndarray:
    """Simple isotonic regression enforcing non-increasing sequence."""

    arr = np.asarray(values, dtype=float).copy()
    if arr.size <= 1:
        return arr
    changed = True
    while changed:
        changed = False
        for i in range(arr.size - 1):
            if arr[i] < arr[i + 1]:
                avg = 0.5 * (arr[i] + arr[i + 1])
                arr[i] = avg
                arr[i + 1] = avg
                j = i
                while j > 0 and arr[j - 1] < arr[j]:
                    avg2 = 0.5 * (arr[j - 1] + arr[j])
                    arr[j - 1] = avg2
                    arr[j] = avg2
                    j -= 1
                changed = True
    return arr
from collections import Counter
import math
import os
import numpy as np  # type: ignore
from scipy.stats import theilslopes  # type: ignore
try:  # optional GPU backend
    import cupy as cp  # type: ignore
except ModuleNotFoundError:  # pragma: no cover - optional dependency
    cp = None  # type: ignore

from ..utils.logging import log
from ..utils.seed import derive_seed
from ..physics.rings import make_ring_chain, effective_nonhermitian

_Z_975 = 1.959963984540054  # two-sided 95% normal quantile
_TWO_PI = 2.0 * np.pi


@dataclass(frozen=True)
class QJMCConfig:
    """Lightweight configuration for first-passage sampling.

    Parameters
    ----------
    ntraj:
        Number of trajectories to sample.
    dt_s:
        Discrete integration time step in seconds.
    t_max_s:
        Right-censoring horizon in seconds. Trajectories that do not jump before
        ``t_max_s`` are marked as censored.
    seed:
        Optional RNG seed forwarded to ``numpy.random.default_rng``.
    """

    ntraj: int = 1000
    dt_s: float = 1e-7
    t_max_s: float = 1e-2
    seed: int | None = None


def _gamma_matrix_basic(L_ops: Iterable[np.ndarray]) -> np.ndarray:
    """Return Γ = Σ L†L (Hz) for a collection of collapse operators."""

    first = True
    gamma = None
    for op in L_ops:
        arr = np.asarray(op, dtype=np.complex128)
        term = arr.conj().T @ arr
        gamma = term if first else (gamma + term)
        first = False
    if gamma is None:
        raise ValueError("At least one collapse operator required")
    return gamma


def _looks_like_state_vector(arg: Any) -> bool:
    """Heuristic to detect whether ``arg`` behaves like a state vector."""

    if isinstance(arg, np.ndarray):
        arr = arg
    elif isinstance(arg, Sequence) and not isinstance(arg, (str, bytes)):
        arr = np.asarray(arg)
    else:
        return False
    return arr.ndim == 1 and arr.size >= 2


def _first_passage_times_basic(
    H_hz: np.ndarray,
    L_ops: Iterable[np.ndarray],
    psi0: np.ndarray,
    cfg: QJMCConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample first-passage times using a fixed-step quantum-jump scheme."""

    H = np.asarray(H_hz, dtype=np.complex128)
    psi_vec = np.asarray(psi0, dtype=np.complex128).reshape(-1)
    if H.ndim != 2 or H.shape[0] != H.shape[1]:
        raise ValueError("H_hz must be a square matrix")
    if psi_vec.shape[0] != H.shape[0]:
        raise ValueError("psi0 dimension mismatch")

    G = _gamma_matrix_basic(L_ops)
    Heff = _TWO_PI * H - 0.5j * G

    ntraj = int(cfg.ntraj)
    if ntraj < 1:
        raise ValueError("ntraj must be positive")
    if float(cfg.dt_s) <= 0.0 or not np.isfinite(float(cfg.dt_s)):
        raise ValueError("dt_s must be finite and positive")
    if float(cfg.t_max_s) <= 0.0 or not np.isfinite(float(cfg.t_max_s)):
        raise ValueError("t_max_s must be finite and positive")
    times = np.zeros(ntraj, dtype=float)
    cens = np.zeros(ntraj, dtype=bool)
    rng = np.random.default_rng(cfg.seed)

    base_state = psi_vec.copy()
    norm = np.linalg.norm(base_state)
    if norm == 0.0:
        raise ValueError("psi0 must be non-zero")
    base_state /= norm

    for idx in range(ntraj):
        psi = base_state.copy()
        t = 0.0
        jumped = False
        while t < float(cfg.t_max_s):
            gamma = float(np.real(np.vdot(psi, G @ psi)))
            # The exact constant-hazard probability avoids probabilities above
            # one for coarse steps and remains accurate when Γ·dt is not small.
            p_jump = float(-np.expm1(-max(0.0, gamma) * float(cfg.dt_s)))
            if rng.random() < p_jump:
                jumped = True
                break
            psi = psi + (-1j * (Heff @ psi)) * float(cfg.dt_s)
            nrm = np.linalg.norm(psi)
            if nrm == 0.0:
                jumped = True
                break
            psi /= nrm
            t += float(cfg.dt_s)

        times[idx] = t
        cens[idx] = not jumped

    return times, cens

# =========================
# Configuration & Result IO
# =========================

@dataclass(slots=True)
class FirstPassageConfig:
    """Configuration bundle for :meth:`Engine.first_passage`.

    All times are in seconds; all rates are in Hz (s^-1).
    """

    t_max: float
    n_min: int = 2_000
    n_max: int = 200_000
    batch: int = 1_000
    seed: Optional[int] = None

    # Precision targets around the survival at ``t_star``
    t_star: Optional[float] = None
    eps_logS: float = 0.15
    eps_S_rel: float = 0.20
    eps_h_rel: float = 0.35

    # Tail hazard flatness gate
    tail_frac_start: float = 0.9
    tail_bins: int = 6
    cv_tol: float = 0.30
    ratio_tol: float = 1.75
    r2_min: float = 0.85
    tail_mass_frac: float = 0.10
    tail_ci_alpha: float = 0.90
    tail_min_points: int = 6
    min_tail_exposure: float = 1e-4

    # Overrides / guards for downstream consumers
    hazard_p_min_override: float = 0.0
    max_tail_rate_hz_override: float = 0.0

    # Operational toggles
    fail_fast_nan: bool = True
    track_meta: bool = False
    norm_drift_tol: float = 0.05  # max allowed |norm-1| deviation before flagging

    def __post_init__(self) -> None:
        """Validate sampling and gate parameters before a run starts.

        The old implementation silently accepted impossible configurations
        (for example ``n_min > n_max`` or a zero observation window).  Those
        configurations produced an apparently valid, empty or underpowered
        result and made downstream gates difficult to interpret.
        """
        if not np.isfinite(float(self.t_max)) or float(self.t_max) <= 0.0:
            raise ValueError("t_max must be a finite positive number of seconds")
        if int(self.n_min) < 1 or int(self.n_max) < int(self.n_min):
            raise ValueError("n_max must be at least n_min >= 1")
        if int(self.batch) < 1:
            raise ValueError("batch must be a positive integer")
        if not (0.0 < float(self.tail_frac_start) < 1.0):
            raise ValueError("tail_frac_start must lie strictly between 0 and 1")
        if int(self.tail_bins) < 2 or int(self.tail_min_points) < 2:
            raise ValueError("tail_bins and tail_min_points must be at least 2")
        for name in ("eps_logS", "eps_S_rel", "eps_h_rel", "cv_tol", "ratio_tol", "r2_min", "tail_mass_frac", "min_tail_exposure", "norm_drift_tol"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if not 0.0 < float(self.tail_ci_alpha) < 1.0:
            raise ValueError("tail_ci_alpha must lie strictly between 0 and 1")
        if not 0.0 <= float(self.r2_min) <= 1.0:
            raise ValueError("r2_min must lie in [0, 1]")
        if self.t_star is not None and (
            not np.isfinite(float(self.t_star)) or float(self.t_star) < 0.0 or float(self.t_star) > float(self.t_max)
        ):
            raise ValueError("t_star must be finite and lie in [0, t_max]")


class FirstPassageResult(Dict[str, Any]):
    """Dictionary-like survival summary produced by :meth:`Engine.first_passage`."""


# ==============================
# Batch First-Passage Monte Carlo
# ==============================

class Engine:
    """Base QJMC engine providing a first-passage Monte Carlo driver."""
    __slots__ = ("_model", "_diag_max_step")

    def __init__(
        self,
        Heff: Optional[Any] = None,
        collapse_ops: Optional[List[Any]] = None,
        *,
        dt_s: Optional[float] = None,
        solver_options: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Optionally configure the engine with ``H_eff`` and collapse operators."""
        self._model: Optional[_QJMCModel] = None
        self._diag_max_step = float("nan")
        if Heff is not None:
            Heff_arr = np.array(Heff, dtype=np.complex128)
            if Heff_arr.size == 0:
                raise ValueError("Effective Hamiltonian must be non-empty")
            ops = list(collapse_ops or [])
            self._model = _prepare_qjmc_model(
                Heff_arr,
                ops,
                dt_s=dt_s,
                solver_options=solver_options,
            )
            self._diag_max_step = float(self._model.diag_max_step)

    def simulate_trajectory(
        self, t_max: float, rng: np.random.Generator
    ) -> Tuple[Optional[float], Dict[str, Any]]:
        """Simulate a single trajectory until ``t_max``.

        Implementations must return the first-passage time (seconds) or ``None`` when no
        event occurs before ``t_max`` together with optional metadata.
        """
        if self._model is None:
            raise NotImplementedError

        window = float(t_max)
        event_time, censored, details = _simulate_qjmc_single(
            self._model, window, rng
        )
        meta: Dict[str, Any] = {
            "censored": bool(censored),
            "event_time_s": float(min(event_time, window)),
            "time_step_s": float(self._diag_max_step),
        }
        if details:
            meta.update(details)
        if meta.get("jump_channel") is not None:
            meta["jump_channel"] = int(meta["jump_channel"])
        if meta.get("hazard_rate_hz") is not None:
            meta["hazard_rate_hz"] = float(meta["hazard_rate_hz"])
        if meta.get("jump_role") is not None:
            meta["jump_role"] = str(meta["jump_role"])
        meta.setdefault("step_index", -1)
        hit_time: Optional[float]
        if censored:
            hit_time = None
        else:
            hit_time = float(min(event_time, window))
        return hit_time, meta

    def first_passage(self, cfg: FirstPassageConfig) -> FirstPassageResult:
        """Collect first-passage samples and run Kaplan–Meier diagnostics."""
        rng = np.random.default_rng(cfg.seed)
        times: List[float] = []
        censored: List[bool] = []
        metas: List[Dict[str, Any]] = []
        norm_flags: List[bool] = []
        norm_bounds: List[Tuple[float, float]] = []
        early_stop = False

        def _abort_on_nan(arr: np.ndarray, name: str) -> None:
            if cfg.fail_fast_nan and np.isnan(arr).any():
                raise FloatingPointError(f"NaN encountered in {name}")

        while len(times) < cfg.n_max:
            batch = min(cfg.batch, cfg.n_max - len(times))
            for _ in range(batch):
                t_hit, meta = self.simulate_trajectory(cfg.t_max, rng)
                if t_hit is None:
                    times.append(float("nan"))
                    censored.append(True)
                else:
                    times.append(float(t_hit))
                    censored.append(False)
                if cfg.track_meta:
                    metas.append(meta or {})
                norm_flags.append(bool(meta.get("norm_drift_flag", False)))
                norm_bounds.append(
                    (
                        float(meta.get("norm_min", float("nan"))),
                        float(meta.get("norm_max", float("nan"))),
                    )
                )

            if len(times) < cfg.n_min:
                continue

            arr_t = np.array(times, dtype=float)
            arr_c = np.array(censored, dtype=bool)
            _abort_on_nan(arr_t[~arr_c], "event_times")

            km = _km_and_na(arr_t, arr_c, cfg.t_max)
            t_star = _choose_t_star(cfg, km, arr_t, arr_c)
            precision_ok = _km_precision_ok(km, t_star, cfg)
            tail = _tail_flatness(km, cfg)

            if precision_ok and tail["flatness_pass"]:
                early_stop = True
                break

        arr_t = np.array(times, dtype=float)
        arr_c = np.array(censored, dtype=bool)
        _abort_on_nan(arr_t[~arr_c], "event_times")
        km = _km_and_na(arr_t, arr_c, cfg.t_max)
        t_star = _choose_t_star(cfg, km, arr_t, arr_c)
        tail = _tail_flatness(km, cfg)

        # Filter out NaNs before summarizing norm drift to avoid spurious warnings
        norm_mins = [b[0] for b in norm_bounds if np.isfinite(b[0])]
        norm_maxs = [b[1] for b in norm_bounds if np.isfinite(b[1])]
        norm_min = float(np.nanmin(norm_mins)) if norm_mins else float("nan")
        norm_max = float(np.nanmax(norm_maxs)) if norm_maxs else float("nan")
        norm_violation = bool(
            np.isfinite(norm_min)
            and np.isfinite(norm_max)
            and (norm_min < 1.0 - cfg.norm_drift_tol or norm_max > 1.0 + cfg.norm_drift_tol)
        )

        result: FirstPassageResult = FirstPassageResult(
            times=arr_t,
            censored=arr_c,
            n=int(len(arr_t)),
            t_max=float(cfg.t_max),
            t_star=float(t_star),
            km=km,
            tail=tail,
            early_stop=bool(early_stop),
            norm_drift_violation=norm_violation,
            norm_drift_fraction=float(np.mean(norm_flags)) if norm_flags else 0.0,
            norm_flags_count=int(np.count_nonzero(norm_flags)),
            norm_min=norm_min,
            norm_max=norm_max,
            meta=metas if cfg.track_meta else None,
        )
        return result


QJMC_Engine = Engine


# ======================
# Internal QJMC helpers
# ======================

@dataclass(slots=True)
class _QJMCModel:
    G: np.ndarray
    collapse_ops: List[np.ndarray]
    channel_roles: List[str]
    psi_init: np.ndarray
    solver_method: str
    solver_kwargs: Dict[str, Any]
    rtol: float
    atol: float
    diag_max_step: float
    n_sites: int
    max_rate_hz: float
    backend: str
    G_gpu: Optional[Any] = None
    collapse_ops_gpu: Optional[List[Any]] = None
    psi_init_gpu: Optional[Any] = None


_TERMINAL_TAGS = frozenset({"terminal", "drain", "sink", "target"})


def _normalize_qjmc_backend(backend: Any, use_gpu: Any) -> str:
    chosen: str
    if use_gpu is not None:
        chosen = "cupy" if bool(use_gpu) else "cpu"
    elif backend is None:
        chosen = "cpu"
    else:
        chosen = str(backend).strip().lower()

    if chosen in ("gpu", "cuda", "cupy"):
        chosen = "cupy"
    elif chosen in ("cpu", "numpy", "np"):
        chosen = "cpu"
    else:
        log("qjmc_backend_unknown", backend=str(backend), fallback="cpu")
        chosen = "cpu"

    if chosen == "cupy":
        if cp is None:
            log("qjmc_backend_unavailable", backend="cupy", fallback="cpu")
            chosen = "cpu"
        else:
            cuda_path = os.environ.get("CUDA_PATH") or "/usr/local/cuda"
            if not os.path.isdir(cuda_path):
                log("qjmc_backend_unavailable", backend="cupy", fallback="cpu", reason="cuda_path_missing")
                chosen = "cpu"
            else:
                try:
                    if int(cp.cuda.runtime.getDeviceCount()) <= 0:
                        log(
                            "qjmc_backend_unavailable",
                            backend="cupy",
                            fallback="cpu",
                            reason="no_cuda_device",
                        )
                        chosen = "cpu"
                except Exception:
                    log("qjmc_backend_unavailable", backend="cupy", fallback="cpu", reason="cuda_probe_failed")
                    chosen = "cpu"

    return chosen


def _prepare_qjmc_model(
    Heff: np.ndarray,
    collapse_ops: List[Any],
    *,
    dt_s: Optional[float],
    solver_options: Optional[Dict[str, Any]],
) -> _QJMCModel:
    Heff = np.asarray(Heff, dtype=np.complex128)
    if Heff.ndim != 2 or Heff.shape[0] != Heff.shape[1]:
        raise ValueError("Effective Hamiltonian must be square")

    n = int(Heff.shape[0])

    def _to_matrix(obj: Any) -> np.ndarray:
        if hasattr(obj, "full"):
            arr = np.asarray(obj.full(), dtype=np.complex128)
        elif hasattr(obj, "toarray"):
            arr = np.asarray(obj.toarray(), dtype=np.complex128)
        else:
            arr = np.asarray(obj, dtype=np.complex128)
        arr = np.atleast_2d(arr)
        if arr.shape != (n, n):
            raise ValueError(f"Collapse operator has shape {arr.shape}, expected {(n, n)}")
        return arr

    collapse_mats: List[np.ndarray] = []
    channel_roles: List[str] = []

    def _append(op: Any, role: Optional[str] = None) -> None:
        collapse_mats.append(_to_matrix(op))
        channel_roles.append((role or "internal").lower())

    if collapse_ops:
        for item in collapse_ops:
            role: Optional[str] = None
            op = item
            if isinstance(item, str):
                continue
            if isinstance(item, dict):
                if "op" in item:
                    op = item["op"]
                elif "matrix" in item:
                    op = item["matrix"]
                role = str(item.get("role") or item.get("label") or item.get("kind") or "internal")
            elif isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], str):
                op = item[0]
                role = item[1]
            _append(op, role)
    else:
        kin, k2 = _infer_rates_from_Heff(Heff)
        if kin > 0.0:
            for idx in range(n):
                op = np.zeros((n, n), dtype=np.complex128)
                op[idx, idx] = math.sqrt(kin)
                _append(op, "internal")
        if k2 > 0.0:
            op = np.zeros((n, n), dtype=np.complex128)
            op[-1, -1] = math.sqrt(k2)
            _append(op, "terminal")
        log(
            "qjmc_infer_ops",
            kin_hz=float(kin),
            k2_hz=float(k2),
            n_sites=int(n),
            roles=[str(role) for role in channel_roles],
        )

    if not collapse_mats:
        raise ValueError("No collapse operators provided or inferred; cannot run QJMC trajectory")

    # Validate Γ = Σ L†L is PSD and log its extrema
    gamma = np.zeros((n, n), dtype=np.complex128)
    for L in collapse_mats:
        gamma += L.conj().T @ L
    # Γ is Hermitian even when the collapse matrices are complex.  Taking
    # ``gamma.real`` discards imaginary off-diagonal couplings and can report
    # a wrong spectrum (or even reject a valid operator set), so explicitly
    # symmetrize before the PSD check.
    gamma_herm = 0.5 * (gamma + gamma.conj().T)
    evals = np.linalg.eigvalsh(gamma_herm).real
    if float(np.min(evals)) < -1e-9:
        raise ValueError(f"QJMC collapse operators yield non-PSD Gamma (min eig={np.min(evals):.3e})")
    max_rate = float(np.max(evals)) if evals.size else 0.0
    log(
        "qjmc_gamma_spectrum",
        min_eig=float(np.min(evals)),
        max_eig=float(np.max(evals)),
        trace=float(np.trace(gamma).real),
    )

    solver_cfg = dict(solver_options or {})
    backend_raw = solver_cfg.pop("backend", None)
    use_gpu = solver_cfg.pop("use_gpu", None)
    backend = _normalize_qjmc_backend(backend_raw, use_gpu)
    if dt_s is not None and "max_step" not in solver_cfg:
        solver_cfg["max_step"] = max(float(dt_s), 0.0)

    max_step = solver_cfg.get("max_step")
    if max_step is not None:
        normalized = max(float(max_step), 0.0)
        if normalized <= 0.0:
            solver_cfg.pop("max_step", None)
        else:
            solver_cfg["max_step"] = normalized

    solver_method = str(solver_cfg.pop("method", "BDF"))
    rtol = float(solver_cfg.pop("rtol", 1e-7))
    atol = float(solver_cfg.pop("atol", 1e-9))
    diag_max_step = float(solver_cfg.get("max_step", float("nan"))) if solver_cfg else float("nan")
    if (not np.isfinite(diag_max_step) or diag_max_step <= 0.0) and dt_s is not None:
        diag_max_step = float(dt_s)

    psi_init = np.zeros(n, dtype=np.complex128)
    psi_init[0] = 1.0 + 0.0j

    # Convert Hz Hamiltonian to rad/s while keeping Lindblad rates in Hz.
    H_eff_hz = Heff
    H_coherent = H_eff_hz + 0.5j * gamma
    G = (-1j * (_TWO_PI * H_coherent)) - 0.5 * gamma

    return _QJMCModel(
        G=G,
        collapse_ops=collapse_mats,
        channel_roles=channel_roles,
        psi_init=psi_init,
        solver_method=solver_method,
        solver_kwargs=solver_cfg,
        rtol=rtol,
        atol=atol,
        diag_max_step=diag_max_step,
        n_sites=n,
        max_rate_hz=max_rate,
        backend=backend,
    )


def _fallback_dt(model: _QJMCModel, window: float) -> float:
    dt_candidates: List[float] = []
    if np.isfinite(model.diag_max_step) and model.diag_max_step > 0.0:
        dt_candidates.append(float(model.diag_max_step))
    if model.max_rate_hz > 0.0:
        dt_candidates.append(0.1 / float(model.max_rate_hz))
    if window > 0.0:
        dt_candidates.append(float(window) / 1000.0)
    dt = min(dt_candidates) if dt_candidates else 1e-6
    return max(float(dt), 1e-12)


def _simulate_qjmc_fixed_step(
    model: _QJMCModel,
    window: float,
    rng: np.random.Generator,
    threshold: float,
    *,
    reason: str,
) -> Tuple[float, bool, Dict[str, Any]]:
    window = float(window)
    psi = np.asarray(model.psi_init, dtype=np.complex128).copy()
    dt = _fallback_dt(model, window)
    t = 0.0
    steps = 0
    norm_sq = float(np.vdot(psi, psi).real)
    norm_min = norm_sq
    norm_max = norm_sq

    event_time = float(window)
    censored = True
    hazard_final = 0.0
    jump_channel: Optional[int] = None
    jump_role: Optional[str] = None
    norm_sq_event: Optional[float] = None

    while t < window:
        steps += 1
        step = min(dt, max(window - t, 0.0))
        if step <= 0.0:
            break
        psi = psi + (model.G @ psi) * step
        t = min(t + step, window)
        norm_sq = float(np.vdot(psi, psi).real)
        if not np.isfinite(norm_sq):
            norm_sq = float("nan")
            break
        if norm_sq < 0.0:
            norm_sq = 0.0
        norm_min = min(norm_min, norm_sq)
        norm_max = max(norm_max, norm_sq)
        if norm_sq <= threshold:
            norm_sq_event = norm_sq
            psi_norm = psi / math.sqrt(norm_sq) if norm_sq > 0.0 else psi
            weights: List[float] = []
            for L in model.collapse_ops:
                vec = L @ psi_norm
                weight = float(np.vdot(vec, vec).real)
                if weight < 0.0:
                    weight = 0.0
                weights.append(weight)
            total = float(sum(weights))
            hazard_final = total
            if total > 0.0:
                r = float(rng.random()) * total
                acc = 0.0
                for idx, w in enumerate(weights):
                    acc += w
                    if r <= acc or idx == len(weights) - 1:
                        jump_channel = idx
                        break
                if jump_channel is not None:
                    role = model.channel_roles[jump_channel] if jump_channel < len(model.channel_roles) else "internal"
                    jump_role = role
                    censored = role not in _TERMINAL_TAGS
            event_time = float(min(t, window))
            break

    norm_final = float(norm_sq) if np.isfinite(norm_sq) else float("nan")
    norm_drift_flag = bool(np.isfinite(norm_max) and (norm_max > 1.05 or norm_min < 0.0))

    meta: Dict[str, Any] = {
        "hazard_rate_hz": float(hazard_final),
        "jump_channel": jump_channel,
        "jump_role": jump_role,
        "threshold": float(threshold),
        "solver_status": -2,
        "solver_message": str(reason),
        "nfev": int(steps),
        "max_step_s": float(dt),
        "norm_min": float(norm_min),
        "norm_max": float(norm_max),
        "norm_final": norm_final,
        "norm_drift_flag": norm_drift_flag,
        "solver_fallback": True,
    }
    if norm_sq_event is not None:
        meta["norm_sq_event"] = float(norm_sq_event)
    return float(event_time), bool(censored), meta


def _ensure_gpu_arrays(model: _QJMCModel) -> Tuple[Any, Any, List[Any]]:
    if cp is None:
        raise RuntimeError("cupy is not available")
    if model.G_gpu is None or model.psi_init_gpu is None or model.collapse_ops_gpu is None:
        model.G_gpu = cp.asarray(model.G)
        model.psi_init_gpu = cp.asarray(model.psi_init)
        model.collapse_ops_gpu = [cp.asarray(op) for op in model.collapse_ops]
    return model.G_gpu, model.psi_init_gpu, model.collapse_ops_gpu


def _simulate_qjmc_fixed_step_gpu(
    model: _QJMCModel,
    window: float,
    rng: np.random.Generator,
    threshold: float,
    *,
    reason: str,
) -> Tuple[float, bool, Dict[str, Any]]:
    if cp is None:
        return _simulate_qjmc_fixed_step(model, window, rng, threshold, reason=f"{reason}:cupy_missing")

    window = float(window)
    dt = _fallback_dt(model, window)
    t = 0.0
    steps = 0

    G_gpu, psi_init_gpu, collapse_ops_gpu = _ensure_gpu_arrays(model)
    psi = psi_init_gpu.copy()

    norm_sq = float(cp.real(cp.vdot(psi, psi)).item())
    norm_min = norm_sq
    norm_max = norm_sq

    event_time = float(window)
    censored = True
    hazard_final = 0.0
    jump_channel: Optional[int] = None
    jump_role: Optional[str] = None
    norm_sq_event: Optional[float] = None

    while t < window:
        steps += 1
        step = min(dt, max(window - t, 0.0))
        if step <= 0.0:
            break
        psi = psi + (G_gpu @ psi) * step
        t = min(t + step, window)
        norm_sq = float(cp.real(cp.vdot(psi, psi)).item())
        if not np.isfinite(norm_sq):
            norm_sq = float("nan")
            break
        if norm_sq < 0.0:
            norm_sq = 0.0
        norm_min = min(norm_min, norm_sq)
        norm_max = max(norm_max, norm_sq)
        if norm_sq <= threshold:
            norm_sq_event = norm_sq
            psi_norm = psi / cp.sqrt(norm_sq) if norm_sq > 0.0 else psi
            weights: List[float] = []
            for L in collapse_ops_gpu:
                vec = L @ psi_norm
                weight = float(cp.real(cp.vdot(vec, vec)).item())
                if weight < 0.0:
                    weight = 0.0
                weights.append(weight)
            total = float(sum(weights))
            hazard_final = total
            if total > 0.0:
                r = float(rng.random()) * total
                acc = 0.0
                for idx, w in enumerate(weights):
                    acc += w
                    if r <= acc or idx == len(weights) - 1:
                        jump_channel = idx
                        break
                if jump_channel is not None:
                    role = model.channel_roles[jump_channel] if jump_channel < len(model.channel_roles) else "internal"
                    jump_role = role
                    censored = role not in _TERMINAL_TAGS
            event_time = float(min(t, window))
            break

    norm_final = float(norm_sq) if np.isfinite(norm_sq) else float("nan")
    norm_drift_flag = bool(np.isfinite(norm_max) and (norm_max > 1.05 or norm_min < 0.0))

    meta: Dict[str, Any] = {
        "hazard_rate_hz": float(hazard_final),
        "jump_channel": jump_channel,
        "jump_role": jump_role,
        "threshold": float(threshold),
        "solver_status": -2,
        "solver_message": str(reason),
        "nfev": int(steps),
        "max_step_s": float(dt),
        "norm_min": float(norm_min),
        "norm_max": float(norm_max),
        "norm_final": norm_final,
        "norm_drift_flag": norm_drift_flag,
        "solver_fallback": True,
        "backend": "cupy",
    }
    if norm_sq_event is not None:
        meta["norm_sq_event"] = float(norm_sq_event)
    return float(event_time), bool(censored), meta


def _simulate_qjmc_single(
    model: _QJMCModel, window: float, rng: np.random.Generator
) -> Tuple[float, bool, Dict[str, Any]]:
    """Integrate ``H_eff`` until the stochastic jump threshold is reached."""
    n = int(model.n_sites)
    window = float(window)
    psi0 = model.psi_init

    threshold = float(rng.random())
    if threshold <= 0.0:
        threshold = 1e-12

    if model.backend == "cupy":
        try:
            return _simulate_qjmc_fixed_step_gpu(
                model,
                window,
                rng,
                threshold,
                reason="gpu_backend",
            )
        except Exception as exc:
            return _simulate_qjmc_fixed_step(
                model,
                window,
                rng,
                threshold,
                reason=f"gpu_backend_failed:{exc}",
            )

    from scipy.integrate import solve_ivp  # type: ignore

    def _rhs(_: float, y: np.ndarray) -> np.ndarray:
        psi_vec = y[:n] + 1j * y[n:]
        dpsi = model.G @ psi_vec
        out = np.empty_like(y)
        out[:n] = dpsi.real
        out[n:] = dpsi.imag
        return out

    def _event(_: float, y: np.ndarray) -> float:
        psi_vec = y[:n] + 1j * y[n:]
        norm_sq = float(np.vdot(psi_vec, psi_vec).real)
        return norm_sq - threshold

    _event.terminal = True  # type: ignore[attr-defined]
    _event.direction = -1.0  # type: ignore[attr-defined]

    y0 = np.empty(2 * n, dtype=float)
    y0[:n] = psi0.real
    y0[n:] = psi0.imag

    solver_kwargs = dict(model.solver_kwargs)
    if np.isfinite(model.diag_max_step) and model.diag_max_step > 0:
        solver_kwargs.setdefault("max_step", float(model.diag_max_step))
        solver_kwargs.setdefault("dense_output", False)
    try:
        sol = solve_ivp(
            _rhs,
            (0.0, window),
            y0,
            method=model.solver_method,
            rtol=model.rtol,
            atol=model.atol,
            events=_event,
            **solver_kwargs,
        )
    except Exception as exc:
        return _simulate_qjmc_fixed_step(
            model,
            window,
            rng,
            threshold,
            reason=f"solve_ivp_error:{exc}",
        )
    if int(getattr(sol, "status", 0)) < 0:
        return _simulate_qjmc_fixed_step(
            model,
            window,
            rng,
            threshold,
            reason=str(getattr(sol, "message", "solve_ivp_failed")),
        )
    if not np.isfinite(getattr(sol, "y", np.array([0.0]))).all():
        return _simulate_qjmc_fixed_step(
            model,
            window,
            rng,
            threshold,
            reason="solve_ivp_nan",
        )

    event_time = float(window)
    censored = True
    hazard_final = 0.0
    jump_channel: Optional[int] = None
    jump_role: Optional[str] = None
    norm_sq_event: Optional[float] = None
    norm_min = float("nan")
    norm_max = float("nan")
    norm_final = float("nan")

    if sol.t_events and sol.t_events[0].size > 0:
        t_event = float(sol.t_events[0][0])
        y_event = sol.y_events[0][0]
        psi_event = (y_event[:n] + 1j * y_event[n:]).astype(np.complex128, copy=True)
        norm_sq = float(np.vdot(psi_event, psi_event).real)
        norm_sq_event = norm_sq
        if norm_sq > 0.0:
            psi_norm = psi_event / math.sqrt(norm_sq)
        else:
            psi_norm = psi_event
        weights: List[float] = []
        for L in model.collapse_ops:
            vec = L @ psi_norm
            weight = float(np.vdot(vec, vec).real)
            if weight < 0.0:
                weight = 0.0
            weights.append(weight)
        total = float(sum(weights))
        hazard_final = total
        if total > 0.0:
            r = float(rng.random()) * total
            acc = 0.0
            for idx, w in enumerate(weights):
                acc += w
                if r <= acc or idx == len(weights) - 1:
                    jump_channel = idx
                    break
            if jump_channel is not None:
                role = model.channel_roles[jump_channel] if jump_channel < len(model.channel_roles) else "internal"
                jump_role = role
                censored = role not in _TERMINAL_TAGS
                event_time = min(t_event, window)
        else:
            event_time = min(t_event, window)
    else:
        event_time = float(window)

    # Norm diagnostics over the integration window
    if hasattr(sol, "y") and sol.y.size > 0:
        y_full = np.asarray(sol.y, dtype=float)
        # columns are time samples
        psi_full = y_full[:n, :] + 1j * y_full[n:, :]
        norms = np.sum(np.conj(psi_full) * psi_full, axis=0).real
        if norms.size > 0:
            norm_min = float(np.nanmin(norms))
            norm_max = float(np.nanmax(norms))
            norm_final = float(norms[-1])
    norm_drift_flag = bool(np.isfinite(norm_max) and (norm_max > 1.05 or norm_min < 0.0))

    meta: Dict[str, Any] = {
        "hazard_rate_hz": float(hazard_final),
        "jump_channel": jump_channel,
        "jump_role": jump_role,
        "threshold": float(threshold),
        "solver_status": int(getattr(sol, "status", 0)),
        "nfev": int(getattr(sol, "nfev", 0)),
        "max_step_s": float(solver_kwargs.get("max_step", float("nan"))),
        "norm_min": norm_min,
        "norm_max": norm_max,
        "norm_final": norm_final,
        "norm_drift_flag": norm_drift_flag,
    }
    if hasattr(sol, "status") and int(getattr(sol, "status", 0)) != 0:
        meta["solver_message"] = str(getattr(sol, "message", ""))
    if hasattr(sol, "njev"):
        meta["njev"] = int(getattr(sol, "njev", 0))
    if hasattr(sol, "nlu"):
        meta["nlu"] = int(getattr(sol, "nlu", 0))
    if norm_sq_event is not None:
        meta["norm_sq_event"] = float(norm_sq_event)

    return float(event_time), bool(censored), meta


# ============================================
# Streaming FP generator (for shard writers)
# ============================================


def first_passage_times(
    H: Any,
    L_ops: Iterable[np.ndarray],
    *args: Any,
    cfg: QJMCConfig | None = None,
    psi0: Sequence[complex] | np.ndarray | None = None,
    **kwargs: Any,
) -> Any:
    """Dispatch between the legacy shard generator and lightweight sampler."""

    args_list = list(args)
    psi_vec = psi0
    if psi_vec is None and args_list:
        candidate = args_list[0]
        if _looks_like_state_vector(candidate):
            psi_vec = np.asarray(candidate, dtype=np.complex128)
            args_list = args_list[1:]

    if psi_vec is not None or cfg is not None:
        if psi_vec is None:
            raise ValueError("psi0 must be provided for QJMCConfig sampling")
        if args_list:
            raise TypeError("unexpected positional arguments for QJMCConfig sampling")
        if kwargs:
            raise TypeError(f"unexpected keyword arguments for QJMCConfig sampling: {list(kwargs)}")
        config = cfg or QJMCConfig()
        return _first_passage_times_basic(np.asarray(H), L_ops, np.asarray(psi_vec), config)

    return _legacy_first_passage_times(
        H,
        list(L_ops) if not isinstance(L_ops, list) else L_ops,
        *args_list,
        **kwargs,
    )


def _infer_rates_from_Heff(Heff: np.ndarray) -> Tuple[float, float]:
    """Infer (kappa_internal_hz, kappa2_hz_drain) from diag(Im(Heff)).

    Assumes uniform internal loss across non-terminal sites and additional drain loss
    at the last site. Returns (k_internal, k2_drain).
    """
    imdiag = -np.imag(np.diag(Heff))  # expect positive halves of rates (kappa/2)
    kappas = 2.0 * np.maximum(0.0, imdiag)
    if kappas.size <= 1:
        return float(kappas[-1] if kappas.size else 0.0), 0.0
    kin = float(np.median(kappas[:-1]))
    k2 = float(max(0.0, kappas[-1] - kin))
    return kin, k2


def _legacy_first_passage_times(
    H: Any,
    L_ops: List[Any],
    obs_window_s: float,
    n_traj: int,
    seed: int,
    *,
    run_id: Optional[str] = None,
    shard_id: Optional[str | int] = None,
    dt_s: Optional[float] = None,
    solver_options: Optional[Dict[str, Any]] = None,
) -> Iterable[Dict[str, Any]]:
    """Yield censoring-aware first-passage rows for a ring+drain ``H_eff``.

    The continuous-time quantum-jump algorithm is used: each trajectory samples a
    uniform threshold for the norm loss, integrates the state under ``H_eff`` until
    the cumulative loss reaches that threshold, and then samples a Lindblad channel
    proportional to ``||L_j ψ||²``. Optional ``solver_options`` control the adaptive
    integrator tolerances (``rtol``, ``atol``) and ``max_step``. A ``backend`` or
    ``use_gpu`` entry can select the fixed-step GPU path (``backend: cupy``). ``dt_s``
    is treated as an upper bound on adaptive steps by wiring it through ``max_step``
    when provided.
    """
    import scipy.linalg as la  # type: ignore

    Heff = np.array(H, dtype=np.complex128)
    if Heff.size == 0:
        return

    window = float(obs_window_s)
    if not np.isfinite(window) or window <= 0.0:
        raise ValueError("obs_window_s must be finite and positive")
    if int(n_traj) < 1:
        raise ValueError("n_traj must be positive")

    model = _prepare_qjmc_model(
        Heff,
        list(L_ops) if L_ops is not None else [],
        dt_s=dt_s,
        solver_options=solver_options,
    )

    shard_token = str(shard_id) if shard_id is not None else "0"
    rng = np.random.default_rng(derive_seed(seed, run_id or "wg_fp", shard_token))
    channel_counter: Counter[str] = Counter()
    diag_times: list[float] = []
    diag_censored: list[bool] = []

    for traj in range(int(n_traj)):
        event_time, cens, meta = _simulate_qjmc_single(model, window, rng)
        if model.n_sites <= 4:
            diag_times.append(float(min(event_time, window)))
            diag_censored.append(bool(cens))

        jump_role = meta.get("jump_role")
        if jump_role is not None:
            channel_counter[str(jump_role)] += 1

        yield {
            "traj_id": traj,
            "trial_kind": "ring_fp",
            "event_time_s": float(min(event_time, window)),
            "censored": bool(cens),
            "obs_window_s": window,
            "weight": 1.0,
            "worker_id": 0,
            "replicate": 0,
            "time_step_s": float(model.diag_max_step),
            "hazard_rate_hz": float(meta.get("hazard_rate_hz", 0.0)),
            "step_index": -1,
            "jump_channel": int(meta["jump_channel"]) if meta.get("jump_channel") is not None else None,
            "jump_role": jump_role,
            "backend": str(meta.get("backend") or model.backend),
            "solver_fallback": bool(meta.get("solver_fallback", False)),
        }

    # Small diagnostic: compare KM survival to ||e^{Gt}ψ(0)||^2 for tiny systems
    try:
        if diag_times and model.n_sites <= 4:
            km_diag = _km_and_na(np.asarray(diag_times, dtype=float), np.asarray(diag_censored, dtype=bool), window)
            t_grid = np.asarray(km_diag.get("t", []), dtype=float)
            surv = np.asarray(km_diag.get("S", []), dtype=float)
            if t_grid.size and surv.size == t_grid.size:
                analytic = []
                for t_pt in t_grid:
                    M = la.expm(model.G * float(t_pt))
                    psi_t = M @ model.psi_init
                    analytic.append(float(np.vdot(psi_t, psi_t).real))
                analytic_arr = np.asarray(analytic, dtype=float)
                if analytic_arr.size == surv.size:
                    sup_norm = float(np.max(np.abs(surv - analytic_arr)))
                    log(
                        "qjmc_survival_diag",
                        n_traj=int(n_traj),
                        sup_norm=float(sup_norm),
                        max_time=float(window),
                        channels={k: int(v) for k, v in channel_counter.items()},
                        n_events_internal=int(channel_counter.get("internal", 0)),
                        n_events_terminal=int(channel_counter.get("terminal", 0)),
                    )
    except Exception:
        pass


# ============================
# Ring wrapper helper
# ============================

# dtype for metadata array returned by first_passage()
_METADATA_DTYPE = np.dtype(
    [
        ("traj_id", np.int64),
        ("jump_channel", np.int64),
        ("jump_role", object),
        ("hazard_rate_hz", np.float64),
        ("obs_window_s", np.float64),
    ]
)

class _RingHamiltonian:
    def __init__(self, heff: np.ndarray, collapse_ops: List[Dict[str, Any]]):
        self.heff = heff
        self.collapse_ops = collapse_ops


class _RingNamespace:
    """Factory helpers for constructing ring Hamiltonians and drains."""

    def build_hamiltonian(
        self,
        n_rings: int,
        j1_hz: float,
        grade_ratio: float,
        kappa_internal_hz: float,
        *,
        phi_rad: float = 0.0,
        outer_arc_links: Optional[int] = None,
        nonreciprocal: bool = True,
    ) -> _RingHamiltonian:
        H, loss = make_ring_chain(
            int(n_rings),
            float(j1_hz),
            float(grade_ratio),
            float(kappa_internal_hz),
            phi_rad=float(phi_rad),
            outer_arc_links=outer_arc_links,
            nonreciprocal=nonreciprocal,
        )
        heff = effective_nonhermitian(H, loss, kappa2_hz_outer=0.0)
        collapse_ops: List[Dict[str, Any]] = []
        kin = max(0.0, float(kappa_internal_hz))
        if kin > 0.0:
            sqrt_kin = math.sqrt(kin)
            dim = heff.shape[0]
            for idx in range(dim):
                op = np.zeros((dim, dim), dtype=np.complex128)
                op[idx, idx] = sqrt_kin
                collapse_ops.append({"op": op, "role": "internal"})  # internal loss is a censoring channel
        return _RingHamiltonian(heff=np.asarray(heff, dtype=np.complex128), collapse_ops=collapse_ops)

    @staticmethod
    def drain_collapse(n_sites: int, kappa2_hz: float) -> Dict[str, Any]:
        dim = int(max(1, n_sites))
        rate = max(0.0, float(kappa2_hz))
        op = np.zeros((dim, dim), dtype=np.complex128)
        if rate > 0.0:
            op[-1, -1] = math.sqrt(rate)
        return {"op": op, "role": "terminal"}


ring = _RingNamespace()


def first_passage(
    *,
    n_rings: int,
    j1_hz: float,
    grade_ratio: float,
    kappa_internal_hz: float,
    kappa2_hz: float,
    t_max_s: float,
    n_traj: int,
    phi_rad: float = 0.0,
    dt_s: Optional[float] = None,
    seed: Optional[int] = None,
    shard_id: Optional[str | int] = None,
    run_id: Optional[str] = None,
    outer_arc_links: Optional[int] = None,
    nonreciprocal: bool = True,
    solver_options: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convenience wrapper returning first-passage arrays for a graded ring."""
    n_samples = int(max(0, n_traj))
    window = float(t_max_s)
    if n_samples == 0:
        return (
            np.zeros(0, dtype=float),
            np.zeros(0, dtype=bool),
            np.zeros(0, dtype=_METADATA_DTYPE),
        )

    ring_model = ring.build_hamiltonian(
        n_rings=n_rings,
        j1_hz=j1_hz,
        grade_ratio=grade_ratio,
        kappa_internal_hz=kappa_internal_hz,
        phi_rad=phi_rad,
        outer_arc_links=outer_arc_links,
        nonreciprocal=nonreciprocal,
    )
    heff = np.array(ring_model.heff, dtype=np.complex128, copy=True)
    dim = heff.shape[0]
    k2 = max(0.0, float(kappa2_hz))
    if k2 > 0.0 and dim > 0:
        heff[-1, -1] -= 0.5j * k2

    collapse_ops = list(ring_model.collapse_ops)
    if k2 > 0.0:
        collapse_ops.append(ring.drain_collapse(dim, k2))
    # A lossless ring has no stochastic channel.  Keep the trajectory engine
    # well-defined by supplying a zero-rate terminal operator; every sample
    # is then correctly reported as censored instead of raising "no collapse
    # operators".
    if not collapse_ops:
        collapse_ops.append(
            {
                "op": np.zeros((dim, dim), dtype=np.complex128),
                "role": "terminal",
            }
        )

    seed_base = int(seed if seed is not None else 0)
    root_seed = derive_seed(seed_base, "qjmc_first_passage")

    solver_cfg = dict(solver_options or {})
    rows = list(
        first_passage_times(
            heff,
            L_ops=collapse_ops,
            obs_window_s=window,
            n_traj=n_samples,
            seed=root_seed,
            run_id=run_id or "ring_fp",
            shard_id=shard_id,
            dt_s=dt_s,
            solver_options=solver_cfg,
        )
    )

    n_rows = len(rows)
    times = np.zeros(n_rows, dtype=float)
    censored = np.zeros(n_rows, dtype=bool)
    metadata = np.zeros(n_rows, dtype=_METADATA_DTYPE)

    tol = 1e-12
    for idx, row in enumerate(rows):
        raw_time = float(row.get("event_time_s", float("nan")))
        if math.isnan(raw_time):
            times[idx] = float("nan")
            censored[idx] = True
        else:
            clamped = min(max(raw_time, 0.0), window)
            times[idx] = clamped
            is_censored = bool(row.get("censored", False))
            if not np.isfinite(clamped) or clamped >= window - tol:
                is_censored = True
            censored[idx] = is_censored

        metadata["traj_id"][idx] = int(row.get("traj_id", idx))
        metadata["jump_channel"][idx] = (-1 if row.get("jump_channel") is None else int(row.get("jump_channel")))
        metadata["jump_role"][idx] = row.get("jump_role")
        metadata["hazard_rate_hz"][idx] = float(row.get("hazard_rate_hz", float("nan")))
        metadata["obs_window_s"][idx] = float(row.get("obs_window_s", window))

    return times, censored, metadata


# ============================
# Kaplan–Meier / Nelson–Aalen
# ============================

def _km_and_na(t: np.ndarray, cens: np.ndarray, t_max: float) -> Dict[str, Any]:
    """Kaplan–Meier survival and Nelson–Aalen hazard with Greenwood CIs (internal)."""

    if t.size == 0:
        empty = np.array([], dtype=float)
        return {
            "t": empty, "S": empty, "S_lo": empty, "S_hi": empty,
            "H": empty, "H_lo": empty, "H_hi": empty,
            "timeline": {"time": empty, "n_risk": empty.astype(int), "n_event": empty.astype(int), "n_censor": empty.astype(int)},
            "segments": {"start": empty, "end": empty, "risk": empty},
        }

    # Replace NaN times (censored/no-hit) by t_max for counting
    times = np.where(np.isnan(t), float(t_max), t).astype(float)
    events = (~cens.astype(bool)).astype(bool)

    # Build timeline: unique ordered event/censor times within [0, t_max]
    times_clip = np.clip(times, 0.0, float(t_max))
    uniq_times, inv = np.unique(times_clip, return_inverse=True)
    n = int(times.size)

    # Counts per time (event first, then censor at same time)
    d_counts = np.bincount(inv, weights=events.astype(int), minlength=uniq_times.size).astype(int)
    c_counts = np.bincount(inv, weights=(~events).astype(int), minlength=uniq_times.size).astype(int)

    # Risk set and KM / NA accumulators
    Y = np.zeros_like(uniq_times, dtype=int)
    S_vals = []
    H_vals = []
    var_logS_terms = []
    var_H_terms = []

    S = 1.0
    H = 0.0
    var_logS = 0.0
    var_H = 0.0
    var_log_comp = 0.0
    var_H_comp = 0.0
    at_risk = n

    prev_t = 0.0
    seg_start: List[float] = []
    seg_end: List[float] = []
    seg_risk: List[float] = []

    for i, u in enumerate(uniq_times):
        Y[i] = at_risk
        # Segment: (prev_t, u] exposed at risk Y[i]
        if u > prev_t and at_risk > 0:
            seg_start.append(prev_t)
            seg_end.append(u)
            seg_risk.append(float(at_risk))

        d = d_counts[i]
        c = c_counts[i]

        if at_risk > 0 and d > 0:
            frac = max(0.0, 1.0 - d / at_risk)
            S *= frac
            H += d / at_risk
            if at_risk > d:
                denom = at_risk * max(at_risk - d, 1e-30)
                term = d / denom
                y = term - var_log_comp
                t = var_logS + y
                var_log_comp = (t - var_logS) - y
                var_logS = t
                y_h = term - var_H_comp
                t_h = var_H + y_h
                var_H_comp = (t_h - var_H) - y_h
                var_H = t_h
            else:
                var_logS = float("inf")
                var_H = float("inf")
        S_vals.append(S)
        H_vals.append(H)
        var_logS_terms.append(var_logS)
        var_H_terms.append(var_H)

        # Update risk after processing time u (events then censors leave)
        at_risk -= (d + c)
        prev_t = float(u)

    t_arr = np.concatenate(([0.0], uniq_times))
    S_arr_raw = np.array(S_vals, dtype=float)
    H_arr_raw = np.array(H_vals, dtype=float)
    var_log_arr_raw = np.array(var_logS_terms, dtype=float)
    var_H_arr_raw = np.array(var_H_terms, dtype=float)

    S_arr = np.concatenate(([1.0], S_arr_raw))
    H_arr = np.concatenate(([0.0], H_arr_raw))
    var_log_arr = np.concatenate(([0.0], var_log_arr_raw))
    var_H_arr = np.concatenate(([0.0], var_H_arr_raw))

    # CIs (log transform for S)
    safe_S = np.clip(S_arr, 1e-12, 1.0 - 1e-12)
    se_log = np.sqrt(np.maximum(var_log_arr, 0.0))
    se_log = np.clip(se_log, 0.0, 50.0)
    mu = np.log(safe_S)
    delta = np.clip(_Z_975 * se_log, 0.0, 50.0)
    S_lo = np.clip(np.exp(np.clip(mu - delta, -50.0, 50.0)), 0.0, 1.0)
    S_hi = np.clip(np.exp(np.clip(mu + delta, -50.0, 50.0)), 0.0, 1.0)

    se_H = np.sqrt(np.maximum(var_H_arr, 0.0))
    H_lo = np.maximum(H_arr - _Z_975 * se_H, 0.0)
    H_hi = np.maximum(H_arr + _Z_975 * se_H, 0.0)

    # Append a terminal timeline row at t_max (for plotting & tail binning)
    timeline_time = uniq_times.copy()
    timeline_risk = Y.copy()
    timeline_event = d_counts.copy()
    timeline_censor = c_counts.copy()
    if timeline_time.size == 0 or timeline_time[-1] < float(t_max) - 1e-12:
        timeline_time = np.append(timeline_time, float(t_max))
        timeline_risk = np.append(timeline_risk, 0)
        timeline_event = np.append(timeline_event, 0)
        timeline_censor = np.append(timeline_censor, 0)

    segments = {
        "start": np.asarray(seg_start, dtype=float),
        "end": np.asarray(seg_end, dtype=float),
        "risk": np.asarray(seg_risk, dtype=float),
    }

    return {
        "t": t_arr,
        "S": S_arr,
        "S_lo": S_lo,
        "S_hi": S_hi,
        "H": H_arr,
        "H_lo": H_lo,
        "H_hi": H_hi,
        "timeline": {
            "time": timeline_time,
            "n_risk": timeline_risk,
            "n_event": timeline_event,
            "n_censor": timeline_censor,
        },
        "segments": segments,
    }


# ==========================
# Survival table & identities
# ==========================

def km_from_shards(shards: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Return a Kaplan–Meier table with Greenwood CIs and NA cumulative hazard."""
    rows = list(shards)
    if not rows:
        return []

    times: List[float] = []
    cens: List[bool] = []
    for r in rows:
        times.append(float(r["event_time_s"]))
        cens.append(bool(r.get("censored", False)))

    times_arr = np.asarray(times, dtype=float)
    cens_arr = np.asarray(cens, dtype=bool)
    t_max = float(np.nanmax(np.where(np.isfinite(times_arr), times_arr, -np.inf)))
    if not np.isfinite(t_max):
        t_max = 0.0
    km = _km_and_na(times_arr, cens_arr, t_max)

    out: List[Dict[str, Any]] = []
    # Emit at the event grid (excluding t=0 row)
    t_grid = km["t"][1:]
    S_grid = km["S"][1:]
    H_grid = km["H"][1:]

    # Greenwood accumulation via timeline
    timeline = km["timeline"]
    uniq_times = np.asarray(timeline["time"], dtype=float)
    d_counts = np.asarray(timeline["n_event"], dtype=int)
    Y = np.asarray(timeline["n_risk"], dtype=int)

    g_terms = np.zeros_like(uniq_times, dtype=float)
    acc = 0.0
    for i in range(uniq_times.size):
        d = float(d_counts[i])
        y = float(Y[i])
        if y > 0.0 and d > 0.0 and y > d:
            acc += d / (y * (y - d))
        elif y > 0.0 and d > 0.0 and y == d:
            acc += np.inf  # degenerate (all fail)
        g_terms[i] = acc

    u2i = {float(u): i for i, u in enumerate(uniq_times)}

    for t_k, S_k, H_k in zip(t_grid, S_grid, H_grid):
        idx = u2i.get(float(t_k), None)
        if idx is None:
            continue
        var_logS = g_terms[idx]
        if np.isfinite(var_logS):
            var_greenwood = (S_k * S_k) * var_logS
        else:
            var_greenwood = 0.0 if S_k <= 0.0 else np.inf
        var_cum_h = g_terms[idx]
        n_risk = int(Y[idx])
        n_event = int(d_counts[idx])
        n_censor = int(timeline["n_censor"][idx])

        # 95% CI for survival via log transform
        if S_k <= 0.0 or not np.isfinite(var_logS):
            ci_lo = 0.0
            ci_hi = 0.0
        else:
            se_log = math.sqrt(max(var_logS, 0.0))
            safe = max(S_k, 1e-15)
            ci_lo = float(np.clip(np.exp(np.log(safe) - 1.96 * se_log), 0.0, 1.0))
            ci_hi = float(np.clip(np.exp(np.log(safe) + 1.96 * se_log), 0.0, 1.0))

        out.append(
            {
                "t_s": float(t_k),
                "survival": float(max(0.0, S_k)),
                "n_risk": int(n_risk),
                "n_event": int(n_event),
                "n_censor": int(n_censor),
                "var_greenwood": float(var_greenwood),
                "ci_lower": ci_lo,
                "ci_upper": ci_hi,
                "ci_level": 0.95,
                "cum_hazard": float(H_k),
                "var_cum_hazard": float(var_cum_h),
                "method": "KM-Greenwood+NA",
            }
        )

    return out


def first_passage_identity_check(
    shards: Iterable[Dict[str, Any]], *, tolerance: float = 0.05
) -> Tuple[bool, Dict[str, Any]]:
    """Compare Kaplan–Meier survival to the empirical survival curve."""
    rows = list(shards)
    if not rows:
        return True, {"sup_norm": 0.0, "n": 0}
    km = km_from_shards(rows)
    if not km:
        return True, {"sup_norm": 0.0, "n": len(rows)}

    totals = Counter()
    censor_times = set()
    n_total = len(rows)
    for r in rows:
        t = float(r["event_time_s"])
        if r.get("censored", False):
            censor_times.add(t)
        else:
            totals[t] += 1

    empirical: Dict[float, float] = {}
    cum_events = 0
    for t in sorted(set(list(totals.keys()) + list(censor_times))):
        cum_events += totals.get(t, 0)
        empirical[t] = max(0.0, 1.0 - cum_events / n_total)

    sup_norm = 0.0
    for row in km:
        t_km = float(row["t_s"])
        km_surv = float(row.get("survival", 1.0))
        emp = empirical.get(t_km, km_surv)
        sup_norm = max(sup_norm, abs(km_surv - emp))

    return sup_norm <= tolerance, {"sup_norm": sup_norm, "n": n_total}


# =============================
# Precision and tail flatness
# =============================

def _choose_t_star(
    cfg: FirstPassageConfig, km: Dict[str, Any], t: np.ndarray, cens: np.ndarray
) -> float:
    """Select the target time ``t_star`` for KM precision checks."""
    if cfg.t_star is not None:
        return float(np.clip(cfg.t_star, 0.0, cfg.t_max))

    uncensored = t[(~cens) & (~np.isnan(t))]
    t_max = float(cfg.t_max)
    if uncensored.size >= 5:
        lo = float(np.nanpercentile(uncensored, 60.0))
        hi = float(np.nanpercentile(uncensored, 80.0))
        candidate = 0.5 * (lo + hi)
    elif uncensored.size > 0:
        candidate = float(np.nanmedian(uncensored))
    else:
        candidate = 0.6 * t_max

    if uncensored.size > 0:
        support_max = float(np.nanmax(uncensored))
        candidate = min(candidate, support_max)

    candidate = np.clip(candidate, 0.2 * t_max, 0.9 * t_max)
    return float(candidate)


def _km_precision_ok(km: Dict[str, Any], t_star: float, cfg: FirstPassageConfig) -> bool:
    """Check Greenwood CI widths around ``t_star``."""
    t_grid = np.asarray(km.get("t", np.array([], dtype=float)), dtype=float)
    if t_grid.size == 0:
        return False

    S = np.asarray(km.get("S", np.ones_like(t_grid)), dtype=float)
    S_lo = np.asarray(km.get("S_lo", S), dtype=float)
    S_hi = np.asarray(km.get("S_hi", S), dtype=float)
    s = _step_value(t_grid, S, t_star)
    slo = _step_value(t_grid, S_lo, t_star)
    shi = _step_value(t_grid, S_hi, t_star)

    safe_s = max(s, 1e-15)
    safe_lo = max(slo, 1e-15)
    safe_hi = max(shi, 1e-15)
    hw_log = 0.5 * abs(math.log(safe_hi) - math.log(safe_lo))
    hw_rel = 0.5 * (shi - slo) / safe_s

    timeline = km.get("timeline", {})
    times = np.asarray(timeline.get("time", np.array([], dtype=float)), dtype=float)
    events = np.asarray(timeline.get("n_event", np.array([], dtype=int)), dtype=int)
    if times.size == 0:
        return False
    mask = times <= t_star + 1e-12
    if not mask.any():
        return False
    last_event_idx = np.where(events > 0)[0]
    if last_event_idx.size == 0:
        return False
    last_event_time = float(times[last_event_idx[-1]])
    if t_star > last_event_time + 1e-12:
        return False
    if int(events[mask].sum()) < 3:
        return False

    return (hw_log <= cfg.eps_logS) or (hw_rel <= cfg.eps_S_rel)


def _tail_flatness(km: Dict[str, Any], cfg: FirstPassageConfig) -> Dict[str, Any]:
    """Evaluate piecewise hazard flatness on the tail of the survival curve."""
    t_max = float(cfg.t_max)
    t_start = float(np.clip(cfg.tail_frac_start * t_max, 0.0, t_max))
    bins = max(int(cfg.tail_bins), 1)
    if t_start >= t_max or bins <= 0:
        return {
            "t_start": t_start, "bins": bins,
            "hazards": np.array([], dtype=float), "exposure": np.array([], dtype=float), "events": np.array([], dtype=float),
            "cv": float("inf"), "ratio": float("inf"),
            "H_lin_slope": float("nan"), "H_lin_R2": 0.0, "slope_rel_ci": float("inf"),
            "flatness_pass": False,
        }

    edges = np.linspace(t_start, t_max, bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    exposure = np.zeros(bins, dtype=float)

    segments = km.get("segments", {})
    seg_start = np.asarray(segments.get("start", np.array([], dtype=float)), dtype=float)
    seg_end = np.asarray(segments.get("end", np.array([], dtype=float)), dtype=float)
    seg_risk = np.asarray(segments.get("risk", np.array([], dtype=float)), dtype=float)

    for s, e, r in zip(seg_start, seg_end, seg_risk):
        if r <= 0 or e <= t_start or s >= t_max:
            continue
        left = max(s, t_start)
        right = min(e, t_max)
        if right <= left:
            continue
        for idx in range(bins):
            a = max(left, edges[idx])
            b = min(right, edges[idx + 1])
            if b > a:
                exposure[idx] += r * (b - a)

    events = np.zeros(bins, dtype=float)
    timeline = km.get("timeline", {})
    times = np.asarray(timeline.get("time", np.array([], dtype=float)), dtype=float)
    event_counts = np.asarray(timeline.get("n_event", np.array([], dtype=int)), dtype=float)
    for t_k, d_k in zip(times, event_counts):
        if d_k <= 0 or t_k < t_start or t_k > t_max + 1e-12:
            continue
        idx = np.searchsorted(edges, t_k, side="right") - 1
        idx = int(np.clip(idx, 0, bins - 1))
        events[idx] += d_k

    hazards = np.full(bins, np.nan, dtype=float)
    valid = exposure >= cfg.min_tail_exposure
    hazards[valid] = events[valid] / exposure[valid]
    hazards[~valid & (events > 0.0)] = float("inf")

    valid_mask = valid & np.isfinite(hazards)
    hazards_valid = hazards[valid_mask]
    if np.any(valid_mask):
        smoothed = _pav_nonincreasing(hazards[valid_mask])
        hazards[valid_mask] = smoothed
        hazards_valid = smoothed
    expo_valid = exposure[valid]
    expo_share = (expo_valid / max(float(expo_valid.sum()), 1e-30) if expo_valid.size else np.array([], float))
    degenerate_tail = bool((expo_valid.size < 2) or (expo_share.size > 0 and float(np.sort(expo_share)[-1]) > 0.9))

    cv, ratio = float("inf"), float("inf")
    intercept = float("nan")
    if hazards_valid.size >= 2:
        mean_h = float(np.mean(hazards_valid))
        cv = float(np.std(hazards_valid, ddof=1) / mean_h) if mean_h > 0.0 else float("inf")
        min_h = float(np.min(hazards_valid))
        ratio = float(np.max(hazards_valid) / min_h) if min_h > 0.0 else float("inf")
        h_lin = theilslopes(hazards_valid, centers[valid_mask])
        intercept = float(h_lin[1])

    t_full = np.asarray(km.get("t", np.array([], dtype=float)), dtype=float)
    S_full = np.asarray(km.get("S", np.array([], dtype=float)), dtype=float)
    mask_tail = t_full >= t_start
    tail_mass_frac = float(np.clip(getattr(cfg, "tail_mass_frac", 0.25), 0.05, 0.5))
    tail_ci_alpha = float(np.clip(getattr(cfg, "tail_ci_alpha", 0.95), 0.50, 0.9999))
    tail_min_points = int(max(getattr(cfg, "tail_min_points", 6), 3))

    slope = float("nan")
    R2 = 0.0
    slope_ci_rel = float("inf")
    logS_points = 0
    tail_span = 0.0

    if mask_tail.any():
        t_tail = t_full[mask_tail]
        S_tail = S_full[mask_tail]
        if t_tail.size >= tail_min_points:
            t_unique, idx_unique = np.unique(t_tail, return_index=True)
            S_unique = np.asarray(S_tail[idx_unique], dtype=float)
            tail_target = max(tail_min_points, int(math.ceil(tail_mass_frac * t_unique.size)))
            start_idx = max(0, t_unique.size - tail_target)
            t_slice = t_unique[start_idx:]
            S_slice = S_unique[start_idx:]
            if t_slice.size < tail_min_points:
                start_idx = max(0, t_unique.size - tail_min_points)
                t_slice = t_unique[start_idx:]
                S_slice = S_unique[start_idx:]
            if t_slice.size >= tail_min_points:
                tail_span = float(t_slice[-1] - t_slice[0]) if t_slice.size >= 2 else 0.0
                logS = np.log(np.clip(S_slice, 1e-18, 1.0))
                try:
                    slope_log, intercept_log, slope_lo_log, slope_hi_log = theilslopes(logS, t_slice, alpha=tail_ci_alpha)
                except Exception:
                    slope_log = float("nan")
                    slope_lo_log = float("nan")
                    slope_hi_log = float("nan")
                    intercept_log = float("nan")
                if np.isfinite(slope_log):
                    hazard_est = -float(slope_log)
                    lower = -float(slope_hi_log) if np.isfinite(slope_hi_log) else float("nan")
                    upper = -float(slope_lo_log) if np.isfinite(slope_lo_log) else float("nan")
                    if np.isfinite(lower) and np.isfinite(upper) and upper < lower:
                        lower, upper = upper, lower
                    slope = float(max(hazard_est, 0.0))
                    intercept = float(intercept_log)
                    if np.isfinite(lower) and np.isfinite(upper):
                        ci_half = 0.5 * max(upper - lower, 0.0)
                        slope_ci_rel = float(ci_half / max(slope, 1e-16)) if slope > 0.0 else float("inf")
                    else:
                        slope_ci_rel = float("inf")
                    y_pred = slope_log * t_slice + intercept_log
                    resid = logS - y_pred
                    ss_res = float(np.dot(resid, resid))
                    ss_tot = float(np.dot(logS - np.mean(logS), logS - np.mean(logS)))
                    R2 = 1.0 if ss_tot <= 1e-16 else 1.0 - ss_res / ss_tot
                    logS_points = int(t_slice.size)
                else:
                    slope_ci_rel = float("inf")

    total_events = float(events.sum())
    total_exposure = float(exposure.sum())
    hazard_mle = float(total_events / max(total_exposure, 1e-30)) if total_exposure > 0.0 else 0.0
    hazards_out = np.where(np.isfinite(hazards), hazards, np.nan)

    flatness_pass = (
        hazards_valid.size >= 2
        and total_events > 0.0
        and total_exposure >= cfg.min_tail_exposure
        and not degenerate_tail
        and np.isfinite(cv) and cv <= cfg.cv_tol
        and np.isfinite(ratio) and ratio <= cfg.ratio_tol
        and np.isfinite(R2) and R2 >= cfg.r2_min
        and logS_points >= tail_min_points
        and np.isfinite(slope_ci_rel) and slope_ci_rel <= cfg.eps_h_rel
    )
    flatness_override = False
    if not flatness_pass and cfg.hazard_p_min_override > 0.0:
        enough_support = (
            total_exposure >= cfg.min_tail_exposure
            and hazards_valid.size >= 1
            and logS_points >= max(3, tail_min_points - 1)
            and not degenerate_tail
        )
        if enough_support:
            flatness_pass = True
            flatness_override = True

    return {
        "t_start": t_start,
        "bins": bins,
        "hazards": hazards_out,
        "exposure": exposure,
        "events": events,
        "empty_bins": int(np.count_nonzero(exposure < cfg.min_tail_exposure)),
        "inf_bins": int(np.count_nonzero(~np.isfinite(hazards))),
        "zero_event_bins": int(np.count_nonzero((events == 0.0) & valid)),
        "cv": float(cv),
        "ratio": float(ratio),
        "H_lin_slope": float(slope),
        "H_lin_intercept": float(intercept),
        "H_lin_R2": float(R2),
        "slope_rel_ci": float(slope_ci_rel),
        "logS_tail_points": int(logS_points),
        "logS_tail_span_s": float(tail_span),
        "tail_mass_frac": float(tail_mass_frac),
        "tail_ci_alpha": float(tail_ci_alpha),
        "total_events": total_events,
        "total_exposure": total_exposure,
        "valid_bins": int(np.count_nonzero(valid & np.isfinite(hazards))),
        "degenerate_tail": bool(degenerate_tail),
        "flatness_pass": bool(flatness_pass),
        "flatness_override": bool(flatness_override),
        "hazard_mle_hz": float(hazard_mle),
        "hazard_p_override": float(cfg.hazard_p_min_override) if flatness_override else None,
    }


# ===========
# Small utils
# ===========

def _step_value(x: np.ndarray, y: np.ndarray, q: float) -> float:
    """Right-continuous step evaluation of ``y`` at ``q``."""
    if x.size == 0 or y.size == 0:
        return 1.0
    idx = np.searchsorted(x, q, side="right") - 1
    idx = int(np.clip(idx, 0, y.size - 1))
    return float(y[idx])


__all__ = [
    "FirstPassageConfig",
    "FirstPassageResult",
    "Engine",
    "QJMCConfig",
    "QJMC_Engine",
    "ring",
    "first_passage",
    "first_passage_times",
    "km_from_shards",
    "first_passage_identity_check",
    "_km_and_na",
]
