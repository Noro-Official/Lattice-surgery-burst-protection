"""Petermann K(ω) sweeps and spectral guard helpers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, List, Mapping, Sequence

import numpy as np

from ..physics.nonhermitian import SpectralReport, spectral_report


@dataclass(slots=True)
class KGuardSample:
    """Single-frequency snapshot of the non-Hermitian diagnostics."""

    freq_hz: float
    report: SpectralReport
    delta_tr_hz: float | None = None

    def as_row(self) -> Mapping[str, float]:
        delta_tr = float(self.delta_tr_hz) if self.delta_tr_hz is not None else None
        return {
            "freq_hz": float(self.freq_hz),
            "K_max": float(np.max(self.report.K).real),
            "delta_sym_hz": float(self.report.sigma_min),
            "delta_eig_hz": float(self.report.delta_eig),
            "delta_tr_hz": delta_tr,
        }


def sweep_band(
    build_M: Callable[[float], np.ndarray],
    f0_hz: float,
    f1_hz: float,
    n_points: int,
    *,
    transient_fit: Callable[[np.ndarray], float] | None = None,
) -> List[KGuardSample]:
    """Sweep ``build_M`` across a frequency band and collect diagnostics."""

    if n_points <= 1:
        freqs = np.array([f0_hz], dtype=float)
    else:
        freqs = np.linspace(f0_hz, f1_hz, int(n_points), dtype=float)
    samples: List[KGuardSample] = []
    for freq in freqs:
        M = np.asarray(build_M(float(freq)), dtype=complex)
        rep = spectral_report(M)
        delta_tr = transient_fit(M) if transient_fit is not None else None
        samples.append(KGuardSample(freq_hz=float(freq), report=rep, delta_tr_hz=delta_tr))
    return samples


@dataclass(slots=True)
class BandSummary:
    """Aggregate statistics extracted from a sweep."""

    K_max: float
    freq_at_K_max: float
    delta_sym_min_hz: float
    freq_at_delta_sym_min: float
    delta_eig_min_hz: float
    freq_at_delta_eig_min: float
    delta_tr_min_hz: float | None
    freq_at_delta_tr_min: float | None


def summarize_band(samples: Sequence[KGuardSample]) -> BandSummary:
    if not samples:
        raise ValueError("summarize_band expects at least one sample")

    K_vals = [float(np.max(s.report.K)) for s in samples]
    sym_vals = [float(s.report.sigma_min) for s in samples]
    eig_vals = [float(s.report.delta_eig) for s in samples]
    tr_vals = [float(s.delta_tr_hz) if s.delta_tr_hz is not None else np.inf for s in samples]

    K_idx = int(np.argmax(K_vals))
    sym_idx = int(np.argmin(sym_vals))
    eig_idx = int(np.argmin(eig_vals))
    tr_idx = int(np.argmin(tr_vals)) if any(v != np.inf for v in tr_vals) else -1

    return BandSummary(
        K_max=K_vals[K_idx],
        freq_at_K_max=samples[K_idx].freq_hz,
        delta_sym_min_hz=sym_vals[sym_idx],
        freq_at_delta_sym_min=samples[sym_idx].freq_hz,
        delta_eig_min_hz=eig_vals[eig_idx],
        freq_at_delta_eig_min=samples[eig_idx].freq_hz,
        delta_tr_min_hz=None if tr_idx < 0 else tr_vals[tr_idx],
        freq_at_delta_tr_min=None if tr_idx < 0 else samples[tr_idx].freq_hz,
    )


def samples_to_rows(samples: Iterable[KGuardSample]) -> List[Mapping[str, float]]:
    """Convert samples into JSON/Parquet-ready rows."""

    return [sample.as_row() for sample in samples]


__all__ = [
    "KGuardSample",
    "BandSummary",
    "sweep_band",
    "summarize_band",
    "samples_to_rows",
]
