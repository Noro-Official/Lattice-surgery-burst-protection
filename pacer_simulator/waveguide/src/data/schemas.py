"""Typed schemas for survival and mixture data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional


@dataclass(frozen=True)
class FailEvent:
    """Single survival observation for a logical experiment run."""

    t_s: float
    failed: bool
    err_type: Optional[str]
    mixture_id: str
    seed: int
    run_id: int

    def to_dict(self) -> dict[str, object]:
        return {
            "t_s": float(self.t_s),
            "failed": bool(self.failed),
            "err_type": self.err_type,
            "mixture_id": self.mixture_id,
            "seed": int(self.seed),
            "run_id": int(self.run_id),
        }


@dataclass(frozen=True)
class NoiseMixture:
    """Registered mixture entry used for synthetic generation and reporting."""

    mixture_id: str
    description: str
    total_runs: int
    one_over_f: Mapping[str, float]
    telegraph: Mapping[str, float]
    bursts: Mapping[str, float]
    backend: Mapping[str, object] | None = None

    def as_config(self) -> dict[str, object]:
        config: dict[str, object] = {
            "id": self.mixture_id,
            "desc": self.description,
            "total_runs": int(self.total_runs),
            "one_over_f": dict(self.one_over_f),
            "telegraph": dict(self.telegraph),
            "bursts": dict(self.bursts),
        }
        if self.backend:
            config["backend"] = dict(self.backend)
        return config
