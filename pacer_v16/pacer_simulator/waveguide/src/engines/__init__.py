"""
Numerical engines (I/O and heavy compute live here).

Purpose
- Re-export engine entry points while keeping imports lazy. Engines are allowed to depend on
  heavy libs but MUST import them inside function bodies to keep CLI startup snappy.
"""

__all__ = [
    "liouvillian_from_cutout",
    "spectral_gap",
    "propagate_transient",
    "first_passage_times",
    "km_from_shards",
    "compute_photonic_bands",
    "compute_phononic_bands",
    "sample_circuit",
    "write_raw_results",
    "compile_and_decode",
    "sweep_band",
    "summarize_band",
    "tune_symmetry",
    "deltaL_shift_khz",
    "spur_dBc",
]

# Expose lightweight helpers eagerly; heavy imports remain lazy within the
# individual engine modules.
try:  # noqa: SIM105
    from .kguard import sweep_band, summarize_band  # noqa: E402,F401
except ModuleNotFoundError:  # pragma: no cover - lite envs without numpy
    def sweep_band(*_args, **_kwargs):  # type: ignore[override]
        raise RuntimeError("kguard requires numpy; install the analysis extras to enable sweep_band")

    def summarize_band(*_args, **_kwargs):  # type: ignore[override]
        raise RuntimeError("kguard requires numpy; install the analysis extras to enable summarize_band")

try:  # noqa: SIM105
    from .symmetry_tune import tune_symmetry  # noqa: E402,F401
except ModuleNotFoundError:  # pragma: no cover
    def tune_symmetry(*_args, **_kwargs):  # type: ignore[override]
        raise RuntimeError("symmetry_tune requires optional dependencies")

try:  # noqa: SIM105
    from .deltaL_compare import deltaL_shift_khz  # noqa: E402,F401
except ModuleNotFoundError:  # pragma: no cover - numpy-less envs
    def deltaL_shift_khz(*_args, **_kwargs):  # type: ignore[override]
        raise RuntimeError("deltaL_compare requires numpy; install the analysis extras to enable deltaL_shift_khz")

try:  # noqa: SIM105
    from .spur_calc import spur_dBc  # noqa: E402,F401
except ModuleNotFoundError:  # pragma: no cover - numpy-less envs
    def spur_dBc(*_args, **_kwargs):  # type: ignore[override]
        raise RuntimeError("spur_calc requires numpy; install the analysis extras to enable spur_dBc")
