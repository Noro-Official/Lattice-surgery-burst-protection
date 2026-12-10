# src/physics/__init__.py
"""Physics primitives (pure NumPy/SciPy domain; no I/O).

This package exposes lightweight, dependency-minimal building blocks used by
the Waveguide physics layer. Heavy/optional pieces are guarded so that lite
environments can import the module and fail gracefully on use.
"""

from __future__ import annotations

# Export table (filled incrementally below)
__all__: list[str] = []

# -----------------------------------------------------------------------------
# Core ring / Non-Hermitian utilities (legacy compatibility if rings.py exists)
# -----------------------------------------------------------------------------
try:  # noqa: SIM105
    from .rings import (  # noqa: F401
        make_ring_chain,
        effective_nonhermitian,
        eigengap_from_H_eff,
        analytic_gap_bound,
        boundary_weight_from_chain,
    )
except ModuleNotFoundError:  # pragma: no cover
    pass
else:  # pragma: no cover - exercised only when rings.py present
    __all__.extend(
        [
            "make_ring_chain",
            "effective_nonhermitian",
            "eigengap_from_H_eff",
            "analytic_gap_bound",
            "boundary_weight_from_chain",
        ]
    )

# -----------------------------------------------------------------------------
# Ring builders & drain collapse (always available via ring.py)
# -----------------------------------------------------------------------------
from .ring import (  # noqa: F401
    RingConfig,
    analytic_gap_bound_hz,
    build_hamiltonian,
    drain_collapse_ops,
)

__all__.extend(
    [
        "RingConfig",
        "build_hamiltonian",
        "drain_collapse_ops",
        "analytic_gap_bound_hz",
    ]
)

# -----------------------------------------------------------------------------
# Units (Hz discipline, physics-facing)
# -----------------------------------------------------------------------------
from .units import hz_only, hz_to_rad_s, rad_s_to_hz, assert_two_pi_scaling  # noqa: F401

__all__.extend(["hz_only", "hz_to_rad_s", "rad_s_to_hz", "assert_two_pi_scaling"])

# -----------------------------------------------------------------------------
# Gap bounds (optional; provide graceful stubs if module absent)
# -----------------------------------------------------------------------------
try:  # noqa: SIM105
    from .gap_bounds import (  # noqa: F401
        dirichlet_plus_drain_floor,
        dirichlet_floor_component,
        drain_floor_component,
    )
except ModuleNotFoundError:  # pragma: no cover
    def _missing_gap_bounds(*_args, **_kwargs):  # type: ignore
        raise RuntimeError(
            "gap_bounds is not available. Add src/physics/gap_bounds.py implementing "
            "{dirichlet_plus_drain_floor, dirichlet_floor_component, drain_floor_component} "
            "or install the full physics extras."
        )

    dirichlet_plus_drain_floor = _missing_gap_bounds  # type: ignore
    dirichlet_floor_component = _missing_gap_bounds  # type: ignore
    drain_floor_component = _missing_gap_bounds  # type: ignore

__all__.extend(
    [
        "dirichlet_plus_drain_floor",
        "dirichlet_floor_component",
        "drain_floor_component",
    ]
)

# -----------------------------------------------------------------------------
# Optional heavy dependency (SciPy via Lindblad path)
# -----------------------------------------------------------------------------
try:  # noqa: SIM105
    from .gates import ratio_gate  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover - exercised in lite envs
    def ratio_gate(*_args, **_kwargs):  # type: ignore[override]
        raise RuntimeError(
            "ratio_gate requires the full waveguide physics stack (SciPy/Lindblad). "
            "Install optional solver dependencies to enable this API."
        )

__all__.append("ratio_gate")

# -----------------------------------------------------------------------------
# Liouvillian helpers (optional SciPy dependency)
# -----------------------------------------------------------------------------
try:  # noqa: SIM105
    from .liouvillian import (  # noqa: F401
        AsymmetricChainParams,
        build_asymmetric_chain_hamiltonian,
        build_asymmetric_chain_liouvillian,
        liouvillian_gap,
        liouvillian_ops,
        liouvillian_gap_hz,
        heff_ops_ang,
        heff_transient_gap_hz,
    )
except ModuleNotFoundError:  # pragma: no cover - exercised in lite envs
    def _missing_liouvillian(*_args, **_kwargs):  # type: ignore
        raise RuntimeError(
            "Liouvillian helpers require the full solver stack (SciPy). "
            "Install optional dependencies to access liouvillian_gap/liouvillian_ops."
        )

    liouvillian_gap = _missing_liouvillian  # type: ignore
    liouvillian_ops = _missing_liouvillian  # type: ignore
    liouvillian_gap_hz = _missing_liouvillian  # type: ignore
    heff_ops_ang = _missing_liouvillian  # type: ignore
    heff_transient_gap_hz = _missing_liouvillian  # type: ignore
    AsymmetricChainParams = object  # type: ignore
    build_asymmetric_chain_hamiltonian = _missing_liouvillian  # type: ignore
    build_asymmetric_chain_liouvillian = _missing_liouvillian  # type: ignore

__all__.extend(
    [
        "AsymmetricChainParams",
        "build_asymmetric_chain_hamiltonian",
        "build_asymmetric_chain_liouvillian",
        "liouvillian_ops",
        "liouvillian_gap",
        "liouvillian_gap_hz",
        "heff_ops_ang",
        "heff_transient_gap_hz",
    ]
)

# -----------------------------------------------------------------------------
# Cat Liouvillian + bias diagnostics
# -----------------------------------------------------------------------------
try:  # noqa: SIM105
    from .cat_liouvillian import (  # noqa: F401
        CatParams,
        CatBiasRates,
        build_cat_liouvillian,
        estimate_cat_bias,
        is_bias_preserving_gate,
    )
except ModuleNotFoundError:  # pragma: no cover - exercised in lite envs
    def _missing_cat(*_args, **_kwargs):  # type: ignore
        raise RuntimeError(
            "Cat Liouvillian helpers require the full solver stack (SciPy). "
            "Install optional dependencies to access cat bias diagnostics."
        )

    CatParams = object  # type: ignore
    CatBiasRates = object  # type: ignore
    build_cat_liouvillian = _missing_cat  # type: ignore
    estimate_cat_bias = _missing_cat  # type: ignore
    is_bias_preserving_gate = _missing_cat  # type: ignore

__all__.extend(
    [
        "CatParams",
        "CatBiasRates",
        "build_cat_liouvillian",
        "estimate_cat_bias",
        "is_bias_preserving_gate",
    ]
)

# -----------------------------------------------------------------------------
# Skin-effect / dephasing scaling (Hatano–Nelson helper)
# -----------------------------------------------------------------------------
try:  # noqa: SIM105
    from .skin_scaling import (  # noqa: F401
        SkinModeProfile,
        analyze_skin_mode,
        compare_boundary_vs_bulk,
        gap_scaling_with_dephasing,
        hatano_hoppings,
        skin_scaling_table,
    )
except ModuleNotFoundError:  # pragma: no cover - exercised in lite envs
    def _missing_skin(*_args, **_kwargs):  # type: ignore
        raise RuntimeError(
            "skin_scaling requires the full solver stack (SciPy). Install physics extras."
        )

    SkinModeProfile = object  # type: ignore
    analyze_skin_mode = _missing_skin  # type: ignore
    compare_boundary_vs_bulk = _missing_skin  # type: ignore
    gap_scaling_with_dephasing = _missing_skin  # type: ignore
    hatano_hoppings = _missing_skin  # type: ignore
    skin_scaling_table = _missing_skin  # type: ignore

__all__.extend(
    [
        "SkinModeProfile",
        "analyze_skin_mode",
        "compare_boundary_vs_bulk",
        "gap_scaling_with_dephasing",
        "hatano_hoppings",
        "skin_scaling_table",
    ]
)

# -----------------------------------------------------------------------------
# LDOS / Green-function utilities (optional pandas/pyarrow dependency)
# -----------------------------------------------------------------------------
try:  # noqa: SIM105
    from .ldos import (  # noqa: F401
        LDOSResult,
        from_bands,
        forecast_ldos_from_bands,
        from_green,
        purcell,
        notch_metrics,
        kappa2_floor,
        green_ii,
        ldos_at,
        purcell_rate,
        added_dephasing_bound,
    )
except ModuleNotFoundError:  # pragma: no cover - exercised in lite envs
    def _missing_ldos(*_args, **_kwargs):  # type: ignore
        raise RuntimeError(
            "LDOS utilities require optional data deps (pandas/pyarrow). "
            "Install the full analysis stack to enable LDOS helpers."
        )

    LDOSResult = object  # type: ignore
    from_bands = _missing_ldos  # type: ignore
    forecast_ldos_from_bands = _missing_ldos  # type: ignore
    from_green = _missing_ldos  # type: ignore
    purcell = _missing_ldos  # type: ignore
    notch_metrics = _missing_ldos  # type: ignore
    kappa2_floor = _missing_ldos  # type: ignore
    green_ii = _missing_ldos  # type: ignore
    ldos_at = _missing_ldos  # type: ignore
    purcell_rate = _missing_ldos  # type: ignore
    added_dephasing_bound = _missing_ldos  # type: ignore

__all__.extend(
    [
        "LDOSResult",
        "from_bands",
        "forecast_ldos_from_bands",
        "from_green",
        "purcell",
        "notch_metrics",
        "kappa2_floor",
        "green_ii",
        "ldos_at",
        "purcell_rate",
        "added_dephasing_bound",
    ]
)

# -----------------------------------------------------------------------------
# Schrieffer–Wolff helpers (optional LDOS/solver dependencies)
# -----------------------------------------------------------------------------
try:  # noqa: SIM105
    from .sw_map import SWBlocks, sw_second_order, ldos_from_green  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover - lite environments
    def _missing_sw(*_args, **_kwargs):  # type: ignore
        raise RuntimeError(
            "Schrieffer-Wolff helpers require the optional LDOS/solver dependencies."
        )

    SWBlocks = object  # type: ignore
    sw_second_order = _missing_sw  # type: ignore
    ldos_from_green = _missing_sw  # type: ignore

__all__.extend(["SWBlocks", "sw_second_order", "ldos_from_green"])

# -----------------------------------------------------------------------------
# Petermann (modal non-orthogonality) helper (optional)
# -----------------------------------------------------------------------------
try:  # noqa: SIM105
    from .petermann import petermann_factor  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    def petermann_factor(*_args, **_kwargs):  # type: ignore[override]
        raise RuntimeError(
            "petermann_factor is unavailable. Add src/physics/petermann.py or "
            "install the full physics extras to enable this API."
        )

__all__.append("petermann_factor")

# -----------------------------------------------------------------------------
# Non-Hermitian spectral utilities (optional)
# -----------------------------------------------------------------------------
try:  # noqa: SIM105
    from .nonhermitian import (  # noqa: F401
        SpectralReport,
        biorthogonal_eigs,
        eigengap,
        petermann_factors,
        spectral_report,
        symmetrized_gap,
    )
except ModuleNotFoundError:  # pragma: no cover
    def _missing_nonhermitian(*_args, **_kwargs):  # type: ignore
        raise RuntimeError(
            "nonhermitian utilities are unavailable. Add src/physics/nonhermitian.py "
            "or install the full physics extras."
        )

    SpectralReport = object  # type: ignore
    biorthogonal_eigs = _missing_nonhermitian  # type: ignore
    eigengap = _missing_nonhermitian  # type: ignore
    petermann_factors = _missing_nonhermitian  # type: ignore
    spectral_report = _missing_nonhermitian  # type: ignore
    symmetrized_gap = _missing_nonhermitian  # type: ignore
else:
    __all__.extend(
        [
            "SpectralReport",
            "biorthogonal_eigs",
            "petermann_factors",
            "symmetrized_gap",
            "eigengap",
            "spectral_report",
        ]
    )

# -----------------------------------------------------------------------------
# Directional emitter node primitives (optional)
# -----------------------------------------------------------------------------
try:  # noqa: SIM105
    from .den import DEN  # noqa: F401
    from .den_pulses import bell_state_phase, phi_for_direction  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    def _missing_den(*_args, **_kwargs):  # type: ignore
        raise RuntimeError(
            "DEN primitives require src/physics/den.py and den_pulses.py or the full extras."
        )

    DEN = _missing_den  # type: ignore
    bell_state_phase = _missing_den  # type: ignore
    phi_for_direction = _missing_den  # type: ignore

__all__.extend(["DEN", "bell_state_phase", "phi_for_direction"])

# -----------------------------------------------------------------------------
# Programmable bus primitives (optional)
# -----------------------------------------------------------------------------
try:  # noqa: SIM105
    from .programmable import (  # noqa: F401
        FloquetSection,
        ProgBus,
        ProgrammableSection,
        SquidCell,
        assemble_prog_bus,
    )
except ModuleNotFoundError:  # pragma: no cover
    pass
else:  # pragma: no cover
    __all__.extend(
        [
            "FloquetSection",
            "ProgBus",
            "ProgrammableSection",
            "SquidCell",
            "assemble_prog_bus",
        ]
    )

try:  # noqa: SIM105
    from .floquet import mini_gap_first_order, spur_levels_dBc  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    pass
else:  # pragma: no cover
    __all__.extend(["mini_gap_first_order", "spur_levels_dBc"])

# -----------------------------------------------------------------------------
# Logical-noise helpers (optional)
# -----------------------------------------------------------------------------
try:  # noqa: SIM105
    from .noise_models import (  # noqa: F401
        HazardProfile,
        hz_to_probs,
        OpClassRates,
        TelegraphProcess,
        hazard_to_ler,
        mixture_to_opclass_rates,
        mixture_to_hazard,
        probs_from_hz,
        synthesize_failures,
    )
except ModuleNotFoundError:  # pragma: no cover - lite envs without noise_models
    def hazard_to_ler(*_args, **_kwargs):  # type: ignore[override]
        raise RuntimeError(
            "hazard_to_ler requires src/physics/noise_models.py (full analysis stack)."
        )

    def mixture_to_hazard(*_args, **_kwargs):  # type: ignore[override]
        raise RuntimeError(
            "mixture_to_hazard requires src/physics/noise_models.py (full analysis stack)."
        )

    def synthesize_failures(*_args, **_kwargs):  # type: ignore[override]
        raise RuntimeError(
            "synthesize_failures requires src/physics/noise_models.py (full analysis stack)."
        )

    class TelegraphProcess:  # type: ignore
        """Placeholder; install full analysis stack for telegraph support."""

        def __init__(self, *_args, **_kwargs) -> None:
            raise RuntimeError(
                "TelegraphProcess requires src/physics/noise_models.py (full analysis stack)."
            )

    class OpClassRates(dict):  # type: ignore
        """Placeholder; install full analysis stack for op-class rates."""

        pass

    def hz_to_probs(*_args, **_kwargs):  # type: ignore[override]
        raise RuntimeError(
            "hz_to_probs requires src/physics/noise_models.py (full analysis stack)."
        )

    def probs_from_hz(*_args, **_kwargs):  # type: ignore[override]
        raise RuntimeError(
            "probs_from_hz requires src/physics/noise_models.py (full analysis stack)."
        )

    def mixture_to_opclass_rates(*_args, **_kwargs):  # type: ignore[override]
        raise RuntimeError(
            "mixture_to_opclass_rates requires src/physics/noise_models.py (full analysis stack)."
        )

    # Provide a minimal surface so downstream imports don't break.
    class HazardProfile:  # type: ignore
        """Placeholder; install full analysis stack for real type."""
        pass

    __all__.extend(["hazard_to_ler", "hz_to_probs"])  # keep API surface conservative
else:
    __all__.extend(
        [
            "HazardProfile",
            "hz_to_probs",
            "OpClassRates",
            "TelegraphProcess",
            "hazard_to_ler",
            "mixture_to_opclass_rates",
            "mixture_to_hazard",
            "probs_from_hz",
            "synthesize_failures",
        ]
    )

# -----------------------------------------------------------------------------
# Final: de-duplicate __all__ while preserving order
# -----------------------------------------------------------------------------
_seen: set[str] = set()
__all__ = [x for x in __all__ if not (x in _seen or _seen.add(x))]
