"""Distance-general QEC snapshot services for PACER Physical Bridge V1.

A radiation burst lasts thousands of QEC cycles while its channel changes on
millisecond scales.  Logical risk is therefore estimated piecewise-stationary:
for each time bin the bin-averaged per-qubit Pauli channel is inserted once per
round into a rotated memory experiment with ``R`` rounds, and the per-round
logical error rate is inferred from the decoded failure probability.

Transport noise is inserted in the laboratory basis before the optional XZZX
local-H transformation so that the same physical channel acts on both codes.
Gate-level background noise is inserted after the transformation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from .pacer_estimator_contract import classify_fixed_budget_cell
from .pacer_reference_memory_services import (
    _append_mixed_basis_operation,
    _copy,
    _qubit_targets,
)
from .pacer_xzzx_background import inject_gate_level_background, inject_si1000_background

try:  # Optional in light environments; callers report a clear error.
    import pymatching  # type: ignore
    import stim  # type: ignore
except ImportError:  # pragma: no cover
    pymatching = None  # type: ignore
    stim = None  # type: ignore

SERVICES = ("css_rotated", "xzzx_rotated")


@dataclass(frozen=True)
class PatchLayout:
    distance: int
    data_ids: tuple[int, ...]
    ancilla_ids: tuple[int, ...]
    x_ancilla_ids: tuple[int, ...]
    coordinates: dict[int, tuple[float, float]]

    def positions_mm(self, ids: tuple[int, ...], *, pitch_mm: float, center_mm: float) -> np.ndarray:
        """Physical positions: nearest neighbours (diagonal in Stim coordinates) at ``pitch_mm``."""

        unit = float(pitch_mm) / math.sqrt(2.0)
        span = 2.0 * self.distance
        return np.asarray(
            [
                [
                    center_mm + (self.coordinates[q][0] - span / 2.0) * unit,
                    center_mm + (self.coordinates[q][1] - span / 2.0) * unit,
                ]
                for q in ids
            ],
            dtype=float,
        )


def clean_memory(distance: int, rounds: int, basis: str) -> Any:
    if stim is None:
        raise RuntimeError("Stim is required")
    task = {"X": "surface_code:rotated_memory_x", "Z": "surface_code:rotated_memory_z"}[
        str(basis).upper()
    ]
    return stim.Circuit.generated(task, distance=int(distance), rounds=int(rounds)).flattened()


def patch_layout(distance: int) -> PatchLayout:
    circuit = clean_memory(distance, 1, "Z")
    coords = {
        int(q): (float(c[0]), float(c[1])) for q, c in circuit.get_final_qubit_coordinates().items()
    }
    data = tuple(sorted(q for q, (x, y) in coords.items() if int(x) % 2 == 1 and int(y) % 2 == 1))
    ancilla = tuple(sorted(q for q in coords if q not in data))
    x_ancilla: set[int] = set()
    for instruction in circuit:
        if instruction.name == "H":
            x_ancilla.update(_qubit_targets(instruction))
    return PatchLayout(
        distance=int(distance),
        data_ids=data,
        ancilla_ids=ancilla,
        x_ancilla_ids=tuple(sorted(x_ancilla & set(ancilla))),
        coordinates=coords,
    )


def xzzx_mask(layout: PatchLayout) -> tuple[int, ...]:
    """Data qubits conjugated by H: one diagonal sublattice of each plaquette."""

    return tuple(
        q
        for q in layout.data_ids
        if (int(layout.coordinates[q][0] + layout.coordinates[q][1]) // 2) % 2 == 1
    )


def insert_round_channels(
    clean: Any,
    layout: PatchLayout,
    data_probabilities: np.ndarray,
    ancilla_probabilities: np.ndarray,
) -> tuple[Any, int]:
    """Insert one ``PAULI_CHANNEL_1`` per qubit per round after the first H layer.

    ``data_probabilities`` has shape ``[n_data, 3]`` in ``layout.data_ids`` order;
    ``ancilla_probabilities`` has shape ``[n_ancilla, 3]``.  At this point X-type
    ancillas are on the equator, so their phase flips corrupt the syndrome, while
    Z-type ancillas are unaffected by Z, matching the physical exposure.
    """

    data_p = np.asarray(data_probabilities, dtype=float)
    anc_p = np.asarray(ancilla_probabilities, dtype=float)
    output = stim.Circuit()
    h_count = 0
    inserted = 0
    for instruction in clean:
        output.append(instruction)
        if instruction.name != "H":
            continue
        h_count += 1
        if h_count % 2 == 0:
            continue
        for ids, table in ((layout.data_ids, data_p), (layout.ancilla_ids, anc_p)):
            for index, qubit in enumerate(ids):
                probs = [float(v) for v in table[index]]
                # Zero channels are kept so templates have a fixed slot layout.
                output.append("PAULI_CHANNEL_1", [int(qubit)], probs)
        inserted += 1
    return output, inserted


def to_xzzx(circuit: Any, layout: PatchLayout) -> Any:
    mask = set(xzzx_mask(layout))
    output = stim.Circuit()
    for instruction in circuit:
        name = str(instruction.name)
        targets = _qubit_targets(instruction)
        if name in {"R", "RX", "RY", "M", "MX", "MY", "MR", "MRX", "MRY"}:
            _append_mixed_basis_operation(output, name, targets, mask)
            continue
        if name == "CX" and targets:
            wrapped = sorted({target for target in targets if target in mask})
            if wrapped:
                output.append("H", wrapped)
            _copy(instruction, output)
            if wrapped:
                output.append("H", wrapped)
            continue
        _copy(instruction, output)
    return output


def noisy_snapshot(
    *,
    service: str,
    basis: str,
    distance: int,
    rounds: int,
    layout: PatchLayout,
    data_probabilities: np.ndarray | None,
    ancilla_probabilities: np.ndarray | None,
    background_probability: float,
    noise_model: str = "uniform",
) -> Any:
    clean = clean_memory(distance, rounds, basis)
    if data_probabilities is not None:
        clean, inserted = insert_round_channels(
            clean, layout, data_probabilities, ancilla_probabilities
        )
        if inserted != int(rounds):
            raise ValueError(f"expected {rounds} transport insertions, found {inserted}")
    if service == "xzzx_rotated":
        clean = to_xzzx(clean, layout)
    elif service != "css_rotated":
        raise ValueError(f"unknown service {service!r}")
    if background_probability > 0.0:
        if noise_model == "si1000":
            clean, _meta = inject_si1000_background(
                clean, probability=float(background_probability), compile_dem=False
            )
        elif noise_model == "uniform":
            clean, _meta = inject_gate_level_background(
                clean, probability=float(background_probability), include_idle=True, compile_dem=False
            )
        else:
            raise ValueError(f"unknown noise_model {noise_model!r}")
    return clean


def snapshot_template(
    *, service: str, basis: str, distance: int, rounds: int, layout: PatchLayout,
    background_probability: float, noise_model: str = "uniform",
) -> Any:
    """Noisy circuit with zero-probability transport slots on every qubit per round."""

    return noisy_snapshot(
        service=service, basis=basis, distance=distance, rounds=rounds, layout=layout,
        data_probabilities=np.zeros((len(layout.data_ids), 3)),
        ancilla_probabilities=np.zeros((len(layout.ancilla_ids), 3)),
        background_probability=background_probability, noise_model=noise_model,
    )


def fill_template(
    template: Any, layout: PatchLayout, data_probabilities: np.ndarray, ancilla_probabilities: np.ndarray
) -> Any:
    """Replace every transport slot's arguments by the per-qubit channel.

    Background noise never uses ``PAULI_CHANNEL_1``, so every such instruction in
    the template is a transport slot targeting exactly one qubit.
    """

    lookup: dict[int, list[float]] = {}
    for ids, table in ((layout.data_ids, data_probabilities), (layout.ancilla_ids, ancilla_probabilities)):
        for index, qubit in enumerate(ids):
            lookup[int(qubit)] = [float(v) for v in np.asarray(table)[index]]
    output = stim.Circuit()
    for instruction in template:
        if instruction.name == "PAULI_CHANNEL_1":
            # Stim merges adjacent identical zero-probability slots into one
            # multi-target instruction, so every target is rewritten.
            for target in instruction.targets_copy():
                qubit = int(target.value)
                output.append("PAULI_CHANNEL_1", [qubit], lookup[qubit])
        else:
            output.append(instruction)
    return output


def split_template(template: Any) -> tuple[list[Any], list[list[int]]]:
    """Pre-split a snapshot template into fixed chunks and transport-slot qubit lists.

    ``fill_template`` rebuilds the entire circuit instruction-by-instruction in Python
    for every cell, which profiling showed to be ~43% of per-cell campaign cost (about
    1.0 s per cell at d=11).  The circuit structure is identical across cells; only the
    PAULI_CHANNEL_1 arguments change.  So the template is split ONCE into constant
    chunks, and each cell is assembled by concatenating those chunks (a C++-level Stim
    operation) around freshly built channel blocks.

    Returns (chunks, slots) with len(chunks) == len(slots) + 1, so the circuit is
    chunks[0] + channels(slots[0]) + chunks[1] + ... + chunks[-1].
    """

    chunks: list[Any] = []
    slots: list[list[int]] = []
    current = stim.Circuit()
    for instruction in template:
        if instruction.name == "PAULI_CHANNEL_1":
            chunks.append(current)
            current = stim.Circuit()
            slots.append([int(t.value) for t in instruction.targets_copy()])
        else:
            current.append(instruction)
    chunks.append(current)
    return chunks, slots


def fill_split(
    chunks: list[Any], slots: list[list[int]], layout: PatchLayout,
    data_probabilities: np.ndarray, ancilla_probabilities: np.ndarray,
) -> Any:
    """Assemble a cell circuit from pre-split chunks.  Equivalent to ``fill_template``."""

    lookup: dict[int, list[float]] = {}
    for ids, table in ((layout.data_ids, data_probabilities), (layout.ancilla_ids, ancilla_probabilities)):
        arr = np.asarray(table)
        for index, qubit in enumerate(ids):
            lookup[int(qubit)] = [float(v) for v in arr[index]]
    # Within one cell every round carries the SAME per-qubit channel, so a slot with a
    # given qubit list produces an identical block each time it occurs.  Build each
    # distinct block once and concatenate it, instead of re-appending per qubit per
    # round (about 5300 Python appends at d=11).
    blocks: dict[tuple[int, ...], Any] = {}
    for qubits in slots:
        key = tuple(qubits)
        if key not in blocks:
            # Built from text in one parse (repr() round-trips every float exactly), which is ~25x faster than one
            # append per qubit and yields an identical circuit (tests/test_pacer_circuit_text_build.py).
            blocks[key] = stim.Circuit("\n".join(
                "PAULI_CHANNEL_1({!r},{!r},{!r}) {}".format(*lookup[qubit], qubit) for qubit in qubits))
    output = stim.Circuit()
    for i, chunk in enumerate(chunks):
        output += chunk
        if i < len(slots):
            output += blocks[tuple(slots[i])]
    return output


def matcher_for(circuit: Any) -> Any:
    dem = circuit.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)
    return pymatching.Matching.from_detector_error_model(dem)


# Set to False to restore the pre-optimisation decode path exactly (see
# ``observable_support_mask``).  Used by tests/analysis/test_pacer_perf_equivalence.py
# to compare the old and new paths on identical inputs; also an emergency off switch.
_USE_OBSERVABLE_MASK = True

_MASK_UNSET = object()


def observable_support_mask(matching: Any) -> np.ndarray | None:
    """Detectors whose matching-graph component can affect a logical observable.

    A CSS memory circuit measures BOTH stabiliser families every round, so the
    detector error model contains two components that touch no common detector:
    the one carrying the observable's fault ids, and the conjugate one, which
    carries none.  At d=7 with 14 rounds that conjugate component is 312 of the
    672 detectors -- 46% of the syndrome.

    Matching those detectors cannot change the prediction for any fault id: the
    two components share only the virtual boundary node, whose parity is
    unconstrained, so the optimal matching restricted to each component is
    independent of the other.  Zeroing the conjugate detectors therefore leaves
    every ``decode_batch`` fault-id column bit-identical while removing ~46% of
    the detection events the blossom solver has to resolve (measured 1.8-1.9x on
    the decode step, which is ~86% of campaign cost).

    Returns a boolean mask over ``matching.num_detectors``, or ``None`` when no
    detector can be pruned (a single component, e.g. some XZZX graphs), so the
    caller can skip the masking work entirely.
    """

    cached = getattr(matching, "_pacer_observable_mask", _MASK_UNSET)
    if cached is not _MASK_UNSET:
        return cached

    n_det = int(matching.num_detectors)
    n_nodes = int(matching.num_nodes)
    boundary = set(int(b) for b in (matching.boundary or ()))
    # Nodes at or beyond num_detectors are pymatching's virtual boundary nodes.
    parent = list(range(n_nodes + 1))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def is_boundary(node: Any) -> bool:
        return node is None or int(node) >= n_det or int(node) in boundary

    faulted: set[int] = set()
    for edge in matching.edges():
        u, v, attr = edge[0], edge[1], edge[2]
        fault_ids = (attr or {}).get("fault_ids") or ()
        # The boundary is shared by every component, so it never joins them.
        if not is_boundary(u) and not is_boundary(v):
            ru, rv = find(int(u)), find(int(v))
            if ru != rv:
                parent[ru] = rv
        if fault_ids:
            if not is_boundary(u):
                faulted.add(int(u))
            if not is_boundary(v):
                faulted.add(int(v))

    roots = {find(node) for node in faulted}
    mask: np.ndarray | None
    if not roots:
        mask = None
    else:
        keep = np.fromiter((find(i) in roots for i in range(n_det)), dtype=bool, count=n_det)
        mask = None if bool(keep.all()) else keep
    try:
        matching._pacer_observable_mask = mask
    except Exception:  # pragma: no cover - pymatching object without __dict__
        pass
    return mask


def _decode_column(matching: Any, detectors: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """``matching.decode_batch(detectors)[:, 0]`` with the conjugate component pruned."""

    if mask is not None and detectors.shape[1] == mask.size:
        detectors = detectors & mask[None, :]
    return matching.decode_batch(detectors)[:, 0]


def per_round_rate(probability: float, rounds: int) -> float:
    p = min(max(float(probability), 0.0), 0.4999)
    return 0.5 * (1.0 - (1.0 - 2.0 * p) ** (1.0 / int(rounds)))


def per_round_rate_se(probability: float, shots: int, rounds: int) -> float:
    p = min(max(float(probability), 1.0 / (2.0 * max(int(shots), 1))), 0.4999)
    derivative = (1.0 - 2.0 * p) ** (1.0 / int(rounds) - 1.0) / int(rounds)
    return float(derivative * math.sqrt(p * (1.0 - p) / max(int(shots), 1)))


def estimate_logical(
    circuit: Any,
    *,
    fixed_matcher: Any,
    rounds: int,
    seed: int,
    batch_shots: int,
    max_shots: int,
    min_failures: int,
    informed: bool = True,
    adaptive_stopping: bool = False,
) -> dict[str, Any]:
    """Estimate logical failure with a predeclared shot budget by default.

    ``adaptive_stopping=True`` is retained only for explicitly exploratory
    callers. Production callers should pass ``adaptive_stopping=False``.
    """

    if int(batch_shots) <= 0 or int(max_shots) <= 0:
        raise ValueError("batch_shots and max_shots must be positive")
    if int(min_failures) <= 0:
        raise ValueError("min_failures must be positive")

    sampler = circuit.compile_detector_sampler(seed=int(seed))
    informed_matcher = matcher_for(circuit) if informed else None
    # Prune the conjugate (fault-id free) matching component once per matcher.  This is
    # bit-identical on every fault-id column; see ``observable_support_mask``.
    if _USE_OBSERVABLE_MASK:
        fixed_mask = observable_support_mask(fixed_matcher)
        informed_mask = observable_support_mask(informed_matcher) if informed_matcher is not None else None
    else:
        fixed_mask = informed_mask = None
    shots = 0
    fixed_fail = 0
    informed_fail = 0
    while shots < int(max_shots):
        n = min(int(batch_shots), int(max_shots) - shots)
        detectors, observables = sampler.sample(n, separate_observables=True)
        truth = observables[:, 0]
        fixed_fail += int(
            np.count_nonzero(_decode_column(fixed_matcher, detectors, fixed_mask) != truth)
        )
        if informed_matcher is not None:
            informed_fail += int(
                np.count_nonzero(_decode_column(informed_matcher, detectors, informed_mask) != truth)
            )
        shots += n
        if adaptive_stopping and min(
            fixed_fail, informed_fail if informed else fixed_fail
        ) >= int(min_failures):
            break
    out = {
        "shots": shots,
        "rounds": int(rounds),
        "fixed_budget": not bool(adaptive_stopping),
        "adaptive_stopping": bool(adaptive_stopping),
    }
    for label, fails in (("fixed", fixed_fail), ("informed", informed_fail)):
        if label == "informed" and not informed:
            continue
        p = fails / shots
        out[f"{label}_failures"] = int(fails)
        out[f"{label}_block_failure"] = float(p)
        out[f"{label}_per_round"] = per_round_rate(p, rounds)
        out[f"{label}_per_round_se"] = per_round_rate_se(p, shots, rounds)
        resolution = classify_fixed_budget_cell(fails, shots, int(min_failures))
        if fails == 0:
            upper_block = float(resolution.zero_failure_upper_block_rate)
        else:
            # One-sided 95% Wilson upper limit for nonzero observations.
            z = 1.6448536269514722
            denominator = 1.0 + z * z / shots
            centre = p + z * z / (2.0 * shots)
            radius = z * math.sqrt(p * (1.0 - p) / shots + z * z / (4.0 * shots * shots))
            upper_block = min(1.0, (centre + radius) / denominator)
        out[f"{label}_resolution"] = {
            "failures": int(fails),
            "shots": int(shots),
            "min_failures": int(min_failures),
            "target_reached": bool(fails >= int(min_failures)),
            "zero_failures": bool(fails == 0),
            "fixed_budget": not bool(adaptive_stopping),
            "resolved": bool(resolution.resolved),
            "state": resolution.state,
            "upper_95": per_round_rate(upper_block, rounds),
        }
    return out


__all__ = [
    "PatchLayout",
    "SERVICES",
    "clean_memory",
    "estimate_logical",
    "fill_template",
    "snapshot_template",
    "insert_round_channels",
    "matcher_for",
    "noisy_snapshot",
    "observable_support_mask",
    "patch_layout",
    "per_round_rate",
    "per_round_rate_se",
    "to_xzzx",
    "xzzx_mask",
]
