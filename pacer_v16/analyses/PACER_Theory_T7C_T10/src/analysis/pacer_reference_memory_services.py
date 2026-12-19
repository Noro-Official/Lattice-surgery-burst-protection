"""Reference-derived CSS and whole-circuit XZZX memory services.

The Stim generated rotated surface-code memories provide an independent
auditor baseline.  The XZZX counterpart is obtained by conjugating every
operation, preparation and readout by the same local-H transformation; the
laboratory noise basis is deliberately left unchanged.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from typing import Any, Iterable, Mapping, Sequence

import stim

from .pacer_circuit_resources import active_qubit_ids, resource_accounting

REFERENCE_SERVICE_VERSION = "PACER_REFERENCE_MEMORY_SERVICES_V2_COORDINATE_MASK"
REPAIRED_SERVICE_VERSION = "PACER_REPAIRED_REFERENCE_MEMORY_SERVICES_V1"
REPAIRED_SERVICE_IDS = ("css_repaired_reference", "xzzx_repaired_reference")
# The generated rotated-surface circuit uses sparse Stim IDs.  These are the
# physical IDs corresponding to dense row-major data indices (1, 3, 5, 7),
# the odd checkerboard colour of the intended local-H construction.
DEFAULT_H_MASK_DATA = (3, 8, 12, 17)
INTENDED_DENSE_H_MASK = (1, 3, 5, 7)


def circuit_sha256(circuit: stim.Circuit) -> str:
    return hashlib.sha256(str(circuit).encode("utf-8")).hexdigest()


def _resource_counts(circuit: stim.Circuit, rounds: int) -> dict[str, Any]:
    counts = Counter(str(instruction.name) for instruction in circuit.flattened())
    target_counts: Counter[str] = Counter()
    two_qubit_pairs = 0
    measurement_targets = 0
    reset_targets = 0
    for instruction in circuit.flattened():
        targets = [target for target in instruction.targets_copy() if target.is_qubit_target]
        target_counts[str(instruction.name)] += len(targets)
        if instruction.name in {"CX", "CZ", "ISWAP", "SWAP", "SQRT_ISWAP"}:
            two_qubit_pairs += len(targets) // 2
        if instruction.name in {"M", "MX", "MY", "MR", "MRX", "MRY"}:
            measurement_targets += len(targets)
        if instruction.name in {"R", "RX", "RY", "MR", "MRX", "MRY"}:
            reset_targets += len(targets)
    tick_count = int(counts.get("TICK", 0))
    accounting = resource_accounting(circuit, rounds=int(rounds))
    return {
        "instruction_count": int(sum(counts.values())),
        # Preserve the historical key as index-space size and expose the
        # physical active-site count separately.
        "qubit_count": int(circuit.num_qubits),
        "index_space_qubit_count": accounting["index_space_qubit_count"],
        "active_physical_qubit_count": accounting["active_physical_qubit_count"],
        "active_qubit_ids": accounting["active_qubit_ids"],
        "unused_index_ids": accounting["unused_index_ids"],
        "active_data_qubit_ids": accounting["active_data_qubit_ids"],
        "active_syndrome_ancilla_ids": accounting["active_syndrome_ancilla_ids"],
        "physical_coordinates": accounting["physical_coordinates"],
        "tick_count": tick_count,
        "ticks_per_round": int(tick_count // max(1, int(rounds))),
        "gate_counts": dict(sorted(counts.items())),
        "target_counts": dict(sorted(target_counts.items())),
        "two_qubit_gate_pairs": int(two_qubit_pairs),
        "measurement_targets": int(measurement_targets),
        "reset_targets": int(reset_targets),
        "gate_application_counts": accounting["gate_application_counts"],
        "h_instruction_count": accounting["h_instruction_count"],
        "h_gate_application_count": accounting["h_gate_application_count"],
    }


def build_reference_css_memory(*, basis: str, rounds: int = 3) -> dict[str, Any]:
    logical_basis = str(basis).upper()
    if logical_basis not in {"X", "Z"}:
        raise ValueError("basis must be X or Z")
    if int(rounds) < 1:
        raise ValueError("rounds must be positive")
    kind = "rotated_memory_x" if logical_basis == "X" else "rotated_memory_z"
    circuit = stim.Circuit.generated(f"surface_code:{kind}", distance=3, rounds=int(rounds))
    return {
        "service_id": "stim_rotated_css_reference",
        "service_version": REFERENCE_SERVICE_VERSION,
        "basis": logical_basis,
        "rounds": int(rounds),
        "circuit": circuit,
        "source": "stim.Circuit.generated",
        "generator_kind": f"surface_code:{kind}",
        "circuit_sha256": circuit_sha256(circuit),
        "detector_count": int(circuit.num_detectors),
        "observable_count": int(circuit.num_observables),
        "num_qubits": int(circuit.num_qubits),
        "noise_basis": "laboratory_XYZ_unchanged",
        "resource_counts": _resource_counts(circuit, int(rounds)),
    }


def _qubit_targets(instruction: Any) -> list[int]:
    return [int(target.value) for target in instruction.targets_copy() if target.is_qubit_target]


def _coordinate_mapped_h_mask(circuit: stim.Circuit) -> tuple[int, ...]:
    """Map the dense odd-checkerboard mask onto active physical data IDs."""

    resources = resource_accounting(circuit, rounds=3)
    coordinates = resources["physical_coordinates"]
    data_ids = [int(value) for value in resources["active_data_qubit_ids"]]
    ordered = sorted(
        data_ids,
        key=lambda qubit: (
            float(coordinates[str(qubit)][1]),
            float(coordinates[str(qubit)][0]),
        ),
    )
    if len(ordered) != 9:
        raise ValueError("coordinate-derived XZZX mask requires nine active data sites")
    return tuple(ordered[index] for index in INTENDED_DENSE_H_MASK)


def _copy(instruction: Any, output: stim.Circuit) -> None:
    output.append(instruction.name, instruction.targets_copy(), instruction.gate_args_copy())


def _append_mixed_basis_operation(
    output: stim.Circuit, name: str, targets: Sequence[int], h_mask: set[int]
) -> None:
    """Append a reset/measurement while preserving record order."""

    for target in targets:
        mapped = str(name)
        selected = int(target) in h_mask
        if name == "R":
            mapped = "RX" if selected else "R"
        elif name == "RX":
            mapped = "R" if selected else "RX"
        elif name == "RY":
            mapped = "RY"
        elif name == "M":
            mapped = "MX" if selected else "M"
        elif name == "MX":
            mapped = "M" if selected else "MX"
        elif name == "MY":
            mapped = "MY"
        elif name == "MR":
            mapped = "MRX" if selected else "MR"
        elif name == "MRX":
            mapped = "MR" if selected else "MRX"
        elif name == "MRY":
            mapped = "MRY"
        output.append(mapped, [int(target)])


def build_xzzx_from_css_reference(
    *, basis: str, rounds: int = 3, h_mask_data: Iterable[int] | None = None
) -> dict[str, Any]:
    """Conjugate the complete generated CSS circuit by local H gates.

    The transformation is implemented at the circuit level.  CX operations are
    wrapped by H gates on transformed data wires, while preparation and
    measurement bases are mapped individually.  This is intentionally explicit
    rather than changing only the stabilizer labels.
    """

    reference = build_reference_css_memory(basis=basis, rounds=int(rounds))
    source = reference["circuit"]
    if h_mask_data is None:
        mask = set(_coordinate_mapped_h_mask(source))
        mask_source = "coordinate_mapped_dense_odd_checkerboard"
    else:
        mask = {int(value) for value in h_mask_data}
        mask_source = "caller_supplied_physical_ids"
    if not mask.issubset(set(range(int(source.num_qubits)))):
        raise ValueError("h_mask_data contains a qubit outside the reference circuit")
    output = stim.Circuit()
    for instruction in source.flattened():
        name = str(instruction.name)
        targets = _qubit_targets(instruction)
        if name in {"R", "RX", "RY", "M", "MX", "MY", "MR", "MRX", "MRY"}:
            _append_mixed_basis_operation(output, name, targets, mask)
            continue
        if name == "CX" and targets:
            transformed_targets = sorted({target for target in targets if target in mask})
            if transformed_targets:
                output.append("H", transformed_targets)
            _copy(instruction, output)
            if transformed_targets:
                output.append("H", transformed_targets)
            continue
        # H is self-conjugate; detector and observable record references remain
        # valid because the transformed operations preserve measurement order.
        _copy(instruction, output)
    output.detector_error_model(approximate_disjoint_errors=True)
    return {
        "service_id": "reference_derived_xzzx",
        "service_version": REFERENCE_SERVICE_VERSION,
        "basis": str(basis).upper(),
        "rounds": int(rounds),
        "circuit": output,
        "source_service_id": reference["service_id"],
        "source_generator_kind": reference["generator_kind"],
        "source_circuit_sha256": reference["circuit_sha256"],
        "circuit_sha256": circuit_sha256(output),
        "detector_count": int(output.num_detectors),
        "observable_count": int(output.num_observables),
        "num_qubits": int(output.num_qubits),
        "local_clifford": {
            "gate": "H",
            "data_qubits": sorted(mask),
            "active_data_qubits": sorted(mask.intersection(active_qubit_ids(source))),
            "inactive_requested_ids": sorted(mask.difference(active_qubit_ids(source))),
            "dense_h_mask": list(INTENDED_DENSE_H_MASK),
            "mask_source": mask_source,
            "transformation_scope": "preparation_gates_schedule_measurement_bases_logical_records",
        },
        "noise_basis": "laboratory_XYZ_unchanged",
        "resource_counts": _resource_counts(output, int(rounds)),
        "additional_gate_policy": "explicit_H_wrappers_around_conjugated_CX_operations",
    }


def _append_deterministic_pauli(
    circuit: stim.Circuit, terms: Sequence[tuple[str, int]]
) -> None:
    """Append a deterministic laboratory-basis Pauli fault.

    This helper is used only for deterministic service probes.  It never
    changes the stochastic production channel and keeps multi-qubit probes as
    one correlated mechanism.
    """

    if not terms:
        return
    if len(terms) == 1:
        circuit.append(f"{terms[0][0]}_ERROR", [int(terms[0][1])], 1.0)
        return
    targets: list[Any] = []
    for index, (pauli, qubit) in enumerate(terms):
        if index:
            targets.append(stim.target_combiner())
        targets.append(getattr(stim, f"target_{str(pauli).lower()}")(int(qubit)))
    circuit.append("CORRELATED_ERROR", targets, 1.0)


def _append_faults_after_tick(
    source: stim.Circuit,
    *,
    faults_by_tick: Mapping[int, Sequence[tuple[int, str]]],
) -> stim.Circuit:
    """Insert deterministic faults after selected TICK boundaries.

    The reference generator has seven scheduling ticks per round.  Insertion
    after a boundary keeps the generated gate order and detector record order
    intact while giving deterministic qualification probes an explicit place.
    """

    output = stim.Circuit()
    tick_index = -1
    for instruction in source.flattened():
        output.append(instruction.name, instruction.targets_copy(), instruction.gate_args_copy())
        if instruction.name == "TICK":
            tick_index += 1
            for qubit, pauli in faults_by_tick.get(tick_index, ()):
                _append_deterministic_pauli(output, ((str(pauli).upper(), int(qubit)),))
    return output


def _repaired_metadata(
    service: Mapping[str, Any],
    *,
    logical_basis: str,
    rounds: int,
    cycle_time_s: float,
    fault_contract: Mapping[str, Any],
) -> dict[str, Any]:
    circuit = service["circuit"]
    ticks = int(circuit.num_ticks)
    if ticks % int(rounds) != 0:
        raise ValueError("reference circuit tick count is not divisible by rounds")
    ticks_per_round = ticks // int(rounds)
    if ticks_per_round != 7:
        raise ValueError("the repaired service requires the seven-tick reference schedule")
    return {
        "service": "repaired_reference_derived_memory",
        "service_id": (
            "css_repaired_reference"
            if service["service_id"] == "stim_rotated_css_reference"
            else "xzzx_repaired_reference"
        ),
        "service_version": REPAIRED_SERVICE_VERSION,
        "logical_basis": str(logical_basis).upper(),
        "rounds": int(rounds),
        "n_data": 9,
        "n_ancilla": 8,
        "physical_qubits": int(circuit.num_qubits),
        "detector_count": int(circuit.num_detectors),
        "observable_count": int(circuit.num_observables),
        "circuit_sha256": circuit_sha256(circuit),
        "circuit_serialization": "stim_text_utf8_sha256",
        "source_generator": service.get("generator_kind"),
        "source_circuit_sha256": service.get("source_circuit_sha256"),
        "ticks_per_round": int(ticks_per_round),
        "cycle_time_s": float(cycle_time_s),
        "duration_model": {
            "round_duration_s": float(cycle_time_s),
            "ticks_per_round": int(ticks_per_round),
            "equal_slot_duration_s": float(cycle_time_s) / float(ticks_per_round),
            "channel_dwell_per_tick_s": float(cycle_time_s) / float(ticks_per_round),
            "physical_gate_idle_measurement_calibrated": False,
            "schedule_variant": "stim_generated_seven_tick_reference_v1",
        },
        "modeled_elapsed_time_s": float(rounds) * float(cycle_time_s),
        "duration_status": "computational_equal_slot_contract; hardware uncalibrated",
        "logical_observable_definition": {
            "observable_index": 0,
            "basis": str(logical_basis).upper(),
            "record_source": "generated_circuit_OBSERVABLE_INCLUDE",
        },
        "decoder_mapping": "detector_error_model_observable_0",
        "physical_noise_basis": "laboratory_XYZ_unchanged",
        "repair_basis": (
            "Stim-generated rotated CSS memory plus explicit whole-circuit local-H "
            "transformation; historical custom tableau-preparation service is frozen."
        ),
        "fault_injection": dict(fault_contract),
        "dem_compiled": True,
    }


def build_repaired_memory_service(
    service_id: str,
    *,
    rounds: int = 3,
    logical_basis: str,
    cycle_time_s: float = 1.0e-6,
    slots_per_round: int = 7,
    compile_dem: bool = True,
    faults_after_preparation: Sequence[tuple[int, str]] | None = None,
    faults_after_round: int | None = None,
    faults_after_round_paulis: Sequence[tuple[int, str]] | None = None,
    faults_after_round_schedule: Mapping[int, Sequence[tuple[int, str]]] | None = None,
    **_unused: Any,
) -> dict[str, Any]:
    """Build the repaired, reference-derived seven-slot memory service.

    The legacy custom service remains available under its original factory for
    reproducibility.  This explicitly versioned builder is the only service
    eligible for post-repair temporal work.
    """

    name = str(service_id)
    aliases = {
        "css_repaired_reference": "css_repaired_reference",
        "xzzx_repaired_reference": "xzzx_repaired_reference",
        "css_rotated_validated": "css_repaired_reference",
        "xzzx_validated": "xzzx_repaired_reference",
    }
    if name not in aliases:
        raise ValueError(f"unknown repaired service {service_id!r}")
    if int(rounds) < 1:
        raise ValueError("rounds must be positive")
    if int(slots_per_round) != 7:
        raise ValueError("repaired reference services are fixed to seven ticks per round")
    basis = str(logical_basis).upper()
    if basis not in {"X", "Z"}:
        raise ValueError("logical_basis must be X or Z")

    if aliases[name] == "css_repaired_reference":
        service = build_reference_css_memory(basis=basis, rounds=int(rounds))
    else:
        service = build_xzzx_from_css_reference(basis=basis, rounds=int(rounds))

    schedule: dict[int, list[tuple[int, str]]] = {}
    if faults_after_preparation:
        # The first generated round has seven TICKs; the first boundary is the
        # earliest stable post-preparation probe point.
        schedule[0] = [
            (int(qubit), str(pauli).upper()) for qubit, pauli in faults_after_preparation
        ]
    if faults_after_round is not None:
        tick = (int(faults_after_round) + 1) * 7 - 1
        default_probe_qubit = int(service["resource_counts"]["active_qubit_ids"][0])
        schedule.setdefault(tick, []).extend(
            (int(qubit), str(pauli).upper())
            for qubit, pauli in (
                faults_after_round_paulis or ((default_probe_qubit, "X"),)
            )
        )
    for round_index, faults in (faults_after_round_schedule or {}).items():
        tick = (int(round_index) + 1) * 7 - 1
        schedule.setdefault(tick, []).extend(
            (int(qubit), str(pauli).upper()) for qubit, pauli in faults
        )
    if schedule:
        service["circuit"] = _append_faults_after_tick(service["circuit"], faults_by_tick=schedule)

    fault_contract = {
        "after_preparation": [
            {"qubit": int(q), "pauli": str(p).upper()}
            for q, p in (faults_after_preparation or ())
        ],
        "after_round": None if faults_after_round is None else int(faults_after_round),
        "after_round_paulis": [
            {"qubit": int(q), "pauli": str(p).upper()}
            for q, p in (faults_after_round_paulis or ())
        ],
        "after_round_schedule": {
            str(index): [
                {"qubit": int(q), "pauli": str(p).upper()} for q, p in faults
            ]
            for index, faults in sorted((faults_after_round_schedule or {}).items())
        },
    }
    if bool(compile_dem):
        service["circuit"].detector_error_model(approximate_disjoint_errors=True)
    metadata = _repaired_metadata(
        service,
        logical_basis=basis,
        rounds=int(rounds),
        cycle_time_s=float(cycle_time_s),
        fault_contract=fault_contract,
    )
    return {
        "circuit": service["circuit"],
        "condition_id": f"{metadata['service_id']}_d3_{basis}_rounds{int(rounds)}",
        "detector_count": int(service["circuit"].num_detectors),
        "observable_count": int(service["circuit"].num_observables),
        "metadata": metadata,
        "service_identity": {
            "circuit_sha256": metadata["circuit_sha256"],
            "observable_definition": metadata["logical_observable_definition"],
            "service_version": REPAIRED_SERVICE_VERSION,
        },
    }


def validate_reference_services(*, rounds: int = 3) -> dict[str, Any]:
    """Run deterministic/noiseless checks for both reference-derived services."""

    rows: dict[str, Any] = {}
    for basis in ("X", "Z"):
        reference = build_reference_css_memory(basis=basis, rounds=int(rounds))
        transformed = build_xzzx_from_css_reference(basis=basis, rounds=int(rounds))
        checks: dict[str, Any] = {}
        for service_name, service in (
            ("css_reference", reference),
            ("xzzx_reference_derived", transformed),
        ):
            detectors, observables = (
                service["circuit"]
                .compile_detector_sampler(seed=20260913)
                .sample(1, separate_observables=True)
            )
            checks[service_name] = {
                "detector_event_indices": [int(value) for value in detectors[0].nonzero()[0]],
                "sampled_observables": [int(value) for value in observables[0]],
                "noiseless_deterministic": bool(not detectors[0].any()),
                "logical_zero": bool(not observables[0].any()),
                "circuit_sha256": service["circuit_sha256"],
                "detector_count": int(service["detector_count"]),
                "observable_count": int(service["observable_count"]),
            }
        rows[basis] = {
            "reference": {key: value for key, value in reference.items() if key != "circuit"},
            "transformed": {key: value for key, value in transformed.items() if key != "circuit"},
            "checks": checks,
        }
    return {
        "schema_name": "pacer_reference_memory_services.schema.json",
        "service_version": REFERENCE_SERVICE_VERSION,
        "status": "pass"
        if all(
            check["noiseless_deterministic"] and check["logical_zero"]
            for row in rows.values()
            for check in row["checks"].values()
        )
        else "blocked",
        "rounds": int(rounds),
        "bases": rows,
        "noise_contract": {
            "laboratory_basis": "X/Y/Z unchanged under local-H circuit transformation",
            "transport_or_background_attached": False,
        },
    }


__all__ = [
    "DEFAULT_H_MASK_DATA",
    "INTENDED_DENSE_H_MASK",
    "REPAIRED_SERVICE_IDS",
    "REPAIRED_SERVICE_VERSION",
    "REFERENCE_SERVICE_VERSION",
    "build_repaired_memory_service",
    "build_reference_css_memory",
    "build_xzzx_from_css_reference",
    "circuit_sha256",
    "validate_reference_services",
]
