"""Physical-resource accounting for sparse-index Stim circuits.

Stim's ``num_qubits`` is an index-space upper bound.  The helpers here keep
that value separate from the qubit IDs that actually occur in the circuit so
transport and idle-noise stages cannot create fictitious sites.
"""

from __future__ import annotations

from collections import Counter
from typing import Any


def active_qubit_ids(circuit: Any) -> tuple[int, ...]:
    """Return sorted qubit IDs occurring in any circuit target or coordinate."""

    ids: set[int] = set()
    for instruction in circuit.flattened():
        for target in instruction.targets_copy():
            if (
                target.is_qubit_target
                or target.is_x_target
                or target.is_y_target
                or target.is_z_target
            ):
                ids.add(int(target.value))
    return tuple(sorted(ids))


def physical_coordinates(circuit: Any) -> dict[int, list[float]]:
    """Return the coordinates explicitly assigned by QUBIT_COORDS."""

    coordinates: dict[int, list[float]] = {}
    for instruction in circuit.flattened():
        if str(instruction.name) != "QUBIT_COORDS":
            continue
        args = [float(value) for value in instruction.gate_args_copy()]
        for target in instruction.targets_copy():
            if target.is_qubit_target:
                coordinates[int(target.value)] = list(args)
    return dict(sorted(coordinates.items()))


def resource_accounting(circuit: Any, *, rounds: int = 0) -> dict[str, Any]:
    """Return index-space, active-site, coordinate and target-count receipts."""

    active = active_qubit_ids(circuit)
    coordinates = physical_coordinates(circuit)
    instruction_counts: Counter[str] = Counter()
    target_counts: Counter[str] = Counter()
    gate_application_counts: Counter[str] = Counter()
    two_qubit_pairs = 0
    measurement_targets = 0
    reset_targets = 0
    non_gate = {
        "QUBIT_COORDS",
        "DETECTOR",
        "OBSERVABLE_INCLUDE",
        "TICK",
        "SHIFT_COORDS",
    }
    two_qubit_names = {"CX", "CZ", "ISWAP", "SWAP", "SQRT_ISWAP"}
    measurement_names = {"M", "MX", "MY", "MR", "MRX", "MRY"}
    reset_names = {"R", "RX", "RY", "MR", "MRX", "MRY"}
    for instruction in circuit.flattened():
        name = str(instruction.name)
        targets = [target for target in instruction.targets_copy() if target.is_qubit_target]
        instruction_counts[name] += 1
        target_counts[name] += len(targets)
        if name not in non_gate:
            gate_application_counts[name] += len(targets)
        if name in two_qubit_names:
            two_qubit_pairs += len(targets) // 2
        if name in measurement_names:
            measurement_targets += len(targets)
        if name in reset_names:
            reset_targets += len(targets)
    data_ids: list[int] = []
    ancilla_ids: list[int] = []
    for qubit in active:
        coordinate = coordinates.get(int(qubit), [])
        if len(coordinate) >= 2 and all(
            abs(value - round(value)) < 1e-9 for value in coordinate[:2]
        ):
            x, y = (int(round(coordinate[0])), int(round(coordinate[1])))
            # Stim's generated rotated surface-code references use even/even
            # coordinates for syndrome ancillas and the complementary sites
            # for data qubits.  Report the rule; do not silently apply it to
            # circuits without coordinates.
            if x % 2 == 0 and y % 2 == 0:
                ancilla_ids.append(int(qubit))
            else:
                data_ids.append(int(qubit))
    tick_count = int(instruction_counts.get("TICK", 0))
    return {
        "index_space_qubit_count": int(circuit.num_qubits),
        "active_physical_qubit_count": len(active),
        "active_qubit_ids": list(active),
        "unused_index_ids": [
            int(qubit) for qubit in range(int(circuit.num_qubits)) if qubit not in active
        ],
        "physical_coordinates": {str(key): value for key, value in coordinates.items()},
        "coordinate_classification_rule": (
            "even_even_coordinate_is_syndrome_ancilla_for_generated_rotated_surface_reference"
        ),
        "active_data_qubit_ids": sorted(data_ids),
        "active_syndrome_ancilla_ids": sorted(ancilla_ids),
        "instruction_count": int(sum(instruction_counts.values())),
        "tick_count": tick_count,
        "ticks_per_round": int(tick_count // max(1, int(rounds))),
        "instruction_counts": dict(sorted(instruction_counts.items())),
        "target_counts": dict(sorted(target_counts.items())),
        "gate_application_counts": dict(sorted(gate_application_counts.items())),
        "two_qubit_gate_pairs": int(two_qubit_pairs),
        "measurement_targets": int(measurement_targets),
        "reset_targets": int(reset_targets),
        "h_instruction_count": int(instruction_counts.get("H", 0)),
        "h_gate_application_count": int(gate_application_counts.get("H", 0)),
    }


def physical_site_mapping(circuit: Any) -> tuple[dict[str, Any], ...]:
    """Return a coordinate-defined mapping from physical sites to Stim IDs.

    Stim qubit numbers are an index space and may be sparse.  The transport
    model uses the physical ordering (data sites first, then non-data sites)
    and this mapping is the single boundary contract used by profile mapping,
    exposure matching and channel insertion.
    """

    resources = resource_accounting(circuit)
    coordinates = resources["physical_coordinates"]
    active = [int(value) for value in resources["active_qubit_ids"]]
    data = [int(value) for value in resources["active_data_qubit_ids"]]
    ancilla = [int(value) for value in resources["active_syndrome_ancilla_ids"]]
    classified = set(data) | set(ancilla)
    auxiliary = [value for value in active if value not in classified]

    def coordinate_key(qubit: int) -> tuple[tuple[float, ...], int]:
        raw = coordinates.get(str(qubit), [])
        return tuple(float(value) for value in raw), int(qubit)

    rows: list[dict[str, Any]] = []
    global_index = 0
    for kind, values in (
        ("data", sorted(data, key=coordinate_key)),
        ("ancilla", sorted(ancilla, key=coordinate_key)),
        ("auxiliary", sorted(auxiliary, key=coordinate_key)),
    ):
        for within_kind, qubit in enumerate(values):
            rows.append(
                {
                    "physical_site_id": f"{kind}_{within_kind:03d}",
                    "physical_site_index": int(global_index),
                    "site_kind": kind,
                    "site_index_within_kind": int(within_kind),
                    "active_stim_id": int(qubit),
                    "coordinate": list(coordinates.get(str(qubit), [])),
                }
            )
            global_index += 1
    if {int(row["active_stim_id"]) for row in rows} != set(active):
        raise ValueError("physical site mapping does not cover every active Stim ID")
    return tuple(rows)


def map_profile_to_circuit_sites(
    profile: Any,
    circuit: Any,
    *,
    site_mapping: tuple[dict[str, Any], ...] | None = None,
) -> Any:
    """Map dense physical-site profile values into the circuit's sparse IDs."""

    import numpy as np

    values = np.asarray(profile, dtype=float)
    mapping = tuple(site_mapping or physical_site_mapping(circuit))
    if values.ndim != 1 or values.size != len(mapping):
        raise ValueError(
            "profile length must equal the number of mapped physical sites "
            f"({len(mapping)}), got {values.shape}"
        )
    result = np.zeros(int(circuit.num_qubits), dtype=float)
    for index, row in enumerate(mapping):
        result[int(row["active_stim_id"])] = float(values[index])
    return result


__all__ = [
    "active_qubit_ids",
    "map_profile_to_circuit_sites",
    "physical_coordinates",
    "physical_site_mapping",
    "resource_accounting",
]
