"""Explicit computational background-noise contract for the validated XZZX service.

The transport channel is injected by the PACER transport mapper at ``TICK``
boundaries.  This module adds a separate, declared background model at actual
Stim operations so that the two sources cannot silently be counted twice.
It is a model assumption for a noisy-memory acceptance pilot, not a hardware
calibration.
"""

from __future__ import annotations

import hashlib
from typing import Any

import stim

from .pacer_circuit_resources import active_qubit_ids

BACKGROUND_MODEL_ID = "generic_gate_idle_measurement_reset_v1"
BACKGROUND_VERSION = "PACER_XZZX_BACKGROUND_CONTRACT_V1"


def _probability(value: object, name: str) -> float:
    result = float(value)
    if not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} must lie in [0,1]")
    return result


def default_background_contract(*, probability: float = 0.001) -> dict[str, Any]:
    """Return the fixed per-location background contract used by the pilot."""

    p = _probability(probability, "probability")
    return {
        "model_id": BACKGROUND_MODEL_ID,
        "version": BACKGROUND_VERSION,
        "probability": p,
        "probability_semantics": "per_declared_operation_or_tick",
        "operations": {
            "one_qubit_gate": "DEPOLARIZE1(total_probability=p) after H",
            "two_qubit_gate": "DEPOLARIZE2(total_probability=p) after CX pair",
            "idle_per_round": "DEPOLARIZE1(total_probability=p) after every TICK on all qubits",
            "measurement_basis_flip": (
                "X_ERROR(p) before M/MR and Z_ERROR(p) before MX/MRX; "
                "DEPOLARIZE1(p) before MPP on measured qubits"
            ),
            "reset_preparation_flip": "X_ERROR(p) after R/MR and Z_ERROR(p) after RX/MRX",
        },
        "transport_separation": (
            "Transport PAULI_CHANNEL_1 and Z_ERROR instructions are injected independently "
            "at TICK boundaries; no background rate is folded into transport theta."
        ),
        "physical_status": "computational_assumption_uncalibrated",
        "hardware_calibration_claimed": False,
        "layout_independent": True,
    }


def _targets(instruction: Any) -> list[int]:
    return [int(target.value) for target in instruction.targets_copy() if target.is_qubit_target]


def _mpp_qubits(instruction: Any) -> list[int]:
    return sorted(
        {
            int(target.value)
            for target in instruction.targets_copy()
            if target.is_x_target or target.is_z_target
        }
    )


def inject_gate_level_background(
    circuit: stim.Circuit,
    *,
    probability: float = 0.001,
    include_idle: bool = True,
    compile_dem: bool = True,
) -> tuple[stim.Circuit, dict[str, Any]]:
    """Inject the declared background into a flattened Stim circuit.

    The insertion order is deterministic.  Measurement flips occur immediately
    before the measurement; reset flips immediately after reset; gate noise
    immediately after the gate; and idle noise immediately after each TICK.
    Existing transport instructions are copied unchanged.
    """

    p = _probability(probability, "probability")
    output = stim.Circuit()
    counts: dict[str, int] = {
        "one_qubit_gate": 0,
        "two_qubit_gate": 0,
        "idle_per_round": 0,
        "measurement_basis_flip": 0,
        "reset_preparation_flip": 0,
    }
    # ``num_qubits`` is Stim index space.  Idle noise must target only IDs
    # that occur in the circuit, otherwise sparse generated circuits acquire
    # fictitious physical sites.
    active_ids = active_qubit_ids(circuit)
    num_qubits = int(circuit.num_qubits)
    for instruction in circuit.flattened():
        name = str(instruction.name)
        targets = _targets(instruction)
        if name in {"M", "MR"} and targets:
            output.append("X_ERROR", targets, p)
            counts["measurement_basis_flip"] += len(targets)
        elif name in {"MX", "MRX"} and targets:
            output.append("Z_ERROR", targets, p)
            counts["measurement_basis_flip"] += len(targets)
        elif name == "MPP":
            measured = _mpp_qubits(instruction)
            if measured:
                output.append("DEPOLARIZE1", measured, p)
                counts["measurement_basis_flip"] += len(measured)
        output.append(instruction)
        if name in {"R", "MR"} and targets:
            output.append("X_ERROR", targets, p)
            counts["reset_preparation_flip"] += len(targets)
        elif name in {"RX", "MRX"} and targets:
            output.append("Z_ERROR", targets, p)
            counts["reset_preparation_flip"] += len(targets)
        elif name == "H" and targets:
            output.append("DEPOLARIZE1", targets, p)
            counts["one_qubit_gate"] += len(targets)
        elif name == "CX" and targets:
            output.append("DEPOLARIZE2", targets, p)
            counts["two_qubit_gate"] += len(targets) // 2
        elif name == "TICK" and include_idle and active_ids:
            output.append("DEPOLARIZE1", list(active_ids), p)
            counts["idle_per_round"] += len(active_ids)
    # Compile here by default so malformed insertion or detector topology is
    # caught at the acceptance boundary rather than during a long shot run.
    # Long no-shot feasibility audits may disable this after validating the
    # noiseless service separately; the emitted metadata records that choice.
    if bool(compile_dem):
        output.detector_error_model(approximate_disjoint_errors=True)
    metadata = default_background_contract(probability=p)
    metadata["insertion_counts"] = counts
    metadata["num_qubits"] = num_qubits
    metadata["index_space_qubit_count"] = num_qubits
    metadata["active_physical_qubit_count"] = len(active_ids)
    metadata["active_qubit_ids"] = list(active_ids)
    metadata["unused_index_ids"] = [
        int(qubit) for qubit in range(num_qubits) if qubit not in active_ids
    ]
    metadata["idle_noise_target_policy"] = "active_circuit_qubit_ids_only"
    metadata["include_idle"] = bool(include_idle)
    metadata["dem_compiled"] = bool(compile_dem)
    metadata["source_circuit_sha256"] = hashlib.sha256(str(circuit).encode("utf-8")).hexdigest()
    metadata["noisy_circuit_sha256"] = hashlib.sha256(str(output).encode("utf-8")).hexdigest()
    return output, metadata


SI1000_MODEL_ID = "si1000_superconducting_inspired_v1"


def inject_si1000_background(
    circuit: stim.Circuit,
    *,
    probability: float = 0.002,
    compile_dem: bool = False,
) -> tuple[stim.Circuit, dict[str, Any]]:
    """Inject SI1000 superconducting-inspired circuit noise.

    The uniform model applies a single probability to every operation, which is
    optimistic in the place that dominates real superconducting devices:
    measurement.  SI1000 is the standard published profile for this hardware class
    and scales each operation from one parameter ``p``:

        two-qubit gate (CX/CZ)    DEPOLARIZE2(p)
        one-qubit gate (H, ...)   DEPOLARIZE1(p / 10)
        measurement flip          5p          (basis-matched X_ERROR / Z_ERROR)
        reset flip                2p          (basis-matched)
        idle in a gate layer      DEPOLARIZE1(p / 10)
        idle during measurement   DEPOLARIZE1(2p)   ("resonator idle")

    Measurement error at 5p, not p, is the substantive change: on real devices
    readout is several times worse than a two-qubit gate, and it is the term that
    sets how fast the logical error falls with distance.

    Insertion order matches the uniform injector so the two are comparable:
    measurement flips immediately before the measurement, reset flips immediately
    after the reset, gate noise immediately after the gate, idle after each TICK.
    Existing transport instructions (PAULI_CHANNEL_1) are copied unchanged.
    """

    p = _probability(probability, "probability")
    p1 = p / 10.0
    p_meas = min(5.0 * p, 0.4999)
    p_reset = min(2.0 * p, 0.4999)
    p_res_idle = min(2.0 * p, 0.4999)
    output = stim.Circuit()
    counts: dict[str, int] = {
        "one_qubit_gate": 0,
        "two_qubit_gate": 0,
        "idle_gate_layer": 0,
        "idle_measure_layer": 0,
        "measurement_basis_flip": 0,
        "reset_preparation_flip": 0,
    }
    active_ids = active_qubit_ids(circuit)
    num_qubits = int(circuit.num_qubits)
    # A TICK that directly follows a measurement layer is resonator idle (2p);
    # every other TICK is gate-layer idle (p/10).
    last_layer_had_measurement = False
    for instruction in circuit.flattened():
        name = str(instruction.name)
        targets = _targets(instruction)
        if name in {"M", "MR"} and targets:
            output.append("X_ERROR", targets, p_meas)
            counts["measurement_basis_flip"] += len(targets)
        elif name in {"MX", "MRX"} and targets:
            output.append("Z_ERROR", targets, p_meas)
            counts["measurement_basis_flip"] += len(targets)
        elif name == "MPP":
            measured = _mpp_qubits(instruction)
            if measured:
                output.append("DEPOLARIZE1", measured, p_meas)
                counts["measurement_basis_flip"] += len(measured)
        output.append(instruction)
        if name in {"M", "MR", "MX", "MRX", "MPP"}:
            last_layer_had_measurement = True
        if name in {"R", "MR"} and targets:
            output.append("X_ERROR", targets, p_reset)
            counts["reset_preparation_flip"] += len(targets)
        elif name in {"RX", "MRX"} and targets:
            output.append("Z_ERROR", targets, p_reset)
            counts["reset_preparation_flip"] += len(targets)
        elif name == "H" and targets:
            output.append("DEPOLARIZE1", targets, p1)
            counts["one_qubit_gate"] += len(targets)
        elif name == "CX" and targets:
            output.append("DEPOLARIZE2", targets, p)
            counts["two_qubit_gate"] += len(targets) // 2
        elif name == "TICK" and active_ids:
            if last_layer_had_measurement:
                output.append("DEPOLARIZE1", list(active_ids), p_res_idle)
                counts["idle_measure_layer"] += len(active_ids)
            else:
                output.append("DEPOLARIZE1", list(active_ids), p1)
                counts["idle_gate_layer"] += len(active_ids)
            last_layer_had_measurement = False
    if bool(compile_dem):
        output.detector_error_model(approximate_disjoint_errors=True)
    metadata = {
        "model_id": SI1000_MODEL_ID,
        "probability": p,
        "two_qubit_gate": p,
        "one_qubit_gate": p1,
        "measurement_flip": p_meas,
        "reset_flip": p_reset,
        "idle_gate_layer": p1,
        "idle_measure_layer": p_res_idle,
        "insertion_counts": counts,
        "num_qubits": num_qubits,
        "active_physical_qubit_count": len(active_ids),
        "noisy_circuit_sha256": hashlib.sha256(str(output).encode("utf-8")).hexdigest(),
    }
    return output, metadata


__all__ = [
    "BACKGROUND_MODEL_ID",
    "BACKGROUND_VERSION",
    "default_background_contract",
    "inject_gate_level_background",
    "inject_si1000_background",
    "SI1000_MODEL_ID",
]
