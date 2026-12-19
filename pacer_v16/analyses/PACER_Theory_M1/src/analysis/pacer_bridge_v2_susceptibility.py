"""Frozen decoder spatial-susceptibility map, and the directional prediction.

The map answers a question about the *code and decoder only*: if one extra Pauli
fault lands on site ``i``, how much more likely is a logical failure?  It is
computed by inserting deterministic faults into the background-only circuit, so
no candidate design and no candidate QEC outcome enters it.

    V(i, a)          single-site vulnerability
    K(i, j, a)       excess beyond additivity for a simultaneous pair

Each design is then projected onto the frozen map,

    J(m) = sum_{i,a} n_{m,i,a} V(i,a) + sum_{i<j,a} n_{m,i,a} n_{m,j,a} K(i,j,a)

with ``n`` the expected error counts predicted by the bridge.  ``J`` is used only
to fix the *sign* of the prospective prediction; it never selects a design.
"""

from __future__ import annotations

import itertools
import math
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Mapping, Sequence

import numpy as np

from ..utils.seed import derive_seed
from . import pacer_bridge_v1_qec as qec

PROTOCOL_ID = "PACER_BRIDGE_V2_SUSCEPTIBILITY"
SCHEMA = "pacer_bridge_v2_susceptibility_result.schema.json"
PAULIS = ("X", "Y", "Z")
_CACHE: dict[Any, Any] = {}


def _context(service: str, basis: str, distance: int, rounds: int, p_bg: float) -> dict[str, Any]:
    key = ("ctx", service, basis, distance, rounds, p_bg)
    if key not in _CACHE:
        layout = qec.patch_layout(distance)
        circuit = qec.noisy_snapshot(
            service=service, basis=basis, distance=distance, rounds=rounds, layout=layout,
            data_probabilities=None, ancilla_probabilities=None, background_probability=p_bg,
        )
        _CACHE[key] = {"layout": layout, "circuit": circuit, "matcher": qec.matcher_for(circuit)}
    return _CACHE[key]


def _with_faults(circuit: Any, faults: Sequence[tuple[int, str]], target_round: int) -> Any:
    """Insert deterministic Pauli faults after the target round's first H layer."""

    import stim

    output = stim.Circuit()
    h_count = 0
    for instruction in circuit:
        output.append(instruction)
        if instruction.name != "H":
            continue
        h_count += 1
        if h_count % 2 == 1 and (h_count + 1) // 2 == target_round:
            for qubit, pauli in faults:
                output.append(f"{pauli}_ERROR", [int(qubit)], 1.0)
    return output


def _failure_probability(circuit: Any, matcher: Any, shots: int, seed: int) -> tuple[float, float]:
    sampler = circuit.compile_detector_sampler(seed=int(seed))
    detectors, observables = sampler.sample(int(shots), separate_observables=True)
    predicted = matcher.decode_batch(detectors)[:, 0]
    fails = int(np.count_nonzero(predicted != observables[:, 0]))
    p = fails / int(shots)
    return float(p), float(math.sqrt(max(p * (1.0 - p), 1e-12) / int(shots)))


def _single_task(args: tuple) -> dict[str, Any]:
    service, basis, distance, rounds, p_bg, qubit, pauli, shots, seed, target_round = args
    ctx = _context(service, basis, distance, rounds, p_bg)
    circuit = _with_faults(ctx["circuit"], [(qubit, pauli)], target_round)
    p, se = _failure_probability(circuit, ctx["matcher"], shots, seed)
    return {"qubit": int(qubit), "pauli": pauli, "p_fail": p, "se": se}


def _pair_task(args: tuple) -> dict[str, Any]:
    service, basis, distance, rounds, p_bg, a, b, pauli, shots, seed, target_round = args
    ctx = _context(service, basis, distance, rounds, p_bg)
    circuit = _with_faults(ctx["circuit"], [(a, pauli), (b, pauli)], target_round)
    p, se = _failure_probability(circuit, ctx["matcher"], shots, seed)
    return {"qubit_a": int(a), "qubit_b": int(b), "pauli": pauli, "p_fail": p, "se": se}


def build_map(config: Mapping[str, Any], *, workers: int = 1, basis: str | None = None) -> dict[str, Any]:
    spec = config["design_study"]["susceptibility"]
    study = config["design_study"]
    service = str(spec["service"])
    basis = str(basis or spec["basis"])
    distance = int(study["distance"])
    rounds = int(study["snapshot_rounds_factor"]) * distance
    p_bg = float(study["background_probability"])
    shots = int(spec["shots"])
    root = int(study["root_seed"])
    target_round = int(spec.get("target_round", max(1, rounds // 2)))
    ctx = _context(service, basis, distance, rounds, p_bg)
    sites = list(ctx["layout"].data_ids + ctx["layout"].ancilla_ids)

    baseline, baseline_se = _failure_probability(
        ctx["circuit"], ctx["matcher"], int(spec["baseline_shots"]),
        derive_seed(root, "susceptibility", "baseline", service, basis),
    )

    started = time.perf_counter()
    single_args = [
        (service, basis, distance, rounds, p_bg, q, a, shots,
         derive_seed(root, "susceptibility", "single", service, basis, str(q), a), target_round)
        for q in sites for a in PAULIS
    ]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=int(workers)) as pool:
            singles = list(pool.map(_single_task, single_args, chunksize=4))
    else:
        singles = [_single_task(arg) for arg in single_args]
    V = {(row["qubit"], row["pauli"]): row["p_fail"] - baseline for row in singles}
    V_se = {(row["qubit"], row["pauli"]): math.hypot(row["se"], baseline_se) for row in singles}

    pair_args = []
    for a, b in itertools.combinations(sites, 2):
        for pauli in PAULIS:
            pair_args.append(
                (service, basis, distance, rounds, p_bg, a, b, pauli, int(spec["pair_shots"]),
                 derive_seed(root, "susceptibility", "pair", service, basis, str(a), str(b), pauli),
                 target_round)
            )
    if workers > 1:
        with ProcessPoolExecutor(max_workers=int(workers)) as pool:
            pairs = list(pool.map(_pair_task, pair_args, chunksize=8))
    else:
        pairs = [_pair_task(arg) for arg in pair_args]
    K = {}
    for row in pairs:
        key = (row["qubit_a"], row["qubit_b"], row["pauli"])
        additive = V[(row["qubit_a"], row["pauli"])] + V[(row["qubit_b"], row["pauli"])]
        K[key] = (row["p_fail"] - baseline) - additive
    return {
        "service": service, "basis": basis, "distance": distance, "rounds": rounds,
        "background_probability": p_bg, "target_round": target_round,
        "baseline_failure": baseline, "baseline_se": baseline_se,
        "sites": [int(q) for q in sites],
        "V": {f"{q}|{a}": float(v) for (q, a), v in V.items()},
        "V_se": {f"{q}|{a}": float(v) for (q, a), v in V_se.items()},
        "K": {f"{a}|{b}|{p}": float(v) for (a, b, p), v in K.items()},
        "single_cells": len(singles), "pair_cells": len(pairs),
        "compute_seconds": time.perf_counter() - started,
    }


def project(design_counts: Mapping[str, np.ndarray], sites: Sequence[int], smap: Mapping[str, Any]) -> dict[str, float]:
    """``J(m)`` for each design from expected per-site, per-Pauli error counts."""

    out = {}
    for name, counts in design_counts.items():
        counts = np.asarray(counts, dtype=float)  # [site, 3]
        total = 0.0
        for index, qubit in enumerate(sites):
            for axis, pauli in enumerate(PAULIS):
                total += counts[index, axis] * float(smap["V"].get(f"{qubit}|{pauli}", 0.0))
        for i, a in enumerate(sites):
            for j, b in enumerate(sites):
                if j <= i:
                    continue
                for axis, pauli in enumerate(PAULIS):
                    key = f"{a}|{b}|{pauli}"
                    kernel = smap["K"].get(key)
                    if kernel:
                        total += counts[i, axis] * counts[j, axis] * kernel
        out[name] = float(total)
    return out


def build_average_map(config: Mapping[str, Any], *, workers: int = 1) -> dict[str, Any]:
    """Vulnerability averaged over the bases that enter ``R_C = 0.5 (L_X + L_Z)``."""

    spec = config["design_study"]["susceptibility"]
    bases = [str(b) for b in spec.get("bases", [spec["basis"]])]
    maps = {b: build_map(config, workers=workers, basis=b) for b in bases}
    keys_v = set().union(*[set(m["V"]) for m in maps.values()])
    keys_k = set().union(*[set(m["K"]) for m in maps.values()])
    average = {
        "bases": bases,
        "per_basis": {b: {k: v for k, v in m.items() if k not in ("V", "K", "V_se")} for b, m in maps.items()},
        "V": {k: float(np.mean([m["V"].get(k, 0.0) for m in maps.values()])) for k in keys_v},
        "K": {k: float(np.mean([m["K"].get(k, 0.0) for m in maps.values()])) for k in keys_k},
        "V_se": {k: float(np.mean([m["V_se"].get(k, 0.0) for m in maps.values()])) for k in keys_v},
        "sites": maps[bases[0]]["sites"],
        "service": maps[bases[0]]["service"],
        "distance": maps[bases[0]]["distance"],
        "rounds": maps[bases[0]]["rounds"],
        "background_probability": maps[bases[0]]["background_probability"],
        "target_round": maps[bases[0]]["target_round"],
        "single_cells": sum(m["single_cells"] for m in maps.values()),
        "pair_cells": sum(m["pair_cells"] for m in maps.values()),
        "compute_seconds": sum(m["compute_seconds"] for m in maps.values()),
    }
    return average


__all__ = ["PROTOCOL_ID", "SCHEMA", "PAULIS", "build_average_map", "build_map", "project"]
