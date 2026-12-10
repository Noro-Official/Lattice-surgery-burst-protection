"""Duration-spread burst channel (model B) for the d>=9 stim pipeline (2026-09-28).

The single-slot channel (model A: one Pauli channel per qubit per round, after the first H) mislocates
exposure: e.g. freshly reset Z-ancillas absorb twirled relaxation they could not physically suffer.
Model B spreads each site's per-cycle twirled channel over the round's layers in proportion to layer
duration (H 25 ns, CX 40 ns x4, readout 600 ns, reset 290 ns; 1.1 us cycle), exactly as
scripts/pacer_placement_channel_validation.py builds it at d=3:
  * after every H and CX layer: every qubit, weight = layer duration / cycle;
  * before each ancilla MR: ancillas with the readout weight, data with readout + reset;
  * before the final data M/MX: data with the readout weight.
Per layer with weight w: g_l = 1 - (1 - g)^w and q_l = (1 - (1 - 2q)^w)/2, composed as the Bridge twirl
(pX = pY = g_l/4, pZ = pz_ad(g_l)(1 - q_l) + (1 - 2 pX - pz_ad) q_l).

Templates are split once into constant chunks and kind-tagged slots (as qec.split_template), so a cell is
assembled by concatenation.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

try:
    import stim
except Exception:  # pragma: no cover
    stim = None

from . import pacer_bridge_v1_qec as qec
from .pacer_xzzx_background import inject_si1000_background

TIMING = {"H": 25.0, "CX": 40.0, "meas": 600.0, "reset": 290.0}
CYCLE = 2 * TIMING["H"] + 4 * TIMING["CX"] + TIMING["meas"] + TIMING["reset"]
KIND_WEIGHT = {
    "H": TIMING["H"] / CYCLE,
    "CX": TIMING["CX"] / CYCLE,
    "anc_meas": TIMING["meas"] / CYCLE,
    "data_idle_readout": (TIMING["meas"] + TIMING["reset"]) / CYCLE,
    "data_final_meas": TIMING["meas"] / CYCLE,
}


def invert(pauli: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(g, q) per site from the Bridge twirled_pauli output (pX = g/4; pZ = pz_ad + q (pi - pz_ad))."""
    px, pz = pauli[..., 0], pauli[..., 2]
    g = np.clip(4.0 * px, 0.0, 1.0)
    pz_ad = (2.0 - g - 2.0 * np.sqrt(np.clip(1.0 - g, 0.0, 1.0))) / 4.0
    pi = 1.0 - 2.0 * px - pz_ad
    q = np.clip((pz - pz_ad) / np.maximum(pi - pz_ad, 1e-30), 0.0, 0.5)
    return g, q


def layer_pauli(g: float, q: float, w: float) -> tuple[float, float, float]:
    gl = 1.0 - (1.0 - g) ** w
    ql = 0.5 * (1.0 - (1.0 - 2.0 * q) ** w)
    px = gl / 4.0
    pz_ad = (2.0 - gl - 2.0 * math.sqrt(max(1.0 - gl, 0.0))) / 4.0
    pi = 1.0 - 2.0 * px - pz_ad
    return px, px, pz_ad * (1.0 - ql) + pi * ql


def timed_template(basis: str, distance: int, rounds: int, p_bg: float, noise_model: str = "si1000") -> Any:
    """Clean memory circuit + zero-probability kind-tagged slots + background noise."""
    layout = qec.patch_layout(distance)
    clean = qec.clean_memory(distance, rounds, basis)
    data_ids = list(layout.data_ids)
    all_ids = data_ids + list(layout.ancilla_ids)
    circ = stim.Circuit()

    def slot(kind, qubits):
        for q in qubits:  # one instruction per qubit so stim cannot merge slots
            circ.append(stim.CircuitInstruction("PAULI_CHANNEL_1", [q], [0.0, 0.0, 0.0], tag=kind))

    for inst in clean:
        name = inst.name
        if name in ("MR", "M", "MX"):
            targets = [int(t.value) for t in inst.targets_copy()]
            if name == "MR":
                slot("anc_meas", [q for q in all_ids if q in targets])
                slot("data_idle_readout", [q for q in data_ids if q not in targets])
            else:
                slot("data_final_meas", [q for q in all_ids if q in targets])
            circ.append(inst)
            continue
        circ.append(inst)
        if name in ("H", "CX"):
            slot(name, all_ids)
    if p_bg > 0:
        if noise_model == "si1000":
            circ, _ = inject_si1000_background(circ, probability=float(p_bg), compile_dem=False)
        else:
            raise ValueError("timed template supports the si1000 background only")
    return circ


def split_timed(template: Any) -> tuple[list[Any], list[list[tuple[str, int]]]]:
    """Split into constant chunks and GROUPS of consecutive kind-tagged slots (one group per layer)."""
    chunks, groups, current, group = [], [], stim.Circuit(), []
    for inst in template:
        if inst.name == "PAULI_CHANNEL_1" and getattr(inst, "tag", ""):
            if not group:
                chunks.append(current)
                current = stim.Circuit()
            for t in inst.targets_copy():  # stim merges identical consecutive slots
                group.append((inst.tag, int(t.value)))
        else:
            if group:
                groups.append(group)
                group = []
            current.append(inst)
    if group:
        groups.append(group)
    chunks.append(current)  # len(chunks) == len(groups) + 1
    return chunks, groups


def fill_timed(chunks: list[Any], groups: list[list[tuple[str, int]]], layout: Any,
               g_data: np.ndarray, q_data: np.ndarray, g_anc: np.ndarray, q_anc: np.ndarray) -> Any:
    """Assemble a cell circuit; g_*/q_* are per-cycle rates in layout.data_ids / ancilla_ids order."""
    gq: dict[int, tuple[float, float]] = {}
    for ids, g, q in ((layout.data_ids, g_data, q_data), (layout.ancilla_ids, g_anc, q_anc)):
        for i, qb in enumerate(ids):
            gq[int(qb)] = (float(g[i]), float(q[i]))
    line: dict[tuple[str, int], str] = {}
    blocks: dict[tuple, Any] = {}
    out = stim.Circuit()
    for i, chunk in enumerate(chunks):
        out += chunk
        if i < len(groups):
            key = tuple(groups[i])
            if key not in blocks:
                parts = []
                for kind, qb in groups[i]:
                    if (kind, qb) not in line:
                        g, q = gq[qb]
                        pp = layer_pauli(g, q, KIND_WEIGHT[kind]) if (g > 0 or q > 0) else (0.0, 0.0, 0.0)
                        line[(kind, qb)] = ("PAULI_CHANNEL_1({!r},{!r},{!r}) {}".format(pp[0], pp[1], pp[2], qb)
                                            if any(pp) else "")
                    if line[(kind, qb)]:
                        parts.append(line[(kind, qb)])
                blocks[key] = stim.Circuit("\n".join(parts))
            out += blocks[key]
    return out
