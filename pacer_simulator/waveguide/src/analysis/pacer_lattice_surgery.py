"""Lattice-surgery ZZ merge-split circuits for the PACER burst pipeline (2026-09-30).

Question this serves: does a FIXED protection mask chosen for memory (the opposite-boundary rule) stay useful
while two patches perform a logical ZZ measurement, when a former boundary becomes an active interface?

Geometry (stim css_rotated conventions, identical to ``stim.Circuit.generated("surface_code:rotated_memory_*")``)
------------------------------------------------------------------------------------------------------------
* Data qubits at odd (x, y); plaquette ancillas at even (x, y) covering data (x +- 1, y +- 1).
* Plaquette type: X iff ((x + y) / 2) is odd (checked against stim for d = 3..9 in the tests).
* Weight-2 plaquettes: X-type only on top/bottom edges (X boundaries), Z-type only on left/right edges.
  The logical Z of a patch is a horizontal row, logical X a vertical column.
* Patch A occupies y in [0, 2d] (exactly the stim memory patch), patch B y in [2d + 2, 4d + 2], and the seam
  is the single data row y = 2d + 1 between them.  A and B face each other with X boundaries, so the product
  of the new Z plaquettes across the seam is Z_A Z_B (row logicals): this is the standard ZZ ("rough") merge
  (Horsman, Fowler, Devitt, Van Meter, NJP 14, 123011 (2012); Fowler & Gidney arXiv:1808.06709).  Because d is
  odd the plaquette checkerboard of B (offset 2d + 2) coincides with the merged patch's, so the merged code is the
  width-d, height-(2d + 1) rotated code on y in [0, 4d + 2].

Phases
------
``r_pre`` memory rounds on A and B -> seam data RX (|+>), seam-only ancillas R -> ``r_merge`` rounds of the merged
code -> split: seam data MX -> ``r_post`` memory rounds on A and B -> final data measurement in the basis.

* Merge: the A/B weight-2 X plaquettes on the facing edges become weight-4 (same ancilla).  Their first merged value
  equals the old weight-2 value times X on fresh |+> seam qubits, so their detectors continue.  The new Z seam
  plaquettes are individually random in the first merged round (no detector); their product is Z_A Z_B.
* Split: measuring the seam in X restores the weight-2 X checks; the first post-split value is the last merged
  weight-4 value times the two seam MX outcomes (detector).  The seam Z plaquettes are simply dropped.

Observables (justification in reports/PACER_LATTICE_SURGERY_NOTES.md)
--------------------------------------------------------------------
After the ZZ measurement the logical state space is stabilised by Z_A Z_B = (-1)^m; its logical operators are
Z_A (== Z_B up to the known sign) and X_A X_B.  A complete check therefore needs m, Z_A and X_A X_B, and the
first two commute with the third only as a pair, so no single product state makes all three deterministic.
Two bases (as the memory pipeline runs X and Z memory):

* basis "Z": |0>_A |0>_B, final M.   O0 = m (XOR of the first merged round of every new seam Z plaquette; the
  parity the operation REPORTS; deterministic 0), O1 = Z_A (row y = 1), O2 = Z_B (row y = 4d + 1).
* basis "X": |+>_A |+>_B, final MX.  O0 = X_A X_B = MX(column x = 1 of A) + MX(column x = 1 of B) + MX of the
  seam qubit (1, 2d + 1) at the split (Pauli-frame term), deterministic 0.  m is random here and is not declared.

Noise hooks
-----------
* SI1000 background via ``pacer_xzzx_background.inject_si1000_background`` (unchanged).
* Kind-tagged PAULI_CHANNEL_1 slots exactly as ``pacer_timed_channel.timed_template`` (kinds H, CX, anc_meas,
  data_idle_readout, data_final_meas), emitted only for qubits ACTIVE in that round (seam qubits only during the
  merge; the seam MX at the split is a ``data_final_meas`` slot).  ``pacer_timed_channel.split_timed`` and
  ``fill_timed`` work unchanged on the template because :class:`SurgeryLayout` exposes ``data_ids`` and
  ``ancilla_ids``; one (g, q) per site is used in every phase, i.e. the mask is fixed in hardware.

Burst delivery
--------------
``prepare_surgery`` mirrors ``scripts/pacer_placement_mechanism._prep`` (+ ``pacer_matched_distance_sweep._prepare``)
on a RECTANGULAR chip: width = the memory chip (16 mm), height extended by the B + seam offset so patch A sits at
exactly the memory-pipeline position.  ``pacer_qp_bridge_v1.ChipGeometry`` is square and silently clamps sites
outside the chip, so a rectangular copy of ``integrated_phonon_delivery`` (no-absorber case) is provided and
checked against the original on a square chip.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

try:
    import stim
except Exception:  # pragma: no cover
    stim = None

from . import pacer_timed_channel as tc
from .pacer_xzzx_background import inject_si1000_background

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/pacer/pacer_bridge_v1.yaml"
CALIBRATION = ROOT / "data/reports/pacer_bridge_v1_calibration_20260918/PACER_BRIDGE_V1_CALIBRATION.json"
PITCH_MM = 1.15          # design_study.pitch_mm
MEMORY_CHIP_MM = 16.0    # design_study.chip_size_mm
CELL_MM = 0.2            # design_study.cell_mm
KAPPA = 0.5              # scripts/pacer_burst_scaling_realdata.KAPPA (real-data L* setting used by _prep)

# CX schedule of stim's rotated code: data = ancilla + offset, one offset per layer.
X_ORDER = ((1, 1), (-1, 1), (1, -1), (-1, -1))
Z_ORDER = ((1, 1), (1, -1), (-1, 1), (-1, -1))


def plaquette_type(x: int, y: int) -> str:
    return "X" if ((x + y) // 2) % 2 == 1 else "Z"


def _plaquettes(distance: int, ymin: int, ymax: int) -> dict[tuple[int, int], tuple[str, tuple[tuple[int, int], ...]]]:
    """Rotated-code plaquettes of the d-wide patch with data rows ymin+1 .. ymax-1 (stim boundary rules)."""
    xmax = 2 * distance
    out = {}
    for y in range(ymin, ymax + 1, 2):
        for x in range(0, xmax + 1, 2):
            t = plaquette_type(x, y)
            supp = tuple((x + dx, y + dy) for dx, dy in ((1, 1), (-1, 1), (1, -1), (-1, -1))
                         if 0 < x + dx < xmax and ymin < y + dy < ymax)
            if len(supp) < 2:
                continue
            if len(supp) == 2:
                on_tb = y in (ymin, ymax)
                on_lr = x in (0, xmax)
                if on_tb and on_lr:
                    continue
                if on_tb and t != "X":
                    continue
                if on_lr and t != "Z":
                    continue
            out[(x, y)] = (t, supp)
    return out


@dataclass(frozen=True)
class SurgeryLayout:
    """Qubits of patch A, seam and patch B.  Site order everywhere = ``data_ids + ancilla_ids``."""

    distance: int
    data_ids: tuple[int, ...]
    ancilla_ids: tuple[int, ...]
    x_ancilla_ids: tuple[int, ...]
    coordinates: dict[int, tuple[int, int]]
    region: dict[int, str]              # 'A' | 'B' | 'seam'
    role: dict[int, str]                # 'data' | 'X-anc' | 'Z-anc'
    seam_only: frozenset                # seam data + new Z seam ancillas (active only during the merge)
    seam_extended: frozenset            # A/B facing-edge weight-2 X ancillas that become weight-4 in the merge
    patch_stim_id: dict[int, int]       # A/B qubit -> qubit id in qec.patch_layout(d) (same local coordinates)
    stabilizers: dict[str, dict[int, tuple[str, tuple[int, ...]]]] = field(repr=False)  # 'split' | 'merged'
    id_of: dict[tuple[int, int], int] = field(repr=False)

    @property
    def site_ids(self) -> tuple[int, ...]:
        return self.data_ids + self.ancilla_ids

    @property
    def offset_b(self) -> int:
        return 2 * self.distance + 2

    def positions_mm(self, ids: Sequence[int], *, pitch_mm: float = PITCH_MM,
                     center_mm: float | Sequence[float] = MEMORY_CHIP_MM / 2.0, anchor: str = "A") -> np.ndarray:
        """Physical positions with ``PatchLayout.positions_mm`` conventions (nearest neighbours at ``pitch_mm``).

        anchor="A": ``center_mm`` is the centre of patch A, so A lands exactly where the memory pipeline puts its
        single patch (same pitch, axes, orientation) and B + seam extend towards +y.  anchor="footprint":
        ``center_mm`` is the centre of the whole A + seam + B footprint.
        """
        unit = float(pitch_mm) / math.sqrt(2.0)
        cx, cy = (float(center_mm), float(center_mm)) if np.isscalar(center_mm) else map(float, center_mm)
        d = self.distance
        ref_y = d if anchor == "A" else 2 * d + 1
        if anchor not in ("A", "footprint"):
            raise ValueError(anchor)
        return np.asarray([[cx + (self.coordinates[q][0] - d) * unit, cy + (self.coordinates[q][1] - ref_y) * unit]
                           for q in ids], dtype=float)

    def sites(self, *, pitch_mm: float = PITCH_MM, center_mm: float | Sequence[float] = MEMORY_CHIP_MM / 2.0,
              anchor: str = "A") -> list[dict[str, Any]]:
        pos = self.positions_mm(self.site_ids, pitch_mm=pitch_mm, center_mm=center_mm, anchor=anchor)
        return [{"qubit": q, "index": i, "role": self.role[q], "region": self.region[q],
                 "seam_only": q in self.seam_only, "seam_extended": q in self.seam_extended,
                 "coords": self.coordinates[q], "position_mm": tuple(float(v) for v in pos[i]),
                 "patch_stim_id": self.patch_stim_id.get(q)} for i, q in enumerate(self.site_ids)]

    def counts(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for q in self.site_ids:
            key = "seam" if q in self.seam_only else self.region[q]
            out.setdefault(key, {"data": 0, "X-anc": 0, "Z-anc": 0})[self.role[q]] += 1
        for v in out.values():
            v["total"] = v["data"] + v["X-anc"] + v["Z-anc"]
        out["all"] = {k: sum(out[r][k] for r in ("A", "B", "seam")) for k in ("data", "X-anc", "Z-anc", "total")}
        return out


def surgery_layout(distance: int) -> SurgeryLayout:
    d = int(distance)
    if d < 3 or d % 2 == 0:
        raise ValueError("odd distance >= 3 required (the B checkerboard must coincide with the merged one)")
    ob = 2 * d + 2
    pa, pb, pm = _plaquettes(d, 0, 2 * d), _plaquettes(d, ob, ob + 2 * d), _plaquettes(d, 0, ob + 2 * d)
    data_xy = [(x, y) for y in range(1, 4 * d + 2, 2) for x in range(1, 2 * d, 2)]
    split_anc = set(pa) | set(pb)
    anc_xy = sorted(split_anc | set(pm), key=lambda c: (c[1], c[0]))
    if not split_anc <= set(pm):
        raise AssertionError("an A/B plaquette is missing from the merged code")
    for c in split_anc:
        if (pa.get(c) or pb.get(c))[0] != pm[c][0]:
            raise AssertionError("checkerboards of A/B and the merged code disagree")
    id_of = {c: i for i, c in enumerate(data_xy + anc_xy)}
    coords = {i: c for c, i in id_of.items()}
    region, role = {}, {}
    for c, q in id_of.items():
        region[q] = "A" if c[1] <= 2 * d else ("B" if c[1] >= ob else "seam")
        role[q] = "data" if c in set(data_xy) else f"{pm[c][0]}-anc"
    seam_only = frozenset(q for q, c in coords.items() if region[q] == "seam" or (role[q] != "data" and c not in split_anc))
    for q in seam_only:
        region[q] = "seam"
    seam_ext = frozenset(id_of[c] for c in split_anc if set((pa.get(c) or pb.get(c))[1]) != set(pm[c][1]))

    def stabs(table):
        return {id_of[c]: (t, tuple(id_of[s] for s in supp)) for c, (t, supp) in table.items()}

    from . import pacer_bridge_v1_qec as qec
    pl = qec.patch_layout(d)
    local = {(int(x), int(y)): q for q, (x, y) in pl.coordinates.items()}
    patch_id = {}
    for q, (x, y) in coords.items():
        if region[q] == "A":
            patch_id[q] = local[(x, y)]
        elif region[q] == "B":
            patch_id[q] = local[(x, y - ob)]
    n_data = len(data_xy)
    return SurgeryLayout(
        distance=d, data_ids=tuple(range(n_data)), ancilla_ids=tuple(range(n_data, len(id_of))),
        x_ancilla_ids=tuple(q for q in range(n_data, len(id_of)) if role[q] == "X-anc"), coordinates=coords,
        region=region, role=role, seam_only=seam_only, seam_extended=seam_ext, patch_stim_id=patch_id,
        stabilizers={"split": {**stabs(pa), **stabs(pb)}, "merged": stabs(pm)}, id_of=id_of)


# ---------------------------------------------------------------------------------------------------------------
# Circuit
# ---------------------------------------------------------------------------------------------------------------

@dataclass
class SurgeryCircuit:
    circuit: Any
    layout: SurgeryLayout
    basis: str
    rounds: dict[str, int]
    observables: list[str]
    detector_phase: list[tuple[str, int]]     # (phase, global round) per detector; final data detectors: ('final', R)
    parity_records: list[int]                 # absolute measurement indices of the first merged seam Z round
    measurement_count: int


def _slot(circ, kind: str, qubits) -> None:
    for q in qubits:  # one instruction per qubit (as timed_template)
        circ.append(stim.CircuitInstruction("PAULI_CHANNEL_1", [q], [0.0, 0.0, 0.0], tag=kind))


def surgery_circuit(distance: int, basis: str, *, r_pre: int = None, r_merge: int = None, r_post: int = None,
                    slots: bool = False) -> SurgeryCircuit:
    """Noiseless ZZ merge-split circuit (optionally with zero-probability kind-tagged slots).

    Defaults: r_pre = r_post = 1, r_merge = d (d merged rounds give time-like distance d for the parity).
    """
    if stim is None:
        raise RuntimeError("stim is required")
    lay = surgery_layout(distance)
    d = lay.distance
    basis = str(basis).upper()
    if basis not in ("X", "Z"):
        raise ValueError(basis)
    r_pre = 1 if r_pre is None else int(r_pre)
    r_merge = d if r_merge is None else int(r_merge)
    r_post = 1 if r_post is None else int(r_post)
    if r_pre < 0 or r_post < 0 or r_merge < 1:
        raise ValueError("need r_pre, r_post >= 0 and r_merge >= 1")
    phases = ["pre"] * r_pre + ["merge"] * r_merge + ["post"] * r_post
    split_s, merged_s = lay.stabilizers["split"], lay.stabilizers["merged"]
    ab_data = [q for q in lay.data_ids if lay.region[q] != "seam"]
    seam_data = [q for q in lay.data_ids if lay.region[q] == "seam"]
    seam_anc = sorted(q for q in lay.seam_only if lay.role[q] != "data")
    coords = lay.coordinates
    circ = stim.Circuit()
    for q in lay.site_ids:
        circ.append("QUBIT_COORDS", [q], list(coords[q]))
    nrec = 0
    prev: dict[int, list[int] | None] = {}
    det_phase: list[tuple[str, int]] = []

    def detector(recs, xy, t, phase):
        circ.append("DETECTOR", [stim.target_rec(r - nrec) for r in sorted(recs)], [xy[0], xy[1], t])
        det_phase.append((phase, t))

    # --- initial reset: data in the basis, every ancilla active from round 0 (seam ones reset at the merge)
    reset_seam_now = r_pre == 0
    circ.append("R" if basis == "Z" else "RX", ab_data)
    first_stabs = merged_s if reset_seam_now else split_s
    circ.append("R", sorted(first_stabs))
    if reset_seam_now:
        circ.append("RX", seam_data)
    for a, (t, _s) in first_stabs.items():
        prev[a] = [] if t == basis and not (reset_seam_now and a in lay.seam_only) else None
    if reset_seam_now:
        for a in seam_anc:
            prev[a] = None
        # merged X checks: seam qubits in |+>; in the X basis they are deterministic, otherwise random (set above)
    circ.append("TICK")

    parity_records: list[int] = []
    seam_mx: dict[int, int] = {}
    for r, phase in enumerate(phases):
        stabs = merged_s if phase == "merge" else split_s
        data_active = ab_data + (seam_data if phase == "merge" else [])
        anc = sorted(stabs)
        active = sorted(data_active + anc)
        xs = [a for a in anc if stabs[a][0] == "X"]
        circ.append("H", xs)
        if slots:
            _slot(circ, "H", active)
        circ.append("TICK")
        for k in range(4):
            pairs, used = [], set()
            for a in anc:
                t, supp = stabs[a]
                ox, oy = (X_ORDER if t == "X" else Z_ORDER)[k]
                c = (coords[a][0] + ox, coords[a][1] + oy)
                q = lay.id_of.get(c)
                if q is None or q not in supp:
                    continue
                if q in used or a in used:
                    raise AssertionError("qubit used twice in a CX layer")
                used.update((q, a))
                pairs += [a, q] if t == "X" else [q, a]
            circ.append("CX", pairs)
            if slots:
                _slot(circ, "CX", active)
            circ.append("TICK")
        circ.append("H", xs)
        if slots:
            _slot(circ, "H", active)
        circ.append("TICK")
        if slots:
            _slot(circ, "anc_meas", anc)
            _slot(circ, "data_idle_readout", data_active)
        circ.append("MR", anc)
        rec_of = {a: nrec + i for i, a in enumerate(anc)}
        nrec += len(anc)
        for a in anc:
            if prev.get(a) is not None:
                detector(prev[a] + [rec_of[a]], coords[a], r, phase)
        if phase == "merge" and (r == 0 or phases[r - 1] != "merge"):
            parity_records = [rec_of[a] for a in seam_anc if merged_s[a][0] == "Z"]
        for a in anc:
            prev[a] = [rec_of[a]]
        nxt = phases[r + 1] if r + 1 < len(phases) else None
        if phase != "merge" and nxt == "merge":  # merge: fresh seam, extended X checks keep their history
            circ.append("RX", seam_data)
            circ.append("R", seam_anc)
            for a, (t, supp) in merged_s.items():
                old = split_s.get(a)
                if old is None:
                    prev[a] = None
                elif set(old[1]) != set(supp):
                    diff = set(old[1]) ^ set(supp)
                    prev[a] = prev[a] if (t == "X" and diff <= set(seam_data)) else None
        if phase == "merge" and nxt != "merge":  # split: measure the seam in X
            if slots:
                _slot(circ, "data_final_meas", seam_data)
            circ.append("MX", seam_data)
            seam_mx = {q: nrec + i for i, q in enumerate(seam_data)}
            nrec += len(seam_data)
            for a, (t, supp) in split_s.items():
                old = merged_s[a]
                if set(old[1]) != set(supp):
                    diff = set(old[1]) ^ set(supp)
                    ok = t == "X" and diff <= set(seam_data) and prev[a] is not None
                    prev[a] = prev[a] + [seam_mx[q] for q in sorted(diff)] if ok else None
            for a in seam_anc:
                prev.pop(a, None)
        if nxt is not None:
            circ.append("TICK")

    # --- final data measurement (A and B; the seam was measured at the split)
    if slots:
        _slot(circ, "data_final_meas", ab_data)
    circ.append("M" if basis == "Z" else "MX", ab_data)
    final = {q: nrec + i for i, q in enumerate(ab_data)}
    nrec += len(ab_data)
    R = len(phases)
    for a, (t, supp) in split_s.items():
        if t == basis and prev.get(a) is not None:
            detector(prev[a] + [final[q] for q in supp], coords[a], R, "final")

    def obs(i, recs):
        circ.append("OBSERVABLE_INCLUDE", [stim.target_rec(x - nrec) for x in sorted(recs)], [i])

    ob = lay.offset_b
    if basis == "Z":
        row_a = [lay.id_of[(x, 1)] for x in range(1, 2 * d, 2)]
        row_b = [lay.id_of[(x, ob + 2 * d - 1)] for x in range(1, 2 * d, 2)]
        obs(0, parity_records)
        obs(1, [final[q] for q in row_a])
        obs(2, [final[q] for q in row_b])
        names = ["ZZ_parity_m", "Z_A", "Z_B"]
    else:
        col = [lay.id_of[(1, y)] for y in range(1, 2 * d, 2)] + [lay.id_of[(1, ob + y)] for y in range(1, 2 * d, 2)]
        obs(0, [final[q] for q in col] + [seam_mx[lay.id_of[(1, 2 * d + 1)]]])
        names = ["X_A_X_B"]
    return SurgeryCircuit(circ, lay, basis, {"pre": r_pre, "merge": r_merge, "post": r_post}, names, det_phase,
                          parity_records, nrec)


def noisy_surgery(distance: int, basis: str, p_bg: float, **rounds) -> Any:
    """Background-only (SI1000) surgery circuit: the fixed-matcher circuit."""
    sc = surgery_circuit(distance, basis, **rounds)
    return inject_si1000_background(sc.circuit, probability=float(p_bg), compile_dem=False)[0] if p_bg > 0 else sc.circuit


def timed_template_surgery(basis: str, distance: int, p_bg: float, noise_model: str = "si1000", **rounds) -> Any:
    """Surgery analogue of ``pacer_timed_channel.timed_template``: clean circuit + kind-tagged slots + background."""
    sc = surgery_circuit(distance, basis, slots=True, **rounds)
    circ = sc.circuit
    if p_bg > 0:
        if noise_model != "si1000":
            raise ValueError("surgery template supports the si1000 background only")
        circ, _ = inject_si1000_background(circ, probability=float(p_bg), compile_dem=False)
    return circ


def split_surgery(template: Any):
    """Pre-split chunks and slot groups (``pacer_timed_channel.split_timed`` is generic over tags)."""
    return tc.split_timed(template)


def fill_surgery(chunks, groups, layout: SurgeryLayout, g_sites: np.ndarray, q_sites: np.ndarray) -> Any:
    """Assemble a cell circuit; ``g_sites`` / ``q_sites`` are per-cycle (g, q) in ``layout.site_ids`` order.

    One value per site is used in every phase (the protection mask is fixed in hardware).  Delegates to the
    unmodified ``pacer_timed_channel.fill_timed``.
    """
    g, q = np.asarray(g_sites, float), np.asarray(q_sites, float)
    nd = len(layout.data_ids)
    return tc.fill_timed(chunks, groups, layout, g[:nd], q[:nd], g[nd:], q[nd:])


def group_rounds(groups, rounds: Mapping[str, int]) -> list[int]:
    """Round index of every slot group (7 per round; the split's seam MX group -> last merged round; the final
    data-measurement group -> R = total rounds)."""
    r_pre, r_merge, r_post = int(rounds["pre"]), int(rounds["merge"]), int(rounds["post"])
    R = r_pre + r_merge + r_post
    out: list[int] = []
    for r in range(R):
        out += [r] * 7
        if r == r_pre + r_merge - 1:
            out.append(r)
    out.append(R)
    if len(out) != len(groups):
        raise ValueError(f"template has {len(groups)} slot groups, schedule implies {len(out)}")
    return out


def fill_surgery_rounds(chunks, groups, layout: SurgeryLayout, rounds: Mapping[str, int],
                        g_rounds: np.ndarray, q_rounds: np.ndarray) -> Any:
    """Time-resolved fill: row r of ``g_rounds``/``q_rounds`` ([R + 1, n_sites], site order) drives round r
    (row R: the final data measurement).  The site -> protection map is still one fixed design; only the burst's
    time dependence changes row to row.  With identical rows this equals :func:`fill_surgery`."""
    g_rounds, q_rounds = np.asarray(g_rounds, float), np.asarray(q_rounds, float)
    rid = group_rounds(groups, rounds)
    pos = {q: i for i, q in enumerate(layout.site_ids)}
    out = stim.Circuit()
    for i, chunk in enumerate(chunks):
        out += chunk
        if i < len(groups):
            r = rid[i]
            parts = []
            for kind, qb in groups[i]:
                g, q = float(g_rounds[r, pos[qb]]), float(q_rounds[r, pos[qb]])
                if g > 0 or q > 0:
                    pp = tc.layer_pauli(g, q, tc.KIND_WEIGHT[kind])
                    if any(pp):
                        parts.append("PAULI_CHANNEL_1({!r},{!r},{!r}) {}".format(pp[0], pp[1], pp[2], qb))
            if parts:
                out += stim.Circuit("\n".join(parts))
    return out


def matcher_for(circuit: Any):
    import pymatching
    return pymatching.Matching.from_detector_error_model(
        circuit.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True))


# ---------------------------------------------------------------------------------------------------------------
# Memory-rule mask on the merged geometry
# ---------------------------------------------------------------------------------------------------------------

def opposite_boundary_counts(distance: int, fraction: float = 0.85) -> dict[str, int]:
    """Unprotected ancillas per patch as in scripts/pacer_placement_mechanism.generality (22:29 Z:X split)."""
    n = 2 * distance * distance - 1
    u = n - int(round(fraction * n))
    z = int(round(22 * u / 51))
    return {"Z": z, "X": u - z}


def memory_rule_unprotected(distance: int, counts: Mapping[str, int] | None = None) -> set[int]:
    """H_opp on ONE memory patch, in qec.patch_layout(d) ids (same tie-break as placement_mechanism.boundary_rule)."""
    from . import pacer_bridge_v1_qec as qec
    pl = qec.patch_layout(distance)
    counts = counts or opposite_boundary_counts(distance)
    span = 2.0 * distance
    xs = set(pl.x_ancilla_ids)
    typ = np.array(["X" if q in xs else "Z" for q in pl.ancilla_ids])
    xy = np.array([pl.coordinates[q] for q in pl.ancilla_ids], float)
    u = np.minimum(xy[:, 0], span - xy[:, 0]) / span
    v = np.minimum(xy[:, 1], span - xy[:, 1]) / span
    out = set()
    for t, key in (("Z", v), ("X", u)):
        ii = np.nonzero(typ == t)[0]
        out.update(pl.ancilla_ids[i] for i in ii[np.argsort(key[ii], kind="stable")[:counts[t]]])
    return out


def surgery_mask(layout: SurgeryLayout, *, seam_policy: str = "protected",
                 counts: Mapping[str, int] | None = None) -> np.ndarray:
    """Protected-site boolean over ``layout.site_ids``: the memory rule on A and on B, seam per ``seam_policy``.

    seam_policy: 'protected' (seam-only sites strong) | 'weak' (seam-only sites unprotected).
    """
    unp = memory_rule_unprotected(layout.distance, counts)
    prot = np.ones(len(layout.site_ids), bool)
    for i, q in enumerate(layout.site_ids):
        if q in layout.seam_only:
            prot[i] = seam_policy == "protected"
        elif layout.patch_stim_id[q] in unp and layout.role[q] != "data":
            prot[i] = False
    if seam_policy not in ("protected", "weak"):
        raise ValueError(seam_policy)
    return prot


def boundary_context(layout: SurgeryLayout) -> list[dict[str, Any]]:
    """Per ancilla: distance (stim units) to the nearest boundary of the OPPOSITE type, in memory vs merged.

    Z-anc: to an X boundary (top/bottom); X-anc: to a Z boundary (left/right).  In the merged patch the facing
    edges vanish, so Z-ancillas near them move to the bulk and the facing weight-2 X checks become weight-4.
    """
    d, ob = layout.distance, layout.offset_b
    rows = []
    for q in layout.ancilla_ids:
        x, y = layout.coordinates[q]
        t = layout.role[q][0]
        if t == "Z":
            if layout.region[q] == "seam":
                mem = None
            else:
                ly = y if layout.region[q] == "A" else y - ob
                mem = min(ly, 2 * d - ly)
            merged = min(y, 4 * d + 2 - y)
        else:
            mem = None if layout.region[q] == "seam" else min(x, 2 * d - x)
            merged = min(x, 2 * d - x)
        facing = (layout.region[q] == "A" and y >= 2 * d - 2) or (layout.region[q] == "B" and y <= ob + 2)
        rows.append({"qubit": q, "type": t, "region": layout.region[q], "coords": (x, y),
                     "patch_stim_id": layout.patch_stim_id.get(q), "memory_opp_dist": mem, "merged_opp_dist": merged,
                     "seam_extended": q in layout.seam_extended, "seam_only": q in layout.seam_only,
                     "near_facing_edge": bool(facing)})
    return rows


def mask_mapping(distance: int, counts: Mapping[str, int] | None = None) -> dict[str, Any]:
    """Which memory-rule-unprotected ancillas change role during the merge."""
    lay = surgery_layout(distance)
    unp = memory_rule_unprotected(distance, counts)
    ctx = boundary_context(lay)
    weak = [r for r in ctx if not r["seam_only"] and r["patch_stim_id"] in unp]
    to_bulk = [r for r in weak if r["type"] == "Z" and r["merged_opp_dist"] > r["memory_opp_dist"]]
    to_seam = [r for r in weak if r["seam_extended"]]
    unchanged = [r for r in weak if r not in to_bulk and r not in to_seam]
    return {"distance": distance, "counts_per_patch": dict(counts or opposite_boundary_counts(distance)),
            "unprotected_total": len(weak), "z_to_bulk": to_bulk, "x_to_seam_weight4": to_seam,
            "unchanged": unchanged}


# ---------------------------------------------------------------------------------------------------------------
# Burst delivery on the two-patch chip
# ---------------------------------------------------------------------------------------------------------------

def surgery_chip(distance: int, *, pitch_mm: float = PITCH_MM, memory_chip_mm: float = MEMORY_CHIP_MM,
                 cell_mm: float = CELL_MM) -> dict[str, Any]:
    """Rectangular chip: memory width; height extended by the B + seam offset (2d + 2 stim units).

    Patch A keeps the memory-pipeline position (centre (8, 8) mm) and B sits below it with the same outer margin.
    Raises if any site falls outside the chip (the square solver would clamp it silently).
    """
    lay = surgery_layout(distance)
    unit = pitch_mm / math.sqrt(2.0)
    width = float(memory_chip_mm)
    height = float(memory_chip_mm) + lay.offset_b * unit
    height = math.ceil(height / cell_mm - 1e-9) * cell_mm
    centre = (memory_chip_mm / 2.0, memory_chip_mm / 2.0)
    pos = lay.positions_mm(lay.site_ids, pitch_mm=pitch_mm, center_mm=centre, anchor="A")
    if pos.min() < 0 or pos[:, 0].max() > width or pos[:, 1].max() > height:
        raise ValueError(f"d={distance}: surgery footprint leaves the {width} x {height:.2f} mm chip "
                         "(memory-pipeline sites already exceed the 16 mm chip for d >= 11); pass a wider chip")
    return {"width_mm": width, "height_mm": height, "cell_mm": float(cell_mm), "center_A_mm": centre,
            "pitch_mm": float(pitch_mm), "positions_mm": pos, "layout": lay}


def _laplacian_rect(nx: int, ny: int):
    import scipy.sparse as sp

    def lap1(n):
        one = np.ones(n)
        m = sp.diags([one[:-1], -2.0 * one, one[:-1]], [-1, 0, 1], format="lil")
        m[0, 0] = -1.0
        m[n - 1, n - 1] = -1.0
        return m.tocsr()
    return sp.kron(sp.identity(ny, format="csr"), lap1(nx)) + sp.kron(lap1(ny), sp.identity(nx, format="csr"))


def rect_phonon_delivery(width_mm: float, height_mm: float, cell_mm: float, params: Any, sources_mm: np.ndarray,
                         sites_mm: np.ndarray, *, base_loss_hz: float) -> np.ndarray:
    """``pacer_qp_bridge_v1.integrated_phonon_delivery`` (no absorber) on a width x height chip.  [source, site]."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    nx, ny = int(round(width_mm / cell_mm)), int(round(height_mm / cell_mm))
    h = float(cell_mm)
    op = sp.diags(np.full(nx * ny, float(base_loss_hz))) - (params.diffusivity_mm2_s / h ** 2) * _laplacian_rect(nx, ny)
    solver = spla.splu(op.tocsc())

    def cell(xy):
        i = min(nx - 1, max(0, int(float(xy[0]) / h)))
        j = min(ny - 1, max(0, int(float(xy[1]) / h)))
        return j * nx + i
    src = np.atleast_2d(np.asarray(sources_mm, float))
    rhs = np.zeros((nx * ny, src.shape[0]))
    for col, s in enumerate(src):
        rhs[cell(s), col] = 1.0 / h ** 2
    sol = solver.solve(rhs)
    return np.asarray(sol[[cell(s) for s in np.atleast_2d(sites_mm)], :].T, float)


def sample_events_rect(energy_keV: Sequence[float], width_mm: float, height_mm: float, *, seed: int, count: int,
                       prefix: str) -> dict[str, Any]:
    """``study_mod.sample_events`` on a rectangle (identical stream when width == height)."""
    rng = np.random.default_rng(int(seed))
    low, high = (float(v) for v in energy_keV)
    pos = rng.uniform(0.0, np.array([width_mm, height_mm]), size=(int(count), 2))
    return {"event_ids": [f"{prefix}_{i:04d}" for i in range(int(count))], "position_mm": pos,
            "energy_keV": np.exp(rng.uniform(math.log(low), math.log(high), size=int(count)))}


def load_params():
    import json
    import yaml
    from . import pacer_bridge_v2_spatial as spatial
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    calibration = json.loads(CALIBRATION.read_text(encoding="utf-8-sig"))
    return config, spatial._params_for(config, calibration, config["design_study"]["rotation_campaign"])


def prepare_surgery(d: int, seed: int, n_events: int, *, kappa: float | None = KAPPA, prefix: str | None = None
                    ) -> dict[str, Any]:
    """Events and per-site delivered dose x0 [event, site] for every surgery site (``layout.site_ids`` order).

    Mirrors ``_prep`` (kappa-scaled flip-chip loss, per-event renormalised to the reference total) and
    ``_prepare`` (energies x 0.01) with the rectangular two-patch chip of :func:`surgery_chip`.  ``kappa=None``
    returns the unscaled reference delivery (``_prepare``/``_delivery_by_design`` semantics).
    """
    from dataclasses import replace
    config, params = load_params()
    chip = surgery_chip(d, pitch_mm=float(config["design_study"]["pitch_mm"]),
                        memory_chip_mm=float(config["design_study"]["chip_size_mm"]),
                        cell_mm=float(config["design_study"]["cell_mm"]))
    low, high = config["design_study"]["energy_keV"]
    ev = sample_events_rect([low * 0.01, high * 0.01], chip["width_mm"], chip["height_mm"], seed=seed,
                            count=n_events, prefix=prefix or f"ls{seed}")

    def deliver(p):
        return rect_phonon_delivery(chip["width_mm"], chip["height_mm"], chip["cell_mm"], p, ev["position_mm"],
                                    chip["positions_mm"], base_loss_hz=p.flipchip_loss_hz) \
            * ev["energy_keV"][:, None] * p.generation_scale
    x_ref = deliver(params)
    if kappa is None or float(kappa) == 1.0:
        x0, used = x_ref, params
    else:
        used = replace(params, flipchip_loss_hz=float(params.flipchip_loss_hz) * float(kappa))
        x0 = deliver(used)
        x0 = x0 * (x_ref.sum(1) / np.maximum(x0.sum(1), 1e-300))[:, None]
    return {"layout": chip["layout"], "chip": {k: v for k, v in chip.items() if k not in ("layout", "positions_mm")},
            "sites_mm": chip["positions_mm"], "events": ev, "x0": x0, "params": used, "config": config}


__all__ = [
    "SurgeryLayout", "SurgeryCircuit", "surgery_layout", "surgery_circuit", "noisy_surgery",
    "timed_template_surgery", "split_surgery", "fill_surgery", "fill_surgery_rounds", "group_rounds", "matcher_for", "memory_rule_unprotected",
    "surgery_mask", "boundary_context", "mask_mapping", "surgery_chip", "rect_phonon_delivery",
    "sample_events_rect", "prepare_surgery", "opposite_boundary_counts",
]
