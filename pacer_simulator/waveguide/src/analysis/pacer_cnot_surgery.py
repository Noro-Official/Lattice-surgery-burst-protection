"""Ancilla-mediated logical CNOT by lattice surgery on an L-shaped three-patch layout (2026-10-05/06).

Conventions (plaquette types, CX order, round structure, kind-tagged noise slots, MR readout) are those of
`pacer_lattice_surgery` / `pacer_chain_surgery`, so the circuit runs on the PACER burst pipeline unchanged.

Layout (rotated surface code, distance d odd, data on odd coordinates, plaquette centres on even coordinates):
    A (ancilla)  x, y in [1, 2d-1]
    C (control)  A shifted by (0, S),  S = 2d + 2      -> the C-A interface joins two horizontal edges: a ZZ merge
    T (target)   A shifted by (S, 0)                   -> the A-T interface joins two vertical edges:   an XX merge
Boundary rule for every rectangle: weight-2 plaquettes on horizontal edges are X type, on vertical edges Z type.
Logical Z of a patch = a row of Z, logical X = a column of X.  A straight chain cannot host both merges (opposite
edges of a patch have the same type), hence the L.

Sequence (one continuous circuit; one syndrome round = H, four CX layers, H, MR of every active plaquette ancilla):
    A reset in |+>;                  r_pre rounds, three separate patches
    seam row  y = 2d+1 reset |+>;    r_zz  rounds, C + seam + A merged       a = product of the new Z plaquettes, round 1
    seam row measured in X;          r_gap rounds, separate
    seam column x = 2d+1 reset |0>;  r_xx  rounds, A + seam + T merged       b = product of the new X plaquettes, round 1
    seam column measured in Z and A measured in Z (c = a Z row of A);  r_post rounds on C and T
Logical action with the measurement-dependent frame (verified by `flows`):
    Z_C -> Z_C          X_T -> X_T
    X_C -> X_C X_T  * s1 * b          s1 = MX of seam-row qubit (2d-1, 2d+1) at the ZZ split (X_C = column x = 2d-1)
    Z_T -> Z_C Z_T  * a * s2 * c      s2 = M  of seam-column qubit (2d+1, 2d-1) at the XX split (Z_T = row y = 2d-1)
Detectors follow the stabiliser-history rule: a plaquette whose support changes keeps its history only if every added
qubit was just reset, and every removed qubit just measured, in the plaquette's basis.

modes
    "flow"  C and T are neither prepared nor measured (arbitrary inputs): for `stim.Circuit.has_flow`
    "Z"     C, T prepared in |0>, measured in Z: observables  Z_C  and  Z_C Z_T a s2 c
    "X"     C, T prepared in |+>, measured in X: observables  X_T  and  X_C X_T s1 b
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import stim

from . import pacer_lattice_surgery as ls
from .pacer_xzzx_background import inject_si1000_background

OBS = {"Z": ("Z_C", "Z_C Z_T"), "X": ("X_T", "X_C X_T")}


def rect_plaquettes(x0: int, x1: int, y0: int, y1: int) -> dict:
    """{(cx, cy): (type, support)} for the rectangle of data qubits with odd coordinates in [x0, x1] x [y0, y1]."""
    out = {}
    for cx in range(x0 - 1, x1 + 2, 2):
        for cy in range(y0 - 1, y1 + 2, 2):
            sup = tuple((cx + dx, cy + dy) for dx, dy in ((1, 1), (-1, 1), (1, -1), (-1, -1)) if x0 <= cx + dx <= x1 and y0 <= cy + dy <= y1)
            t = ls.plaquette_type(cx, cy)
            if len(sup) == 4:
                out[(cx, cy)] = (t, sup)
            elif len(sup) == 2:
                horizontal_edge = cy in (y0 - 1, y1 + 1)
                if (horizontal_edge and t == "X") or (not horizontal_edge and t == "Z"):
                    out[(cx, cy)] = (t, sup)
    return out


@dataclass(frozen=True)
class CnotLayout:
    """Site order everywhere = data_ids + ancilla_ids (as `pacer_lattice_surgery.SurgeryLayout`)."""
    distance: int
    data_ids: tuple
    ancilla_ids: tuple
    x_ancilla_ids: tuple
    coordinates: dict
    region: dict                     # 'A' | 'C' | 'T' | 'seam_zz' | 'seam_xx'
    role: dict                       # 'data' | 'X-anc' | 'Z-anc'
    seam_only: frozenset             # seam data and plaquette ancillas that exist only during a merge
    stabilizers: dict = field(repr=False)   # table name -> {ancilla id: (type, support ids)}
    id_of: dict = field(repr=False)
    patches: dict = field(repr=False)       # name -> data ids

    @property
    def site_ids(self) -> tuple:
        return self.data_ids + self.ancilla_ids


def cnot_layout(distance: int) -> CnotLayout:
    d = int(distance)
    if d < 3 or d % 2 == 0:
        raise ValueError("odd distance >= 3 required")
    S, hi = 2 * d + 2, 2 * d - 1
    odd = range(1, hi + 1, 2)
    A = [(x, y) for y in odd for x in odd]
    C = [(x, y + S) for x, y in A]
    T = [(x + S, y) for x, y in A]
    seam_row = [(x, hi + 2) for x in odd]
    seam_col = [(hi + 2, y) for y in odd]
    rA, rC, rT = (1, hi, 1, hi), (1, hi, 1 + S, hi + S), (1 + S, hi + S, 1, hi)
    tabs = {"sep": {**rect_plaquettes(*rA), **rect_plaquettes(*rC), **rect_plaquettes(*rT)},
            "zz": {**rect_plaquettes(1, hi, 1, hi + S), **rect_plaquettes(*rT)},
            "xx": {**rect_plaquettes(1, hi + S, 1, hi), **rect_plaquettes(*rC)},
            "post": {**rect_plaquettes(*rC), **rect_plaquettes(*rT)},
            "postA": {**rect_plaquettes(*rC), **rect_plaquettes(*rA)}}
    data_xy = A + C + T + seam_row + seam_col
    anc_xy = sorted({c for t in tabs.values() for c in t}, key=lambda c: (c[1], c[0]))
    typ = {}
    for t in tabs.values():
        for c, (ty, _s) in t.items():
            if typ.setdefault(c, ty) != ty:
                raise AssertionError("a plaquette centre changes type between phases")
    id_of = {c: i for i, c in enumerate(data_xy + anc_xy)}
    coords = {i: c for c, i in id_of.items()}
    region, role = {}, {}
    for name, pts in (("A", A), ("C", C), ("T", T), ("seam_zz", seam_row), ("seam_xx", seam_col)):
        for c in pts:
            region[id_of[c]], role[id_of[c]] = name, "data"
    sep = tabs["sep"]
    for c in anc_xy:
        q = id_of[c]
        role[q] = f"{typ[c]}-anc"
        if c in sep:
            region[q] = "C" if c[1] >= S else ("T" if c[0] >= S else "A")
        else:
            region[q] = "seam_zz" if c in tabs["zz"] else "seam_xx"
    seam_only = frozenset(q for q in id_of.values() if region[q].startswith("seam"))
    nd = len(data_xy)
    stabs = {n: {id_of[c]: (ty, tuple(id_of[s] for s in sup)) for c, (ty, sup) in t.items()} for n, t in tabs.items()}
    return CnotLayout(d, tuple(range(nd)), tuple(range(nd, len(id_of))), tuple(q for q in range(nd, len(id_of)) if role[q] == "X-anc"), coords, region, role, seam_only,
                      stabs, id_of, {"A": [id_of[c] for c in A], "C": [id_of[c] for c in C], "T": [id_of[c] for c in T], "seam_zz": [id_of[c] for c in seam_row], "seam_xx": [id_of[c] for c in seam_col]})


def phases(d: int, r_pre: int | None = None, r_zz: int | None = None, r_gap: int = 0, r_xx: int | None = None, r_post: int | None = None, keep: str = "T") -> list:
    """One table name per syndrome round.  keep = "T": the standard CNOT (helper A measured out, outputs on C and T).
    keep = "A": the target-teleporting variant (T measured out in Z after the XX merge, target output on A)."""
    f = lambda v: d if v is None else int(v)  # noqa: E731
    if keep not in ("T", "A"):
        raise ValueError(keep)
    return ["sep"] * f(r_pre) + ["zz"] * f(r_zz) + ["sep"] * int(r_gap) + ["xx"] * f(r_xx) + ["post" if keep == "T" else "postA"] * f(r_post)


@dataclass
class CnotCircuit:
    circuit: Any
    layout: CnotLayout
    mode: str
    phases: list
    observables: tuple
    records: dict                    # named measurement-record lists: "a", "b", "c", "s1", "s2"
    logical: dict                    # ("Z"|"X", patch) -> data ids of the representative used
    detector_phase: list
    measurement_count: int
    logical_out: dict = None         # output representatives (the target output sits on A in the teleporting variant)
    keep: str = "T"


def cnot_circuit(distance: int, mode: str = "flow", names: list | None = None, *, slots: bool = False, inputs: tuple = (0, 0)) -> CnotCircuit:
    """inputs = (c, t): computational-basis input |c t> in mode "Z", or X-basis input with eigenvalue bits (c, t) in mode "X";
    prepared by a transversal logical operator on the freshly reset patch (part of the reference sample, not an error)."""
    lay = cnot_layout(distance)
    d = lay.distance
    if mode not in ("flow", "Z", "X"):
        raise ValueError(mode)
    names = phases(d) if names is None else list(names)
    seq = [n for i, n in enumerate(names) if i == 0 or names[i - 1] != n]
    if seq[:-1] not in (["sep", "zz", "xx"], ["sep", "zz", "sep", "xx"]) or seq[-1] not in ("post", "postA"):
        raise ValueError(f"unsupported phase order {seq}")
    keep = "T" if seq[-1] == "post" else "A"
    gone = "A" if keep == "T" else "T"                                     # the patch measured out in Z at the XX split
    S, hi = 2 * d + 2, 2 * d - 1
    odd = range(1, hi + 1, 2)
    idx, coords, T = lay.id_of, lay.coordinates, lay.stabilizers
    P = lay.patches
    data_of = {"sep": P["A"] + P["C"] + P["T"], "zz": P["A"] + P["C"] + P["T"] + P["seam_zz"], "xx": P["A"] + P["C"] + P["T"] + P["seam_xx"], "post": P["C"] + P["T"], "postA": P["C"] + P["A"]}
    circ = stim.Circuit()
    for q in lay.site_ids:
        circ.append("QUBIT_COORDS", [q], list(coords[q]))
    st = {"n": 0}
    last: dict = {}                                                        # ancilla -> (support, record)
    recs: dict = {"a": [], "b": [], "c": [], "s1": [], "s2": []}
    det_phase: list = []

    def rel(i):
        return stim.target_rec(i - st["n"])

    def measure(qubits, basis):
        if slots:
            ls._slot(circ, "data_final_meas", qubits)
        circ.append("MX" if basis == "X" else "M", qubits)
        out = {q: (basis, st["n"] + k) for k, q in enumerate(qubits)}
        st["n"] += len(qubits)
        return out

    def reset(qubits, basis):
        circ.append("RX" if basis == "X" else "R", qubits)
        return {q: basis for q in qubits}

    def close_vanished(new_tab, just_meas, r):
        for a in [a for a in last if a not in new_tab]:
            sup, rec = last.pop(a)
            t = lay.role[a][0]
            if all(q in just_meas and just_meas[q][0] == t for q in sup):
                circ.append("DETECTOR", [rel(rec)] + [rel(just_meas[q][1]) for q in sorted(sup)], [coords[a][0], coords[a][1], r])
                det_phase.append(("close", r))

    def syndrome_round(name, r, just_reset, just_meas, tag):
        stabs = T[name]
        anc = sorted(stabs)
        active = sorted(data_of[name] + anc)
        xs = [a for a in anc if stabs[a][0] == "X"]
        circ.append("H", xs)
        if slots:
            ls._slot(circ, "H", active)
        circ.append("TICK")
        for k in range(4):
            pairs, used = [], set()
            for a in anc:
                t, supp = stabs[a]
                ox, oy = (ls.X_ORDER if t == "X" else ls.Z_ORDER)[k]
                q = idx.get((coords[a][0] + ox, coords[a][1] + oy))
                if q is None or q not in supp:
                    continue
                if q in used or a in used:
                    raise AssertionError("qubit used twice in a CX layer")
                used.update((q, a))
                pairs += [a, q] if t == "X" else [q, a]
            circ.append("CX", pairs)
            if slots:
                ls._slot(circ, "CX", active)
            circ.append("TICK")
        circ.append("H", xs)
        if slots:
            ls._slot(circ, "H", active)
        circ.append("TICK")
        if slots:
            ls._slot(circ, "anc_meas", anc)
            ls._slot(circ, "data_idle_readout", data_of[name])
        circ.append("MR", anc)
        base = st["n"]
        st["n"] += len(anc)
        for j, a in enumerate(anc):
            rec, t, sup = base + j, stabs[a][0], frozenset(stabs[a][1])
            prev = last.get(a)
            det = None
            if prev is None:
                if all(just_reset.get(q) == t for q in sup):
                    det = [rec]
                elif tag is not None and t == tag[0]:
                    recs[tag[1]].append(rec)
            elif prev[0] == sup:
                det = [rec, prev[1]]
            else:
                added, removed = sup - prev[0], prev[0] - sup
                if all(just_reset.get(q) == t for q in added) and all(q in just_meas and just_meas[q][0] == t for q in removed):
                    det = [rec, prev[1]] + [just_meas[q][1] for q in sorted(removed)]
            if det is not None:
                circ.append("DETECTOR", [rel(i) for i in sorted(det)], [coords[a][0], coords[a][1], r])
                det_phase.append((name, r))
            last[a] = (sup, rec)

    logical = {("Z", "C"): [idx[(x, 1 + S)] for x in odd], ("Z", "T"): [idx[(x + S, hi)] for x in odd],
               ("X", "C"): [idx[(hi, y + S)] for y in odd], ("X", "T"): [idx[(1 + S, y)] for y in odd]}
    jr = reset(P["A"], "X")
    if mode != "flow":
        jr.update(reset(P["C"] + P["T"], mode))
        flip = "X" if mode == "Z" else "Z"
        for patch, bit in zip("CT", inputs):
            if bit:
                circ.append(flip, logical[(flip, patch)])
    elif any(inputs):
        raise ValueError("inputs apply to the Z and X modes only")
    circ.append("R", sorted(T["sep"]))
    circ.append("TICK")
    jm: dict = {}
    for r, name in enumerate(names):
        first = r == 0 or names[r - 1] != name
        if first and r > 0:
            prev_name = names[r - 1]
            if prev_name == "zz":                                          # ZZ split: seam row measured in X
                jm = measure(P["seam_zz"], "X")
                recs["s1"] = [jm[idx[(hi, hi + 2)]][1]]
            elif prev_name == "xx":                                        # XX split: seam column and the ancilla patch measured in Z
                jm = measure(P["seam_xx"] + P[gone], "Z")
                recs["s2"] = [jm[idx[(hi + 2, hi)]][1]]
                recs["c"] = [jm[idx[(x + (0 if gone == "A" else S), hi)]][1] for x in odd]
            else:
                jm = {}
            if name == "zz":
                jr = reset(P["seam_zz"], "X")
            elif name == "xx":
                jr = reset(P["seam_xx"], "Z")
            else:
                jr = {}
            new_anc = sorted(a for a in T[name] if a not in T[prev_name])
            if new_anc:
                circ.append("R", new_anc)
            close_vanished(T[name], jm, r)
            circ.append("TICK")
        elif r > 0:
            circ.append("TICK")
        syndrome_round(name, r, jr if first else {}, jm if first else {}, {"zz": ("Z", "a"), "xx": ("X", "b")}.get(name) if first else None)
    R = len(names)
    logical_out = dict(logical)
    if keep == "A":
        logical_out[("Z", "T")] = [idx[(x, hi)] for x in odd]
        logical_out[("X", "T")] = [idx[(hi, y)] for y in odd]
    # frame of each output:  standard  X_T: none, X_C X_T: s1 b      teleporting  X_T: b, X_C X_T: s1      (Z_C Z_T: a s2 c in both)
    frame = {"X_T": [] if keep == "T" else list(recs["b"]), "X_C X_T": recs["s1"] + (recs["b"] if keep == "T" else []), "Z_C Z_T": recs["a"] + recs["s2"] + recs["c"]}
    if mode != "flow":
        mf = measure(data_of[names[-1]], mode)
        close_vanished({}, mf, R)
        lo = logical_out
        if mode == "Z":
            circ.append("OBSERVABLE_INCLUDE", [rel(mf[q][1]) for q in lo[("Z", "C")]], 0)
            circ.append("OBSERVABLE_INCLUDE", [rel(mf[q][1]) for q in lo[("Z", "C")] + lo[("Z", "T")]] + [rel(i) for i in frame["Z_C Z_T"]], 1)
        else:
            circ.append("OBSERVABLE_INCLUDE", [rel(mf[q][1]) for q in lo[("X", "T")]] + [rel(i) for i in frame["X_T"]], 0)
            circ.append("OBSERVABLE_INCLUDE", [rel(mf[q][1]) for q in lo[("X", "C")] + lo[("X", "T")]] + [rel(i) for i in frame["X_C X_T"]], 1)
    recs["frame"] = frame
    return CnotCircuit(circ, lay, mode, names, OBS.get(mode, ()), recs, logical, det_phase, st["n"], logical_out, keep)


def flows(cc: CnotCircuit) -> dict:
    """The four logical flows of a CNOT (control C, target T) with their measurement-dependent signs."""
    n = cc.circuit.num_qubits

    def ps(pauli, names, table):
        p = stim.PauliString(n)
        for nm in names:
            for q in table[(pauli, nm)]:
                p[q] = pauli
        return p
    L, O, f = cc.logical, cc.logical_out, cc.records["frame"]
    return {"Z_C -> Z_C": stim.Flow(input=ps("Z", "C", L), output=ps("Z", "C", O)),
            "X_T -> X_T": stim.Flow(input=ps("X", "T", L), output=ps("X", "T", O), measurements=f["X_T"]),
            "X_C -> X_C X_T": stim.Flow(input=ps("X", "C", L), output=ps("X", "CT", O), measurements=f["X_C X_T"]),
            "Z_T -> Z_C Z_T": stim.Flow(input=ps("Z", "T", L), output=ps("Z", "CT", O), measurements=f["Z_C Z_T"])}


def noisy_cnot(distance: int, mode: str, names: list | None, p_bg: float, inputs: tuple = (0, 0)) -> Any:
    cc = cnot_circuit(distance, mode, names, inputs=inputs)
    return inject_si1000_background(cc.circuit, probability=float(p_bg), compile_dem=False)[0] if p_bg > 0 else cc.circuit


def template_cnot(distance: int, mode: str, names: list | None, p_bg: float, inputs: tuple = (0, 0)) -> Any:
    """Slots + SI1000 background + one "anc_post_reset" slot per ancilla after each MR (as `pacer_chain_surgery.template_chain`)."""
    circ = cnot_circuit(distance, mode, names, slots=True, inputs=inputs).circuit
    if p_bg > 0:
        circ, _ = inject_si1000_background(circ, probability=float(p_bg), compile_dem=False)
    out = stim.Circuit()
    for inst in circ:
        out.append(inst)
        if inst.name == "MR":
            for t in inst.targets_copy():
                out.append(stim.CircuitInstruction("PAULI_CHANNEL_1", [int(t.value)], [0.0, 0.0, 0.0], tag="anc_post_reset"))
    return out
