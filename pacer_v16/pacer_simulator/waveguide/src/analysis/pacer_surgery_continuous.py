"""Continuous memory -> ZZ merge-split -> memory trajectories on the current PACER pipeline (2026-10-03).

Brings `pacer_lattice_surgery` (clean circuit, layout, observables; validated 2026-09-30) onto the machinery of the
d=13 continuous memory benchmark (`pacer_continuous`, `pacer_readout_model`):
  * round-resolved channel-B rates per site (burst at round `onset`, cycle r - onset afterwards; no bin averaging);
  * the physical slot weights and the post-reset slot of `readout_timed_template`;
  * state-conditioned readout: flips applied to the reported ancilla records with per-round (eps0, eps1);
  * one fixed protection mask through every phase (gap per site; seam sites carry a gap like any other site);
  * decoder D0: ONE background-only matcher over the whole sequence (it must span the merge and the split).
The ancilla set changes with the phase (seam-only Z ancillas are measured only during the merge), so the record
map is explicit: (record index, ancilla position, round) per ancilla measurement.

Geometry and events: `scripts/pacer_vulnerability_surgery.mapping` (30 mm-wide chip, patch A at the v1 memory
position, impacts over the two-patch footprint + 1.15 mm, kappa-scaled loss with the reference total).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import stim

from . import pacer_continuous as pc
from . import pacer_lattice_surgery as ls

P_BG, NOISE = 1e-3, "si1000"
_C: dict = {}


def schedule(d: int, r_pre: int, r_post: int, r_merge: int | None = None) -> dict:
    return {"pre": int(r_pre), "merge": int(d if r_merge is None else r_merge), "post": int(r_post)}


def template(basis: str, d: int, rounds: dict, p_bg: float = P_BG) -> Any:
    """Surgery circuit + kind-tagged zero slots + SI1000 background + one "anc_post_reset" slot per ancilla after each MR."""
    base = ls.timed_template_surgery(basis, d, p_bg, NOISE, r_pre=rounds["pre"], r_merge=rounds["merge"], r_post=rounds["post"])
    out = stim.Circuit()
    for inst in base:
        out.append(inst)
        if inst.name == "MR":
            for t in inst.targets_copy():
                out.append(stim.CircuitInstruction("PAULI_CHANNEL_1", [int(t.value)], [0.0, 0.0, 0.0], tag="anc_post_reset"))
    return out


def record_map(circuit, layout) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(record index, position in layout.ancilla_ids, round) of every ancilla measurement, in record order."""
    pos = {int(q): i for i, q in enumerate(layout.ancilla_ids)}
    rec, anc, rnd = [], [], []
    k, r = 0, 0
    for inst in circuit.flattened():
        if inst.name in ("M", "MR", "MX"):
            for t in inst.targets_copy():
                q = int(t.value)
                if q in pos:
                    if inst.name != "MR":
                        raise ValueError("ancillas must be read out with MR")
                    rec.append(k); anc.append(pos[q]); rnd.append(r)
                k += 1
            if inst.name == "MR":
                r += 1
    if k != circuit.num_measurements:
        raise ValueError("record count mismatch")
    return np.asarray(rec, int), np.asarray(anc, int), np.asarray(rnd, int)


def prepared(basis: str, d: int, rounds: dict) -> dict:
    """Per-process cache: split template, slot rounds, record map, clean-circuit bookkeeping, D0 matcher and mask."""
    key = (basis, d, rounds["pre"], rounds["merge"], rounds["post"])
    if key not in _C:
        from . import pacer_bridge_v1_qec as qec
        sc = ls.surgery_circuit(d, basis, r_pre=rounds["pre"], r_merge=rounds["merge"], r_post=rounds["post"])
        tpl = template(basis, d, rounds)
        ch, gr, rid = pc.split_rounds(tpl)
        R = rounds["pre"] + rounds["merge"] + rounds["post"]
        if max(rid) != R:
            raise AssertionError("slot rounds do not end at the final data measurement")
        bg = ls.noisy_surgery(d, basis, P_BG, r_pre=rounds["pre"], r_merge=rounds["merge"], r_post=rounds["post"])
        if bg.num_detectors != tpl.num_detectors or bg.num_measurements != tpl.num_measurements:
            raise AssertionError("template and background circuit disagree")
        fixed = ls.matcher_for(bg)
        _C[key] = {"layout": sc.layout, "chunks": ch, "groups": gr, "rid": rid, "R": R, "rounds": dict(rounds),
                   "records": record_map(tpl, sc.layout), "observables": sc.observables, "detector_phase": sc.detector_phase,
                   "background": bg, "fixed": fixed, "fmask": qec.observable_support_mask(fixed), "template": tpl}
    return _C[key]


def stage_of_round(rounds: dict, r: int) -> str:
    if r < rounds["pre"]:
        return "pre"
    if r < rounds["pre"] + rounds["merge"]:
        return "merge"
    return "post"


def design(M: dict, weak: np.ndarray) -> dict:
    """Per-site gaps/traps for a weak-site mask (data always strong), in layout.site_ids order."""
    nd = len(M["layout"].data_ids)
    gaps = np.where(np.asarray(weak, bool), M["weak"], M["strong"]).astype(float)
    gaps[:nd] = M["strong"]
    return {"gaps": gaps, "traps": np.full(len(gaps), M["params"].trapping_hz)}


def fill(P: dict, M: dict, x0_event, des: dict, adapter, onset: int | None):
    """(trajectory circuit, eps0, eps1).  onset None = burst-free trajectory."""
    lay, R = P["layout"], P["R"]
    nd, na = len(lay.data_ids), len(lay.ancilla_ids)
    if onset is None:
        z, za = np.zeros((R + 1, nd)), np.zeros((R + 1, na))
        gd, qd, ga, qa, pr, e0, e1 = z, z, za, za, za, za, za
    else:
        gd, qd, ga, qa, pr, e0, e1 = pc.trajectory_channels(x0_event, des, M["pstar"], lay, adapter, R, int(onset))
    circ, _ = pc.fill_rounds_pair(P["chunks"], P["groups"], P["rid"], lay, gd, qd, ga, qa, pr, None)
    return circ, e0, e1


def sample(circuit, shots: int, seed: int, records, eps0, eps1, chunk: int = 1024):
    """(det, obs, y): detectors and observables computed from the REPORTED records; y [S, n_ancilla_records] reported
    ancilla bits.  Readout flips are state-conditioned (eps1 if the physical bit is 1, else eps0), drawn only where a
    rate is non-zero, as `pacer_continuous.sample_trajectory_fast`."""
    rec, anc, rnd = records
    e0, e1 = np.asarray(eps0)[rnd, anc], np.asarray(eps1)[rnd, anc]
    act = np.nonzero((e0 > 0) | (e1 > 0))[0]
    smp = circuit.compile_sampler(seed=seed)
    conv = circuit.compile_m2d_converter()
    rng = np.random.default_rng([int(seed) % (2 ** 63), 5])
    dets, obss, ys = [], [], []
    for k in range(0, shots, chunk):
        n = min(chunk, shots - k)
        meas = smp.sample(n)
        m = meas[:, rec]
        if len(act):
            ma = m[:, act]
            m[:, act] = ma ^ (rng.random(ma.shape) < np.where(ma, e1[act], e0[act]))
            meas[:, rec] = m
        d_, o_ = conv.convert(measurements=meas, separate_observables=True)
        dets.append(d_); obss.append(o_); ys.append(m)
    return np.concatenate(dets), np.concatenate(obss), np.concatenate(ys)


def decode_d0(P: dict, det: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """Per-observable failure [S, n_obs] of the background-only matcher (conjugate component zeroed when separable)."""
    if P["fmask"] is not None:
        det = det & P["fmask"][None, :]
    return P["fixed"].decode_batch(det) != obs
