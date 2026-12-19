#!/usr/bin/env python3
"""T7 transfer of the T6 temporal-information ablation to the frozen M1 model.

This is a post-M1 mechanism follow-up. It reuses the M1 event banks and trajectory seeds,
adds a paired no-burst control, and changes only the detector information given
to the background-correlated matching decoder. The physical Stim circuit and
all M1 burst channels are unchanged by either decoder ablation.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
PACER_ROOT = HERE.parents[1]
sys.path.insert(0, str(PACER_ROOT))
from pinned_env import activate  # noqa: E402

activate("S20_FOLLOWUP_FREEZE.json")
sys.path.insert(0, str(HERE))
import m1_equal_duration as m  # noqa: E402
import r2_pipeline_closure as r2  # noqa: E402
from src.analysis import pacer_fast_runtime as fr  # noqa: E402

FREEZE_PATH = HERE / "T7_INFORMATION_ABLATION_FREEZE.json"
INPUT_DIR = HERE / "t7_inputs"
M1_RESULTS_DIR = HERE / "results"
RESULTS_DIR = M1_RESULTS_DIR / "t7_amendment2"
CACHE_DIR = HERE / "cache" / "t7_information_ablation_v3"
MODEL_DIR = CACHE_DIR / "models"
CHECKPOINT_DIR = CACHE_DIR / "checkpoints"
DISTANCES = (9, 13, 15)
ARMS = ("B_hold_ZZ", "C_separate_wait")
BASES = ("Z", "X")
CONDITIONS = ("burst", "quiet")
BOOTSTRAP_REPLICATES = 20_000

# Deep target-patch Z-stabilizer tracks, frozen before T7 outcome sampling.
# Detector coordinates use the coordinates from the unchanged M1 CNOT circuit.
MATCHED_TARGET_Z_COORDS = {
    9: [(28, 8), (30, 10), (26, 6), (30, 6), (32, 8), (26, 10), (28, 12), (32, 12), (24, 4), (28, 4)],
    13: [(40, 12), (42, 14), (38, 10), (42, 10), (44, 12), (38, 14), (40, 16), (44, 16),
         (36, 8), (40, 8), (44, 8), (46, 10), (36, 12), (46, 14)],
    15: [(46, 14), (48, 16), (44, 12), (48, 12), (50, 14), (44, 16), (46, 18), (50, 18),
         (42, 10), (46, 10), (50, 10), (52, 12), (42, 14), (52, 16), (42, 18), (44, 20)],
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def runtime_fingerprint() -> dict[str, str]:
    from importlib.metadata import version
    return {"python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "platform": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor(), "numpy": np.__version__,
            "stim": version("stim"), "pymatching": version("pymatching")}


def atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_contract() -> tuple[dict, dict, dict]:
    freeze = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    m1_freeze, selection, _, _, identities = m.verify_pre_sampling()
    if freeze.get("status") not in {
            "frozen_before_T7_outcome_sampling",
            "amendment_1_frozen_post_initial_attempt_before_relaunch",
            "amendment_2_frozen_after_replay_failure_before_relaunch"}:
        raise RuntimeError("T7 freeze is missing or has an invalid status")
    parent = freeze["parent_M1"]
    for table in freeze["frozen_readout_tables"]:
        for relative in table["paths"]:
            path = PACER_ROOT / relative
            if sha256(path) != table["sha256"]:
                raise RuntimeError(f"frozen M1 readout table hash mismatch: {relative}")
    if m.sha256(m.FREEZE_PATH) != parent["freeze_sha256"]:
        raise RuntimeError("M1 freeze hash differs from T7 freeze")
    if identities["selection_sha256"] != parent["selection_sha256"]:
        raise RuntimeError("M1 selected-event file differs from T7 freeze")
    if identities["validation_sha256"] != parent["validation_sha256"]:
        raise RuntimeError("M1 validation file differs from T7 freeze")
    for d in DISTANCES:
        outcome = M1_RESULTS_DIR / f"m1_equal_duration_d{d}.json"
        if sha256(outcome) != parent["outcome_sha256"][str(d)]:
            raise RuntimeError(f"parent M1 d={d} outcome file differs from T7 freeze")
    if sha256(Path(__file__).resolve()) != freeze["source_hashes"]["t7_driver"]:
        raise RuntimeError("T7 driver hash differs from the published freeze")
    workflow_path = PACER_ROOT.parent / ".github" / "workflows" / "pacer-t7-information-ablation.yml"
    if sha256(workflow_path) != freeze["source_hashes"]["t7_workflow"]:
        raise RuntimeError("T7 GitHub Actions workflow hash differs from the published freeze")
    return freeze, m1_freeze, selection


def load_event_bank(distance: int, freeze: dict, selection: dict) -> tuple[np.ndarray, np.ndarray]:
    path = INPUT_DIR / f"t7_m1_selected_impacts_d{distance}.npz"
    expected_archive = freeze["inputs"][str(distance)]["archive_sha256"]
    if sha256(path) != expected_archive:
        raise RuntimeError(f"T7 selected-event archive hash mismatch at d={distance}")
    with np.load(path, allow_pickle=False) as z:
        xs, labels = np.asarray(z["xs"], float), np.asarray(z["labels"], dtype=np.int64)
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(xs).tobytes())
    h.update(np.ascontiguousarray(labels).tobytes())
    expected_selected = selection["per_distance"][str(distance)]["selected_impact_bank_sha256"]
    if h.hexdigest() != expected_selected:
        raise RuntimeError(f"T7 impact values do not reproduce M1 selected bank at d={distance}")
    if xs.shape[0] != int(freeze["sampling"]["events_per_distance"]):
        raise RuntimeError(f"unexpected event count at d={distance}")
    return xs, labels


def coord_xy(values: Any) -> tuple[int, int]:
    vals = list(values)
    return int(round(float(vals[0]))), int(round(float(vals[1])))


def late_detector_sets(P: dict, distance: int) -> dict[str, list[int]]:
    """Return late seam ZZ checks and matched target-patch ZZ checks by original detector ID."""
    d = int(distance)
    lay = P["layout"]
    phases = P["detector_phase"]
    template = P["template"]
    if len(phases) != template.num_detectors or template.num_detectors != P["background"].num_detectors:
        raise RuntimeError("M1 detector annotations and circuit dimensions disagree")
    late_start = 2 * d + 1
    late_stop = 2 * d + 51  # exclusive; exactly 50 extra ZZ rounds
    seam_xy = {
        coord_xy(lay.coordinates[q])
        for q in lay.ancilla_ids
        if lay.region[q] == "seam_zz" and lay.role[q] == "Z-anc"
    }
    expected_tracks = d + 1
    if len(seam_xy) != expected_tracks:
        raise RuntimeError(f"expected {expected_tracks} newly activated ZZ seam tracks at d={d}; got {len(seam_xy)}")
    target_xy = set(MATCHED_TARGET_Z_COORDS[d])
    target_z_anc = {
        coord_xy(lay.coordinates[q])
        for q in lay.ancilla_ids
        if lay.region[q] == "T"
        and lay.role[q] == "Z-anc"
        and q in lay.stabilizers["zz"]
        and len(lay.stabilizers["zz"][q][1]) == 4
    }
    if not target_xy <= target_z_anc:
        raise RuntimeError(f"matched-control coordinates are not target-patch interior Z checks at d={d}")
    out = {"seam_zz": [], "matched_target_z": []}
    for det_id, (phase, rnd) in enumerate(phases):
        if phase != "zz" or not late_start <= int(rnd) < late_stop:
            continue
        detector_coords = template.get_detector_coordinates(det_id)
        if len(detector_coords) != 1:
            raise RuntimeError(f"expected exactly one coordinate record for detector {det_id}")
        xy = coord_xy(next(iter(detector_coords.values())))
        if xy in seam_xy:
            out["seam_zz"].append(det_id)
        if xy in target_xy:
            out["matched_target_z"].append(det_id)
    expected = expected_tracks * 50
    if len(out["seam_zz"]) != expected or len(out["matched_target_z"]) != expected:
        raise RuntimeError(
            f"late detector count mismatch at d={d}: seam={len(out['seam_zz'])}, "
            f"control={len(out['matched_target_z'])}, expected={expected} each"
        )
    if set(out["seam_zz"]) & set(out["matched_target_z"]):
        raise RuntimeError("the matched control overlaps the newly activated ZZ seam checks")
    return out


def detector_keep_indices(n_detectors: int, dropped: list[int]) -> np.ndarray:
    drop = np.asarray(sorted(set(map(int, dropped))), dtype=np.int64)
    if np.any(drop < 0) or np.any(drop >= n_detectors):
        raise RuntimeError("detector ablation contains an out-of-range original detector ID")
    keep = np.ones(n_detectors, dtype=bool)
    keep[drop] = False
    return np.flatnonzero(keep)


def circuit_without_detector_declarations(circuit, dropped: list[int]):
    """Keep every physical/noise/observable instruction and omit selected DETECTOR declarations."""
    import stim

    dropped_set = set(map(int, dropped))
    out = stim.Circuit()
    detector_id = 0
    for inst in circuit.flattened():
        if inst.name == "DETECTOR":
            omit = detector_id in dropped_set
            detector_id += 1
            if omit:
                continue
        out.append(inst.name, inst.targets_copy(), inst.gate_args_copy())
    if detector_id != circuit.num_detectors:
        raise RuntimeError("flattened DEM source detector count changed unexpectedly")
    if out.num_detectors != circuit.num_detectors - len(dropped_set):
        raise RuntimeError("filtered circuit has the wrong retained detector count")
    if out.num_observables != circuit.num_observables:
        raise RuntimeError("filtered circuit changed the logical observable count")
    return out


def make_matcher(background, dropped: list[int]) -> tuple[Any, np.ndarray, dict]:
    import pymatching

    keep = detector_keep_indices(background.num_detectors, dropped)
    filtered = circuit_without_detector_declarations(background, dropped)
    dem = filtered.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)
    if dem.num_detectors != len(keep) or dem.num_observables != background.num_observables:
        raise RuntimeError("filtered M1 DEM dimensions do not match the retained syndrome and observables")
    matcher = pymatching.Matching.from_detector_error_model(dem, enable_correlations=True)
    pred = matcher.decode_batch(np.zeros((1, len(keep)), dtype=np.bool_))
    if np.shape(pred) != (1, background.num_observables):
        raise RuntimeError("correlated matching decoder returned an invalid observable shape")
    metadata = {"n_detectors_original": background.num_detectors,
                "n_detectors_retained": int(len(keep)), "n_detectors_removed": int(len(dropped)),
                "n_observables": background.num_observables}
    return matcher, keep, metadata


def build_task_model(distance: int, arm: str, basis: str) -> dict:
    # Avoid pickles written by older Python/NumPy environments in the original cache.
    m.BUILD_CACHE = MODEL_DIR
    m.BUILD_CACHE.mkdir(parents=True, exist_ok=True)
    return m.prepare_model(distance, arm, basis)


def build_decoder_set(model: dict, arm: str, distance: int) -> dict:
    P = model["P"]
    if arm == "B_hold_ZZ":
        sets = late_detector_sets(P, distance)
        full_drop: list[int] = []
        cut_drop = sets["seam_zz"]
        control_drop = sets["matched_target_z"]
        decoder_specs = {"full": full_drop, "zz_cut": cut_drop, "matched_control": control_drop}
    elif arm == "C_separate_wait":
        sets = {"seam_zz": [], "matched_target_z": []}
        decoder_specs = {"full": []}
    else:
        raise ValueError(arm)
    decoders = {}
    keeps = {}
    metadata = {}
    for name, dropped in decoder_specs.items():
        if name == "full":
            # Use the canonical M1 D0C object for the full-information view.
            decoders[name] = m.p.background_correlated(P)
            keep = detector_keep_indices(P["background"].num_detectors, [])
            meta = {"n_detectors_original": P["background"].num_detectors,
                    "n_detectors_retained": int(len(keep)), "n_detectors_removed": 0,
                    "n_observables": P["background"].num_observables}
        else:
            decoders[name], keep, meta = make_matcher(P["background"], dropped)
        keeps[name] = keep
        metadata[name] = meta
    del P
    gc.collect()
    return {"matchers": decoders, "keeps": keeps, "metadata": metadata, "selected": sets}


def event_condition_channels(model: dict, x0: np.ndarray, onset: int, tau: int, q_phi: float,
                             condition: str) -> tuple:
    burst = r2.plateau_event_channels(model, x0, onset, tau, q_phi)
    if condition == "burst":
        return burst
    if condition != "quiet":
        raise ValueError(condition)
    return tuple(np.zeros_like(a) for a in burst)


def paired_any_counts(a: np.ndarray, b: np.ndarray) -> list[int]:
    fa, fb = np.any(a, axis=1), np.any(b, axis=1)
    return [int(np.sum(~fa & ~fb)), int(np.sum(fa & ~fb)),
            int(np.sum(~fa & fb)), int(np.sum(fa & fb))]


def sample_and_decode(model: dict, channels: tuple, shots: int, seed: int,
                      decoders: dict[str, tuple[Any, np.ndarray]]) -> dict:
    """Use M1's sampling and full-batch decode path with the frozen trajectory seed."""
    P, C, FT = model["P"], model["C"], model["FT"]
    gd, qd, ga, qa, pr, e0, e1 = channels
    circ = fr.fast_fill(P, C, FT, gd, qd, ga, qa, pr)
    # M1 samples in 1,024-shot chunks but decodes the concatenated 10,000-shot
    # detector array once. Correlated PyMatching results can differ by batch
    # boundary, so preserve that exact contract for full and ablated decoders.
    det, obs, _reported = m.sx.sample(circ, int(shots), int(seed), P["records"], e0, e1)
    counts = {}
    failed = {}
    for name, (matcher, keep) in decoders.items():
        detector_rows = det if len(keep) == det.shape[1] else det[:, keep]
        pred = matcher.decode_batch(detector_rows, enable_correlations=True)
        err = np.asarray(pred, dtype=np.bool_) != obs
        mask = err[:, 0].astype(np.uint8) + 2 * err[:, 1].astype(np.uint8)
        counts[name] = np.bincount(mask, minlength=4).astype(np.int64)
        failed[name] = err
    paired = {}
    if "full" in failed:
        paired = {name: paired_any_counts(failed["full"], failed[name])
                  for name in failed if name != "full"}
    output = {name: [int(v) for v in hist] for name, hist in counts.items()}
    output["paired_any_vs_full"] = paired
    return output


def m1_expected_rows(distance: int, arm: str, basis: str) -> dict[int, dict]:
    record = json.loads((M1_RESULTS_DIR / f"m1_equal_duration_d{distance}.json").read_text(encoding="utf-8"))
    if record.get("status") != "completed_fixed_initial_sample":
        raise RuntimeError(f"M1 d={distance} parent outcome is incomplete")
    return {int(event["event_index"]): event["arms"][arm][basis] for event in record["event_records"]}


def seed_for(freeze: dict, distance: int, event_index: int, basis: str, arm: str, condition: str) -> int:
    if condition == "burst":
        return int(m.p.task_seed(int(freeze["sampling"]["trajectory_seed_base"]),
                                 freeze["parent_M1"]["study_id"], distance, event_index, basis, arm))
    return int(m.p.task_seed(int(freeze["sampling"]["quiet_seed_base"]),
                             freeze["study_id"], distance, event_index, basis, arm, "quiet"))


def task_paths(distance: int, arm: str, basis: str, event_start: int, event_stop: int) -> tuple[Path, Path]:
    stem = f"t7_d{distance}_{arm}_{basis}_e{event_start}-{event_stop}"
    return CHECKPOINT_DIR / f"{stem}_checkpoint.json", RESULTS_DIR / f"{stem}.json"


def run_task(distance: int, arm: str, basis: str, freeze: dict,
             m1_freeze: dict, selection: dict, event_start: int = 0,
             event_stop: int | None = None) -> dict:
    d = int(distance)
    if d not in DISTANCES or arm not in ARMS or basis not in BASES:
        raise ValueError("invalid T7 task key")
    xs, labels = load_event_bank(d, freeze, selection)
    n_total = len(xs)
    start = int(event_start)
    stop = n_total if event_stop is None else int(event_stop)
    if not 0 <= start < stop <= n_total:
        raise ValueError(f"invalid T7 event range [{start}, {stop}) for {n_total} events")
    checkpoint, out_path = task_paths(d, arm, basis, start, stop)
    shots = int(freeze["sampling"]["shots_per_event_basis_arm_condition"])
    identity = {"study_id": freeze["study_id"], "freeze_sha256": sha256(FREEZE_PATH),
                "m1_freeze_sha256": m.sha256(m.FREEZE_PATH),
                "m1_selection_sha256": m.sha256(m.SELECTION_PATH),
                "distance": d, "arm": arm, "basis": basis,
                "event_start": start, "event_stop": stop,
                "selected_bank_sha256": selection["per_distance"][str(d)]["selected_impact_bank_sha256"],
                "shots_per_event_condition": shots}
    state = {"identity": identity, "rows_by_condition": {condition: [] for condition in CONDITIONS}}
    if checkpoint.is_file():
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        if state.get("identity") != identity:
            raise RuntimeError(f"T7 checkpoint identity mismatch: {checkpoint.name}")
    expected_m1 = m1_expected_rows(d, arm, basis)
    model = build_task_model(d, arm, basis)
    decoder_bundle = build_decoder_set(model, arm, d)
    if len(decoder_bundle["matchers"]) != (3 if arm == "B_hold_ZZ" else 1):
        raise RuntimeError("T7 decoder set has an invalid number of arms")

    # Separate-seed smoke: exercises M1's physical channel path and all configured matchers;
    # its counts are discarded and never enter the frozen outcome data.
    smoke_channels = event_condition_channels(
        model, xs[0], int(m.arm_schedule(d, arm)["pre"] - m1_freeze["noise_model"]["onset_rounds_before_zz"]),
        int(m1_freeze["noise_model"]["relaxation_decay_rounds"]),
        float(m1_freeze["noise_model"]["q_phi"]), "burst")
    smoke_seed = int(m.p.task_seed(int(freeze["sampling"]["smoke_seed_base"]), freeze["study_id"], d, arm, basis))
    smoke_decoders = {name: (matcher, decoder_bundle["keeps"][name])
                      for name, matcher in decoder_bundle["matchers"].items()}
    sample_and_decode(model, smoke_channels, 16, smoke_seed, smoke_decoders)

    for condition in CONDITIONS:
        rows = state["rows_by_condition"].setdefault(condition, [])
        if len(rows) > stop - start:
            raise RuntimeError("T7 checkpoint has more event rows than its frozen range")
        if len(rows) == stop - start:
            continue
        for offset in range(len(rows), stop - start):
            i = start + offset
            channels = event_condition_channels(
                model, xs[i],
                int(m.arm_schedule(d, arm)["pre"] - m1_freeze["noise_model"]["onset_rounds_before_zz"]),
                int(m1_freeze["noise_model"]["relaxation_decay_rounds"]),
                float(m1_freeze["noise_model"]["q_phi"]), condition)
            seed = seed_for(freeze, d, i, basis, arm, condition)
            decoded = sample_and_decode(model, channels, shots, seed, smoke_decoders)
            if condition == "burst":
                parent_row = expected_m1[i]
                expected_seed = int(parent_row["trajectory_seed"])
                if seed != expected_seed:
                    raise RuntimeError(
                        f"M1 trajectory seed mismatch at d={d}, event={i}, {arm}/{basis}: "
                        f"seed {seed} vs {expected_seed}"
                    )
            rows.append({"event_index": i, "event_bank_seed": int(labels[i]), "trajectory_seed": seed,
                         "shots": shots, "decoder_counts": {k: v for k, v in decoded.items() if k != "paired_any_vs_full"},
                         "paired_any_vs_full": decoded["paired_any_vs_full"],
                         "runtime_fingerprint": runtime_fingerprint()})
            state["rows_by_condition"] = {key: state["rows_by_condition"][key] for key in CONDITIONS}
            atomic_json(checkpoint, state)
            if (offset + 1) % 8 == 0 or offset + 1 == stop - start:
                print(f"T7 d={d} {arm}/{basis} events {start}:{stop} {condition}: {offset + 1}/{stop - start}", flush=True)
    for condition in CONDITIONS:
        rows = state["rows_by_condition"][condition]
        if len(rows) != stop - start or any(
                r["event_index"] != start + offset for offset, r in enumerate(rows)):
            raise RuntimeError(f"T7 task is incomplete or out of order: {condition}")
    task_runtime_fingerprints = {}
    for condition_rows in state["rows_by_condition"].values():
        for row in condition_rows:
            fingerprint = row["runtime_fingerprint"]
            task_runtime_fingerprints[json.dumps(fingerprint, sort_keys=True)] = fingerprint
    output = {"study_id": freeze["study_id"], "status": "completed_fixed_paired_seed_reuse",
              "freeze_sha256": sha256(FREEZE_PATH), "distance": d, "arm": arm, "basis": basis,
              "event_start": start, "event_stop": stop, "events": stop - start,
              "shots_per_event_basis_arm_condition": shots,
              "conditions": state["rows_by_condition"],
              "runtime_fingerprints": [task_runtime_fingerprints[k] for k in sorted(task_runtime_fingerprints)],
              "decoder_construction": decoder_bundle["metadata"],
              "decoder_selection": {key: {"detector_id_sha256": hashlib.sha256(
                  np.asarray(value, dtype="<u4").tobytes()).hexdigest(),
                  "count": len(value), "dropped_original_detector_ids": sorted(map(int, value))}
                                  for key, value in decoder_bundle["selected"].items()},
              "m1_burst_seed_reuse_verified_for_all_events": True,
              "source_hashes": freeze["source_hashes"]}
    atomic_json(out_path, output)
    print(f"wrote {out_path}", flush=True)
    del model, decoder_bundle
    gc.collect()
    return output


def load_task_result(path: Path, freeze: dict) -> dict:
    result = json.loads(path.read_text(encoding="utf-8"))
    if result.get("status") != "completed_fixed_paired_seed_reuse":
        raise RuntimeError(f"incomplete T7 task result: {path}")
    if result.get("freeze_sha256") != sha256(FREEZE_PATH):
        raise RuntimeError(f"T7 task result has wrong freeze identity: {path}")
    if not result.get("m1_burst_seed_reuse_verified_for_all_events"):
        raise RuntimeError(f"T7 task failed frozen M1 seed reuse verification: {path}")
    if not isinstance(result.get("runtime_fingerprints"), list) or not result["runtime_fingerprints"]:
        raise RuntimeError(f"T7 task is missing its runtime fingerprints: {path}")
    return result


def task_result_pattern(distance: int, arm: str, basis: str) -> str:
    return f"t7_d{distance}_{arm}_{basis}_e*.json"


def load_merged_task_result(distance: int, arm: str, basis: str,
                           freeze: dict, selection: dict) -> dict:
    n = int(freeze["sampling"]["events_per_distance"])
    shots = int(freeze["sampling"]["shots_per_event_basis_arm_condition"])
    xs, labels = load_event_bank(distance, freeze, selection)
    expected_m1 = m1_expected_rows(distance, arm, basis)
    paths = sorted(RESULTS_DIR.glob(task_result_pattern(distance, arm, basis)))
    if not paths:
        raise RuntimeError(f"missing T7 task results: d={distance} {arm}/{basis}")
    covered = np.zeros(n, dtype=bool)
    merged = {condition: [] for condition in CONDITIONS}
    source_hashes = None
    runtime_fingerprints = {}
    reference_metadata = None
    for path in paths:
        result = load_task_result(path, freeze)
        for runtime in result["runtime_fingerprints"]:
            if not isinstance(runtime, dict):
                raise RuntimeError(f"invalid runtime fingerprint in {path.name}")
            runtime_fingerprints[json.dumps(runtime, sort_keys=True)] = runtime
        if (int(result.get("distance", -1)), result.get("arm"), result.get("basis")) != (distance, arm, basis):
            raise RuntimeError(f"T7 task metadata mismatch in {path.name}")
        start, stop = int(result.get("event_start", -1)), int(result.get("event_stop", -1))
        if not 0 <= start < stop <= n or int(result.get("events", -1)) != stop - start:
            raise RuntimeError(f"invalid T7 event range in {path.name}")
        if covered[start:stop].any():
            raise RuntimeError(f"overlapping T7 event ranges for d={distance} {arm}/{basis}")
        metadata = {key: result.get(key) for key in
                    ("decoder_construction", "decoder_selection", "source_hashes",
                     "shots_per_event_basis_arm_condition")}
        if reference_metadata is None:
            reference_metadata = metadata
        elif metadata != reference_metadata:
            raise RuntimeError(f"T7 decoder or source metadata differ across shards for d={distance} {arm}/{basis}")
        for condition in CONDITIONS:
            rows = result["conditions"].get(condition, [])
            if len(rows) != stop - start or any(
                    int(row.get("event_index", -1)) != start + offset
                    for offset, row in enumerate(rows)):
                raise RuntimeError(f"incomplete or unordered {condition} rows in {path.name}")
            for offset, row in enumerate(rows):
                event_index = start + offset
                if int(row.get("event_bank_seed", -1)) != int(labels[event_index]):
                    raise RuntimeError(f"impact-bank label mismatch at d={distance}, event={event_index}")
                if int(row.get("shots", -1)) != shots:
                    raise RuntimeError(f"shot-count mismatch at d={distance}, event={event_index}")
                row_runtime = row.get("runtime_fingerprint")
                if not isinstance(row_runtime, dict):
                    raise RuntimeError(f"missing row runtime fingerprint at d={distance}, event={event_index}")
                runtime_fingerprints[json.dumps(row_runtime, sort_keys=True)] = row_runtime
                expected_seed = seed_for(freeze, distance, event_index, basis, arm, condition)
                if int(row.get("trajectory_seed", -1)) != expected_seed:
                    raise RuntimeError(f"trajectory seed mismatch at d={distance}, event={event_index}, {condition}")
                counts = row.get("decoder_counts", {})
                expected_decoders = {"full", "zz_cut", "matched_control"} if arm == "B_hold_ZZ" else {"full"}
                if set(counts) != expected_decoders:
                    raise RuntimeError(f"decoder output set mismatch in {path.name}")
                for decoder, histogram in counts.items():
                    if len(histogram) != 4 or sum(map(int, histogram)) != shots:
                        raise RuntimeError(f"decoder shot histogram mismatch in {path.name}")
                if arm == "B_hold_ZZ":
                    paired = row.get("paired_any_vs_full", {})
                    if set(paired) != {"zz_cut", "matched_control"} or any(
                            len(histogram) != 4 or sum(map(int, histogram)) != shots
                            for histogram in paired.values()):
                        raise RuntimeError(f"paired decoder counts mismatch in {path.name}")
                    full_any = sum(map(int, counts["full"][1:]))
                    for decoder_name, histogram in paired.items():
                        variant_any = sum(map(int, counts[decoder_name][1:]))
                        if (int(histogram[1]) + int(histogram[3]) != full_any
                                or int(histogram[2]) + int(histogram[3]) != variant_any):
                            raise RuntimeError(f"paired decoder margins mismatch in {path.name}: {decoder_name}")
                if condition == "burst":
                    parent = expected_m1[event_index]
                    if int(row["trajectory_seed"]) != int(parent["trajectory_seed"]):
                        raise RuntimeError(f"M1 trajectory seed mismatch at d={distance}, event={event_index}")
                    # Historical M1 shot histograms are not a cross-runtime identity check.
                    # Keep the seed/event identity; compare decoders on this T7 sample.
            merged[condition].extend(rows)
        covered[start:stop] = True
        if source_hashes is None:
            source_hashes = result.get("source_hashes")
        elif result.get("source_hashes") != source_hashes:
            raise RuntimeError(f"T7 source hashes differ across shards for d={distance} {arm}/{basis}")
    missing = np.flatnonzero(~covered)
    if len(missing):
        raise RuntimeError(f"T7 event ranges omit {len(missing)} events for d={distance} {arm}/{basis}")
    for condition in CONDITIONS:
        merged[condition].sort(key=lambda row: int(row["event_index"]))
    return {"study_id": freeze["study_id"], "status": "completed_fixed_paired_seed_reuse",
            "freeze_sha256": sha256(FREEZE_PATH), "distance": distance, "arm": arm, "basis": basis,
            "events": n, "event_start": 0, "event_stop": n,
            "shots_per_event_basis_arm_condition": shots,
            "conditions": merged, "m1_burst_seed_reuse_verified_for_all_events": True,
            "decoder_construction": reference_metadata["decoder_construction"],
            "decoder_selection": reference_metadata["decoder_selection"],
            "runtime_fingerprints": [runtime_fingerprints[k] for k in sorted(runtime_fingerprints)],
            "source_hashes": source_hashes}


def percentile_interval(values: np.ndarray, confidence: float) -> list[float] | None:
    vals = np.asarray(values, float)
    vals = vals[np.isfinite(vals)]
    if not len(vals):
        return None
    alpha = 1.0 - float(confidence)
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return [float(lo), float(hi)]


def analyze_distance(distance: int, task_results: dict, freeze: dict) -> dict:
    n = int(freeze["sampling"]["events_per_distance"])
    shots = int(freeze["sampling"]["shots_per_event_basis_arm_condition"])
    arrays = {condition: {cell: np.zeros(n, dtype=np.int64) for cell in
                         ("B_full", "B_zz_cut", "B_matched_control", "C_full")}
              for condition in CONDITIONS}
    second_z = {condition: {cell: np.zeros(n, dtype=np.int64) for cell in
                            ("B_full", "B_zz_cut", "B_matched_control", "C_full")}
                for condition in CONDITIONS}
    paired_discordance = {condition: {name: {"full_only": 0, "variant_only": 0} for name in
                                      ("zz_cut", "matched_control")} for condition in CONDITIONS}
    seed_reuse = True
    for arm in ARMS:
        for basis in BASES:
            result = task_results[(distance, arm, basis)]
            seed_reuse &= bool(result["m1_burst_seed_reuse_verified_for_all_events"])
            for condition in CONDITIONS:
                rows = result["conditions"][condition]
                if len(rows) != n:
                    raise RuntimeError(f"task event count mismatch at d={distance} {arm}/{basis}/{condition}")
                for row in rows:
                    i = int(row["event_index"])
                    histograms = row["decoder_counts"]
                    if arm == "B_hold_ZZ":
                        decoder_cell = {"full": "B_full", "zz_cut": "B_zz_cut", "matched_control": "B_matched_control"}
                        for dec, cell in decoder_cell.items():
                            hist = np.asarray(histograms[dec], dtype=np.int64)
                            arrays[condition][cell][i] += int(hist[1:].sum())
                            if basis == "Z":
                                second_z[condition][cell][i] += int(hist[2] + hist[3])
                        pair = row["paired_any_vs_full"]
                        paired_discordance[condition]["zz_cut"]["full_only"] += int(pair["zz_cut"][1])
                        paired_discordance[condition]["zz_cut"]["variant_only"] += int(pair["zz_cut"][2])
                        paired_discordance[condition]["matched_control"]["full_only"] += int(pair["matched_control"][1])
                        paired_discordance[condition]["matched_control"]["variant_only"] += int(pair["matched_control"][2])
                    else:
                        hist = np.asarray(histograms["full"], dtype=np.int64)
                        arrays[condition]["C_full"][i] += int(hist[1:].sum())
                        if basis == "Z":
                            second_z[condition]["C_full"][i] += int(hist[2] + hist[3])

    rng = np.random.default_rng(int(freeze["analysis"]["bootstrap_seed_base"]) + int(distance))
    reps = int(freeze["analysis"]["whole_event_bootstrap_replicates"])
    indices = rng.integers(0, n, size=(reps, n), dtype=np.int32)
    per_event_shots = 2 * shots  # Z and X basis trajectories are pooled per event.
    burst_arr = arrays["burst"]
    point = {k: float(v.sum() / (n * per_event_shots)) for k, v in burst_arr.items()}
    boot = {k: v[indices].sum(axis=1) / (n * per_event_shots) for k, v in burst_arr.items()}
    delta_cut = boot["B_zz_cut"] - boot["B_full"]
    delta_control = boot["B_matched_control"] - boot["B_full"]
    specificity = boot["B_zz_cut"] - boot["B_matched_control"]
    m1_gap = boot["C_full"] - boot["B_full"]
    valid_gap = m1_gap > 0
    erased_fraction = np.full(reps, np.nan, dtype=float)
    erased_fraction[valid_gap] = delta_cut[valid_gap] / m1_gap[valid_gap]
    confidence = float(freeze["analysis"]["per_distance_primary_confidence"])

    quiet_boot = {k: v[indices].sum(axis=1) / (n * per_event_shots) for k, v in arrays["quiet"].items()}
    quiet_specificity = quiet_boot["B_zz_cut"] - quiet_boot["B_matched_control"]
    quiet_delta_cut = quiet_boot["B_zz_cut"] - quiet_boot["B_full"]

    t7_supported = bool(
        percentile_interval(specificity, confidence) is not None
        and percentile_interval(specificity, confidence)[0] > 0
        and percentile_interval(erased_fraction, confidence) is not None
        and percentile_interval(erased_fraction, confidence)[0] > 0.5
        and percentile_interval(m1_gap, confidence) is not None
        and percentile_interval(m1_gap, confidence)[0] > 0
    )
    quiet_specific_ci = percentile_interval(quiet_specificity, 0.95)
    quiet_cut_ci = percentile_interval(quiet_delta_cut, 0.95)
    return {
        "distance": distance,
        "status": "analyzed",
        "m1_burst_seed_reuse_verified_for_all_events_and_bases": bool(seed_reuse),
        "pooled_burst_failure_rates": point,
        "pooled_burst_failure_rate_percent": {k: 100.0 * v for k, v in point.items()},
        "m1_burst_gap_C_minus_B": point["C_full"] - point["B_full"],
        "burst_primary_contrasts": {
            "B_ZZ_cut_minus_B_full": {"estimate": point["B_zz_cut"] - point["B_full"],
                                      "familywise_interval": percentile_interval(delta_cut, confidence)},
            "B_matched_control_minus_B_full": {"estimate": point["B_matched_control"] - point["B_full"],
                                                "familywise_interval": percentile_interval(delta_control, confidence)},
            "specificity_B_ZZ_cut_minus_B_matched_control": {"estimate": point["B_zz_cut"] - point["B_matched_control"],
                                                             "familywise_interval": percentile_interval(specificity, confidence)},
            "fraction_of_original_BC_gap_erased_by_ZZ_cut": {
                "estimate": ((point["B_zz_cut"] - point["B_full"]) / (point["C_full"] - point["B_full"]))
                if point["C_full"] > point["B_full"] else None,
                "familywise_interval": percentile_interval(erased_fraction, confidence),
                "valid_bootstrap_replicates": int(valid_gap.sum()),
                "requested_bootstrap_replicates": reps,
            },
            "familywise_confidence_per_distance": confidence,
            "whole_event_bootstrap_replicates": reps,
            "decision": "T7_PHYSICAL_INFORMATION_TRANSFER_SUPPORTED" if t7_supported else "UNRESOLVED_UNDER_FROZEN_RULE",
        },
        "quiet_control_rates": {k: float(v.sum() / (n * per_event_shots)) for k, v in arrays["quiet"].items()},
        "quiet_control_secondary": {
            "B_ZZ_cut_minus_B_full": {"estimate": float(quiet_boot["B_zz_cut"].mean() - quiet_boot["B_full"].mean()),
                                      "95pct_interval": percentile_interval(quiet_delta_cut, 0.95)},
            "B_ZZ_cut_minus_B_matched_control": {"estimate": float(quiet_specificity.mean()),
                                                 "95pct_interval": quiet_specific_ci},
        },
        "T6_matched_endpoint_Z_basis_observable_1": {
            "burst_failure_rates": {k: float(v.sum() / (n * shots)) for k, v in second_z["burst"].items()},
            "quiet_failure_rates": {k: float(v.sum() / (n * shots)) for k, v in second_z["quiet"].items()},
        },
        "paired_shot_discordance_counts_burst": paired_discordance["burst"],
        "paired_shot_discordance_counts_quiet": paired_discordance["quiet"],
        "sampling": {"events": n, "shots_per_event_basis_condition": shots,
                     "pooled_basis_shots_per_cell": n * per_event_shots},
    }


def analyze(artifact_dir: Path | None, freeze: dict, selection: dict) -> dict:
    if artifact_dir is not None:
        # Action artifacts retain their individual artifact-name directory.
        for path in artifact_dir.rglob("t7_d*_*.json"):
            if path.name.endswith("_checkpoint.json"):
                continue
            target = RESULTS_DIR / path.name
            if path.resolve() != target.resolve():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(path.read_bytes())
    task_results = {}
    for d in DISTANCES:
        for arm in ARMS:
            for basis in BASES:
                result = load_merged_task_result(d, arm, basis, freeze, selection)
                task_results[(d, arm, basis)] = result
    runtime_fingerprints = {}
    for result in task_results.values():
        for fingerprint in result.get("runtime_fingerprints", []):
            runtime_fingerprints[json.dumps(fingerprint, sort_keys=True)] = fingerprint
    output = {"study_id": freeze["study_id"], "status": "complete", "freeze_sha256": sha256(FREEZE_PATH),
              "analysis_source_sha256": sha256(Path(__file__).resolve()),
              "parent_M1": freeze["parent_M1"],
              "runtime_fingerprints": [runtime_fingerprints[k] for k in sorted(runtime_fingerprints)],
              "distances": [analyze_distance(d, task_results, freeze) for d in DISTANCES],
              "scope": "Decoder-information ablation for the specified M1 D0C correlated matching decoder. This is not a decoder-independent lower bound.",
              "source_hashes": freeze["source_hashes"]}
    out_path = RESULTS_DIR / "t7_information_ablation_analysis.json"
    atomic_json(out_path, output)
    write_report(output)
    print(json.dumps({"status": output["status"], "freeze_sha256": output["freeze_sha256"],
                      "distances": [{"d": x["distance"], "decision": x["burst_primary_contrasts"]["decision"],
                                     "gap_erased": x["burst_primary_contrasts"]["fraction_of_original_BC_gap_erased_by_ZZ_cut"]["estimate"]}
                                    for x in output["distances"]]}, indent=2))
    return output


def write_report(output: dict) -> None:
    lines = [
        "# T7 — Full M1 temporal-information ablation", "",
        "## Design", "",
        "T7 reuses the selected M1 impact banks and event trajectory seeds at d=9, 13, and 15 under the unchanged M1 background and radiation channels. It compares the full B hold decoder with a decoder that cannot observe the 50 late ZZ rounds on newly activated seam tracks, an equal-count target-interior Z-check deletion, and the full C separate-wait decoder. The same held physical trajectories are decoded by all three B decoders.", "",
        "The quiet cells use the same M1 background with all event-dependent channels set to zero. The burst cells retain the complete M1 relaxation, dephasing, reset, and state-conditioned report channels. The synthetic T6 report-error channel is not used.", "",
        "Amendment 2 follows two failed attempts to reproduce one archived M1 histogram bit-for-bit. Run 1 produced partial burst checkpoints but no accepted complete task; run 2 stopped at the replay gate before outcome shards. The original M1 d=9 outcomes do not carry a Stim build or CPU fingerprint, so cross-runtime equality is not a valid launch gate. Amendment 2 requires exact same-run repeatability, reuses M1 event-bank labels and trajectory seeds, and compares all decoders on each T7-generated shot batch. Both earlier attempts remain separately audited and excluded.", "",
        "Each reduced decoder is rebuilt from the corresponding M1 background circuit after omitting only selected `DETECTOR` declarations. The physical circuit and channel trajectory are unchanged; sampled detector records are projected onto retained detector IDs. D0C receives no event identity or burst dose.", "",
        "The primary endpoint pools Z and X bases and counts any-output failures. Uncertainty uses 20,000 whole-event paired bootstrap replicates. Per-distance intervals are Bonferroni-adjusted for three distances. T6's Z-basis second-output endpoint is also reported. The result applies to this specified decoder and does not establish a decoder-independent lower bound.", "",
        "## Results", "",
        "| d | B full | B ZZ cut | B matched control | C full | ZZ cut − full (pp, familywise CI) | Gap erased (familywise CI) | Decision |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for item in output["distances"]:
        rates = item["pooled_burst_failure_rate_percent"]
        primary = item["burst_primary_contrasts"]
        frac = primary["fraction_of_original_BC_gap_erased_by_ZZ_cut"]
        frac_ci = frac["familywise_interval"]
        frac_txt = "unresolved" if frac_ci is None else f"[{frac_ci[0]:.3f}, {frac_ci[1]:.3f}]"
        cut_ci = primary["B_ZZ_cut_minus_B_full"]["familywise_interval"]
        cut_txt = "unresolved" if cut_ci is None else f"[{100*cut_ci[0]:.3g}, {100*cut_ci[1]:.3g}]"
        lines.append(f"| {item['distance']} | {rates['B_full']:.4g}% | {rates['B_zz_cut']:.4g}% | {rates['B_matched_control']:.4g}% | {rates['C_full']:.4g}% | {100*primary['B_ZZ_cut_minus_B_full']['estimate']:.3g} pp {cut_txt} pp | {frac['estimate'] if frac['estimate'] is not None else 'undefined'} {frac_txt} | {primary['decision']} |")
    lines += ["", "## Seed reuse and paired comparisons", ""]
    for item in output["distances"]:
        c = item["burst_primary_contrasts"]
        def pp_ci(value):
            ci = value["familywise_interval"]
            return "unresolved" if ci is None else f"[{100*ci[0]:.3g}, {100*ci[1]:.3g}] pp"
        lines.append(f"- d={item['distance']}: frozen M1 event seeds were reused; full, cut, and control decoders share each T7-generated physical sample. Historical bitwise count equality is not claimed. ZZ-cut minus full is {100*c['B_ZZ_cut_minus_B_full']['estimate']:.3g} pp {pp_ci(c['B_ZZ_cut_minus_B_full'])}; specificity (ZZ cut minus matched control) is {100*c['specificity_B_ZZ_cut_minus_B_matched_control']['estimate']:.3g} pp {pp_ci(c['specificity_B_ZZ_cut_minus_B_matched_control'])}; matched-control minus full is {100*c['B_matched_control_minus_B_full']['estimate']:.3g} pp {pp_ci(c['B_matched_control_minus_B_full'])}.")
    lines += ["", "Quiet-control results and the T6-matched Z-basis observable are in `results/t7_amendment2/t7_information_ablation_analysis.json`. Per-event counts and exact paired shot-discordance counts are in the range-shard files under `results/t7_amendment2/`.", "", "## Scope", "", "T7 tests whether the late seam detector information is used by the M1 D0C decoder under the frozen physical channel. It does not show that no other decoder could recover the same information, and it does not prove a decoder-independent separation for the full radiation model.", ""]
    (RESULTS_DIR / "T7_INFORMATION_ABLATION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def preflight(distance: int, arm: str, basis: str, freeze: dict, m1_freeze: dict, selection: dict) -> dict:
    xs, _labels = load_event_bank(distance, freeze, selection)
    model = build_task_model(distance, arm, basis)
    bundle = build_decoder_set(model, arm, distance)
    selected = bundle["selected"]
    onset = int(m.arm_schedule(distance, arm)["pre"] - m1_freeze["noise_model"]["onset_rounds_before_zz"])
    smoke_channels = event_condition_channels(
        model, xs[0], onset,
        int(m1_freeze["noise_model"]["relaxation_decay_rounds"]),
        float(m1_freeze["noise_model"]["q_phi"]), "burst")
    smoke_seed = int(m.p.task_seed(int(freeze["sampling"]["smoke_seed_base"]),
                                   freeze["study_id"], distance, arm, basis))
    smoke_decoders = {name: (matcher, bundle["keeps"][name])
                      for name, matcher in bundle["matchers"].items()}
    smoke_counts = sample_and_decode(model, smoke_channels, 16, smoke_seed, smoke_decoders)
    if any(sum(v) != 16 for k, v in smoke_counts.items() if k != "paired_any_vs_full"):
        raise RuntimeError("T7 smoke sampler did not account for all 16 shots")
    result = {"distance": distance, "arm": arm, "basis": basis,
              "original_detectors": model["P"]["background"].num_detectors,
              "decoder_metadata": {name: {k: v for k, v in meta.items() if k != "kept_original_detector_ids" and k != "dropped_original_detector_ids"}
                                   for name, meta in bundle["metadata"].items()},
              "seam_late_detector_count": len(selected["seam_zz"]),
              "matched_control_detector_count": len(selected["matched_target_z"]),
              "smoke_shots": 16, "outcome_trajectories_run": 0,
              "selected_event_bank_sha256": selection["per_distance"][str(distance)]["selected_impact_bank_sha256"]}
    del model, bundle, xs, smoke_counts
    gc.collect()
    print(json.dumps(result, indent=2))
    return result


def replay_smoke(distance: int, arm: str, basis: str, event_index: int,
                 freeze: dict, m1_freeze: dict, selection: dict) -> dict:
    """Require same-run seeded repeatability before outcome shards start."""
    d, i = int(distance), int(event_index)
    xs, labels = load_event_bank(d, freeze, selection)
    if not 0 <= i < len(xs):
        raise ValueError(f"repeatability smoke event {i} is invalid at d={d}")
    parent = m1_expected_rows(d, arm, basis)[i]
    if int(labels[i]) != int(parent["event_bank_seed"]):
        raise RuntimeError("repeatability smoke event label differs from the frozen M1 row")
    model = build_task_model(d, arm, basis)
    bundle = build_decoder_set(model, arm, d)
    onset = int(m.arm_schedule(d, arm)["pre"] - m1_freeze["noise_model"]["onset_rounds_before_zz"])
    channels = event_condition_channels(
        model, xs[i], onset,
        int(m1_freeze["noise_model"]["relaxation_decay_rounds"]),
        float(m1_freeze["noise_model"]["q_phi"]), "burst")
    seed = seed_for(freeze, d, i, basis, arm, "burst")
    if seed != int(parent["trajectory_seed"]):
        raise RuntimeError("repeatability smoke seed differs from the frozen M1 event seed")
    full_decoder = {"full": (bundle["matchers"]["full"], bundle["keeps"]["full"])}
    shots = int(freeze["sampling"]["shots_per_event_basis_arm_condition"])
    first = sample_and_decode(model, channels, shots, seed, full_decoder)["full"]
    second = sample_and_decode(model, channels, shots, seed, full_decoder)["full"]
    if first != second:
        raise RuntimeError(f"same-run seeded repeatability failed: first {first}, second {second}")
    result = {"status": "SAME_RUN_SEEDED_REPEATABILITY_PASSED", "distance": d,
              "arm": arm, "basis": basis, "event_index": i, "trajectory_seed": seed,
              "failure_bitmask_counts": first, "shots": int(sum(first)),
              "matches_archived_m1_histogram": first == parent["failure_bitmask_counts"],
              "archived_m1_failure_bitmask_counts": parent["failure_bitmask_counts"],
              "runtime_fingerprint": runtime_fingerprint()}
    print(json.dumps(result, indent=2))
    del model, bundle, channels, first, second
    gc.collect()
    return result


def collect_artifacts(artifact_dir: Path) -> int:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    copied = 0
    for path in artifact_dir.rglob("*.json"):
        if "_checkpoint" in path.name:
            target = CHECKPOINT_DIR / path.name
        elif path.name.startswith("t7_d"):
            target = RESULTS_DIR / path.name
        else:
            continue
        if path.resolve() != target.resolve():
            target.write_bytes(path.read_bytes())
        copied += 1
    print(json.dumps({"status": "collected", "json_files": copied}, indent=2))
    return copied


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("preflight", "replay-smoke", "run", "analyze", "collect"), required=True)
    parser.add_argument("--distance", type=int, choices=DISTANCES)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--basis", choices=BASES)
    parser.add_argument("--event-index", type=int)
    parser.add_argument("--event-start", type=int, default=0)
    parser.add_argument("--event-stop", type=int)
    parser.add_argument("--artifact-dir", type=Path)
    args = parser.parse_args()
    freeze, m1_freeze, selection = load_contract()
    if args.mode == "collect":
        if args.artifact_dir is None:
            raise SystemExit("--mode collect requires --artifact-dir")
        collect_artifacts(args.artifact_dir)
        return
    if args.mode == "analyze":
        analyze(args.artifact_dir, freeze, selection)
        return
    if args.distance is None or args.arm is None or args.basis is None:
        raise SystemExit("preflight/replay-smoke/run require --distance, --arm, and --basis")
    if args.mode == "preflight":
        preflight(args.distance, args.arm, args.basis, freeze, m1_freeze, selection)
    elif args.mode == "replay-smoke":
        if args.event_index is None:
            raise SystemExit("replay-smoke requires --event-index")
        replay_smoke(args.distance, args.arm, args.basis, args.event_index, freeze, m1_freeze, selection)
    elif args.mode == "run":
        run_task(args.distance, args.arm, args.basis, freeze, m1_freeze, selection,
                 args.event_start, args.event_stop)


if __name__ == "__main__":
    main()
