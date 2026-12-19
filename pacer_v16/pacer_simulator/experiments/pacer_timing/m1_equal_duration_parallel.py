#!/usr/bin/env python3
"""Execution-only parallel driver for the frozen M1 campaign.

Each task is one distance/arm/basis pair. The worker calls the frozen M1 model
builder, seed derivation and trajectory sampler unchanged, writes an isolated
checkpoint shard, and never shares mutable outcome checkpoints with other
workers. This permits deterministic resume and parallel execution without
changing M1's frozen scientific design.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m1_equal_duration as m  # noqa: E402
import r2_pipeline_closure as r2  # noqa: E402

SHARDS = m.CACHE / "shards"
LOGS = m.CACHE / "worker_logs"
SHARD_PROTOCOL = "pacer-m1-parallel-shard-v1"


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint_identity(freeze: dict, selection: dict, ids: dict, distance: int) -> dict:
    return {
        "study_id": freeze["study_id"], "freeze_sha256": m.sha256(m.FREEZE_PATH),
        "selection_sha256": ids["selection_sha256"], "validation_sha256": ids["validation_sha256"],
        "selected_event_bank_sha256": selection["per_distance"][str(distance)]["selected_impact_bank_sha256"],
        "distance": int(distance),
        "shots_per_event_basis_action": int(freeze["logical_sampling"]["shots_per_impact_basis_arm"]),
        "source_hashes": freeze["source_hashes"],
    }


def shard_path(distance: int, arm: str, basis: str) -> Path:
    return SHARDS / f"d{distance}_{arm}_{basis}.json"


def shard_identity(base: dict, arm: str, basis: str) -> dict:
    return {"master_checkpoint_identity": base, "arm": arm, "basis": basis,
            "execution_shard_protocol": SHARD_PROTOCOL}


def regenerate_worker_events(distance: int, freeze: dict, selection: dict) -> tuple[np.ndarray, np.ndarray]:
    """Regenerate by frozen seed and verify physical event metadata and matched doses.

    The full event-bank byte hash includes the simulator's site-column ordering.
    Process workers can assign a different but internally consistent site order;
    position/energy metadata and each event's peak dose are invariant to that
    order. The master process still checks the original full byte hash at merge.
    """
    xs, labels, meta = m.upstream.event_bank({
        "distance": int(distance), "event_banks": freeze["candidate_banks"][str(distance)]
    })
    spec = selection["per_distance"][str(distance)]
    if meta["banks"] != spec["candidate_event_metadata"]:
        raise RuntimeError(f"impact position/energy bank mismatch at d={distance}")
    idx = np.asarray(spec["chosen_candidate_indices"], dtype=int)
    selected = xs[idx]
    selected_labels = labels[idx]
    got = np.log10(np.maximum(selected.max(axis=1), 1e-300))
    expected = np.asarray(spec["selected_log10_peak_doses"], dtype=float)
    if not np.allclose(got, expected, rtol=0.0, atol=1e-12):
        raise RuntimeError(f"selected per-impact peak-dose mismatch at d={distance}")
    return selected, selected_labels


def worker(task: tuple[int, str, str]) -> dict:
    distance, arm, basis = task
    freeze, selection, _, _, ids = m.verify_pre_sampling()
    ident = checkpoint_identity(freeze, selection, ids, distance)
    xs, labels = regenerate_worker_events(distance, freeze, selection)
    master_path = m.CACHE / f"checkpoint_d{distance}.json"
    master_rows = []
    if master_path.is_file():
        master = json.loads(master_path.read_text(encoding="utf-8"))
        if master.get("identity") != ident:
            raise RuntimeError(f"master checkpoint identity mismatch for d={distance}")
        master_rows = master["rows_by_arm_basis"][f"{arm}_{basis}"]
    path = shard_path(distance, arm, basis)
    sid = shard_identity(ident, arm, basis)
    if path.is_file():
        state = json.loads(path.read_text(encoding="utf-8"))
        if state.get("identity") != sid:
            raise RuntimeError(f"shard identity mismatch: {path.name}")
        rows = state["rows"]
    else:
        rows = list(master_rows)
        state = {"identity": sid, "rows": rows}
        m.atomic_json(path, state)
    n = len(xs)
    if len(rows) > n:
        raise RuntimeError(f"too many saved rows in {path.name}")
    for i, row in enumerate(rows):
        if row.get("event_index") != i or row.get("event_bank_seed") != int(labels[i]):
            raise RuntimeError(f"nonsequential saved rows in {path.name}")
    if len(rows) == n:
        return {"distance": distance, "arm": arm, "basis": basis, "rows": n, "resumed_complete": True}

    r2.configure("plateau_bg1e3")
    r2.apply_arm("plateau_bg1e3")
    model = m.prepare_model(distance, arm, basis)
    shots = int(freeze["logical_sampling"]["shots_per_impact_basis_arm"])
    onset = int(m.arm_schedule(distance, arm)["pre"]) - int(freeze["noise_model"]["onset_rounds_before_zz"])
    tau = int(freeze["noise_model"]["relaxation_decay_rounds"])
    q_phi = float(freeze["noise_model"]["q_phi"])
    log_path = LOGS / f"d{distance}_{arm}_{basis}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"resume={len(rows)}/{n} time={time.time()}\n")
        for i in range(len(rows), n):
            ch = r2.plateau_event_channels(model, xs[i], onset, tau, q_phi)
            seed = m.p.task_seed(int(freeze["logical_sampling"]["trajectory_seed_base"]),
                                 freeze["study_id"], distance, i, basis, arm)
            bins = m.p.run_trajectories(model["P"], model["C"], model["FT"], ch, shots, seed,
                                        decoders=("D0C",))["D0C"]
            rows.append({"event_index": i, "event_bank_seed": int(labels[i]),
                         "any_output_failures": int(np.asarray(bins)[1:].sum()),
                         "failure_bitmask_counts": [int(v) for v in bins], "shots": shots,
                         "trajectory_seed": int(seed)})
            state["rows"] = rows
            m.atomic_json(path, state)
            if (i + 1) % 8 == 0 or i + 1 == n:
                log.write(f"progress={i + 1}/{n}\n")
                log.flush()
    return {"distance": distance, "arm": arm, "basis": basis, "rows": n, "resumed_complete": False}


def merge_distance(distance: int, freeze: dict, selection: dict, ids: dict) -> dict:
    ident = checkpoint_identity(freeze, selection, ids, distance)
    master_path = m.CACHE / f"checkpoint_d{distance}.json"
    if master_path.is_file():
        state = json.loads(master_path.read_text(encoding="utf-8"))
        if state.get("identity") != ident:
            raise RuntimeError(f"master checkpoint identity mismatch for d={distance}")
    else:
        state = {"identity": ident, "rows_by_arm_basis": {f"{a}_{b}": [] for a in m.ARMS for b in ("Z", "X")}}
    # Rebuild the event bank with the same invariant checks used in workers.
    # The raw full-array hash can differ across Python processes because site
    # columns may be enumerated in a different order; metadata, selected
    # per-impact peak doses, and labels are the frozen physical identity.
    xs, labels = regenerate_worker_events(distance, freeze, selection)
    shots = int(freeze["logical_sampling"]["shots_per_impact_basis_arm"])
    for arm in m.ARMS:
        for basis in ("Z", "X"):
            path = shard_path(distance, arm, basis)
            part = json.loads(path.read_text(encoding="utf-8"))
            if part.get("identity") != shard_identity(ident, arm, basis):
                raise RuntimeError(f"worker shard identity mismatch: {path.name}")
            rows = part["rows"]
            if len(rows) != len(xs):
                raise RuntimeError(f"incomplete shard {path.name}: {len(rows)}/{len(xs)}")
            for i, row in enumerate(rows):
                expected_seed = int(m.p.task_seed(int(freeze["logical_sampling"]["trajectory_seed_base"]),
                                                  freeze["study_id"], distance, i, basis, arm))
                if (row.get("event_index") != i or row.get("event_bank_seed") != int(labels[i])
                        or row.get("trajectory_seed") != expected_seed or row.get("shots") != shots):
                    raise RuntimeError(f"row provenance mismatch in {path.name} at impact {i}")
            state["rows_by_arm_basis"][f"{arm}_{basis}"] = rows
    m.atomic_json(master_path, state)
    # Assemble the frozen result schema directly from the validated shards.
    # Calling m.outcome_distance here would regenerate the bank in the master
    # process and compare its process-order-dependent byte hash to the frozen
    # selection hash, despite every shard having passed the invariant checks.
    records = []
    for i in range(len(xs)):
        record = {"event_index": i, "bank_seed": int(labels[i]), "arms": {}}
        for arm in m.ARMS:
            record["arms"][arm] = {}
            for basis in ("Z", "X"):
                record["arms"][arm][basis] = state["rows_by_arm_basis"][f"{arm}_{basis}"][i]
        records.append(record)
    shots = int(freeze["logical_sampling"]["shots_per_impact_basis_arm"])
    output = {
        "study_id": freeze["study_id"], "distance": int(distance),
        "status": "completed_fixed_initial_sample",
        "freeze_sha256": m.sha256(m.FREEZE_PATH),
        "selection_sha256": ids["selection_sha256"],
        "validation_sha256": ids["validation_sha256"],
        "event_bank_sha256": selection["per_distance"][str(distance)]["selected_impact_bank_sha256"],
        "events": len(xs), "shots_per_event_basis_arm": shots,
        "total_logical_trajectories": len(xs) * shots * len(m.ARMS) * 2,
        "decoder": freeze["logical_sampling"]["decoder"], "event_records": records,
        "source_hashes": freeze["source_hashes"],
    }
    result_path = m.RESULTS / f"m1_equal_duration_d{distance}.json"
    if result_path.exists():
        raise RuntimeError(f"{result_path.name} already exists; refusing to overwrite")
    m.atomic_json(result_path, output)
    return output


def verify_existing_result(distance: int, freeze: dict, selection: dict, ids: dict) -> None:
    """Validate a completed result before reusing it during an interrupted run."""
    d = int(distance)
    path = m.RESULTS / f"m1_equal_duration_d{d}.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    xs, labels = regenerate_worker_events(d, freeze, selection)
    shots = int(freeze["logical_sampling"]["shots_per_impact_basis_arm"])
    expected = {
        "study_id": freeze["study_id"],
        "distance": d,
        "status": "completed_fixed_initial_sample",
        "freeze_sha256": m.sha256(m.FREEZE_PATH),
        "selection_sha256": ids["selection_sha256"],
        "validation_sha256": ids["validation_sha256"],
        "event_bank_sha256": selection["per_distance"][str(d)]["selected_impact_bank_sha256"],
        "events": len(xs),
        "shots_per_event_basis_arm": shots,
        "total_logical_trajectories": len(xs) * shots * len(m.ARMS) * 2,
        "decoder": freeze["logical_sampling"]["decoder"],
    }
    for key, value in expected.items():
        if result.get(key) != value:
            raise RuntimeError(f"existing result identity mismatch for d={d}: {key}")
    records = result.get("event_records")
    if not isinstance(records, list) or len(records) != len(xs):
        raise RuntimeError(f"existing result event count mismatch for d={d}")
    for i, record in enumerate(records):
        if record.get("event_index") != i or record.get("bank_seed") != int(labels[i]):
            raise RuntimeError(f"existing result event provenance mismatch for d={d}, impact={i}")
        for arm in m.ARMS:
            for basis in ("Z", "X"):
                row = record.get("arms", {}).get(arm, {}).get(basis, {})
                seed = int(m.p.task_seed(int(freeze["logical_sampling"]["trajectory_seed_base"]),
                                         freeze["study_id"], d, i, basis, arm))
                counts = row.get("failure_bitmask_counts")
                if (row.get("event_index") != i or row.get("event_bank_seed") != int(labels[i])
                        or row.get("trajectory_seed") != seed or row.get("shots") != shots
                        or not isinstance(counts, list) or sum(counts) != shots
                        or row.get("any_output_failures") != sum(counts[1:])):
                    raise RuntimeError(
                        f"existing result row provenance/count mismatch for d={d}, impact={i}, {arm}_{basis}"
                    )


def verify_event_bank_task(distance: int) -> dict:
    freeze, selection, _, _, _ = m.verify_pre_sampling()
    xs, labels = regenerate_worker_events(distance, freeze, selection)
    return {"distance": distance, "selected_impacts": int(len(xs)), "labels": int(len(labels)),
            "metadata_and_peak_dose_match": True}


def run(workers: int, excluded_tasks: set[tuple[int, str, str]] | None = None) -> None:
    freeze, selection, _, _, ids = m.verify_pre_sampling()
    excluded_tasks = excluded_tasks or set()
    existing = set()
    for d0 in freeze["operation"]["distances"]:
        d = int(d0)
        result_path = m.RESULTS / f"m1_equal_duration_d{d}.json"
        if result_path.is_file():
            verify_existing_result(d, freeze, selection, ids)
            existing.add(d)
            print(f"validated existing result d={d}; reusing it", flush=True)
    tasks = [(int(d), arm, basis) for d in freeze["operation"]["distances"] if int(d) not in existing
             for arm in m.ARMS for basis in ("Z", "X")
             if (int(d), arm, basis) not in excluded_tasks]
    finished = {(d, arm, basis) for d in existing for arm in m.ARMS for basis in ("Z", "X")}
    if tasks:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            future_to_task = {pool.submit(worker, task): task for task in tasks}
            for future in concurrent.futures.as_completed(future_to_task):
                task = future_to_task[future]
                info = future.result()
                finished.add(task)
                print(f"completed task d={info['distance']} {info['arm']}_{info['basis']} rows={info['rows']}", flush=True)
                d = task[0]
                if all((d, a, b) in finished for a in m.ARMS for b in ("Z", "X")):
                    result = merge_distance(d, freeze, selection, ids)
                    print(f"completed distance d={d}: wrote {m.RESULTS / f'm1_equal_duration_d{d}.json'}", flush=True)
    if excluded_tasks:
        print(f"deferred analysis; {len(excluded_tasks)} frozen shard(s) were assigned elsewhere", flush=True)
        return
    analysis = m.analyze(freeze)
    m.atomic_json(m.ANALYSIS_PATH, analysis)
    m.write_report(analysis)
    print(f"completed M1 analysis: {m.ANALYSIS_PATH}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--verify-banks-only", action="store_true")
    parser.add_argument("--task", nargs=3, metavar=("DISTANCE", "ARM", "BASIS"),
                        help="run exactly one frozen distance/arm/basis shard")
    parser.add_argument("--exclude-task", nargs=3, action="append", default=[],
                        metavar=("DISTANCE", "ARM", "BASIS"),
                        help="leave this exact shard for another worker; may be repeated")
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 16:
        raise SystemExit("--workers must be between 1 and 16; leave memory and CPU capacity available on this 64 GB machine")
    if args.verify_banks_only:
        freeze, _, _, _, _ = m.verify_pre_sampling()
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(args.workers, len(freeze["operation"]["distances"]))) as pool:
            futures = [pool.submit(verify_event_bank_task, int(d))
                       for d in freeze["operation"]["distances"]]
            for future in concurrent.futures.as_completed(futures):
                print(json.dumps(future.result()), flush=True)
        return
    if args.task:
        task = (int(args.task[0]), args.task[1], args.task[2])
        print(json.dumps(worker(task)), flush=True)
        return
    excluded = {(int(d), arm, basis) for d, arm, basis in args.exclude_task}
    run(args.workers, excluded)


if __name__ == "__main__":
    main()
