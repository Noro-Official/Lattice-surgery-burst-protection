#!/usr/bin/env python3
"""Public Actions range worker for the frozen M1 campaign.

This module only partitions the frozen per-impact work into independent ranges.
It calls the unchanged M1 model builder, channel constructor, seed derivation,
trajectory sampler, and frozen source checks. A merge writes the existing
parallel-runner shard format, so the local campaign can resume from it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
PACER_ROOT = HERE.parents[1]
sys.path.insert(0, str(PACER_ROOT))
from pinned_env import activate  # noqa: E402

activate("S20_FOLLOWUP_FREEZE.json")
sys.path.insert(0, str(HERE))
import m1_equal_duration as m  # noqa: E402
import m1_equal_duration_parallel as parallel  # noqa: E402
import r2_pipeline_closure as r2  # noqa: E402

SUBSHARD_PROTOCOL = "pacer-m1-actions-impact-range-v1"
DISTANCE = 15
TASKS = (
    ("B_hold_ZZ", "X"),
    ("B_hold_ZZ", "Z"),
    ("C_separate_wait", "X"),
    ("C_separate_wait", "Z"),
)
PREFIX_ROWS = {
    ("B_hold_ZZ", "X"): 86,
    ("B_hold_ZZ", "Z"): 99,
    ("C_separate_wait", "X"): 74,
    ("C_separate_wait", "Z"): 74,
}


def ranges_for_task(arm: str, basis: str) -> tuple[tuple[int, int], ...]:
    """Split only the unsampled suffix into five nearly equal ranges."""
    first = PREFIX_ROWS[(arm, basis)]
    quotient, remainder = divmod(256 - first, 5)
    ranges = []
    start = first
    for chunk in range(5):
        stop = start + quotient + (1 if chunk < remainder else 0)
        ranges.append((start, stop))
        start = stop
    return tuple(ranges)


RANGES_BY_TASK = {task: ranges_for_task(*task) for task in TASKS}


def helper_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def row_identity_ok(row: dict, index: int, label: int, distance: int,
                    arm: str, basis: str, shots: int, freeze: dict) -> bool:
    seed = int(m.p.task_seed(
        int(freeze["logical_sampling"]["trajectory_seed_base"]),
        freeze["study_id"], distance, index, basis, arm,
    ))
    counts = row.get("failure_bitmask_counts")
    return (
        row.get("event_index") == index
        and row.get("event_bank_seed") == int(label)
        and row.get("trajectory_seed") == seed
        and row.get("shots") == shots
        and isinstance(counts, list)
        and len(counts) == 4
        and sum(counts) == shots
        and row.get("any_output_failures") == sum(counts[1:])
    )


def validate_seed_prefix(distance: int, arm: str, basis: str, freeze: dict,
                         selection: dict, ids: dict, xs, labels) -> list[dict]:
    """Validate one pre-existing frozen checkpoint prefix before extending it."""
    path = parallel.shard_path(distance, arm, basis)
    if not path.is_file():
        raise RuntimeError(f"missing frozen M1 d{distance} seed prefix: {path.name}")
    state = json.loads(path.read_text(encoding="utf-8"))
    ident = parallel.checkpoint_identity(freeze, selection, ids, distance)
    expected = parallel.shard_identity(ident, arm, basis)
    if state.get("identity") != expected:
        raise RuntimeError(f"seed prefix identity mismatch: {path.name}")
    rows = state.get("rows")
    expected_rows = PREFIX_ROWS[(arm, basis)]
    if not isinstance(rows, list) or len(rows) not in (expected_rows, 256):
        raise RuntimeError(
            f"seed prefix length mismatch in {path.name}: "
            f"{len(rows) if isinstance(rows, list) else 'invalid'}/"
            f"{expected_rows} (or 256 if already complete)"
        )
    shots = int(freeze["logical_sampling"]["shots_per_impact_basis_arm"])
    for index, row in enumerate(rows):
        if not row_identity_ok(row, index, int(labels[index]), distance, arm, basis, shots, freeze):
            raise RuntimeError(f"seed prefix provenance/count mismatch in {path.name} at impact {index}")
    return rows


def expected_identity(distance: int, arm: str, basis: str,
                      start: int, stop: int, ident: dict) -> dict:
    return {
        "master_checkpoint_identity": ident,
        "arm": arm,
        "basis": basis,
        "execution_shard_protocol": parallel.SHARD_PROTOCOL,
        "subshard_protocol": SUBSHARD_PROTOCOL,
        "event_range": [start, stop],
        "execution_helper_sha256": helper_sha256(),
    }


def run_range(distance: int, arm: str, basis: str, start: int, stop: int) -> dict:
    freeze, selection, _, _, ids = m.verify_pre_sampling()
    if distance != DISTANCE or (arm, basis) not in TASKS:
        raise RuntimeError("this public worker accepts only its four assigned d15 shards")
    xs, labels = parallel.regenerate_worker_events(distance, freeze, selection)
    if not 0 <= start < stop <= len(xs):
        raise RuntimeError(f"invalid event range [{start}, {stop}) for {len(xs)} impacts")
    if (start, stop) not in RANGES_BY_TASK[(arm, basis)]:
        raise RuntimeError(f"range [{start}, {stop}) is not assigned to {arm}_{basis}")
    seed_rows = validate_seed_prefix(distance, arm, basis, freeze, selection, ids, xs, labels)

    ident = parallel.checkpoint_identity(freeze, selection, ids, distance)
    path = (
        m.CACHE / "actions_subshards"
        / f"d{distance}_{arm}_{basis}_{start}_{stop}.json"
    )
    shard_id = expected_identity(distance, arm, basis, start, stop, ident)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        state = json.loads(path.read_text(encoding="utf-8"))
        if state.get("identity") != shard_id:
            raise RuntimeError(f"subshard identity mismatch: {path.name}")
        rows = state.get("rows", [])
    else:
        rows = []
        state = {"identity": shard_id, "rows": rows}
        m.atomic_json(path, state)

    shots = int(freeze["logical_sampling"]["shots_per_impact_basis_arm"])
    if len(rows) > stop - start:
        raise RuntimeError(f"too many rows in {path.name}")
    for offset, row in enumerate(rows):
        index = start + offset
        if not row_identity_ok(row, index, int(labels[index]), distance, arm, basis, shots, freeze):
            raise RuntimeError(f"saved row provenance/count mismatch in {path.name} at impact {index}")
    if len(seed_rows) == len(xs):
        expected_rows = seed_rows[start:stop]
        if rows != expected_rows[:len(rows)]:
            raise RuntimeError(f"range checkpoint conflicts with completed standard shard: {path.name}")
        rows = expected_rows
        state["rows"] = rows
        m.atomic_json(path, state)
        return {"path": str(path), "rows": len(rows), "resumed_from_complete_standard_shard": True}
    if len(rows) == stop - start:
        return {"path": str(path), "rows": len(rows), "resumed_complete": True}

    r2.configure("plateau_bg1e3")
    r2.apply_arm("plateau_bg1e3")
    model = m.prepare_model(distance, arm, basis)
    onset = int(m.arm_schedule(distance, arm)["pre"]) - int(
        freeze["noise_model"]["onset_rounds_before_zz"]
    )
    tau = int(freeze["noise_model"]["relaxation_decay_rounds"])
    q_phi = float(freeze["noise_model"]["q_phi"])

    for index in range(start + len(rows), stop):
        channels = r2.plateau_event_channels(model, xs[index], onset, tau, q_phi)
        seed = m.p.task_seed(
            int(freeze["logical_sampling"]["trajectory_seed_base"]),
            freeze["study_id"], distance, index, basis, arm,
        )
        bins = m.p.run_trajectories(
            model["P"], model["C"], model["FT"], channels, shots, seed,
            decoders=("D0C",),
        )["D0C"]
        row = {
            "event_index": index,
            "event_bank_seed": int(labels[index]),
            "any_output_failures": int(sum(bins[1:])),
            "failure_bitmask_counts": [int(value) for value in bins],
            "shots": shots,
            "trajectory_seed": int(seed),
        }
        if not row_identity_ok(row, index, int(labels[index]), distance, arm, basis, shots, freeze):
            raise RuntimeError(f"new row provenance/count mismatch at impact {index}")
        rows.append(row)
        state["rows"] = rows
        m.atomic_json(path, state)
        if (index + 1) % 8 == 0 or index + 1 == stop:
            print(
                f"checkpointed d{distance} {arm}_{basis} "
                f"events={start}-{index + 1}/{len(xs)}",
                flush=True,
            )

    return {"path": str(path), "rows": len(rows), "resumed_complete": False}


def merge_ranges(directory: Path, distance: int = DISTANCE) -> list[Path]:
    freeze, selection, _, _, ids = m.verify_pre_sampling()
    xs, labels = parallel.regenerate_worker_events(distance, freeze, selection)
    if len(xs) != 256:
        raise RuntimeError(f"frozen M1 event count changed at d={distance}: {len(xs)}")
    shots = int(freeze["logical_sampling"]["shots_per_impact_basis_arm"])
    written: list[Path] = []

    for arm, basis in TASKS:
        ident = parallel.checkpoint_identity(freeze, selection, ids, distance)
        prefix_rows = validate_seed_prefix(distance, arm, basis, freeze, selection, ids, xs, labels)
        if len(prefix_rows) == len(xs):
            written.append(parallel.shard_path(distance, arm, basis))
            print(f"validated already complete d{distance} {arm}_{basis}: {len(prefix_rows)} rows")
            continue
        prefix_len = PREFIX_ROWS[(arm, basis)]
        if len(prefix_rows) != prefix_len:
            raise RuntimeError(f"unexpected seeded prefix length for d{distance} {arm}_{basis}")
        full_rows: list[dict | None] = list(prefix_rows) + [None] * (len(xs) - len(prefix_rows))
        for start, stop in RANGES_BY_TASK[(arm, basis)]:
            source = directory / f"d{distance}_{arm}_{basis}_{start}_{stop}.json"
            if not source.is_file():
                raise RuntimeError(f"missing action subshard {source.name}")
            part = json.loads(source.read_text(encoding="utf-8"))
            if part.get("identity") != expected_identity(
                distance, arm, basis, start, stop, ident
            ):
                raise RuntimeError(f"action subshard identity mismatch: {source.name}")
            rows = part.get("rows")
            if not isinstance(rows, list) or len(rows) != stop - start:
                raise RuntimeError(f"incomplete action subshard {source.name}")
            for offset, row in enumerate(rows):
                index = start + offset
                if full_rows[index] is not None:
                    raise RuntimeError(f"overlapping impact {index} in action subshards")
                if not row_identity_ok(
                    row, index, int(labels[index]), distance, arm, basis, shots, freeze
                ):
                    raise RuntimeError(f"row provenance/count mismatch in {source.name} at {index}")
                full_rows[index] = row

        if any(row is None for row in full_rows):
            raise RuntimeError(f"incomplete merged d{distance} {arm}_{basis} shard")
        dest = parallel.shard_path(distance, arm, basis)
        complete_state = {
            "identity": parallel.shard_identity(ident, arm, basis),
            "rows": full_rows,
        }
        if dest.is_file():
            existing = json.loads(dest.read_text(encoding="utf-8"))
            existing_rows = existing.get("rows", [])
            if existing.get("identity") != complete_state["identity"]:
                raise RuntimeError(f"refusing to replace incompatible shard {dest.name}")
            if len(existing_rows) > len(full_rows) or existing_rows != full_rows[:len(existing_rows)]:
                raise RuntimeError(f"refusing to replace shard with conflicting rows: {dest.name}")
        m.atomic_json(dest, complete_state)
        written.append(dest)
        print(f"validated and merged d{distance} {arm}_{basis}: {len(full_rows)} rows")

    return written


def save_partials(directory: Path, distance: int = DISTANCE) -> list[Path]:
    """Validate and persist any complete or partial range artifacts we received.

    A collector may run after a matrix failure. Missing ranges are expected in
    that case; present ranges are checked against the frozen seed schedule and
    checkpoint identity before being copied to the branch cache. Existing
    branch checkpoints are retained when they contain a longer valid prefix.
    """
    freeze, selection, _, _, ids = m.verify_pre_sampling()
    xs, labels = parallel.regenerate_worker_events(distance, freeze, selection)
    if len(xs) != 256:
        raise RuntimeError(f"frozen M1 event count changed at d={distance}: {len(xs)}")
    shots = int(freeze["logical_sampling"]["shots_per_impact_basis_arm"])
    ident = parallel.checkpoint_identity(freeze, selection, ids, distance)
    target_dir = m.CACHE / "actions_subshards"
    target_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    for arm, basis in TASKS:
        validate_seed_prefix(distance, arm, basis, freeze, selection, ids, xs, labels)

    expected_names = {
        f"d{distance}_{arm}_{basis}_{start}_{stop}.json"
        for arm, basis in TASKS
        for start, stop in RANGES_BY_TASK[(arm, basis)]
    }
    for arm, basis in TASKS:
        for start, stop in RANGES_BY_TASK[(arm, basis)]:
            name = f"d{distance}_{arm}_{basis}_{start}_{stop}.json"
            sources = list(directory.rglob(name)) if directory.is_dir() else []
            if len(sources) > 1:
                raise RuntimeError(f"duplicate action range artifact: {name}")
            if not sources:
                continue

            part = json.loads(sources[0].read_text(encoding="utf-8"))
            expected = expected_identity(distance, arm, basis, start, stop, ident)
            if part.get("identity") != expected:
                raise RuntimeError(f"action subshard identity mismatch: {name}")
            rows = part.get("rows")
            if not isinstance(rows, list) or len(rows) > stop - start:
                raise RuntimeError(f"invalid or overlong partial checkpoint: {name}")
            for offset, row in enumerate(rows):
                index = start + offset
                if not row_identity_ok(
                    row, index, int(labels[index]), distance, arm, basis, shots, freeze
                ):
                    raise RuntimeError(f"row provenance/count mismatch in {name} at impact {index}")

            dest = target_dir / name
            if dest.is_file():
                existing = json.loads(dest.read_text(encoding="utf-8"))
                old_rows = existing.get("rows")
                if existing.get("identity") != expected or not isinstance(old_rows, list):
                    raise RuntimeError(f"branch checkpoint identity mismatch: {name}")
                if len(old_rows) > stop - start:
                    raise RuntimeError(f"branch checkpoint is overlong: {name}")
                for offset, row in enumerate(old_rows):
                    index = start + offset
                    if not row_identity_ok(
                        row, index, int(labels[index]), distance, arm, basis, shots, freeze
                    ):
                        raise RuntimeError(f"branch checkpoint row mismatch in {name} at {index}")
                shared = min(len(rows), len(old_rows))
                if rows[:shared] != old_rows[:shared]:
                    raise RuntimeError(f"conflicting deterministic rows in {name}")
                if len(old_rows) > len(rows):
                    rows = old_rows

            m.atomic_json(dest, {"identity": expected, "rows": rows})
            written.append(dest)

    unknown = sorted(
        p.name for p in directory.rglob("d15_*.json")
        if p.is_file() and p.name not in expected_names
    ) if directory.is_dir() else []
    if unknown:
        raise RuntimeError(f"unexpected d15 range artifacts: {unknown}")
    row_total = sum(
        len(json.loads(path.read_text(encoding="utf-8")).get("rows", []))
        for path in target_dir.glob(f"d{distance}_*.json")
    )
    print(json.dumps({
        "status": "partial_checkpoints_validated_and_saved",
        "files_updated": len(written),
        "saved_rows_across_expected_ranges": row_total,
    }), flush=True)
    return written


def preflight() -> None:
    freeze, selection, _, _, ids = m.verify_pre_sampling()
    xs, labels = parallel.regenerate_worker_events(DISTANCE, freeze, selection)
    if len(xs) != 256 or len(labels) != 256:
        raise RuntimeError("M1 public-runner d15 impact-bank preflight failed")
    for arm, basis in TASKS:
        validate_seed_prefix(DISTANCE, arm, basis, freeze, selection, ids, xs, labels)
    result = {
        "distance": DISTANCE,
        "selected_impacts": len(xs),
        "labels": len(labels),
        "metadata_and_peak_dose_match": True,
        "seed_prefix_rows": {f"{arm}_{basis}": PREFIX_ROWS[(arm, basis)] for arm, basis in TASKS},
    }
    if result.get("metadata_and_peak_dose_match") is not True:
        raise RuntimeError("M1 public-runner event-bank preflight failed")
    print(json.dumps({
        "status": "pre_outcome_preflight_passed",
        "freeze_sha256": m.sha256(m.FREEZE_PATH),
        "source_hashes": freeze["source_hashes"],
        "event_bank": result,
    }), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", nargs=3, metavar=("DISTANCE", "ARM", "BASIS"))
    parser.add_argument("--start", type=int)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--merge-dir", type=Path)
    parser.add_argument("--distance", type=int, default=DISTANCE)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--save-partials", action="store_true")
    args = parser.parse_args()

    if args.preflight_only:
        if args.task or args.start is not None or args.stop is not None or args.merge_dir or args.save_partials:
            raise SystemExit("--preflight-only cannot be combined with a worker task or merge")
        preflight()
        return
    if args.save_partials:
        if args.task or args.start is not None or args.stop is not None or not args.merge_dir:
            raise SystemExit("--save-partials requires --merge-dir and cannot be combined with a worker task")
        save_partials(args.merge_dir, args.distance)
        return
    if args.merge_dir:
        if args.task or args.start is not None or args.stop is not None:
            raise SystemExit("--merge-dir cannot be combined with a worker task")
        merge_ranges(args.merge_dir, args.distance)
        return
    if not args.task or args.start is None or args.stop is None:
        raise SystemExit("provide --task DISTANCE ARM BASIS --start N --stop N")
    distance, arm, basis = int(args.task[0]), args.task[1], args.task[2]
    if distance != DISTANCE or (arm, basis) not in TASKS:
        raise SystemExit("this frozen workflow accepts only its four assigned d15 shards")
    if (args.start, args.stop) not in RANGES_BY_TASK[(arm, basis)]:
        raise SystemExit("range does not match the frozen task-specific action matrix")
    result = run_range(distance, arm, basis, args.start, args.stop)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
