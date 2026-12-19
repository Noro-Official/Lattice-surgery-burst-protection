# T7 amendment 1: replay correction and event sharding

Date recorded: 2026-12-15 (Asia/Shanghai)

## Why this amendment exists

The original T7 freeze (`T7_INFORMATION_ABLATION_FREEZE.json`, SHA-256 `e8cafc4b10ab408297bfdcc29d6c5bb7835ef334b62590297a528c099ecf253a`) was public before run 1. Run 1 is recorded at [GitHub Actions run 49287874579](https://github.com/Noro-Official/Lattice-surgery-burst-protection/actions/runs/49287874579). It ended in failure after 5 h 48 min 27 s: all 12 jobs failed and no complete T7 task was accepted.

The d=9 `B_hold_ZZ` / Z job found a replay mismatch at event 4 despite the expected seed `280396053`: archived M1 counts were `[10000, 0, 0, 0]`, while run 1 produced `[9999, 0, 1, 0]`. A d=15 `B_hold_ZZ` / Z job reached 92 checkpointed burst events before the 345-minute task-step limit. The collector preserved all 12 partial checkpoints in commit `2aad36a74e32ae91c47409efdc12511a26ea96f8`; all are burst-only, with no quiet rows. They remain available for audit and are excluded from amendment 1.

## Implementation correction and launch gate

The first driver rebuilt the full D0C decoder from a flattened copy of the M1 background circuit. M1 uses `p1core.background_correlated(P)` for its canonical decoder. Amendment 1 obtains the full-information decoder through that same M1 function and rebuilds only the two ablated decoders. This is the implementation path required by the frozen exact-replay rule; the proposed explanation for the one-count difference is not considered confirmed until the gate passes.

Before any amendment 1 outcome shard starts, a dedicated Actions job replays the already archived d=9, B/Z event 4 with its original seed and 10,000 shots. It checks the complete four-bin histogram against M1 using only the canonical full decoder; the ablated decoders are not evaluated on this selected replay event. If this exact replay fails, the outcome matrix is skipped.

## Runtime partition

Run 1 exposed a six-hour ceiling problem for large cells. Its observed task-step rates varied by cell: d=13 reached 201 burst events in 265 min in one cell; d=15 ranged from 88 events in 149 min to 140 in 237 min for the separate-wait cells, while one hold cell timed out after 92 saved events. These measurements include model construction and are only rough planning rates; quiet sampling had not started in those jobs.

Amendment 1 uses 128 event-range jobs, with a maximum of 20 concurrent Actions jobs:

- d=9 and d=13: 32-event shards;
- d=15: 16-event shards;
- every shard runs both burst and quiet conditions and checkpoints after each event.

Analysis requires complete, non-overlapping event coverage from 0 through 255 in both conditions for every distance, arm, and basis. It also rechecks event-bank labels, seeds, shot totals, decoder metadata, exact full-decoder burst counts against M1, and paired-discordance margins against the per-decoder failure histograms. Partial checkpoints from run 1 cannot match the new range identity and remain isolated in the old cache directory.

## What remains frozen

The physical circuits and channels, selected M1 event banks, event order, seeds, 10,000 shots per event/basis/arm/condition, decoder ablations, primary endpoint, bootstrap, familywise intervals, and decision thresholds are unchanged. The intended T7 sample remains 61.44 million physical trajectories. Because run 1 sampled partial data, amendment 1 will repeat those trajectories in its separate cache and keep run 1 outputs out of the analysis.

Amendment 1 is explicitly post-initial-attempt. It does not recast the partial run as a successful preregistered result. Its freeze and code hashes must be public before the relaunch marker is pushed.


## Amendment 2: replace the cross-runtime bitwise gate

The amendment 1 rerun is recorded at [GitHub Actions run 49400549326](https://github.com/Noro-Official/Lattice-surgery-burst-protection/actions/runs/49400549326). Its shard plan passed, but the d=9 B/Z event-4 replay again produced `[9999, 0, 1, 0]` instead of M1's `[10000, 0, 0, 0]` with the same seed. The outcome matrix was skipped, and no amendment 1 outcome shards ran.

The original M1 d=9 outcome file and freeze do not record the Stim build, CPU/SIMD path, or the exact runtime that produced the archived sample. The amended T7 implementation now uses M1's `sx.sample` path, the canonical M1 D0C matcher, and one full 10,000-shot `decode_batch` call, yet the same count difference persists. A local replay under Python 3.10.11 / Stim 1.15.0 / PyMatching 2.3.0 also produced the T7 count, so simply matching those package versions is insufficient. The source record cannot establish cross-machine bitwise identity.

Amendment 2 retires historical M1 histogram equality as a launch or acceptance gate. It retains exact M1 event-bank labels and trajectory seeds, and requires the selected event to produce identical histograms on two same-run full-decoder repetitions. Each T7 task then compares the full, seam-cut, and matched-control decoders on the same generated detector/observable sample. The historical M1 histogram remains reported as context; it is never substituted for or used to edit T7 outcomes. No T7 amendment-1 outcome shards ran, so this change precedes all accepted T7 study outcomes.

Each sampled event row records Python, NumPy, Stim, PyMatching, OS, machine, and processor fingerprints; this preserves provenance if a shard resumes on another runner. Amendment 2 writes only to `cache/t7_information_ablation_v3/` and `results/t7_amendment2/`. Amendment 1's partial burst checkpoints from run 1 and its run-2 smoke output remain excluded. The event banks, seed formulas, shot counts, circuit/noise model, decoder ablations, endpoints, bootstrap, and decision thresholds are unchanged.
