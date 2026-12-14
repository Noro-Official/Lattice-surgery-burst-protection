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
