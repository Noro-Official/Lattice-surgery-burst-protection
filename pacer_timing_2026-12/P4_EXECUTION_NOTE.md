# P4 execution note (2026-12-09)

Execution only: no design, seed, shot count, threshold or decision rule changed. The frozen driver
`p4_flagship_studies.py` (sha256 aa05b5c5…) and the four freezes were never modified.

1. `run_p4.bat` started at 14:49. It ran the TI9 smoke check (passed 14:51), then QC outcomes.
2. At 17:25 the remaining steps were started as parallel, detached chains (`cache/par/p_*.bat`). Each chain ran
   the same commands as `run_p4.bat`, in the same folder, with the same Python (miniforge). The `run_p4.bat`
   wrapper itself (cmd only) was stopped so that it could not start a second TI9 calibration on the same
   checkpoint. Its running QC Python process was not touched and finished normally.
3. **MB d15 sharding.** Rows are seeded by row index alone. `cache/par/p4_shard.py` imports the frozen driver
   unchanged and replaces only the checkpoint loop, so that worker w of 6 computes rows with i mod 6 = w.
   - Before use, this path recomputed MB d9 rows 0, 37 and 63 in a fresh process and matched the finished
     checkpoint bitwise. That check printed those three raw rows.
   - At 18:34 the single MB d15 process was stopped after 6 finished rows (0–5). Only its unfinished
     in-progress row was lost.
   - At 20:55 `cache/par/p4_rebalance.py` stopped shards w3 and w4, keeping their finished rows. It spread the
     13 rows still to do over 6 helper processes, which all exited with code 0.
   - The merge built the identity exactly as `run_mb_outcomes` does and confirmed it matched the base
     checkpoint. Rows 6–63 were each present exactly once, with no conflicts between files. They were appended
     in index order.
   - The frozen driver then ran `--study mb --mode outcomes --distance 15` as usual. It found a complete
     checkpoint and performed only the analysis. `results/p4_mb_d15.json` `event_records` equal the merged
     checkpoint.
4. Timing: QC finished 20:07, MB d15 22:12, MB trend 22:12.
5. Logs: `cache/par/*.log`. Shard files: `cache/par/shards/`. Both are in the run folder, not in this repo.
6. In this repo, `p4_exec/` holds the wrapper scripts, launchers and the rebalance log exactly as they ran.
   They ran from `cache/par/`, so `p4_shard.py` locates the driver two levels up. Hashes of the result files
   are in `P4_RESULTS_SHA256SUMS.txt`.
