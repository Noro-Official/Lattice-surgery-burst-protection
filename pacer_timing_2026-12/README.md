# Holding a lattice-surgery merge during burst errors: preregistered runs, December 2026

Eric Kim. Independent research; not affiliated with any lab.

This folder holds the frozen settings, run drivers and outputs for seven simulation studies of one question: when a
burst of correlated errors hits during a lattice-surgery CNOT, should the ZZ merge be held open for 50 extra rounds?
Each freeze file and driver was hashed and its SHA-256 published on this repository's `prereg-hashes` branch
(`prereg/PUBLIC_HASHES.md`) before any outcome was sampled. `SHA256SUMS.txt` here lets you check the files against
that record.

## Results (hold/base logical failure ratio, paired 95% event-bootstrap interval)

All runs: SI1000-style circuit noise, D0C correlated matching that is not told about the burst, P1 phonon-transport
burst model with an exponential T1-like decay and a declared dephasing tail q_phi, burst onset one round before the
ZZ merge starts.

| Study | Setting | Result |
|---|---|---|
| R2 (closure) | d=9, tau 30, q_phi 0.02, S20 events, plateau burst, p=1e-3 | **0.41 [0.24, 0.70]** |
| R2 (closure) | same, p=3e-4 (the original S20 contract) | 0.19 [0.08, 0.42], reproduces S20's 0.276 |
| D13P | d=13, tau 30, q_phi 0.02, fresh events, plateau burst, p=1e-3 | **0.25 [0.12, 0.57]** |
| D13P | d=13, q_phi 0.05 | 0.86 [0.54, 1.33], unresolved |
| DSC | d=11, tau 30, q_phi 0.02, fresh events, plateau burst, p=1e-3 | **0.19 [0.11, 0.41]** |
| DSC | d=15, same cell, fresh events, 20,000 shots per event/basis/action | **0.012 [0.005, 0.054]** (1,010 base vs 12 hold failures) |
| DSC trend | log-ratio slope over d = 9, 11, 13, 15 (frozen rule: GROWS only if interval < 0) | **GROWS**: -0.52 [-0.67, -0.27] per unit distance |
| BQ1P | d=9, recovery 21 / 36 rounds (from arXiv:2402.04245), q_phi 0 to 0.02, p=1e-3 | 0.15 to 0.49, all six cells below 1 |
| BQ1 | as BQ1P with a burst about 3x weaker (onset-round amplitude) | 0.73 to 1.98, no benefit |
| B1 / F1 | d=9 with the weaker burst | harm (1.57; 2.30 on 256 fresh events) |

Main reading: holding the merge helps when the burst reaches the phonon model's plateau strength, at both background
levels tested, and stops helping for bursts about three times weaker or with burst dephasing of about 0.05 per round.

Distance scaling (DSC): in the headline cell the benefit grows with code distance under the frozen trend test. Two
caveats: each distance uses its own event bank, so distance and bank are confounded (the d=15 bank has a higher
base failure rate than d=13's), and the d=9 and d=13 outcomes were known when the trend test was designed; only the
d=11 and d=15 runs were sampled after it was frozen.

## An amendment, stated plainly

F1's frozen rule said to remove the earlier S20 d=9 benefit claim if F1 failed to reproduce it. F1 did fail, but B1
and a code comparison then showed that F1's runner read the burst at the first round of its ramp rather than at its
plateau (as S20's freeze specifies), and used background 1e-3 rather than 3e-4. R2 tested both differences and
reproduced S20 under its own contract. F1 therefore stands as a result about weaker bursts; it did not test S20's
model. This amendment is dated 2026-12-08 and was written after the R2 outcomes.

## Files

- `*_FREEZE.json`: frozen settings, hypotheses and decision rules, one per study.
- `*.py`: study drivers and the pinned grid runner (`s20_grid_validation.py`, `s20_crossover_followup.py`,
  `finite_distance_crossover.py`). The simulator they call (Waveguide, `src/analysis/*`) and the P1 burst model
  (`p1core.py`) are not public yet; their hashes are recorded in each freeze. Paths such as `C:\Users\admin\...` in
  `finite_distance_crossover.py` are the author's machine; the file is unchanged so that its hash still matches.
- `results/*_prediction.json`: theory-proxy predictions written before sampling. The proxy's magnitudes were off by
  factors of 10 to 100 and are not used for any claim.
- `results/*.json`: per-event failure counts for every basis, action and cell, with trajectory seeds.

Limits: simulator results only; not hardware validation. q_phi and the burst model are declared parameters.


## P4 stress tests (added 10 December 2026)

Freezes `P4_QC`, `P4_TI9`, `P4_AMP`, `P4_MB`, driver `p4_flagship_studies.py` (v2, sha256 aa05b5c5...) and
`run_p4.bat`. Hashes were published on `prereg-hashes` before any outcome (commits 386c84f, amendment v2 5e17aad).
Results are in `results/p4_*.json`; `P4_RESULTS_SHA256SUMS.txt` lists their hashes, and `P4_RESULTS_SUMMARY.md` and
`P4_EXECUTION_NOTE.md` describe the run. The dose-matched distance study (MB) is the basis of Fig. 2a of the paper;
`../pacer_simulator/reproduce_impact.py` re-runs any of its impacts.
