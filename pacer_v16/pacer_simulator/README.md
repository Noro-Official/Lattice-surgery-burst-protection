# PACER burst simulator (pinned December 2026 release)

This folder holds the simulator behind the hold-the-merge studies in
"Holding a lattice-surgery merge restores error suppression under radiation
bursts" (E. Kim, 2026). It is the exact code that produced the December
pre-registered results (R2, BQ1P, D13P, DSC, P4) at background `p = 1e-3`.

## What is here

| Path | Role |
|---|---|
| `experiments/pacer_timing/` | Study drivers and the freeze files whose SHA-256 hashes were published before each run (branch `prereg-hashes`). Files are byte-identical to the frozen versions. |
| `experiments/pacer_p1/` | `p1core.py`: impact sampling, phonon-transport dose model, burst channels, trajectory sampling and decoders (PyMatching). `calc.py`: helper calculations. `config.json`: device contract. |
| `waveguide/src/` | The pinned modules from the Waveguide repository at commit `9848047e` that build the lattice-surgery CNOT circuits (Stim), the readout model and the fast calibrated channel tables, plus the modules they import. |
| `waveguide/configs/`, `waveguide/data/reports/` | The calibration config and report that the channel model reads. |
| `simulation/scripts/` | The CNOT workload definition imported by `p1core`. |
| `pinned_env.py` | Sets up paths and checks every pinned file against its freeze hash. |
| `reproduce_impact.py` | Re-runs one impact of the dose-matched study (MB) and prints it next to the published counts. |
| `*.bat` | The launchers used for each study on the author's machine. |

## Run

```bash
pip install "numpy>=1.26" "scipy>=1.11" "stim>=1.13" "pymatching>=2.0"
cd pacer_simulator
python reproduce_impact.py 9 63      # heaviest d=9 impact; about 10 minutes the first time
```

`reproduce_impact.py` reads the dose-matched selection and per-impact counts
(`p4_mb_selection.json`, `p4_mb_d<D>.json`); copy them from
`pacer_timing_2026-12/results/` into `experiments/pacer_timing/results/`.

The first run builds and caches the circuits (about eight minutes at d=9).
Full studies run through the drivers, for example
`python experiments/pacer_timing/p4_flagship_studies.py --study mb --mode outcomes --distance 9`
after `import pinned_env; pinned_env.activate("P4_MB_FREEZE.json")` has set up paths
(the `.bat` files show each study's sequence).

## What differs from the author's machine

The drivers checked two things a public copy cannot contain: that a local
Waveguide checkout sat at commit `9848047e`, and the hash of a private
December archive. `pinned_env.py` replaces both checks with a direct check of
what they protected: each pinned source file is hashed and must match the
freeze. Readout tables (`.npz`) are rebuilt on first use; their byte hashes
depend on the machine that wrote them, so rebuilt tables are reported as
unchecked.

## Reproduction check (10 December 2026)

On a Linux machine with Python 3.13, NumPy 2.5, Stim 1.16 and PyMatching 2.4
(the studies ran on Windows), all pinned files matched their freeze hashes and
the regenerated impact pool matched the selection's median peak dose to 16
digits, but not bit for bit. Re-running published impacts gave counts that
agree within sampling noise rather than exactly:

| d=9 impact | published normal / hold | re-run normal / hold |
|---|---|---|
| index 63 (heaviest) | 1,258 / 209 | 1,308 / 216 |
| index 59 | 828 / 75 | 814 / 80 |
| index 0 | 6 / 22 | 7 / 23 |

Exact reproduction needs the author's readout tables and library versions;
the statistical claims of the paper rest on impact-level bootstrap intervals,
which these differences do not approach.

## Scope

The earlier campaign (S9 to S23, background `3e-4`) used `s23/s20_run.py`
with an earlier copy of `p1core`, which is not part of this release. Its
results are supporting evidence in the paper's appendix.

License: MIT (see `LICENSE`).
