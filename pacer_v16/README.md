# PACER V16 research code

This branch preserves the versioned simulator, controller, recovery models, ablation studies and evidence used in the December 2026 revision. Run the commands below from pacer_v16. The paper, typesetting files and raw external device archives are separate. The analyses subdirectories contain code extracted from the historical investigations. The pinned simulator snapshot in this directory is used for the V16 tests.

## Changes and scope

* Section IV and Note 6 now distinguish the M1 equal-time endpoint, two selected M2A confirmations and an unsuccessful uniform-bank separation test. All new circuit comparisons use the second Z bit. Local forecasts were written during iterative analysis, without external timestamp attestation.
* Theorem 9 uses odd windows and majority after independent degradation. A Fourier remainder bound replaces the incompatible old limit. The old three-track numerical branching argument and unproved middle-track extension are removed. Theorem 11 and Note 10 use a new erasure comparison and crossing bound. The fixed-width result concerns fixed deadlines and independent symmetric report noise. It needs independent mathematical review.
* Table IV of V15 shifts to Table V. The isolated-model risks are simulation estimates using an exact decision rule. The blanket accuracy claim is removed. The 30% figure band is a visual reference.
* Note 6 reports matched graphlike distances, quiet and injection controls, impact sensitivity, a negative ordering prediction, positive direction tests on rescaled fields, and two separate controller evaluations.
* Remaining gaps include the population mechanism, historical S22 per-impact outputs, independent device validation, synthesis and end-to-end latency. This package contains zero new hardware measurements. Timing on the McEwen records is too coarse for the proposed gate.

## Fast verification

Run from this directory using Python with NumPy, SciPy, Stim, PyMatching and Matplotlib. The new circuit runs used Python 3.9, NumPy 2.0.2, Stim 1.15.0 and PyMatching 2.4.0.

    python3 verify.py
    python3 controller.py
    python3 traces.py
    (cd replay && python3 stats.py && python3 recovery.py)

verify.py checks 24 small graphs, the M1 counts, a fresh independent bootstrap, the targeted intervals, the corrected paired replay, and the fixed-bank limit. A zero in its last exact-check column means the geometric bound was not used if 2BD >= 1. verify.log, controller.log and traces.log contain the recorded results. The controller is a reference exact state filter. It is exponential in width. The empirical latency cost is illustrative. The held-out split is by acquisition index, not by device.

windows16.csv contains acquisition, anchor cycle, 25 four-witness fractions, then 25 next-block target fractions. To rebuild it, pack the McEwen MAIN archive from https://doi.org/10.6084/m9.figshare.16673851.v1 using pack.py and run python3 traces.py /path/to/packed. The deposited raw data are external. The derived anchor list is replay/burst_windows.csv. See PROTOCOL.md for the earlier retrospective selection.

## Replay from a working copy

    export P="$PWD/pacer_simulator"
    export T="$P/experiments/pacer_timing"
    export M="$T"
    export PYTHONPATH="$P/waveguide:$P/experiments/pacer_p1:$T"
    cd replay
    python3 population.py
    python3 fixed.py
    ARM=B python3 paired_fixed.py
    python3 newC.py
    ARM=CB python3 newBC.py
    python3 bankC.py
    for i in 0 1 2; do START=$i ARM=B python3 bankB.py; done
    ARM=CB python3 dose.py

The C programs overwrite risk arrays in the working copy. Archive output before rerunning. The MIT-licensed local simulator snapshot includes the two Python 3.9 compatibility changes documented in replay/README.md. It supplies dependencies for these new tests, without the entire Git history. Stim output can differ by processor, batch and version. The original simulation papers and archive locations are cited in the manuscript.

The files ending in .log alongside each script record stdout, with bank0 through bank2 for bankB. population rows 0 to 127 are M2A and the rest are M1 in index order. Columns are row number, mean oracle risk, maximum and capped mean. Paired histograms use mask bits 1, 2, 4 for full, deletion and pair failures. The map-0 attempt duplicated the full view and is retained as extension.py and paired.py for tracing only. Use fixed.py and paired_fixed.py. fixed.py prints the previously computed lengths for unchanged views. The mask and distance checks in Note 3 are distinct from matching outcomes.

first.sha uses the original one-line forecast before the correction appended to physical16.txt. The subsequent protocol hashes are corrected.sha, bank.sha, targeted.sha and dose.sha. Hashes record file content, not time. The top-level checksum manifest covers the delivered package.
