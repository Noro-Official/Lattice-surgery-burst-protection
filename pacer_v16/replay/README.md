# Replaying the V14 tests

Use the public Noro-Official/Lattice-surgery-burst-protection checkout at f2a3c860c487cf09378482c93a987d06c40d578c including the experiment banks and calibration files. From this directory set P to its absolute pacer_simulator directory. Use a clean environment. The local run used Python 3.9.6, NumPy 2.0.2, SciPy 1.13.1, Stim 1.15.0 and PyMatching 2.4.0. To accommodate Python 3.9 the temporary simulator copy bypassed the optional physics package reexports with an empty waveguide/src/physics/__init__.py and deferred type annotations in rings.py. Prefer Python 3.11 with the original package. All nine frozen model files matched hashes. Simulator random streams can vary across machines and versions. The external checkout is required to regenerate trajectories.

    export T="$P/experiments/pacer_timing"
    export PYTHONPATH="$P/waveguide:$P/experiments/pacer_p1:$T"
    export M="$T"
    shasum -a 256 -c freeze.sha
    python3 stats.py

The final command uses only the saved confirmation samples and requires NumPy and SciPy. It prints the uncapped and capped oracle means, simultaneous C lower limit, observed B failures, B upper limit and conservative ratio. Seeds and decisions are in confirm.txt. These local timestamped specifications are not third-party preregistrations. After the exploratory runs the selected impact was fixed and fresh randomness was used.

Run each command in a separate process. Redirect outputs to new filenames to preserve the original logs. The confirmation scripts recreate the risk array in place, so use a working copy.

    python3 new.py
    python3 parity.py
    python3 check.py new
    python3 check.py parity
    python3 pilot.py
    python3 quiet.py
    ARM=B python3 fresh.py
    ARM=C python3 fresh.py
    python3 oraclefresh.py
    python3 confirmC.py
    ARM=B python3 confirmB.py
    python3 cross.py

new and parity logs list distance, held errors, one-sided upper limit and split floor. check.py verifies the split paths. pilot.log and B/C.log list arm, waveform 0 through 3 (W1, W2, W3 peak, W3 integral), zero-based index and errors. The extra B W1 columns in pilot.log are deletion, endpoint XOR and pair XOR. quiet.log starts with batch number then the same four views. cb.log holds the confirmation B row and cc.log the C oracle summary. cross.py enumerates the same risks in log space and checks the saved vector. oracle.py and floor14.py are exploratory M1 diagnostics. The latter uses a symmetric subchannel common to both input states after composing the pre-MR background flip and classical readout, with a residual input-dependent flip before it. It is weak and was not used for confirmation.

    python3 native.py
    python3 qp14.py
    python3 audit.py

Only index 0 per bank is included in W4 diagnostics. Native arrays hold times, normalized source rate, site IDs, unit-source integral and reference. Channel arrays hold cycle centers, relaxation and excitation rates, Pauli probabilities and readout adapter outputs. The native trace runs to 430 microseconds. Channel sampling covers the longest schedule from onset through the final row. Full-bank convergence, adapter review, schedule flow verification for W4 and outcome authorization under the frozen protocol remain outstanding. Do not count channel diagnostics as logical performance.

events.csv columns are acquisition ID, first anchor in 100 microsecond cycles, baseline, early, intermediate and late target ground fractions. Run python3 exp.py ROOT on the original packed archive with ROOT/tmp/mcewen_main_complete/members.tsv mapping member names to packed little-endian uint32 files and ROOT/output/PACER_MCEWEN_MAIN_SPATIAL_20261122/burst_windows.csv as supplied here. Bit 0 is the target. The raw multi-gigabyte archive is excluded. The following analysis runs directly from events.csv.

    python3 recovery.py
