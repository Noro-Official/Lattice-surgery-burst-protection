# Recovery-time analysis (V15, "How long the merge must stay open")

Circuit runs use the public simulator at commit f2a3c860c487cf09378482c93a987d06c40d578c
(pacer_simulator; hash of pacer_cnot_surgery.py checked against M1_EQUAL_DURATION_FREEZE.json).
Set the environment as follows, with P pointing at a checkout of pacer_simulator:

    export T=$P/experiments/pacer_timing M=$P/experiments/pacer_timing
    export PYTHONPATH=$P/waveguide:$P/experiments/pacer_p1:$P/experiments/pacer_timing

- circuit/hold.py      d H shots seed q0 [tau] [arm]  held (B) or split (C) arm, T6 channel, V14 background matcher
- circuit/hold_t2.py   same, matcher built with the T6 channel (informed)
- circuit/burst_hold.py  d H shots arms   W1 waveform on the 256 selected M1 impacts (T7 inputs), B and C arms
- circuit/p_seam.py    seam pair-fault and report-flip rates from the detector error model
- model/fflayer.py     exact free-fermion forward filter (isolated model with seam faults)
- model/v14circ_ml*.py exact-ML predictions at the circuit's rates; outputs are "H:soft/hard"
- counts/              per-cell outputs from the ARM machine
- PREDICTION_LOG.md    timestamped predictions, blinding notes and disclosed departures
- recovery_plots.py    Fig. 4

- counts_x86/ALL_ROWS_win-x86.txt  all 2,772 rows from the x86 machine (burst bank, T6 holds,
  seam-quiet and informed cells, stopping grid). The first field names the run type. Seam rows
  carry scale (seam-band noise), set (row/band) and inf (1 = informed matcher).
- x86/                 the x86 versions of the drivers, the rate extraction (pseam.py), the runner and the aggregator
- x86/SHA256SUMS.txt   checksums for every x86 file, as sent; verify with
  shasum -a 256 -c after converting the two spaces format if needed
- model/seamstop.py    exact forward filter with seam pair faults for the stopping results (Table IV)
- model/seamstop_rb_results.txt  its outputs (Rao-Blackwellised loss)
Stim's seeded sampling depends on CPU architecture: ARM reproduces the V14 logs exactly,
x86 reproduces them statistically.
