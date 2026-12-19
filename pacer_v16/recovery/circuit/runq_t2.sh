P="${P:?set P to a pacer_simulator checkout}"; export T="$P/experiments/pacer_timing" PYTHONPATH="$P/waveguide:$P/experiments/pacer_p1:$P/experiments/pacer_timing" M="$P/experiments/pacer_timing" OMP_NUM_THREADS=1
xargs -P "$2" -L 1 python3 hold_t2.py < "$1" > "$3" 2>&1
