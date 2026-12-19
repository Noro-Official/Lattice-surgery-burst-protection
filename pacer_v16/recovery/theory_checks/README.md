Numerical checks for the seam-fault theory (Sec. VI, Supplementary Notes 8-9).
Run each script from this folder; scripts that need the exact decoder import it from ../model.

- verify_thms.py, verify2.py : window law, Theorem (adaptive stopping) finite-m table, Proposition (half-damage) closed form
- check_genie.py             : brute-force enumeration of the two-track block bounds of the refresh-genie converse
- constants.py               : window-decoder constants kappa_m
- bounds_num.py -> genie.out : numerical refresh-genie converse at p=0.05, eps=0.02
- ach_num.py                 : window-decoder hold by Monte Carlo (n_win in Table S)
- scramble_scan.py, jobs2.txt -> grid2.out : exact-ML holds (fflayer.py), all 33 points
- make_table.py, make_fig.py : Table S (tab_scr.tex) and Fig. scaling.pdf
