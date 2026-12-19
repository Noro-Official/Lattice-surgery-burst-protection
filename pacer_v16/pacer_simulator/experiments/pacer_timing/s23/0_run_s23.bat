@echo off
REM S23 (see S23_FREEZE.json). 8 workers.
cd /d "%~dp0"
set PY=%USERPROFILE%\miniforge3\python.exe
set P1=%~dp0exp\p1
set BG=0
set FOOT=1.0
set CAP=0
set ANCHOR=unif
set REP0=0
set REPS=1
set TM=0
set ORACLE=0
set MASKS=none
set PROFILE=TWO
set TAU=30
set TAUPHI=1000
set PHISCALE=1
set END=0
set REF=zz
set FPMODEL=
set KEEP=
set PRE=0
set PSTART=-2
set MX=0
echo S23 started %DATE% %TIME% >> s23.log
set PHIQ=0
set BANK=14001401
set MODES=Z
set MZ=0
"%PY%" s20_run.py "%P1%" "%~dp0s23q0_14001401_Z_L0.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0
set BANK=14001401
set MODES=Z
set MZ=19
"%PY%" s20_run.py "%P1%" "%~dp0s23q0_14001401_Z_L10.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0
set BANK=14001401
set MODES=Z
set MZ=29
"%PY%" s20_run.py "%P1%" "%~dp0s23q0_14001401_Z_L20.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0
set BANK=14001401
set MODES=Z
set MZ=44
"%PY%" s20_run.py "%P1%" "%~dp0s23q0_14001401_Z_L35.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0
set BANK=14001401
set MODES=Z
set MZ=59
"%PY%" s20_run.py "%P1%" "%~dp0s23q0_14001401_Z_L50.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0
set BANK=14001401
set MODES=Z
set MZ=89
"%PY%" s20_run.py "%P1%" "%~dp0s23q0_14001401_Z_L80.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0
set BANK=14001401
set MODES=X
set MZ=0
"%PY%" s20_run.py "%P1%" "%~dp0s23q0_14001401_X_L0.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0
set BANK=14001401
set MODES=X
set MZ=19
"%PY%" s20_run.py "%P1%" "%~dp0s23q0_14001401_X_L10.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0
set BANK=14001401
set MODES=X
set MZ=29
"%PY%" s20_run.py "%P1%" "%~dp0s23q0_14001401_X_L20.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0
set BANK=14001401
set MODES=X
set MZ=44
"%PY%" s20_run.py "%P1%" "%~dp0s23q0_14001401_X_L35.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0
set BANK=14001401
set MODES=X
set MZ=59
"%PY%" s20_run.py "%P1%" "%~dp0s23q0_14001401_X_L50.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0
set BANK=14001401
set MODES=X
set MZ=89
"%PY%" s20_run.py "%P1%" "%~dp0s23q0_14001401_X_L80.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0
set BANK=15001501
set MODES=Z
set MZ=0
"%PY%" s20_run.py "%P1%" "%~dp0s23q0_15001501_Z_L0.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0
set BANK=15001501
set MODES=Z
set MZ=19
"%PY%" s20_run.py "%P1%" "%~dp0s23q0_15001501_Z_L10.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0
set BANK=15001501
set MODES=Z
set MZ=29
"%PY%" s20_run.py "%P1%" "%~dp0s23q0_15001501_Z_L20.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0
set BANK=15001501
set MODES=Z
set MZ=44
"%PY%" s20_run.py "%P1%" "%~dp0s23q0_15001501_Z_L35.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0
set BANK=15001501
set MODES=Z
set MZ=59
"%PY%" s20_run.py "%P1%" "%~dp0s23q0_15001501_Z_L50.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0
set BANK=15001501
set MODES=Z
set MZ=89
"%PY%" s20_run.py "%P1%" "%~dp0s23q0_15001501_Z_L80.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0
set BANK=15001501
set MODES=X
set MZ=0
"%PY%" s20_run.py "%P1%" "%~dp0s23q0_15001501_X_L0.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0
set BANK=15001501
set MODES=X
set MZ=19
"%PY%" s20_run.py "%P1%" "%~dp0s23q0_15001501_X_L10.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0
set BANK=15001501
set MODES=X
set MZ=29
"%PY%" s20_run.py "%P1%" "%~dp0s23q0_15001501_X_L20.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0
set BANK=15001501
set MODES=X
set MZ=44
"%PY%" s20_run.py "%P1%" "%~dp0s23q0_15001501_X_L35.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0
set BANK=15001501
set MODES=X
set MZ=59
"%PY%" s20_run.py "%P1%" "%~dp0s23q0_15001501_X_L50.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0
set BANK=15001501
set MODES=X
set MZ=89
"%PY%" s20_run.py "%P1%" "%~dp0s23q0_15001501_X_L80.json" 25000 8 9 >> s23.log 2>&1
echo S23 q0 done %DATE% %TIME% >> s23.log
set PHIQ=0.035
set BANK=14001401
set MODES=Z
set MZ=0
"%PY%" s20_run.py "%P1%" "%~dp0s23q035_14001401_Z_L0.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.035
set BANK=14001401
set MODES=Z
set MZ=19
"%PY%" s20_run.py "%P1%" "%~dp0s23q035_14001401_Z_L10.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.035
set BANK=14001401
set MODES=Z
set MZ=29
"%PY%" s20_run.py "%P1%" "%~dp0s23q035_14001401_Z_L20.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.035
set BANK=14001401
set MODES=Z
set MZ=44
"%PY%" s20_run.py "%P1%" "%~dp0s23q035_14001401_Z_L35.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.035
set BANK=14001401
set MODES=Z
set MZ=59
"%PY%" s20_run.py "%P1%" "%~dp0s23q035_14001401_Z_L50.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.035
set BANK=14001401
set MODES=Z
set MZ=89
"%PY%" s20_run.py "%P1%" "%~dp0s23q035_14001401_Z_L80.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.035
set BANK=14001401
set MODES=X
set MZ=0
"%PY%" s20_run.py "%P1%" "%~dp0s23q035_14001401_X_L0.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.035
set BANK=14001401
set MODES=X
set MZ=19
"%PY%" s20_run.py "%P1%" "%~dp0s23q035_14001401_X_L10.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.035
set BANK=14001401
set MODES=X
set MZ=29
"%PY%" s20_run.py "%P1%" "%~dp0s23q035_14001401_X_L20.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.035
set BANK=14001401
set MODES=X
set MZ=44
"%PY%" s20_run.py "%P1%" "%~dp0s23q035_14001401_X_L35.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.035
set BANK=14001401
set MODES=X
set MZ=59
"%PY%" s20_run.py "%P1%" "%~dp0s23q035_14001401_X_L50.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.035
set BANK=14001401
set MODES=X
set MZ=89
"%PY%" s20_run.py "%P1%" "%~dp0s23q035_14001401_X_L80.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.035
set BANK=15001501
set MODES=Z
set MZ=0
"%PY%" s20_run.py "%P1%" "%~dp0s23q035_15001501_Z_L0.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.035
set BANK=15001501
set MODES=Z
set MZ=19
"%PY%" s20_run.py "%P1%" "%~dp0s23q035_15001501_Z_L10.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.035
set BANK=15001501
set MODES=Z
set MZ=29
"%PY%" s20_run.py "%P1%" "%~dp0s23q035_15001501_Z_L20.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.035
set BANK=15001501
set MODES=Z
set MZ=44
"%PY%" s20_run.py "%P1%" "%~dp0s23q035_15001501_Z_L35.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.035
set BANK=15001501
set MODES=Z
set MZ=59
"%PY%" s20_run.py "%P1%" "%~dp0s23q035_15001501_Z_L50.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.035
set BANK=15001501
set MODES=Z
set MZ=89
"%PY%" s20_run.py "%P1%" "%~dp0s23q035_15001501_Z_L80.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.035
set BANK=15001501
set MODES=X
set MZ=0
"%PY%" s20_run.py "%P1%" "%~dp0s23q035_15001501_X_L0.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.035
set BANK=15001501
set MODES=X
set MZ=19
"%PY%" s20_run.py "%P1%" "%~dp0s23q035_15001501_X_L10.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.035
set BANK=15001501
set MODES=X
set MZ=29
"%PY%" s20_run.py "%P1%" "%~dp0s23q035_15001501_X_L20.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.035
set BANK=15001501
set MODES=X
set MZ=44
"%PY%" s20_run.py "%P1%" "%~dp0s23q035_15001501_X_L35.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.035
set BANK=15001501
set MODES=X
set MZ=59
"%PY%" s20_run.py "%P1%" "%~dp0s23q035_15001501_X_L50.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.035
set BANK=15001501
set MODES=X
set MZ=89
"%PY%" s20_run.py "%P1%" "%~dp0s23q035_15001501_X_L80.json" 25000 8 9 >> s23.log 2>&1
echo S23 q035 done %DATE% %TIME% >> s23.log
set PHIQ=0.05
set BANK=14001401
set MODES=Z
set MZ=0
"%PY%" s20_run.py "%P1%" "%~dp0s23q05_14001401_Z_L0.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.05
set BANK=14001401
set MODES=Z
set MZ=19
"%PY%" s20_run.py "%P1%" "%~dp0s23q05_14001401_Z_L10.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.05
set BANK=14001401
set MODES=Z
set MZ=29
"%PY%" s20_run.py "%P1%" "%~dp0s23q05_14001401_Z_L20.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.05
set BANK=14001401
set MODES=Z
set MZ=44
"%PY%" s20_run.py "%P1%" "%~dp0s23q05_14001401_Z_L35.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.05
set BANK=14001401
set MODES=Z
set MZ=59
"%PY%" s20_run.py "%P1%" "%~dp0s23q05_14001401_Z_L50.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.05
set BANK=14001401
set MODES=Z
set MZ=89
"%PY%" s20_run.py "%P1%" "%~dp0s23q05_14001401_Z_L80.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.05
set BANK=14001401
set MODES=X
set MZ=0
"%PY%" s20_run.py "%P1%" "%~dp0s23q05_14001401_X_L0.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.05
set BANK=14001401
set MODES=X
set MZ=19
"%PY%" s20_run.py "%P1%" "%~dp0s23q05_14001401_X_L10.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.05
set BANK=14001401
set MODES=X
set MZ=29
"%PY%" s20_run.py "%P1%" "%~dp0s23q05_14001401_X_L20.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.05
set BANK=14001401
set MODES=X
set MZ=44
"%PY%" s20_run.py "%P1%" "%~dp0s23q05_14001401_X_L35.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.05
set BANK=14001401
set MODES=X
set MZ=59
"%PY%" s20_run.py "%P1%" "%~dp0s23q05_14001401_X_L50.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.05
set BANK=14001401
set MODES=X
set MZ=89
"%PY%" s20_run.py "%P1%" "%~dp0s23q05_14001401_X_L80.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.05
set BANK=15001501
set MODES=Z
set MZ=0
"%PY%" s20_run.py "%P1%" "%~dp0s23q05_15001501_Z_L0.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.05
set BANK=15001501
set MODES=Z
set MZ=19
"%PY%" s20_run.py "%P1%" "%~dp0s23q05_15001501_Z_L10.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.05
set BANK=15001501
set MODES=Z
set MZ=29
"%PY%" s20_run.py "%P1%" "%~dp0s23q05_15001501_Z_L20.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.05
set BANK=15001501
set MODES=Z
set MZ=44
"%PY%" s20_run.py "%P1%" "%~dp0s23q05_15001501_Z_L35.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.05
set BANK=15001501
set MODES=Z
set MZ=59
"%PY%" s20_run.py "%P1%" "%~dp0s23q05_15001501_Z_L50.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.05
set BANK=15001501
set MODES=Z
set MZ=89
"%PY%" s20_run.py "%P1%" "%~dp0s23q05_15001501_Z_L80.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.05
set BANK=15001501
set MODES=X
set MZ=0
"%PY%" s20_run.py "%P1%" "%~dp0s23q05_15001501_X_L0.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.05
set BANK=15001501
set MODES=X
set MZ=19
"%PY%" s20_run.py "%P1%" "%~dp0s23q05_15001501_X_L10.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.05
set BANK=15001501
set MODES=X
set MZ=29
"%PY%" s20_run.py "%P1%" "%~dp0s23q05_15001501_X_L20.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.05
set BANK=15001501
set MODES=X
set MZ=44
"%PY%" s20_run.py "%P1%" "%~dp0s23q05_15001501_X_L35.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.05
set BANK=15001501
set MODES=X
set MZ=59
"%PY%" s20_run.py "%P1%" "%~dp0s23q05_15001501_X_L50.json" 25000 8 9 >> s23.log 2>&1
set PHIQ=0.05
set BANK=15001501
set MODES=X
set MZ=89
"%PY%" s20_run.py "%P1%" "%~dp0s23q05_15001501_X_L80.json" 25000 8 9 >> s23.log 2>&1
echo S23 q05 done %DATE% %TIME% >> s23.log
echo S23 finished %DATE% %TIME% >> s23.log
