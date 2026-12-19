@echo off
REM B1 bridge check. Run from experiments\pacer_timing with the pinned Waveguide 9848047 checkout, as for F1.
cd /d "%~dp0"
python b1_s20_bank_bridge.py --mode predict || goto :fail
python b1_s20_bank_bridge.py --mode outcomes || goto :fail
echo B1 finished.
pause
exit /b 0
:fail
echo B1 stopped with an error.
pause
exit /b 1
