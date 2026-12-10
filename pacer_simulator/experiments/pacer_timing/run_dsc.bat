@echo off
REM Distance scaling (DSC): d=11 then d=15, then the frozen trend test. Run from experiments\pacer_timing in the PACER workspace (same place as R2/P2).
REM Needs results\r2_plateau_bg1e3.json and results\d13p.json already present. d=15 builds new decoder models first and samples 20,000 shots per event, basis and action: expect several hours.
cd /d "%~dp0"
for %%S in (d11s d15s) do (
  python p3_distance_scaling.py --study %%S --mode predict || goto :fail
  python p3_distance_scaling.py --study %%S --mode outcomes || goto :fail
)
python p3_distance_scaling.py --mode trend || goto :fail
echo Distance scaling finished.
pause
exit /b 0
:fail
echo Stopped with an error. Nothing was overwritten.
pause
exit /b 1
