@echo off
REM Plateau follow-ups (BQ1P, then D13P). Run from experiments\pacer_timing in the PACER workspace (same place as B1/R2).
REM D13P builds four d=13 decoder models first (roughly 10 minutes each).
cd /d "%~dp0"
for %%S in (bq1p d13p) do (
  python p2_plateau_studies.py --study %%S --mode predict || goto :fail
  python p2_plateau_studies.py --study %%S --mode outcomes || goto :fail
)
echo Plateau follow-ups finished.
pause
exit /b 0
:fail
echo Stopped with an error. Nothing was overwritten.
pause
exit /b 1
