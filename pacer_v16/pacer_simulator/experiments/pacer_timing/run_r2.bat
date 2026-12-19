@echo off
REM R2 pipeline closure. Run from experiments\pacer_timing in the PACER workspace (same place as B1).
cd /d "%~dp0"
for %%A in (plateau_bg1e3 onset_bg3e4 plateau_bg3e4) do (
  python r2_pipeline_closure.py --arm %%A --mode predict || goto :fail
  python r2_pipeline_closure.py --arm %%A --mode outcomes || goto :fail
)
python r2_pipeline_closure.py --mode summary || goto :fail
echo R2 finished.
pause
exit /b 0
:fail
echo R2 stopped with an error. Nothing was overwritten.
pause
exit /b 1
