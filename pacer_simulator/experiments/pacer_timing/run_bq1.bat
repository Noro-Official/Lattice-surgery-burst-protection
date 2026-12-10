@echo off
REM BQ1 BAQIS-parameter scenario. Run from experiments\pacer_timing in the PACER workspace, after B1.
cd /d "%~dp0"
python bq1_baqis_scenario.py --mode predict || goto :fail
python bq1_baqis_scenario.py --mode outcomes || goto :fail
echo BQ1 finished.
pause
exit /b 0
:fail
echo BQ1 stopped with an error. Nothing was overwritten.
pause
exit /b 1
