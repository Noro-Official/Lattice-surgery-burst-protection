@echo off
REM F1 severity-stratified replication. Run from experiments\pacer_timing in the PACER workspace.
cd /d "%~dp0"
python f1_severity_replication.py --mode predict || goto :fail
python f1_severity_replication.py --mode strata || goto :fail
python f1_severity_replication.py --mode outcomes || goto :fail
python f1_stratified_analysis.py || goto :fail
echo F1 finished.
pause
exit /b 0
:fail
echo F1 stopped with an error. Nothing was overwritten.
pause
exit /b 1
