@echo off
REM P4 flagship-strengthening studies (frozen 2026-12-09). Run from experiments\pacer_timing in the PACER workspace,
REM the same place as run_dsc.bat. Order = priority. Each step refuses to overwrite a finished result and resumes
REM from its checkpoint in cache\ if interrupted, so you can stop and re-run this file at any time.
REM Rough cost relative to DSC d15 (several hours): QC ~1x, TI9 ~0.5x (plus oracle decoder builds), AMP ~1x, MB ~2x.
cd /d "%~dp0"
python p4_flagship_studies.py --study ti9 --mode smoke || goto :fail
if not exist results\p4_qc.json python p4_flagship_studies.py --study qc --mode outcomes || goto :fail
if not exist results\p4_ti9_calibration.json python p4_flagship_studies.py --study ti9 --mode calibrate || goto :fail
if not exist results\p4_ti9.json python p4_flagship_studies.py --study ti9 --mode outcomes || goto :fail
if not exist results\p4_amp.json python p4_flagship_studies.py --study amp --mode outcomes || goto :fail
if not exist results\p4_mb_selection.json python p4_flagship_studies.py --study mb --mode select || goto :fail
for %%D in (9 11 13 15) do (
  if not exist results\p4_mb_d%%D.json python p4_flagship_studies.py --study mb --mode outcomes --distance %%D || goto :fail
)
if not exist results\p4_mb_trend.json python p4_flagship_studies.py --study mb --mode trend || goto :fail
echo P4 studies finished. Send results\p4_*.json.
pause
exit /b 0
:fail
echo Stopped with an error. Nothing finished was overwritten; re-run to resume.
pause
exit /b 1
