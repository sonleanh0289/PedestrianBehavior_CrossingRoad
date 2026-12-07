@echo off
setlocal
cd /d "%~dp0.."
set "SIDEWALK_RUN=vr_v7_risk115_sidewalk_bc200k_01"
set "SIDEWALK_ROOT=results"
if /i "%~1"=="--smoke-test" (
  set "SIDEWALK_RUN=risk115_sidewalk_bc_smoke_01"
  set "SIDEWALK_ROOT=TestResults\Risk115SidewalkBC"
)
python tools\learn_risk115_sidewalk_bc.py config\pedestrian_vr_v7_risk115_sidewalk_bc200k.yaml --run-id=%SIDEWALK_RUN% --results-dir="%SIDEWALK_ROOT%" --env="Builds\CrossingVRV7Risk115Rear2\CrossingVRV7Risk115Rear2.exe" --no-graphics --torch-device=cuda --base-port=5564 --seed=24680 %*
exit /b %ERRORLEVEL%
