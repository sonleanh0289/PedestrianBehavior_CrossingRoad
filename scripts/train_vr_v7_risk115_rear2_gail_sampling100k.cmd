@echo off
setlocal
cd /d "%~dp0.."
set "gailSampleArm=%~1"
if "%gailSampleArm%"=="control" (
  set "gailSampleRun=vr_v7_51_risk115_rear2_gail_control100k_01"
) else if "%gailSampleArm%"=="targeted" (
  set "gailSampleRun=vr_v7_51_risk115_rear2_gail_targeted100k_01"
) else (
  echo Usage: %~nx0 control^|targeted [--check-only]
  exit /b 1
)
if not "%~2"=="" if not "%~2"=="--check-only" exit /b 1
python tools\learn_risk115_gail_then_ppo.py config\pedestrian_vr_v7_risk115_rear2_gail_scratch_1m.yaml --stage=gail --sampling-arm=%gailSampleArm% --run-id=%gailSampleRun% --env="Builds\CrossingVRV7Risk115Rear2\CrossingVRV7Risk115Rear2.exe" --no-graphics --torch-device=cuda --base-port=5538 --seed=24680 %2
exit /b %errorlevel%
