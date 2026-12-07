@echo off
setlocal
cd /d "%~dp0.."
set "stageRisk115=%~1"
if "%stageRisk115%"=="gail" (
  set "configRisk115=config\pedestrian_vr_v7_risk115_rear2_gail_scratch_1m.yaml"
  set "runRisk115=vr_v7_51_risk115_rear2_gail1m_scratch_01"
) else if "%stageRisk115%"=="ppo" (
  set "configRisk115=config\pedestrian_vr_v7_risk115_rear2_ppo_from_gail_1m.yaml"
  set "runRisk115=vr_v7_51_risk115_rear2_gail1m_ppo1m_01"
) else (
  echo Usage: %~nx0 gail^|ppo [--check-only]
  exit /b 1
)
if not "%~2"=="" if not "%~2"=="--check-only" exit /b 1
python tools\learn_risk115_gail_then_ppo.py "%configRisk115%" --stage=%stageRisk115% --run-id=%runRisk115% --env="Builds\CrossingVRV7Risk115Rear2\CrossingVRV7Risk115Rear2.exe" --no-graphics --torch-device=cuda --base-port=5537 --seed=24680 %2
exit /b %errorlevel%
