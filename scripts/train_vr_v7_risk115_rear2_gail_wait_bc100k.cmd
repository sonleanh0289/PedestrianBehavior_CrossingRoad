@echo off
setlocal
cd /d "%~dp0.."
if not "%~1"=="" if not "%~1"=="--check-only" exit /b 1
python tools\learn_risk115_gail_then_ppo.py config\pedestrian_vr_v7_risk115_rear2_gail_scratch_1m.yaml --stage=gail --wait-transition-bc --run-id=vr_v7_51_risk115_rear2_gail_targeted_bc_wait100k_01 --env="Builds\CrossingVRV7Risk115Rear2\CrossingVRV7Risk115Rear2.exe" --no-graphics --torch-device=cuda --base-port=5539 --seed=24680 %1
exit /b %errorlevel%
