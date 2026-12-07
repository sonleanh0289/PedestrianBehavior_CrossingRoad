@echo off
setlocal
cd /d "%~dp0.."
python tools\test_risk115_benchmark100.py %*
exit /b %errorlevel%
