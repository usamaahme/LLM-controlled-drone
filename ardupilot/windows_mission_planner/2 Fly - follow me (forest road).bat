@echo off
title LLM Drone console
cd /d "%~dp0"
set "PY=%USERPROFILE%\Miniconda3\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" drone_follow_ap.py --clip clips\forest_road.mp4 --mission "Take off;Follow me;Stop following;Return home"
pause
