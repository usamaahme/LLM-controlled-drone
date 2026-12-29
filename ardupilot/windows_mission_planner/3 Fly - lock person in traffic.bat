@echo off
title LLM Drone console
cd /d "%~dp0"
set "PY=%USERPROFILE%\Miniconda3\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" drone_follow_ap.py --clip clips\traffic_intersection.mp4 --obstacles --mission "Take off;Lock the person;Stop following;Return home"
pause
