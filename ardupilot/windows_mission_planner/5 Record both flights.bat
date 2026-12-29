@echo off
title LLM Drone console
cd /d "%~dp0"
set "PY=%USERPROFILE%\Miniconda3\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" drone_follow_ap.py --clip clips\forest_road.mp4 --start-delay 45 --mission "Take off;Follow me;Stop following;Return home"
"%PY%" drone_follow_ap.py --clip clips\traffic_intersection.mp4 --obstacles --start-delay 8 --mission "Take off;Lock the person;Stop following;Return home"
echo done > runs\both_done.txt
