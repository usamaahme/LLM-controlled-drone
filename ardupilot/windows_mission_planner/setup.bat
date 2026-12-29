@echo off
title LLM Drone - setup
cd /d "%~dp0"
echo ============================================================
echo  LLM Drone setup: Python packages + Mission Planner
echo ============================================================
set "PY=%USERPROFILE%\Miniconda3\python.exe"
if not exist "%PY%" set "PY=python"
echo Using Python: %PY%
"%PY%" -m pip install --upgrade pip
"%PY%" -m pip install ultralytics pymavlink mss lap opencv-python
if not exist "MissionPlanner\MissionPlanner.exe" (
  echo Downloading Mission Planner from firmware.ardupilot.org ...
  curl.exe -L -o MissionPlanner-latest.zip https://firmware.ardupilot.org/Tools/MissionPlanner/MissionPlanner-latest.zip
  powershell -NoProfile -Command "Expand-Archive -Force MissionPlanner-latest.zip MissionPlanner"
)
if not exist "clips\forest_road.mp4" copy "%USERPROFILE%\Downloads\13947025-hd_1920_1080_30fps.mp4" "clips\forest_road.mp4"
echo Downloading YOLO weights ...
"%PY%" -c "from ultralytics import YOLO; YOLO('yolov8s.pt')"
echo Analysing the clips with YOLO (one time, cached) ...
"%PY%" drone_follow_ap.py --clip clips\forest_road.mp4 --analyse-only
"%PY%" drone_follow_ap.py --clip clips\traffic_intersection.mp4 --obstacles --analyse-only
echo Creating Start menu shortcuts ...
powershell -NoProfile -Command "$d=Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs\LLM Drone'; New-Item -ItemType Directory -Force $d | Out-Null; $w=New-Object -ComObject WScript.Shell; $here=(Get-Location).Path; foreach($p in @(@('LLM Drone Mission Planner','MissionPlanner\MissionPlanner.exe'),@('LLM Drone Fly Follow Me','2 Fly - follow me (forest road).bat'),@('LLM Drone Fly Traffic Lock','3 Fly - lock person in traffic.bat'),@('LLM Drone Type Commands','4 Fly - type your own commands.bat'))){ $s=$w.CreateShortcut((Join-Path $d ($p[0]+'.lnk'))); $s.TargetPath=(Join-Path $here $p[1]); $s.WorkingDirectory=(Split-Path (Join-Path $here $p[1])); $s.Save() }"
echo.
echo ============================================================
echo  SETUP DONE
echo ============================================================
echo done > setup_done.txt
pause
