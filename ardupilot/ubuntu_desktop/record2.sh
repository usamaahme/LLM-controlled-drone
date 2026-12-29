#!/bin/bash
DEMO_DIR=${DEMO_DIR:-$(cd "$(dirname "$0")" && pwd)}; ARDUPILOT=${ARDUPILOT:-$HOME/ardupilot}; MP_DIR=${MP_DIR:-/opt/MissionPlanner}; export DEMO_DIR ARDUPILOT MP_DIR
# usage: record2.sh NAME "camera args" "det args" "c1|c2|c3|c4"
NAME=$1; CAM=$2; DET=$3; IFS='|' read -r C1 C2 C3 C4 <<< "$4"
export DISPLAY=:8 HOME=/root
cd $DEMO_DIR; mkdir -p $DEMO_DIR/recordings
MAIN=""; CLI=""
for w in $(xdotool search --onlyvisible --class xfce4-terminal); do
  x=$(xdotool getwindowgeometry $w | grep Position | sed 's/.*Position: \([0-9]*\),.*/\1/')
  if [ "$x" -gt 600 ]; then MAIN=$w; else CLI=$w; fi
done
echo "MAIN=$MAIN CLI=$CLI"; [ -z "$MAIN" ] || [ -z "$CLI" ] && { echo no terminals; exit 1; }
ty() { xdotool windowactivate --sync "$1"; sleep 0.3; if [ -n "$3" ]; then xdotool key "$3"; sleep 0.5; fi; xdotool type --delay ${4:-55} "$2"; sleep 0.3; xdotool key Return; }
# --- before recording: start ArduPilot SITL and MAVProxy in their tabs
ty $MAIN "cd /tmp/apd8 && $ARDUPILOT/build/sitl/bin/arducopter --model + --defaults $ARDUPILOT/Tools/autotest/default_params/copter.parm -I0 --home -35.363261,149.165230,584,353" alt+2 5
sleep 3
ty $MAIN "mavproxy.py --master tcp:127.0.0.1:5760 --console --map --aircraft drone" alt+3 5
for i in $(seq 1 60); do wmctrl -l | grep -q " Map$" && break; sleep 1; done; sleep 6
ty $MAIN "map follow 1" "" 40
wmctrl -r Console -e 0,838,636,1068,128; wmctrl -r Map -e 0,838,800,1068,272; xdotool mousemove 1919 1079
xdotool windowactivate --sync $MAIN; xdotool key alt+1; sleep 1
# --- recording
ffmpeg -y -loglevel error -f x11grab -framerate 15 -video_size 1920x1080 -i :8 -c:v libx264 -preset ultrafast -crf 22 -pix_fmt yuv420p $DEMO_DIR/recordings/$NAME.mp4 &
FF=$!; sleep 2
ty $MAIN "./detect_live.py --model yolov8n.pt --imgsz 960 $DET" "" 45
sleep 6
ty $CLI "./drone_cli.py $CAM" "" 45
for i in $(seq 1 30); do wmctrl -l | grep -q " detection$" && break; sleep 0.5; done
wmctrl -r detection -e 0,14,20,-1,-1; sleep 4
LOGF=$(ls -t logs/*.jsonl | head -1)
ty $CLI "$C1"
for i in $(seq 1 200); do a=$(grep '"kind": "tel"' $LOGF | tail -1 | grep -o '"alt": [0-9.]*' | grep -o '[0-9.]*$'); [ -n "$a" ] && awk "BEGIN{exit !($a>9.5)}" && break; sleep 0.5; done
sleep 3; ty $CLI "$C2"
for i in $(seq 1 600); do grep -q 'camera ended' $LOGF && break; sleep 0.5; done
xdotool mousemove 1919 1079; sleep 2; ty $CLI "$C3"; sleep 5; ty $CLI "$C4"
for i in $(seq 1 600); do grep -q 'Disarming' $LOGF && break; sleep 0.5; done
sleep 4; ty $CLI "quit"; sleep 3
kill -INT $FF; wait $FF 2>/dev/null; echo recorded $NAME $LOGF
