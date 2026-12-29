#!/bin/bash
DEMO_DIR=${DEMO_DIR:-$(cd "$(dirname "$0")" && pwd)}; ARDUPILOT=${ARDUPILOT:-$HOME/ardupilot}; MP_DIR=${MP_DIR:-/opt/MissionPlanner}; export DEMO_DIR ARDUPILOT MP_DIR
# Starts ArduCopter SITL (tab 2) and Mission Planner (tab 3), places MP bottom-right, connects TCP 5760.
export DISPLAY=:8 HOME=/root
MAIN=""; CLI=""
for w in $(xdotool search --onlyvisible --class xfce4-terminal); do
  x=$(xdotool getwindowgeometry $w | grep Position | sed 's/.*Position: \([0-9]*\),.*/\1/')
  if [ "$x" -gt 600 ]; then MAIN=$w; else CLI=$w; fi
done
ty() { xdotool windowactivate --sync "$1"; sleep 0.3; if [ -n "$3" ]; then xdotool key "$3"; sleep 0.5; fi; xdotool type --delay ${4:-55} "$2"; sleep 0.3; xdotool key Return; }
mkdir -p /tmp/apd8
ty $MAIN "cd /tmp/apd8 && $ARDUPILOT/build/sitl/bin/arducopter --model + --defaults $ARDUPILOT/Tools/autotest/default_params/copter.parm -I0 --home -35.363261,149.165230,584,353" alt+2 5
sleep 3
ty $MAIN "cd $MP_DIR && mono MissionPlanner.exe" alt+3 5
for i in $(seq 1 240); do wmctrl -lG | awk '/Mission Planner/ && $5>900' | grep -q . && break; sleep 1; done
sleep 10
MPW=$(xdotool search --name "^Mission Planner" | head -1)
xdotool windowmove $MPW 838 554; xdotool windowsize $MPW 1080 460; sleep 3
eval $(xdotool getwindowgeometry --shell $MPW); echo "MP at $X,$Y ${WIDTH}x$HEIGHT"
echo "$X $Y" > /tmp/mp_geom
xdotool mousemove $((X+1040)) $((Y-22)) click 1; sleep 3; xdotool key Return; sleep 2; xdotool key ctrl+a; xdotool type 5760; xdotool key Return
sleep 35; xdotool mousemove 1919 1079
