#!/bin/bash
# Lays out the desktop, starts the console in an xterm, types the commands like a person, records the screen.
# usage: driver.sh NAME CLIP "extra args" "cmd1|cmd2|cmd3|cmd4"
NAME=$1; CLIP=$2; EXTRA=$3; IFS='|' read -r C1 C2 C3 C4 <<< "$4"
export DISPLAY=:7; cd $(dirname "$(readlink -f "$0")")
mkdir -p rec; rm -f rec/$NAME.mp4
wmctrl -r Console -e 0,962,548,956,150; wmctrl -r Map -e 0,962,712,956,368
LANG=C.UTF-8 LC_ALL=C.UTF-8 xterm -u8 -T "drone_cli - LLM drone console" -fa 'DejaVu Sans Mono' -fs 11 -bg '#0d1117' -fg '#e6edf3' -geometry 106x24+0+562 \
  -e bash -c "cd $(dirname "$(readlink -f "$0")"); python3 desk_follow.py --desktop --no-screen --clip $CLIP $EXTRA; sleep 3" &
sleep 6
W=$(xdotool search --sync --name "drone_cli" | tail -1)
for i in $(seq 1 20); do wmctrl -l | grep -q "YOLO feed" && break; sleep 0.5; done
wmctrl -r Console -e 0,962,548,956,150; wmctrl -r Map -e 0,962,712,956,368; wmctrl -r "YOLO feed" -e 0,962,22,-1,-1; wmctrl -r "Drone feed" -e 0,0,22,-1,-1; wmctrl -r drone_cli -e 0,0,562,956,480; sleep 1
ffmpeg -y -loglevel error -f x11grab -framerate 15 -video_size 1920x1080 -i :7 -c:v libx264 -preset ultrafast -crf 22 -pix_fmt yuv420p rec/$NAME.mp4 &
FF=$!
RUN=$(ls -td runs/*/ | head -1)
log_has() { grep -q "$1" $RUN/log.jsonl 2>/dev/null; }
type_cmd() { xdotool windowactivate --sync $W 2>/dev/null; xdotool windowfocus $W; sleep 0.5; xdotool type --delay 90 "$1"; sleep 0.4; xdotool key Return; }
sleep 5; RUN=$(ls -td runs/*/ | head -1); echo run $RUN
type_cmd "$C1"
for i in $(seq 1 300); do alt=$(tail -1 $RUN/log.jsonl | grep -o '"rel_alt": [0-9.]*' | grep -o '[0-9.]*$'); [ -n "$alt" ] && awk "BEGIN{exit !($alt>9.5)}" && break; sleep 0.5; done
sleep 4; type_cmd "$C2"
for i in $(seq 1 600); do log_has "Clip ended" && break; sleep 0.5; done
sleep 2; type_cmd "$C3"; sleep 6; type_cmd "$C4"
for i in $(seq 1 600); do log_has '"Disarming' && break; tail -1 $RUN/log.jsonl | grep -q '"armed": 0' && break; sleep 0.5; done
sleep 5; type_cmd "quit"; sleep 4
kill -INT $FF; wait $FF 2>/dev/null; echo recorded rec/$NAME.mp4 $RUN
