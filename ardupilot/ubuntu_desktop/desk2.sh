#!/bin/bash
DEMO_DIR=${DEMO_DIR:-$(cd "$(dirname "$0")" && pwd)}; ARDUPILOT=${ARDUPILOT:-$HOME/ardupilot}; MP_DIR=${MP_DIR:-/opt/MissionPlanner}; export DEMO_DIR ARDUPILOT MP_DIR
# Ubuntu-style desktop on :8 with ArduPilot SITL + MAVProxy running in terminal tabs.
export DISPLAY=:8 HOME=/root LANG=C.UTF-8 LC_ALL=C.UTF-8 GTK_THEME=Yaru
pkill -9 -f "Xvfb :8"; pkill -9 -f mavproxy.py; pkill -9 -f arducopter; pkill -9 xfce4-terminal; pkill -9 -f xfwm4; pkill -9 -f drone_cli.py; pkill -9 -f detect_live.py; sleep 1; pkill -9 -f MissionPlanner.exe
rm -f /tmp/.X8-lock /tmp/.X11-unix/X8
Xvfb :8 -screen 0 1920x1080x24 > /tmp/xvfb8.log 2>&1 &
sleep 2
eval $(dbus-launch --sh-syntax); export DBUS_SESSION_BUS_ADDRESS
xfwm4 --compositor=off > /tmp/xfwm.log 2>&1 &
sleep 2
feh --bg-fill $DEMO_DIR/.wall.png
cd $DEMO_DIR
rm -f /tmp/apd8/eeprom.bin; mkdir -p /tmp/apd8
RC="--rcfile $DEMO_DIR/.bashrc_demo"
# main terminal: detector tab + sitl + mavproxy tabs
xfce4-terminal --disable-server --role=main --geometry=122x21+672+20 -e "bash $RC" --tab -e "bash $RC" --tab -e "bash $RC" &
sleep 4
# drone console terminal
xfce4-terminal --disable-server --role=cli --geometry=80x25+14+520 -e "bash $RC" &
sleep 3
wmctrl -l
