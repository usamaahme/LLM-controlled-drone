#!/bin/bash
export DISPLAY=:7
pkill -9 -f mavproxy.py; pkill -9 -f arducopter; sleep 2
mkdir -p /tmp/apd && cd /tmp/apd && rm -f eeprom.bin
(${ARDUPILOT:-$HOME/ardupilot}/build/sitl/bin/arducopter --model + --defaults ${ARDUPILOT:-$HOME/ardupilot}/Tools/autotest/default_params/copter.parm -I0 --home -35.363261,149.165230,584,353 > sitl.log 2>&1 &)
sleep 3
: > /tmp/apd/mavin.txt; (tail -f /tmp/apd/mavin.txt | /usr/bin/python3.12 /usr/local/bin/mavproxy.py --master tcp:127.0.0.1:5760 --console --map --aircraft drone > mav.log 2>&1 &)
sleep 25
wmctrl -r Console -e 0,962,548,956,150; wmctrl -r Map -e 0,962,712,956,368
echo "map follow 1" >> /tmp/apd/mavin.txt
wmctrl -n 1; wmctrl -s 0
