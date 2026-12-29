#!/usr/bin/env python3
"""Terminal console for the drone.

    ros2 run drone_agent drone_cli

Type a mission in plain English ("take off", "follow me", "lock the car") and
the LLM decides what to do; its reasoning, actions and lock/follow events are
printed live as they happen. Commands starting with "/" skip the LLM.
"""

import json
import sys
import threading
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

try:
    import readline  # line editing and history for input()
except ImportError:  # pragma: no cover
    readline = None

HELP = """\
Plain English goes to the LLM, for example:
  take off            fly 10 meters north        follow me
  lock on the car     follow it                  orbit the person
  what do you see?    how far is the car?        stop following      land

Direct commands (no LLM, instant):
  /takeoff [alt]          take off (default 10 m)
  /followme [dist] [alt]  lock the nearest person and follow (min 5 m away, 3 m up)
  /lock [id|class]        lock an object, e.g. /lock 3  or  /lock car
  /follow [id|class] [dist] [alt]
                          follow the locked object (or lock this one and follow)
  /orbit [#id|class] [radius] [speed] [ccw]
                          circle an object, e.g. /orbit 10  or  /orbit #3 8 2 ccw
  /see                    describe what the camera sees
  /unlock                 release the lock and hover
  /goto <north> <east> [alt]   fly to a position in metres from home
  /hold   /land   /rtl

Console commands:
  objects   what the camera sees, with tracking IDs
  status    drone status            help    this list          quit
"""

USE_COLOUR = sys.stdout.isatty()


def colour(text, code):
    return f'\033[{code}m{text}\033[0m' if USE_COLOUR else text


class Console(Node):
    def __init__(self):
        super().__init__('drone_cli')
        self.pub = self.create_publisher(String, '/user_command', 10)
        self.status = None
        self.detections = []
        self.create_subscription(String, '/drone/events', self._on_event, 50)
        self.create_subscription(String, '/drone/status', self._on_status, 10)
        self.create_subscription(String, '/yolo/detections', self._on_dets, 10)

    def _on_event(self, msg):
        text = msg.data
        if text.startswith('> '):
            return  # our own command echoed back
        if text.startswith('LLM action'):
            text = colour(text, '36')
        elif text.startswith('LLM'):
            text = colour(text, '2')
        elif any(w in text for w in ('Lost', 'failed', 'Unknown', 'Take off first', 'No ')):
            text = colour(text, '33')
        elif any(w in text for w in ('Locked', 'Following', 'Orbiting', 'Re-acquired', 'back in view')):
            text = colour(text, '32')
        elif text.startswith('Drone:'):
            text = colour(text, '1;35')
        say(text)

    def _on_status(self, msg):
        first = self.status is None
        self.status = json.loads(msg.data)
        if first:
            say(colour('Connected to the drone. Type "help" for commands.', '32'))

    def _on_dets(self, msg):
        try:
            self.detections = json.loads(msg.data)
        except json.JSONDecodeError:
            pass

    def send(self, text):
        for _ in range(30):  # wait up to 3 s for brain_node to be listening
            if self.pub.get_subscription_count() > 0:
                break
            time.sleep(0.1)
        else:
            say(colour('brain_node is not running, so nothing received this command.', '33'))
            return
        self.pub.publish(String(data=text))

    def describe_status(self):
        s = self.status
        if not s:
            return 'No status yet (is brain_node running?)'
        lines = []
        p = s.get('position_ned')
        if p:
            lines.append(f'Position: {p[0]:.1f} m north, {p[1]:.1f} m east, {-p[2]:.1f} m up')
        lines.append(f"Armed: {s.get('armed')}   Battery: {s.get('battery_pct')}%")
        tr = s.get('tracker', {})
        if tr.get('mode', 'idle') == 'idle':
            lines.append('Lock: none')
        else:
            extra = f", {tr['distance_m']} m away" if 'distance_m' in tr else ''
            seen = tr.get('seconds_since_seen')
            if seen is not None and seen > 2:
                extra += f', not seen for {seen:.0f} s'
            lines.append(f"Lock: {tr['mode']} {tr.get('target', '')}{extra}")
        if s.get('search_target'):
            lines.append(f"Searching for: {s['search_target']}")
        return '\n'.join(lines)

    def describe_objects(self):
        objs = (self.status or {}).get('objects')
        if objs:
            rows = []
            for o in sorted(objs, key=lambda o: o.get('distance_m', 1e9)):
                tid = f"#{o['id']}" if o.get('id') is not None else '  -'
                where = f"{o['distance_m']:5.1f} m  {o['direction']}" if 'distance_m' in o else ''
                rows.append(f"{tid:>4}  {o['class']:<12} {o.get('confidence', 0):.2f}  {where}")
            return 'ID   object       conf  distance  direction\n' + '\n'.join(rows)
        if not self.detections:
            return 'The camera sees nothing it recognises right now.'
        rows = []
        for d in sorted(self.detections, key=lambda d: -d.get('bbox_area', 0)):
            tid = f"#{d['id']}" if d.get('id') is not None else '  -'
            cx = d['bbox_center'][0]
            where = 'left' if cx < 0.4 else 'right' if cx > 0.6 else 'centre'
            rows.append(f"{tid:>4}  {d['class']:<12} {d['confidence']:.2f}  {where}")
        return 'ID   object       conf  position\n' + '\n'.join(rows)


_print_lock = threading.Lock()
PROMPT = 'drone> '


def say(text):
    """Print above the prompt without breaking what the user is typing."""
    with _print_lock:
        buf = readline.get_line_buffer() if readline else ''
        sys.stdout.write('\r\033[K' if USE_COLOUR else '\n')
        sys.stdout.write(text + '\n')
        if USE_COLOUR:
            sys.stdout.write(PROMPT + buf)
        sys.stdout.flush()


def main(args=None):
    rclpy.init(args=args)
    node = Console()
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()

    print(colour('Drone console', '1') + ' — type "help" for commands, "quit" to leave.')
    try:
        while rclpy.ok():
            try:
                line = input(PROMPT).strip()
            except EOFError:
                break
            if not line:
                continue
            low = line.lower()
            if low in ('quit', 'exit', 'q'):
                break
            if low in ('help', '?', '/help'):
                print(HELP)
            elif low in ('status', '/status'):
                print(node.describe_status())
            elif low in ('objects', '/objects', 'detections'):
                print(node.describe_objects())
            else:
                node.send(line)
    except KeyboardInterrupt:
        print()
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
