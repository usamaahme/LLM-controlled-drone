#!/usr/bin/env python3
"""Brain Node — the main orchestrator for the AI-controlled drone.

This node:
1. Subscribes to PX4 telemetry (odometry, GPS, status, battery)
2. Subscribes to YOLO detections
3. Accepts user natural language commands
4. Calls Gemini LLM for decision-making (throttled, not every frame)
5. Translates LLM commands to PX4 setpoints
6. Publishes offboard control at 10Hz continuously
7. Locks onto / follows YOLO-tracked objects ("lock the car", "follow me")
8. Publishes live events and status for the terminal console (drone_cli)

Commands starting with "/" skip the LLM, e.g. "/followme", "/lock 3", "/unlock".
Type "/help" in drone_cli for the full list.
"""

import json
import math
import re
import time
from collections import deque

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from std_msgs.msg import String
from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleOdometry,
    SensorGps,
    VehicleStatus,
    BatteryStatus,
)

from drone_agent.llm_client import LLMClient
from drone_agent.command_translator import CommandTranslator
from drone_agent.target_tracker import TargetTracker


class BrainNode(Node):
    def __init__(self):
        super().__init__('brain_node')

        # Parameters
        self.declare_parameter('llm_interval_sec', 7.0)
        self.declare_parameter('offboard_rate_hz', 10.0)
        # Replaying the last command on every detection change repeats relative
        # moves ("fly 15m south") without end, so it is off by default.
        self.declare_parameter('retrigger_on_detection', False)
        self.declare_parameter('ollama_url', 'http://localhost:11434')
        self.declare_parameter('ollama_model', 'qwen2.5:32b')
        # Lock / follow
        self.declare_parameter('follow_distance', 8.0)    # m, horizontal (minimum 5)
        self.declare_parameter('follow_altitude', 5.0)    # m above home (minimum 3)
        self.declare_parameter('follow_speed', 3.0)       # m/s
        self.declare_parameter('camera_hfov_rad', 1.74)   # x500_mono_cam
        self.declare_parameter('camera_aspect', 0.75)     # height / width
        self.declare_parameter('camera_pitch_deg', 0.0)   # camera tilt, positive = down

        self.llm_interval = self.get_parameter('llm_interval_sec').value
        offboard_rate = self.get_parameter('offboard_rate_hz').value
        ollama_url = self.get_parameter('ollama_url').value
        ollama_model = self.get_parameter('ollama_model').value

        # Initialize components
        self.llm = LLMClient(model=ollama_model, ollama_url=ollama_url)
        self.translator = CommandTranslator()
        gp = lambda n: self.get_parameter(n).value
        self.tracker = TargetTracker(
            hfov_rad=gp('camera_hfov_rad'), aspect=gp('camera_aspect'),
            distance=gp('follow_distance'), altitude=gp('follow_altitude'),
            speed=gp('follow_speed'),
            camera_pitch_rad=math.radians(gp('camera_pitch_deg')),
        )
        self.pose_history = deque(maxlen=200)   # (wall time, position, quaternion)

        # State
        self.current_command = ''
        self.latest_detections = '[]'
        self.odometry = None
        self.gps = None
        self.vehicle_status = None
        self.battery = None
        self.last_llm_call = 0.0
        self.last_detection_classes = set()
        self.armed = False
        self.offboard_active = False
        # Object to search for during orbit (set from LLM orbit target_class field)
        self.search_target: str | None = None

        # QoS for PX4 topics (best-effort, volatile — matches PX4 uXRCE-DDS)
        px4_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # --- Subscribers ---

        # PX4 adds a _v<N> suffix to the topic name of versioned messages.
        def versioned(topic, msg_type):
            version = getattr(msg_type, 'MESSAGE_VERSION', 0)
            return f'{topic}_v{version}' if version else topic

        # PX4 telemetry
        self.create_subscription(
            VehicleOdometry, '/fmu/out/vehicle_odometry',
            self._odom_cb, px4_qos,
        )
        self.create_subscription(
            SensorGps, '/fmu/out/vehicle_gps_position',
            self._gps_cb, px4_qos,
        )
        self.create_subscription(
            VehicleStatus, versioned('/fmu/out/vehicle_status', VehicleStatus),
            self._status_cb, px4_qos,
        )
        self.create_subscription(
            BatteryStatus, versioned('/fmu/out/battery_status', BatteryStatus),
            self._battery_cb, px4_qos,
        )

        # YOLO detections
        self.create_subscription(
            String, '/yolo/detections',
            self._yolo_cb, 10,
        )

        # User commands
        self.create_subscription(
            String, '/user_command',
            self._user_cmd_cb, 10,
        )

        # --- Publishers ---
        self.offboard_pub = self.create_publisher(
            OffboardControlMode, '/fmu/in/offboard_control_mode', 10,
        )
        self.setpoint_pub = self.create_publisher(
            TrajectorySetpoint, '/fmu/in/trajectory_setpoint', 10,
        )
        self.command_pub = self.create_publisher(
            VehicleCommand, '/fmu/in/vehicle_command', 10,
        )
        # For the terminal console and the detector overlay
        self.event_pub = self.create_publisher(String, '/drone/events', 10)
        self.status_pub = self.create_publisher(String, '/drone/status', 10)
        self.lock_pub = self.create_publisher(String, '/drone/lock', 10)

        # --- Timers ---

        # 10Hz offboard control loop (MUST be continuous for PX4 OFFBOARD mode)
        period = 1.0 / offboard_rate
        self.create_timer(period, self._offboard_loop)

        # LLM decision timer
        self.create_timer(self.llm_interval, self._llm_decision_tick)

        # Status for the console (2 Hz)
        self.create_timer(0.5, self._publish_status)

        self.get_logger().info('Brain node started. Waiting for user command on /user_command ...')

    # ─── Subscriber callbacks ──────────────────────────────────────────

    def _odom_cb(self, msg: VehicleOdometry):
        self.odometry = msg
        pos = msg.position
        self.pose_history.append((time.time(), tuple(pos), tuple(msg.q)))
        self.translator.update_position(pos[0], pos[1], pos[2])
        # Fallback: if vehicle_status is not arriving and the drone is more
        # than 2 m above home, it must be airborne and therefore armed.
        if self.vehicle_status is None and abs(float(pos[2])) > 2.0:
            self.armed = True

    def _gps_cb(self, msg: SensorGps):
        self.gps = msg
        # Set home position on first GPS fix
        if not self.translator.home_set and msg.fix_type >= 3:
            lat = msg.latitude_deg
            lon = msg.longitude_deg
            alt = msg.altitude_msl_m
            self.translator.set_home(lat, lon, alt)
            self.get_logger().info(
                f'Home set: lat={lat:.6f}, lon={lon:.6f}, alt={alt:.1f}m'
            )

    def _status_cb(self, msg: VehicleStatus):
        self.vehicle_status = msg
        self.armed = msg.arming_state == 2  # ARMED

    def _battery_cb(self, msg: BatteryStatus):
        self.battery = msg

    def _pose_at(self, t):
        """Drone (position, quaternion) recorded closest to wall time t."""
        if not self.pose_history:
            return None, None
        if t is None:
            _, pos, q = self.pose_history[-1]
            return pos, q
        _, pos, q = min(self.pose_history, key=lambda h: abs(h[0] - t))
        return pos, q

    def _yolo_cb(self, msg: String):
        self.latest_detections = msg.data

        try:
            detections = json.loads(msg.data)
            new_classes = {d['class'] for d in detections}
        except (json.JSONDecodeError, KeyError):
            new_classes = set()
            detections = []

        # Lock / follow: locate the target using the pose when the frame was taken
        if self.tracker.active:
            t = detections[0].get('t') if detections else None
            pos, q = self._pose_at(t)
            self.tracker.update(detections, pos, q)

        # Target object spotted while in search orbit — stop and descend toward it
        if self.translator.orbiting and self.search_target and self.search_target in new_classes:
            self.last_detection_classes = new_classes
            self.get_logger().info(
                f'"{self.search_target}" detected during orbit — transitioning to hover'
            )
            self._target_found(detections, self.search_target)
            return

        # Otherwise re-trigger LLM on detection class changes
        if new_classes != self.last_detection_classes and self.current_command:
            self.last_detection_classes = new_classes
            if new_classes and self.get_parameter('retrigger_on_detection').value:
                self.get_logger().info(f'Detection change: {new_classes} — triggering LLM')
                self._call_llm()

    def _target_found(self, detections: list, target_class: str):
        """Stop orbiting and descend toward a detected target object.

        Uses the YOLO bbox_center x-coordinate and the drone's current yaw
        to estimate the bearing toward the target, then flies a short distance
        in that direction and descends to 40% of current altitude (min 5 m).

        Args:
            detections: Parsed list of YOLO detection dicts.
            target_class: YOLO class name that was found (e.g. "person", "car").
        """
        self.translator.orbiting = False
        self.translator.square_active = False
        self.search_target = None  # search complete — clear the target

        # Current position from odometry or fall back to last known target
        if self.odometry:
            cur_x = float(self.odometry.position[0])
            cur_y = float(self.odometry.position[1])
            current_alt = abs(float(self.odometry.position[2]))
        else:
            cur_x = self.translator.target_x
            cur_y = self.translator.target_y
            current_alt = abs(self.translator.target_z)

        # Descend to 40% of current altitude, never below 5 m
        hover_alt_z = -max(5.0, current_alt * 0.4)
        target_x = cur_x
        target_y = cur_y
        target_yaw = float('nan')

        target_obj = next((d for d in detections if d.get('class') == target_class), None)
        if target_obj and self.odometry:
            # bbox_center[0]: 0 = left edge, 0.5 = centre, 1 = right edge
            bbox_cx = max(0.1, min(0.9, target_obj['bbox_center'][0]))

            # Extract yaw from VehicleOdometry quaternion [w, x, y, z]
            q = self.odometry.q
            yaw = math.atan2(
                2.0 * (float(q[0]) * float(q[3]) + float(q[1]) * float(q[2])),
                1.0 - 2.0 * (float(q[2]) ** 2 + float(q[3]) ** 2),
            )

            # Horizontal FOV ~90 deg; offset bearing left/right by pixel position
            bearing_offset = (bbox_cx - 0.5) * math.radians(90)
            target_yaw = yaw + bearing_offset

            # Fly a short distance toward the estimated target position
            move_dist = min(current_alt * 0.3, 8.0)
            target_x = cur_x + move_dist * math.cos(target_yaw)
            target_y = cur_y + move_dist * math.sin(target_yaw)

        self.translator.target_x = target_x
        self.translator.target_y = target_y
        self.translator.target_z = hover_alt_z
        self.translator.target_yaw = target_yaw

        self.get_logger().info(
            f'TARGET FOUND: "{target_class}"! Orbit stopped. '
            f'Descending to {abs(hover_alt_z):.1f} m AGL, '
            f'moving to NED=({target_x:.1f}, {target_y:.1f})'
        )

    def _user_cmd_cb(self, msg: String):
        command = msg.data.strip()
        if not command:
            return

        # Direct commands ("/followme", "/lock 3", ...) skip the LLM
        if command.startswith('/'):
            self._event(f'> {command}')
            cmd = self._parse_direct(command)
            if cmd:
                cmd['_direct'] = True
                self._execute(cmd)
            return

        # Special commands handled locally — no LLM call needed
        if command.lower() in ('reset', 'reset memory', 'clear memory', 'new mission'):
            self.llm.reset_memory()
            self.search_target = None
            self.current_command = ''
            self.get_logger().info('Memory and search target cleared. Ready for new mission.')
            return

        self.current_command = command
        self.get_logger().info(f'New user command: "{self.current_command}"')
        self._event(f'> {command}   (asking the LLM...)')
        # Immediately call LLM on new user command (never rate-limited)
        self._call_llm(force=True)

    # ─── Core loops ────────────────────────────────────────────────────

    def _offboard_loop(self):
        """10Hz loop: publish offboard heartbeat + trajectory setpoint."""
        # Use the ROS2 clock (synced to PX4 via uXRCE-DDS) for timestamps.
        # time.time() gives Unix epoch μs (~1.7×10^15) but PX4 expects μs
        # since boot (~10^6–10^9), so the messages would be silently dropped.
        ts = int(self.get_clock().now().nanoseconds / 1000)

        offboard_msg = self.translator.get_offboard_control_mode()
        offboard_msg.timestamp = ts
        self.offboard_pub.publish(offboard_msg)

        # Lock / follow overrides the translator's static target
        if self.tracker.active and self.odometry is not None:
            sp = self.tracker.setpoint_tick(self.odometry.position, self.odometry.q, dt=0.1)
            if sp:
                self.translator.orbiting = False
                self.translator.square_active = False
                (self.translator.target_x, self.translator.target_y,
                 self.translator.target_z, self.translator.target_yaw) = sp
                self.translator.target_vel = self.tracker.feedforward
        else:
            self.translator.target_vel = None
        self._flush_tracker_events()

        setpoint_msg = self.translator.get_setpoint_tick()
        setpoint_msg.timestamp = ts
        self.setpoint_pub.publish(setpoint_msg)

    def _llm_decision_tick(self):
        """Periodic LLM re-evaluation — disabled, LLM called on demand only.

        The LLM is called on new user commands or YOLO detection changes.
        """
        # if not self.current_command:
        #     return
        # self._call_llm()
        pass

    def _call_llm(self, force: bool = False):
        """Format state and call the LLM for a new command."""
        now = time.time()
        # Rate limit: don't call more than once per 3 seconds
        if not force and now - self.last_llm_call < 3.0:
            return
        self.last_llm_call = now

        drone_state = self._format_drone_state()

        self.get_logger().info('=' * 60)
        self.get_logger().info('>>> LLM INPUT <<<')
        self.get_logger().info(f'User command: {self.current_command}')
        self.get_logger().info(f'Drone state:\n{drone_state}')
        self.get_logger().info(f'YOLO detections: {self.latest_detections}')
        self.get_logger().info('Calling Ollama LLM...')

        try:
            cmd = self.llm.ask(drone_state, self.current_command, self._detections_for_llm())
            self.get_logger().info('>>> LLM OUTPUT <<<')

            thought = cmd.pop('thought', None)
            if thought:
                self.get_logger().info(f'LLM reasoning: {thought}')
            self.get_logger().info(f'LLM action: {cmd}')
            self._event(f'LLM: {thought or ""}')
            self._event(f'LLM action: {json.dumps(cmd)}')
            self._execute(cmd)

        except Exception as e:
            self.get_logger().error(f'LLM call failed: {e}')
            self._event(f'LLM call failed: {e}')

    # ─── Executing a command (from the LLM or a direct "/" command) ────

    TRACKER_ACTIONS = ('lock_target', 'follow_target', 'follow_me', 'orbit_target', 'unlock')

    def _airborne(self):
        """In the air, or armed and climbing to a take-off height."""
        if not self.armed or self.odometry is None:
            return False
        return float(self.odometry.position[2]) < -1.5 or self.translator.target_z < -1.5

    # Words in a command that name a YOLO class
    CLASS_WORDS = {'person': ('person', 'people', 'man', 'woman', 'me', 'him', 'her', 'them', 'guy', 'runner', 'walker'),
                   'car': ('car',), 'truck': ('truck',), 'bus': ('bus',), 'bicycle': ('bicycle', 'bike', 'cyclist'),
                   'motorcycle': ('motorcycle', 'motorbike'), 'dog': ('dog',)}

    ORBIT_RADIUS_M = 8.0     # orbit defaults when the user gives no numbers
    ORBIT_SPEED_MS = 2.0

    def _class_in_command(self):
        words = set(re.findall(r"[a-z]+", self.current_command.lower()))
        hits = [c for c, ws in self.CLASS_WORDS.items() if words & set(ws)]
        return hits[0] if len(hits) == 1 else None

    def _execute(self, cmd: dict):
        action = cmd.get('action')
        try:
            if action == 'report':
                # Answer a question ("what do you see?"); the drone keeps doing what it was doing
                self._event(f"Drone: {cmd.get('answer') or self._describe_scene()}")
                return
            if action in self.TRACKER_ACTIONS:
                self._execute_tracker(cmd)
                return
            # Any other flight command takes over from lock / follow
            if self.tracker.active and action not in ('set_speed', 'look_at_gps', 'look_at'):
                self.tracker.unlock()
                self._flush_tracker_events()
            self._execute_flight(cmd)
        except Exception as e:
            self.get_logger().error(f'Command failed: {e}')
            self._event(f'Command failed: {e}')

    def _execute_tracker(self, cmd: dict):
        action = cmd['action']
        tr = self.tracker
        if action == 'unlock':
            tr.unlock()
            self._hold_here()
            self._flush_tracker_events()
            return
        if not self._airborne():
            self._event('Take off first: lock and follow need the drone in the air')
            return
        self.search_target = None
        cls = cmd.get('target_class') or None
        tid = cmd.get('target_id')
        # The LLM sometimes swaps in another object when the one asked for is not in
        # view ("orbit the person" -> the car). Keep the class the user named.
        named = self._class_in_command() if not cmd.get('_direct') else None
        if named and cls not in (None, named):
            self._event(f'Using "{named}" as asked (LLM suggested {cls})')
            cls, tid = named, None
        if named and tid not in (None, '') and self.tracker.target_id != tid:
            if not any(o.get('id') == tid and o.get('class') == named for o in self._objects()):
                tid = None
        if named and cls is None and tid in (None, ''):
            cls = named
        dist, alt = cmd.get('distance'), cmd.get('altitude')
        if action == 'follow_me':
            tr.lock(target_class='person', follow=True, distance=dist, altitude=alt)
        elif action == 'lock_target':
            tr.lock(target_class=cls, target_id=tid, follow=False)
        elif action == 'orbit_target':
            # No numbers in the user's words: keep the safe defaults instead of the LLM's guess
            if not cmd.get('_direct') and not re.search(r'\d', self.current_command):
                r, v = cmd.get('radius'), cmd.get('speed')
                if (r is not None and float(r) != self.ORBIT_RADIUS_M) or (v is not None and float(v) != self.ORBIT_SPEED_MS):
                    self._event(f'Using the default {self.ORBIT_RADIUS_M:g} m radius at {self.ORBIT_SPEED_MS:g} m/s '
                                f'(LLM suggested {r} m at {v} m/s)')
                cmd['radius'], cmd['speed'] = self.ORBIT_RADIUS_M, self.ORBIT_SPEED_MS
            if tr.mode == 'searching' and cls is None and tid in (None, ''):
                cls, tid = tr.target_class, tr.target_id
            same = (tr.mode in ('locked', 'following', 'orbiting')
                    and (cls in (None, tr.target_class))
                    and (tid in (None, '') or int(tid) == tr.target_id))
            cw = str(cmd.get('direction', 'clockwise')).lower() not in ('anticlockwise', 'counterclockwise', 'ccw', 'left')
            if not (same and tr.orbit(cmd.get('radius'), cmd.get('speed'), cw, alt)):
                tr.lock(target_class=cls or ('person' if tid in (None, '') else None), target_id=tid,
                        orbit=True, radius=cmd.get('radius'), orbit_speed=cmd.get('speed'),
                        clockwise=cw, altitude=alt)
        elif action == 'follow_target':
            if tr.mode == 'searching' and cls is None and tid in (None, ''):
                cls, tid = tr.target_class, tr.target_id   # keep what is being searched for
            same = (tr.mode in ('locked', 'following', 'orbiting')
                    and (cls in (None, tr.target_class))
                    and (tid in (None, '') or int(tid) == tr.target_id))
            if not (same and tr.follow(dist, alt)):
                tr.lock(target_class=cls, target_id=tid, follow=True, distance=dist, altitude=alt)
        self._flush_tracker_events()

    def _hold_here(self):
        self.translator.orbiting = False
        self.translator.square_active = False
        if self.odometry:
            pos = self.odometry.position
            self.translator.target_x = float(pos[0])
            self.translator.target_y = float(pos[1])
            self.translator.target_z = float(pos[2])

    def _parse_direct(self, text: str):
        """Turn "/lock 3", "/follow 10 6", "/takeoff 8" ... into a command dict."""
        parts = text[1:].split()
        if not parts:
            return None
        name, args = parts[0].lower().replace('-', '').replace('_', ''), parts[1:]

        def num(i, default=None):
            try:
                return float(args[i])
            except (IndexError, ValueError):
                return default

        if name in ('followme', 'fm'):
            return {'action': 'follow_me', 'distance': num(0), 'altitude': num(1)}
        if name in ('lock', 'follow'):
            cmd = {'action': 'lock_target' if name == 'lock' else 'follow_target'}
            rest = args
            if rest and rest[0].lstrip('#').isdigit():
                cmd['target_id'] = int(rest[0].lstrip('#'))
                rest = rest[1:]
            elif rest and not rest[0].replace('.', '').isdigit():
                cmd['target_class'] = rest[0]
                rest = rest[1:]
            if name == 'follow':
                nums = [float(a) for a in rest if a.replace('.', '').isdigit()]
                if nums:
                    cmd['distance'] = nums[0]
                if len(nums) > 1:
                    cmd['altitude'] = nums[1]
            return cmd
        if name == 'orbit':
            cmd = {'action': 'orbit_target'}
            rest = args
            if rest and rest[0].startswith('#') and rest[0][1:].isdigit():   # /orbit #3 10
                cmd['target_id'] = int(rest[0][1:])
                rest = rest[1:]
            elif rest and not rest[0].replace('.', '').isdigit():
                cmd['target_class'] = rest[0]
                rest = rest[1:]
            nums = [float(a) for a in rest if a.replace('.', '').isdigit()]
            if nums:
                cmd['radius'] = nums[0]
            if len(nums) > 1:
                cmd['speed'] = nums[1]
            if any(a.lower() in ('ccw', 'anticlockwise', 'counterclockwise') for a in rest):
                cmd['direction'] = 'anticlockwise'
            return cmd
        if name in ('see', 'report', 'look'):
            return {'action': 'report'}
        if name in ('unlock', 'release', 'stopfollow'):
            return {'action': 'unlock'}
        if name == 'takeoff':
            alt = num(0, 10.0)
            if not self.armed:
                return {'action': 'takeoff', 'alt': alt}
            p = self.odometry.position if self.odometry else (0, 0, 0)
            return {'action': 'position_ned', 'x': float(p[0]), 'y': float(p[1]), 'z': -abs(alt)}
        if name == 'goto' and len(args) >= 2:
            z = num(2, abs(self.translator.target_z))
            return {'action': 'position_ned', 'x': num(0), 'y': num(1), 'z': -abs(z)}
        if name in ('hold', 'stop'):
            return {'action': 'hold'}
        if name in ('land', 'rtl'):
            return {'action': name}
        self._event(f'Unknown direct command "{text}". Type /help in drone_cli.')
        return None

    def _execute_flight(self, cmd: dict):
        action = cmd.get('action')

        # Orbit with a search goal: extract the YOLO class to watch for
        if action == 'orbit':
            self.search_target = cmd.get('target_class', None)
            if self.search_target:
                self.get_logger().info(
                    f'Search orbit: will stop when YOLO detects "{self.search_target}"'
                )
            else:
                self.get_logger().info('Pure loiter orbit (no search target)')

        # Hold while orbiting/square: stop the pattern and freeze at current position
        elif action == 'hold' and (
            self.translator.orbiting or self.translator.square_active
        ):
            self.translator.orbiting = False
            self.translator.square_active = False
            self.search_target = None
            if self.odometry:
                pos = self.odometry.position
                self.translator.target_x = float(pos[0])
                self.translator.target_y = float(pos[1])
                self.translator.target_z = float(pos[2])
            self.get_logger().info('Hold: pattern stopped, holding current position')

        extra_msgs = self.translator.process_command(cmd)
        self.get_logger().info(f'>>> COMMAND TRANSLATOR <<<')
        self.get_logger().info(
            f'Action: {cmd.get("action")} | '
            f'Target NED: x={self.translator.target_x:.1f}, '
            f'y={self.translator.target_y:.1f}, '
            f'z={self.translator.target_z:.1f} | '
            f'Orbiting: {self.translator.orbiting} | '
            f'Square: {self.translator.square_active} | '
            f'Extra PX4 msgs: {len(extra_msgs)}'
        )
        self.get_logger().info('=' * 60)

        ts = int(self.get_clock().now().nanoseconds / 1000)
        for _, msg in extra_msgs:
            msg.timestamp = ts
            self.command_pub.publish(msg)
        self._event(f'Executing {action}')

    def _objects(self) -> list:
        """Current detections with ID, class, confidence, distance and direction."""
        try:
            dets = json.loads(self.latest_detections)
        except json.JSONDecodeError:
            return []
        pos, q = self._pose_at(dets[0].get('t') if dets else None)
        out = []
        for d in dets:
            o = {k: d[k] for k in ('id', 'class', 'confidence') if k in d}
            if pos is not None and 'bbox' in d:
                o['distance_m'], o['direction'] = self.tracker.describe(d, pos, q)
            out.append(o)
        return out

    def _detections_for_llm(self) -> str:
        """Compact detections (id, class, confidence, distance, direction) for the prompt."""
        return json.dumps(self._objects())

    def _describe_scene(self) -> str:
        """Plain description of what the camera sees, used by /see."""
        objs = self._objects()
        if not objs:
            return 'I do not see any objects I recognise right now.'
        parts = []
        for o in sorted(objs, key=lambda o: o.get('distance_m', 1e9)):
            where = (f" about {o['distance_m']:.0f} m to the {o['direction']}"
                     if 'distance_m' in o else '')
            parts.append(f"a {o['class']} (#{o.get('id')}){where}")
        return 'I can see ' + ', '.join(parts) + '.'

    # ─── Console / overlay output ──────────────────────────────────────

    def _event(self, text: str):
        self.get_logger().info(f'[event] {text}')
        self.event_pub.publish(String(data=text))

    def _flush_tracker_events(self):
        while self.tracker.events:
            self._event(self.tracker.events.pop(0))

    def _publish_status(self):
        pos = self.odometry.position if self.odometry else None
        status = {
            'armed': self.armed,
            'nav_state': self.vehicle_status.nav_state if self.vehicle_status else None,
            'position_ned': [round(float(v), 1) for v in pos] if pos is not None else None,
            'battery_pct': round(self.battery.remaining * 100) if self.battery else None,
            'orbiting': self.translator.orbiting,
            'search_target': self.search_target,
            'tracker': self.tracker.status(pos),
            'objects': self._objects(),
            'last_command': self.current_command,
        }
        self.status_pub.publish(String(data=json.dumps(status)))
        lock = {}
        if self.tracker.mode in ('locked', 'following', 'orbiting') and self.tracker.target_id is not None:
            lock = {'id': self.tracker.target_id,
                    'mode': {'following': 'follow', 'orbiting': 'orbit'}.get(self.tracker.mode, 'lock')}
        self.lock_pub.publish(String(data=json.dumps(lock)))

    def _format_drone_state(self) -> str:
        """Format current telemetry into a human-readable string for the LLM."""
        lines = []

        if self.gps:
            lines.append(
                f'GPS: lat={self.gps.latitude_deg:.6f}, '
                f'lon={self.gps.longitude_deg:.6f}, '
                f'alt={self.gps.altitude_msl_m:.1f}m MSL, '
                f'fix={self.gps.fix_type}'
            )
        else:
            lines.append('GPS: No fix')

        if self.odometry:
            pos = self.odometry.position
            vel = self.odometry.velocity
            lines.append(
                f'Local position (NED): x={pos[0]:.1f}m, y={pos[1]:.1f}m, z={pos[2]:.1f}m'
            )
            lines.append(
                f'Velocity (NED): vx={vel[0]:.1f}, vy={vel[1]:.1f}, vz={vel[2]:.1f} m/s'
            )
        else:
            lines.append('Odometry: Not available')

        if self.battery:
            lines.append(
                f'Battery: {self.battery.remaining * 100:.0f}% '
                f'({self.battery.voltage_v:.1f}V)'
            )

        if self.vehicle_status:
            lines.append(f'Armed: {self.armed} (from vehicle_status arming_state={self.vehicle_status.arming_state})')
            lines.append(f'Nav state: {self.vehicle_status.nav_state}')
        else:
            lines.append(f'Armed: {self.armed} (vehicle_status not received — inferred from altitude)')

        if self.translator.home_set:
            lines.append(
                f'Home GPS (NED origin): lat={self.translator.home_lat:.6f}, '
                f'lon={self.translator.home_lon:.6f}, '
                f'alt={self.translator.home_alt:.1f}m MSL'
            )
        else:
            lines.append('Home GPS: not set yet')

        lines.append(f'Orbiting: {self.translator.orbiting}')
        tr = self.tracker.status(self.odometry.position if self.odometry else None)
        if tr['mode'] == 'idle':
            lines.append('Target lock: none')
        else:
            lines.append(
                f"Target lock: {tr['mode']} {tr.get('target', '')}"
                + (f", {tr['distance_m']} m away" if 'distance_m' in tr else '')
            )
        if self.search_target:
            lines.append(f'Search mode: actively scanning for "{self.search_target}"')
        lines.append(
            f'Current target (NED): '
            f'x={self.translator.target_x:.1f}, '
            f'y={self.translator.target_y:.1f}, '
            f'z={self.translator.target_z:.1f}'
        )

        return '\n'.join(lines)


def main(args=None):
    rclpy.init(args=args)
    node = BrainNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
