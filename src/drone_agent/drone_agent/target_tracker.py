#!/usr/bin/env python3
"""Lock onto a YOLO-detected object, follow it, or orbit it.

No ROS imports: brain_node feeds it detections and drone poses and asks it for
a setpoint every control tick, so this logic can be unit-tested on its own.

Modes
    idle       nothing locked
    searching  waiting for a matching object; the drone turns slowly in place
    locked     hover in place and keep the object centred in the camera
    following  stay `distance` metres from the object at `altitude`, facing it
    orbiting   circle the object at `radius` metres, camera on it

Where an object is
    The camera looks forward from the drone, tilted down by `camera_pitch`.
    A ray through the bottom-centre of the box (where the object meets the
    ground) is rotated by the camera tilt and the drone's attitude into the NED
    frame and intersected with the ground (z = 0). When that ray does not reach
    the ground, the box height and a typical object height give the range.

Safety
    The drone never plans a position closer than MIN_FOLLOW_DISTANCE_M
    (horizontally) to where the object is or was last seen. If it loses sight
    of the object while close, it climbs and backs away before searching.
"""

import math
import time

# Typical heights (m) for range-from-box-height fallback
OBJECT_HEIGHT_M = {'person': 1.7, 'car': 1.5, 'truck': 3.0, 'bus': 3.2,
                   'bicycle': 1.1, 'motorcycle': 1.2, 'dog': 0.6}

# Fastest plausible speed (m/s), used to reject bad position readings
MAX_SPEED_MS = {'person': 3.0, 'dog': 6.0, 'bicycle': 10.0, 'car': 20.0,
                'motorcycle': 25.0, 'truck': 20.0, 'bus': 20.0}

MIN_FOLLOW_DISTANCE_M = 5.0   # never closer than this horizontally
MIN_ALTITUDE_M = 3.0
SEARCH_TURN_RATE = 0.25       # rad/s: one full turn in about 25 s
SEARCH_TIMEOUT_S = 120.0      # keep watching this long before giving up
CHASE_LOST_S = 10.0           # when following, head for the last known spot this long
RETREAT_CLIMB_M = 3.0         # extra height when backing away from a close, lost object


def quat_to_rot(q):
    """Rotation matrix body(FRD) -> NED from PX4 quaternion [w, x, y, z]."""
    w, x, y, z = (float(v) for v in q)
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]


def yaw_from_quat(q):
    w, x, y, z = (float(v) for v in q)
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def compass(bearing_rad):
    names = ['north', 'north-east', 'east', 'south-east', 'south', 'south-west', 'west', 'north-west']
    return names[int(round(math.degrees(bearing_rad) % 360 / 45)) % 8]


class TargetTracker:
    def __init__(self, hfov_rad: float = 1.74, aspect: float = 0.75,
                 distance: float = 8.0, altitude: float = 5.0, speed: float = 3.0,
                 camera_pitch_rad: float = 0.0):
        self.tan_h = math.tan(hfov_rad / 2)          # horizontal half-FOV
        self.tan_v = self.tan_h * aspect              # vertical half-FOV (square pixels)
        self.cam_pitch = camera_pitch_rad             # positive = tilted down
        self.default_distance = distance
        self.default_altitude = altitude
        self.speed = speed
        self.events = []            # human-readable messages for brain_node to publish
        self.reset()

    # ─── Commands ───────────────────────────────────────────────────────

    def reset(self):
        self.mode = 'idle'
        self.want = 'lock'          # what to do once found: lock / follow / orbit
        self.target_class = None
        self.target_id = None
        self.pos = None             # (north, east) of the object, filtered
        self.vel = (0.0, 0.0)
        self.last_seen = 0.0
        self.search_started = 0.0
        self.hold_xy = None
        self.setpoint = None        # last commanded (x, y, z, yaw)
        self.feedforward = (0.0, 0.0)   # velocity hint for PX4 (m/s north, east)
        self.distance = self.default_distance
        self.altitude = self.default_altitude
        self.orbit_radius = self.default_distance
        self.orbit_speed = 2.0
        self.orbit_dir = 1.0        # 1 = clockwise seen from above
        self.orbit_angle = None
        self._lost_reported = False
        self._watch_reported = False
        self._scan_reported = False
        self._retreat_reported = False
        self._retreating = False
        self._rejected = 0

    def lock(self, target_class=None, target_id=None, follow=False,
             distance=None, altitude=None, now=None, orbit=False,
             radius=None, orbit_speed=None, clockwise=True):
        """Lock the object with `target_id`, else the nearest object of `target_class`,
        else the most prominent object in view. Then follow or orbit it if asked."""
        now = time.time() if now is None else now
        self.reset()
        self.target_class = target_class or None
        self.target_id = int(target_id) if target_id not in (None, '') else None
        self.want = 'orbit' if orbit else 'follow' if follow else 'lock'
        self._set_follow(distance, altitude)
        self._set_orbit(radius, orbit_speed, clockwise)
        self.mode = 'searching'
        self.search_started = now
        what = (f'#{self.target_id}' if self.target_id is not None
                else self.target_class or 'the nearest object')
        self._event(f'Searching for {what} to {self.want}')

    def follow(self, distance=None, altitude=None):
        """Start following the object that is already locked."""
        if self.mode not in ('locked', 'following', 'orbiting'):
            return False
        self._set_follow(distance, altitude)
        self.want, self.mode = 'follow', 'following'
        self._event(f'Following {self.label()} at {self.distance:.0f} m, {self.altitude:.0f} m up')
        return True

    def orbit(self, radius=None, speed=None, clockwise=True, altitude=None):
        """Start circling the object that is already locked."""
        if self.mode not in ('locked', 'following', 'orbiting'):
            return False
        self._set_orbit(radius, speed, clockwise)
        if altitude:
            self.altitude = max(MIN_ALTITUDE_M, float(altitude))
        self.want, self.mode, self.orbit_angle = 'orbit', 'orbiting', None
        self._event(f'Orbiting {self.label()} at {self.orbit_radius:.0f} m radius, '
                    f'{self.orbit_speed:.1f} m/s, {"clockwise" if self.orbit_dir > 0 else "anticlockwise"}')
        return True

    def unlock(self):
        if self.mode != 'idle':
            self._event(f'Released {self.label()}')
        self.reset()

    def _set_follow(self, distance, altitude):
        if distance:
            self.distance = float(distance)
        if altitude:
            self.altitude = float(altitude)
        self.distance = max(MIN_FOLLOW_DISTANCE_M, self.distance)
        self.altitude = max(MIN_ALTITUDE_M, self.altitude)

    def _set_orbit(self, radius, speed, clockwise):
        if radius:
            self.orbit_radius = float(radius)
        self.orbit_radius = max(MIN_FOLLOW_DISTANCE_M, self.orbit_radius)
        if speed:
            self.orbit_speed = min(max(0.5, float(speed)), self.speed * 2)
        self.orbit_dir = 1.0 if clockwise in (True, None, 'true', 'clockwise', 'cw') else -1.0

    @property
    def active(self):
        return self.mode != 'idle'

    def label(self):
        cls = self.target_class or 'object'
        return f'{cls} #{self.target_id}' if self.target_id is not None else cls

    # ─── Perception ─────────────────────────────────────────────────────

    def _ray_ned(self, u, v, drone_q):
        """Unit-less ray (NED) through normalised image point (u, v)."""
        xc, yc, zc = 1.0, (u - 0.5) * 2 * self.tan_h, (v - 0.5) * 2 * self.tan_v
        c, s = math.cos(self.cam_pitch), math.sin(self.cam_pitch)
        body = [c * xc - s * zc, yc, s * xc + c * zc]      # camera tilted down by cam_pitch
        R = quat_to_rot(drone_q)
        return [sum(R[i][j] * body[j] for j in range(3)) for i in range(3)]

    def locate(self, det, drone_pos, drone_q):
        """NED (north, east) of a detection's ground contact point."""
        x1, y1, x2, y2 = det['bbox']
        u = (x1 + x2) / 2
        px, py, pz = (float(v) for v in drone_pos)
        height_above_ground = -pz
        obj_h = OBJECT_HEIGHT_M.get(det['class'], 1.5)
        if y2 > 0.97 and y1 > 0.03 and height_above_ground > obj_h + 0.5:
            # Bottom cut off (object close, below the camera): use the top of the box,
            # which is about obj_h above the ground
            top = self._ray_ned(u, y1, drone_q)
            if top[2] > 0.05:
                t = (height_above_ground - obj_h) / top[2]
                return px + t * top[0], py + t * top[1]
        ray = self._ray_ned(u, y2, drone_q)
        if ray[2] > 0.05 and height_above_ground > 0.3:
            t = height_above_ground / ray[2]
            n, e = px + t * ray[0], py + t * ray[1]
            if math.hypot(n - px, e - py) < 150:
                return n, e
        # Fallback: range from apparent height (angle between box top and bottom rays)
        top, bot = self._ray_ned(u, y1, drone_q), ray
        angle = abs(math.atan2(top[2], math.hypot(top[0], top[1])) -
                    math.atan2(bot[2], math.hypot(bot[0], bot[1])))
        rng = obj_h / max(1e-3, math.tan(angle))
        bearing = math.atan2(ray[1], ray[0])
        return px + rng * math.cos(bearing), py + rng * math.sin(bearing)

    def describe(self, det, drone_pos, drone_q):
        """Distance (m) and compass direction of a detection from the drone."""
        n, e = self.locate(det, drone_pos, drone_q)
        dn, de = n - float(drone_pos[0]), e - float(drone_pos[1])
        return round(math.hypot(dn, de), 1), compass(math.atan2(de, dn))

    def update(self, detections, drone_pos, drone_q, now=None):
        """Feed one frame of detections with the drone pose at that frame."""
        if self.mode == 'idle' or drone_pos is None or drone_q is None:
            return
        now = time.time() if now is None else now
        cands = [d for d in detections if 'bbox' in d]

        match = None
        if self.mode == 'searching':
            if self.target_id is not None:
                match = next((d for d in cands if d.get('id') == self.target_id), None)
            else:
                pool = [d for d in cands if not self.target_class or d['class'] == self.target_class]
                if pool:  # the biggest box is usually the closest object
                    match = max(pool, key=lambda d: (d['bbox'][2] - d['bbox'][0]) *
                                (d['bbox'][3] - d['bbox'][1]))
            if match is None:
                return
            self.target_class = match['class']
            self.target_id = match.get('id')
            self.pos = self.locate(match, drone_pos, drone_q)
            self.vel = (0.0, 0.0)
            self.last_seen = now
            self.hold_xy = (float(drone_pos[0]), float(drone_pos[1]))
            self.mode = {'follow': 'following', 'orbit': 'orbiting'}.get(self.want, 'locked')
            dist = math.hypot(self.pos[0] - drone_pos[0], self.pos[1] - drone_pos[1])
            verb = {'following': 'Following', 'orbiting': 'Orbiting'}.get(self.mode, 'Locked')
            self._event(f'{verb} {self.label()} about {dist:.0f} m away')
            return

        # Locked / following / orbiting: same ID first, else re-acquire the same
        # class near where the object should be now (IDs change after occlusion)
        match = next((d for d in cands if self.target_id is not None and d.get('id') == self.target_id), None)
        if match is None and self.pos is not None:
            pred = self._predicted(now)
            lost = now - self.last_seen
            gate = 4.0 + MAX_SPEED_MS.get(self.target_class, 10.0) * min(lost, 20.0)
            best = None
            for d in cands:
                if d['class'] != self.target_class:
                    continue
                p = self.locate(d, drone_pos, drone_q)
                err = math.hypot(p[0] - pred[0], p[1] - pred[1])
                if err < gate and (best is None or err < best[0]):
                    best = (err, d)
            if best:
                match = best[1]
                if match.get('id') != self.target_id:
                    self._event(f'Re-acquired {self.target_class} (now #{match.get("id")})')
                self.target_id = match.get('id')
                if lost > 2.0:   # long gap: restart the estimate from this sighting
                    self.pos, self.vel = self.locate(match, drone_pos, drone_q), (0.0, 0.0)
                    self.last_seen = now
                    self._event(f'{self.label()} back in view')
                    return
        if match is None:
            return

        if now - self.last_seen > 2.0:
            self._event(f'{self.label()} back in view')
        dt = max(1e-3, now - self.last_seen)
        self.last_seen = now
        if match['bbox'][3] > 0.97 and match['bbox'][1] < 0.03:
            return  # cut off at both ends: bearing only, no usable range
        p = self.locate(match, drone_pos, drone_q)

        # Reject readings that would need an impossible speed (bad box, wrong match)
        vmax = MAX_SPEED_MS.get(self.target_class, 10.0)
        pred = (self.pos[0] + self.vel[0] * min(dt, 2.0), self.pos[1] + self.vel[1] * min(dt, 2.0))
        if math.hypot(p[0] - pred[0], p[1] - pred[1]) > 3.0 + vmax * dt:
            self._rejected += 1
            if self._rejected < 4:
                return
            self.pos, self.vel = p, (0.0, 0.0)   # consistently elsewhere: trust it
            self._rejected = 0
            return
        self._rejected = 0

        a = 0.5  # smoothing
        new = (a * p[0] + (1 - a) * self.pos[0], a * p[1] + (1 - a) * self.pos[1])
        if dt < 2.0:
            v = ((new[0] - self.pos[0]) / dt, (new[1] - self.pos[1]) / dt)
            vx, vy = 0.7 * self.vel[0] + 0.3 * v[0], 0.7 * self.vel[1] + 0.3 * v[1]
            speed = math.hypot(vx, vy)
            if speed > vmax:
                vx, vy = vx * vmax / speed, vy * vmax / speed
            self.vel = (vx, vy)
        self.pos = new

    def _predicted(self, now):
        lead = min(2.0, max(0.0, now - self.last_seen))
        return self.pos[0] + self.vel[0] * lead, self.pos[1] + self.vel[1] * lead

    # ─── Control ────────────────────────────────────────────────────────

    def _outside_bubble(self, gx, gy, tx, ty, px, py):
        """Push a planned point out of the safety bubble around the object."""
        dx, dy = gx - tx, gy - ty
        d = math.hypot(dx, dy)
        if d >= MIN_FOLLOW_DISTANCE_M:
            return gx, gy
        if d < 1e-3:   # pick the side the drone is on
            dx, dy, d = px - tx, py - ty, max(1e-3, math.hypot(px - tx, py - ty))
        return tx + MIN_FOLLOW_DISTANCE_M * dx / d, ty + MIN_FOLLOW_DISTANCE_M * dy / d

    def _toward(self, gx, gy, px, py):
        """Limit how far ahead of the drone the setpoint is (sets the flying speed)."""
        lead = self.speed * 1.5
        ex, ey = gx - px, gy - py
        e = math.hypot(ex, ey)
        if e > lead:
            return px + ex * lead / e, py + ey * lead / e
        return gx, gy

    def setpoint_tick(self, drone_pos, drone_q, dt=0.1, now=None):
        """Return (x, y, z, yaw) to fly to, or None when idle.
        Also sets self.feedforward (velocity hint in m/s, north/east)."""
        self.feedforward = (0.0, 0.0)
        if self.mode == 'idle' or drone_pos is None or drone_q is None:
            return None
        now = time.time() if now is None else now
        px, py, pz = (float(v) for v in drone_pos)
        yaw_now = yaw_from_quat(drone_q)
        if self.setpoint is None:   # start no lower than the follow altitude (e.g. during take-off)
            self.setpoint = (px, py, min(pz, -self.altitude), yaw_now)
        sx, sy, sz, syaw = self.setpoint

        if self.mode == 'searching':
            searched = now - self.search_started
            if searched > SEARCH_TIMEOUT_S:
                self._event(f'No {self.target_class or "object"} found, holding position')
                self.reset()
                return (sx, sy, sz, syaw)
            if searched < 2 * math.pi / SEARCH_TURN_RATE:
                # One slow full turn so the camera sweeps all around
                self.setpoint = (sx, sy, sz, wrap(syaw + SEARCH_TURN_RATE * dt))
            elif not self._watch_reported:
                self._event('Turned all the way round without a match; still watching')
                self._watch_reported = True
            return self.setpoint

        lost = now - self.last_seen
        if lost > 2.0 and not self._lost_reported:
            self._event(f'Lost sight of {self.label()}, holding and watching for it')
            self._lost_reported = True
        elif lost <= 2.0:
            self._lost_reported = False

        # Where the object is (or should be): extrapolate up to 2 s from its last motion
        tx, ty = self._predicted(now)
        yaw = math.atan2(ty - py, tx - px)
        near = math.hypot(px - tx, py - ty) < MIN_FOLLOW_DISTANCE_M + 2.0

        # Lost while close: climb and back away, and stay there until it is seen again
        if lost <= 2.0:
            self._retreating = False
            self._retreat_reported = False
        elif (near or self._retreating) and self.mode in ('following', 'orbiting'):
            self._retreating = True
            if not self._retreat_reported:
                self._event(f'Lost {self.label()} close by: climbing and backing away')
                self._retreat_reported = True
            dx, dy = px - tx, py - ty
            d = max(1e-3, math.hypot(dx, dy))
            gx, gy = tx + (MIN_FOLLOW_DISTANCE_M + 3.0) * dx / d, ty + (MIN_FOLLOW_DISTANCE_M + 3.0) * dy / d
            gx, gy = self._toward(gx, gy, px, py)
            gz = -(self.altitude + RETREAT_CLIMB_M)
            # Face where it was; after a while turn slowly to look for it
            gyaw = yaw if lost < CHASE_LOST_S else wrap(syaw + SEARCH_TURN_RATE * dt)
            self.setpoint = (gx, gy, sz + max(-1.0 * dt, min(1.0 * dt, gz - sz)), gyaw)
            return self.setpoint

        scan_after = 5.0 if self.mode == 'locked' else CHASE_LOST_S
        if lost > scan_after:
            # Out of sight for a while: stay put and turn slowly to find it again
            if not self._scan_reported:
                self._event(f'Scanning for {self.label()}')
                self._scan_reported = True
            hx, hy = self.hold_xy if self.mode == 'locked' and self.hold_xy else (sx, sy)
            self.setpoint = (hx, hy, sz, wrap(syaw + SEARCH_TURN_RATE * dt))
            return self.setpoint
        self._scan_reported = False

        if self.mode == 'locked':
            # Stay put, keep facing the object
            hx, hy = self.hold_xy if self.hold_xy else (sx, sy)
            self.setpoint = (hx, hy, sz, yaw)
            return self.setpoint

        if self.mode == 'orbiting':
            r = self.orbit_radius
            if self.orbit_angle is None:   # start from where the drone is now
                self.orbit_angle = math.atan2(py - ty, px - tx)
            # Only advance round the circle once the drone is close to it
            if abs(math.hypot(px - tx, py - ty) - r) < 2.0:
                self.orbit_angle = wrap(self.orbit_angle + self.orbit_dir * self.orbit_speed / r * dt)
            gx, gy = tx + r * math.cos(self.orbit_angle), ty + r * math.sin(self.orbit_angle)
            tang = self.orbit_angle + self.orbit_dir * math.pi / 2
            ffx, ffy = self.orbit_speed * math.cos(tang), self.orbit_speed * math.sin(tang)
        else:
            # Following: stand off `distance` from the object on the drone's side
            dx, dy = px - tx, py - ty
            d = math.hypot(dx, dy)
            if d < 1e-3:
                dx, dy, d = -math.cos(yaw_now), -math.sin(yaw_now), 1.0
            gx, gy = tx + self.distance * dx / d, ty + self.distance * dy / d
            ffx, ffy = self.vel if lost < 2.0 else (0.0, 0.0)

        gx, gy = self._outside_bubble(gx, gy, tx, ty, px, py)
        gx, gy = self._toward(gx, gy, px, py)
        gx, gy = self._outside_bubble(gx, gy, tx, ty, px, py)
        gz = sz + max(-1.0 * dt, min(1.0 * dt, -self.altitude - sz))
        self.setpoint = (gx, gy, gz, yaw)
        self.feedforward = (ffx, ffy)
        return self.setpoint

    def status(self, drone_pos=None, now=None):
        now = time.time() if now is None else now
        s = {'mode': self.mode}
        if self.mode != 'idle':
            s.update(target=self.label(), target_class=self.target_class, target_id=self.target_id)
        if self.pos is not None:
            s['target_ned'] = [round(self.pos[0], 1), round(self.pos[1], 1)]
            s['seconds_since_seen'] = round(now - self.last_seen, 1)
            if drone_pos is not None:
                s['distance_m'] = round(math.hypot(self.pos[0] - float(drone_pos[0]),
                                                   self.pos[1] - float(drone_pos[1])), 1)
        if self.mode == 'following':
            s.update(follow_distance=self.distance, follow_altitude=self.altitude)
        if self.mode == 'orbiting':
            s.update(orbit_radius=self.orbit_radius, orbit_speed=self.orbit_speed,
                     orbit_direction='clockwise' if self.orbit_dir > 0 else 'anticlockwise')
        return s

    def _event(self, text):
        self.events.append(text)
