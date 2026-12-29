"""Unit tests for lock/follow geometry and control (no ROS or simulator needed)."""
import math

from drone_agent.target_tracker import TargetTracker, MIN_FOLLOW_DISTANCE_M

LEVEL_NORTH = [1.0, 0.0, 0.0, 0.0]          # PX4 quaternion w,x,y,z: level, facing north


def yaw_q(yaw):
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def box_for(tr, north, east, drone=(0, 0, -5), yaw=0.0, height=1.7):
    """Synthetic YOLO box for a person standing at (north, east), for a level drone."""
    dn, de = north - drone[0], east - drone[1]
    fwd = dn * math.cos(yaw) + de * math.sin(yaw)
    right = -dn * math.sin(yaw) + de * math.cos(yaw)
    c, s = math.cos(tr.cam_pitch), math.sin(tr.cam_pitch)

    def project(down):                         # body FRD point -> camera image
        xc, zc = c * fwd + s * down, -s * fwd + c * down
        return 0.5 + right / xc / (2 * tr.tan_h), 0.5 + zc / xc / (2 * tr.tan_v)

    u, v_bottom = project(-drone[2])
    _, v_top = project(-drone[2] - height)
    return {'id': 7, 'class': 'person', 'confidence': 0.9,
            'bbox': [u - 0.02, v_top, u + 0.02, v_bottom]}


def test_locate_ahead_and_to_the_side():
    tr = TargetTracker()
    n, e = tr.locate(box_for(tr, 10, 0), (0, 0, -5), LEVEL_NORTH)
    assert abs(n - 10) < 0.05 and abs(e) < 0.05
    n, e = tr.locate(box_for(tr, 12, 4), (0, 0, -5), LEVEL_NORTH)
    assert abs(n - 12) < 0.05 and abs(e - 4) < 0.05
    q = yaw_q(math.pi / 2)                    # facing east
    n, e = tr.locate(box_for(tr, 1, 9, yaw=math.pi / 2), (0, 0, -5), q)
    assert abs(n - 1) < 0.05 and abs(e - 9) < 0.05


def test_lock_holds_position_and_faces_target():
    tr = TargetTracker()
    tr.lock(target_class='person', now=0)
    tr.update([box_for(tr, 10, 5)], (0, 0, -5), LEVEL_NORTH, now=0)
    assert tr.mode == 'locked' and tr.target_id == 7
    x, y, z, yaw = tr.setpoint_tick((0, 0, -5), LEVEL_NORTH, now=0.1)
    assert (x, y) == (0.0, 0.0) and abs(yaw - math.atan2(5, 10)) < 0.01


def test_follow_converges_to_standoff_and_never_closer_than_minimum():
    tr = TargetTracker(distance=2.0, altitude=5.0)   # 2 m asked: clamped to the minimum
    assert tr.distance == 2.0
    tr.lock(target_class='person', follow=True, distance=2.0, now=0)
    assert tr.distance == MIN_FOLLOW_DISTANCE_M
    drone = [0.0, 0.0, -5.0]
    t = 0.0
    for _ in range(400):                       # 40 s, perfect position tracking
        tr.update([box_for(tr, 20, 0, drone=drone)], drone, LEVEL_NORTH, now=t)
        x, y, z, _ = tr.setpoint_tick(drone, LEVEL_NORTH, now=t)
        drone = [x, y, z]
        t += 0.1
    assert abs(drone[0] - (20 - MIN_FOLLOW_DISTANCE_M)) < 0.5 and abs(drone[1]) < 0.5


def test_lost_target_holds_then_reacquires_with_new_id():
    tr = TargetTracker()
    tr.lock(target_class='person', now=0)
    tr.update([box_for(tr, 10, 0)], (0, 0, -5), LEVEL_NORTH, now=0)
    tr.setpoint_tick((0, 0, -5), LEVEL_NORTH, now=0.1)
    tr.setpoint_tick((0, 0, -5), LEVEL_NORTH, now=3.0)
    assert any('Lost sight' in e for e in tr.events)
    d = box_for(tr, 10.5, 0)
    d['id'] = 12
    tr.update([d], (0, 0, -5), LEVEL_NORTH, now=4.0)
    assert tr.target_id == 12 and any('Re-acquired' in e for e in tr.events)


def test_unlock_reports_and_goes_idle():
    tr = TargetTracker()
    tr.lock(target_id=3, now=0)
    tr.unlock()
    assert tr.mode == 'idle' and tr.events[-1].startswith('Released')


def test_follow_keeps_going_towards_last_seen_spot_then_scans():
    tr = TargetTracker(distance=8.0)
    tr.lock(target_class='person', follow=True, now=0)
    drone = [0.0, 0.0, -5.0]
    tr.update([box_for(tr, 20, 0, drone=drone)], drone, LEVEL_NORTH, now=0)
    t = 0.1
    while t < 5:                                   # target out of sight from now on
        x, y, z, _ = tr.setpoint_tick(drone, LEVEL_NORTH, now=t)
        drone = [x, y, z]
        t += 0.1
    assert drone[0] > 10                           # moved towards it while lost
    held = None
    for _ in range(100):                           # well past CHASE_LOST_S
        x, y, z, _ = tr.setpoint_tick(drone, LEVEL_NORTH, now=t)
        drone = [x, y, z]
        t += 0.1
    held = drone[:]
    x, y, z, yaw1 = tr.setpoint_tick(drone, LEVEL_NORTH, now=t + 5)
    x2, y2, z2, yaw2 = tr.setpoint_tick(drone, LEVEL_NORTH, now=t + 5.1)
    assert abs(x - held[0]) < 1e-6 and abs(y - held[1]) < 1e-6   # holds position...
    assert yaw2 != yaw1                                            # ...and turns to scan
    assert any('Scanning' in e for e in tr.events)


def test_bad_reading_far_away_is_ignored():
    tr = TargetTracker()
    tr.lock(target_class='person', follow=True, now=0)
    tr.update([box_for(tr, 10, 0)], (0, 0, -5), LEVEL_NORTH, now=0)
    tr.update([box_for(tr, 10.3, 0)], (0, 0, -5), LEVEL_NORTH, now=0.5)
    before = tr.pos
    tr.update([box_for(tr, 10, -30)], (0, 0, -5), LEVEL_NORTH, now=1.0)   # 30 m jump in 0.5 s
    assert tr.pos == before
    assert math.hypot(*tr.vel) <= 3.0


def test_reacquires_far_from_last_spot_after_a_long_gap():
    tr = TargetTracker()
    tr.lock(target_class='person', follow=True, now=0)
    tr.update([box_for(tr, 10, 0)], (0, 0, -5), LEVEL_NORTH, now=0)
    d = box_for(tr, 10, 12)                   # walked 12 m east while out of sight for 8 s
    d['id'] = 40
    tr.update([d], (0, 0, -5), LEVEL_NORTH, now=8)
    assert tr.target_id == 40 and abs(tr.pos[1] - 12) < 0.1


def test_locate_with_camera_tilted_down():
    tr = TargetTracker(camera_pitch_rad=math.radians(25))
    for n, e in [(6, 0), (10, 3), (4, -2)]:
        got = tr.locate(box_for(tr, n, e), (0, 0, -5), LEVEL_NORTH)
        assert abs(got[0] - n) < 0.05 and abs(got[1] - e) < 0.05


def test_never_plans_inside_the_safety_bubble():
    tr = TargetTracker(camera_pitch_rad=math.radians(25))
    tr.lock(target_class='person', follow=True, now=0)
    drone = [0.0, 0.0, -5.0]
    tr.update([box_for(tr, 6, 0, drone=drone)], drone, LEVEL_NORTH, now=0)
    t = 0.0
    for i in range(200):                       # person walks straight at the drone and past it
        person_n = 6 - 1.2 * t
        if person_n > 3:                        # still in view
            tr.update([box_for(tr, person_n, 0, drone=drone)], drone, LEVEL_NORTH, now=t)
        x, y, z, _ = tr.setpoint_tick(drone, LEVEL_NORTH, now=t)
        tn, te = tr._predicted(t)
        assert math.hypot(x - tn, y - te) >= 5.0 - 1e-6
        drone = [x, y, z]
        t += 0.1


def test_lost_close_by_climbs_and_backs_away():
    tr = TargetTracker(altitude=5.0)
    tr.lock(target_class='person', follow=True, now=0)
    drone = [0.0, 0.0, -5.0]
    tr.update([box_for(tr, 5.5, 0, drone=drone)], drone, LEVEL_NORTH, now=0)
    t = 2.5
    for _ in range(80):                        # 8 s without seeing it
        x, y, z, _ = tr.setpoint_tick(drone, LEVEL_NORTH, now=t)
        drone = [x, y, z]
        t += 0.1
    assert any('backing away' in e for e in tr.events)
    assert -drone[2] > 7.5                     # climbed
    assert math.hypot(drone[0] - tr.pos[0], drone[1] - tr.pos[1]) > 7.5   # backed off


def test_orbit_circles_at_radius_and_keeps_facing_target():
    tr = TargetTracker(speed=3.0)
    tr.lock(target_class='person', orbit=True, radius=8, orbit_speed=2.0, now=0)
    drone = [0.0, 0.0, -5.0]
    tr.update([box_for(tr, 8, 0, drone=drone)], drone, LEVEL_NORTH, now=0)
    assert tr.mode == 'orbiting'
    t, angles = 0.0, []
    for _ in range(600):                       # 60 s; target seen every tick, standing still
        yaw = math.atan2(0 - drone[1], 8 - drone[0])
        q = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        tr.update([box_for(tr, 8, 0, drone=drone, yaw=yaw)], drone, q, now=t)
        x, y, z, sp_yaw = tr.setpoint_tick(drone, q, now=t)
        drone = [x, y, z]
        angles.append(math.atan2(drone[1], drone[0] - 8))
        t += 0.1
    r = math.hypot(drone[0] - 8, drone[1])
    assert abs(r - 8) < 0.6
    assert abs(sp_yaw - math.atan2(-drone[1], 8 - drone[0])) < 0.2
    swept = sum(abs(math.remainder(b - a, 2 * math.pi)) for a, b in zip(angles, angles[1:]))
    assert swept > 2 * math.pi * 0.9           # went (nearly) all the way round


def test_close_person_with_feet_cut_off_is_still_located():
    tr = TargetTracker(camera_pitch_rad=math.radians(25))
    d = box_for(tr, 2.0, 0.3)                  # 2 m ahead, 5 m below: feet below the frame
    assert d['bbox'][3] > 1.0 and d['bbox'][1] < 0.97
    d['bbox'][3] = 1.0                          # YOLO clips the box at the image edge
    n, e = tr.locate(d, (0, 0, -5), LEVEL_NORTH)
    assert abs(n - 2.0) < 0.1 and abs(e - 0.3) < 0.1


def test_person_walking_into_the_drone_pushes_it_away():
    tr = TargetTracker(camera_pitch_rad=math.radians(25))
    tr.lock(target_class='person', follow=True, now=0)
    drone = [0.0, 0.0, -5.0]
    t, closest = 0.0, 99.0
    for _ in range(150):                        # person walks from 9 m straight at the drone
        pn = 9 - 1.1 * t
        d = box_for(tr, pn, 0, drone=drone)
        d['bbox'] = [max(0.0, d['bbox'][0]), max(0.0, d['bbox'][1]), min(1.0, d['bbox'][2]), min(1.0, d['bbox'][3])]
        if d['bbox'][1] < 0.97:
            tr.update([d], drone, LEVEL_NORTH, now=t)
        x, y, z, _ = tr.setpoint_tick(drone, LEVEL_NORTH, now=t)
        drone = [x, y, z]                       # perfect tracking of the setpoint
        closest = min(closest, math.hypot(drone[0] - pn, drone[1]))
        t += 0.1
    assert closest > 4.0
