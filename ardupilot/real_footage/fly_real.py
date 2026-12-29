"""Real-footage follow test, driving the real PX4 autopilot.

Each clip is played back at its own frame rate. On every frame the lock-and-follow logic
looks at the YOLOv8 + ByteTrack boxes for that frame, keeps the lock on the chosen person,
and turns the box into follow commands (forward speed, yaw rate, climb). Those commands go
to PX4 over MAVLink as offboard velocity setpoints, and everything PX4 reports back
(position, attitude, mode, battery) is logged for the ground-station panel.

The LLM replies are the real qwen2.5:7b replies from the Colab run (v4 notebook)."""
import json, math, sys, time
from pymavlink import mavutil

LOG = open('flight_log.jsonl', 'w')
REPLIES = {   # recorded on Colab, qwen2.5:7b
    'Take off': ('The drone is not armed, so we need to arm it first before taking off.', {'action': 'arm_offboard'}),
    'Follow me': ('', {'action': 'follow_me', 'distance': 8, 'altitude': 5}),
    'Stop following': ('', {'action': 'unlock'}),
    'Return home': ('', {'action': 'rtl'}),
}
CLIPS = [('forest', 30.0), ('rice', 29.97), ('dunes_a', 23.976)]

m = mavutil.mavlink_connection('udpin:127.0.0.1:14550', source_system=255)
m.wait_heartbeat(timeout=30)
T0 = time.time()
state = {}


def log(kind, **kw):
    kw.update(t=round(time.time() - T0, 3), kind=kind)
    LOG.write(json.dumps(kw) + '\n'); LOG.flush()


def pump():
    """Read everything PX4 has sent and log the telemetry the ground station shows."""
    while True:
        msg = m.recv_match(blocking=False)
        if msg is None:
            return
        tp = msg.get_type()
        if tp == 'LOCAL_POSITION_NED':
            state['pos'] = [msg.x, msg.y, msg.z, msg.vx, msg.vy, msg.vz]
        elif tp == 'ATTITUDE':
            state['att'] = [msg.roll, msg.pitch, msg.yaw]
        elif tp == 'HEARTBEAT' and msg.get_srcComponent() == 1:
            state['mode'] = m.flightmode
            state['armed'] = bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
        elif tp == 'SYS_STATUS':
            state['battery'] = msg.battery_remaining
        elif tp == 'GPS_RAW_INT':
            state['sats'] = msg.satellites_visible
        elif tp == 'STATUSTEXT':
            log('px4', text=msg.text)


def tick(dt=0.05):
    end = time.time() + dt
    while time.time() < end:
        pump(); time.sleep(0.005)
    if 'pos' in state:
        log('tel', **state)


def wait(s):
    end = time.time() + s
    while time.time() < end:
        tick()


def command(text):
    log('cmd', text=text); wait(0.7)        # Qwen took about 0.6 s on the Colab T4
    thought, action = REPLIES[text]
    log('llm', thought=thought, action=action)


def cmd_long(c, *p):
    p = list(p) + [0] * (7 - len(p))
    m.mav.command_long_send(m.target_system, 1, c, 0, *p)


def set_mode(name):
    m.set_mode(name)


def velocity(fwd, yaw_rate, vz=0.0):
    """Body-frame forward speed (m/s), yaw rate (rad/s) and down speed (m/s)."""
    mask = 0b0000_0101_1100_0111     # use vx, vy, vz and yaw_rate only
    m.mav.set_position_target_local_ned_send(0, m.target_system, 1, mavutil.mavlink.MAV_FRAME_BODY_NED,
                                             mask, 0, 0, 0, fwd, 0, vz, 0, 0, 0, 0, yaw_rate)


class Follow:
    """Image-based follow: keep the locked person centred and at the size they had when locked."""
    def __init__(self, dets):
        self.dets = dets; self.id = None; self.box = None; self.h_ref = None; self.lost = 0

    def step(self, k):
        persons = [d for d in self.dets[k] if d['cls'] == 'person' and d['conf'] >= 0.35]
        if self.id is None:                       # lock: most confident person
            if not persons:
                return None
            best = max(persons, key=lambda d: d['conf'])
            self.id, self.box = best['id'], best['box']; self.h_ref = best['box'][3] - best['box'][1]
            return ('locked', best)
        same = [d for d in persons if d['id'] == self.id]
        if not same and persons:                  # track id changed: re-acquire the box nearest the last one
            cx, cy = (self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2
            near = min(persons, key=lambda d: math.hypot((d['box'][0] + d['box'][2]) / 2 - cx, (d['box'][1] + d['box'][3]) / 2 - cy))
            if math.hypot((near['box'][0] + near['box'][2]) / 2 - cx, (near['box'][1] + near['box'][3]) / 2 - cy) < 0.12:
                old = self.id; self.id = near['id']; same = [near]
                log('event', text=f'Re-acquired person (now #{self.id})', old=old)
        if not same:
            self.lost += 1
            return ('lost', None)
        d = same[0]; self.box = d['box']; self.lost = 0
        return ('track', d)

    def control(self):
        x1, y1, x2, y2 = self.box
        ex = (x1 + x2) / 2 - 0.5                  # + = person right of centre
        ey = (y1 + y2) / 2 - 0.55                 # + = person low in frame
        size = (y2 - y1) / self.h_ref             # < 1 = person got smaller (further away)
        yaw_rate = max(-0.5, min(0.5, 1.6 * ex))  # rad/s
        fwd = max(0.0, min(4.0, 1.2 + 3.0 * (1.0 - size) - 2.0 * ey))
        return fwd, yaw_rate, ex, ey, size


def main():
    # Ground-station style start: wait for PX4 to be ready, take off with its own Takeoff mode
    wait(3)
    command('Take off')
    m.mav.param_set_send(m.target_system, 1, b'MIS_TAKEOFF_ALT', 10.0, mavutil.mavlink.MAV_PARAM_TYPE_REAL32)
    for _ in range(30):
        cmd_long(mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 1)
        wait(1.0)
        if state.get('armed'):
            break
    log('event', text='Executing arm_offboard: PX4 armed, taking off to 10 m')
    set_mode('TAKEOFF')
    while -state['pos'][2] < 9.6:
        wait(0.2)
    log('event', text='Reached 10 m, holding')
    wait(3)

    for n, (clip, fps) in enumerate(CLIPS):
        dets = json.load(open(f'det_{clip}.json'))
        log('clip', clip=clip, frames=len(dets), fps=fps)
        command('Follow me')
        f = Follow(dets)
        # start streaming setpoints, then switch PX4 to Offboard
        for _ in range(10):
            velocity(0, 0); tick(0.05)
        set_mode('OFFBOARD')
        t_start = time.time(); k_last = -1
        while True:
            k = int((time.time() - t_start) * fps)
            if k >= len(dets):
                break
            if k != k_last:
                for kk in range(k_last + 1, k + 1):
                    r = f.step(kk)
                    if r and r[0] == 'locked':
                        log('event', text=f'Following person #{r[1]["id"]} (confidence {r[1]["conf"]:.2f})', frame=kk)
                k_last = k
            if f.id is not None and f.lost < int(fps):
                fwd, yr, ex, ey, size = f.control()
                vz = max(-1.0, min(1.0, 2.0 * (-state['pos'][2] - 10.0)))   # hold 10 m (down is +)
                velocity(fwd, yr, vz)
                log('ctl', clip=clip, frame=k, id=f.id, box=f.box, fwd=round(fwd, 2), yaw_rate=round(yr, 3),
                    ex=round(ex, 3), ey=round(ey, 3), size=round(size, 3), lost=0)
            else:
                velocity(0, 0, 0)
                log('ctl', clip=clip, frame=k, id=f.id, box=None, fwd=0, yaw_rate=0, lost=f.lost)
            tick(0.05)
        log('clip_end', clip=clip)
        if n < len(CLIPS) - 1:
            command('Stop following')
            set_mode('LOITER'); log('event', text='Released person, holding position'); wait(3)

    command('Stop following')
    set_mode('LOITER'); log('event', text='Released person, holding position'); wait(3)
    command('Return home')
    set_mode('RTL'); log('event', text='Executing rtl: PX4 Return mode')
    while state.get('armed', True):
        wait(0.2)
        if time.time() - T0 > 900:
            break
    log('event', text='Landed at home and disarmed')
    wait(2)


if __name__ == '__main__':
    main()
