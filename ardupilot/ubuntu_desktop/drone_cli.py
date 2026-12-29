#!/usr/bin/env -S python3 -u
"""drone_cli: type commands for the drone. An LLM turns each command into an action, and the
action is flown on ArduPilot over MAVLink. The 'detection' window shows the drone camera with
the live YOLO detections from detect_live.py and the lock on the target."""
import argparse, json, math, os, queue, re, socket, sys, threading, time, urllib.request
import cv2, numpy as np
from pymavlink import mavutil

ap = argparse.ArgumentParser()
ap.add_argument('--connect', default='tcp:127.0.0.1:5762')
ap.add_argument('--camera', required=True, help='camera stream (video file)')
ap.add_argument('--camera-start', type=int, default=0)
ap.add_argument('--alt', type=float, default=10.0)
ap.add_argument('--detector', default='127.0.0.1:9870')
ap.add_argument('--listen', default='127.0.0.1:9871')
ap.add_argument('--ollama', default='http://127.0.0.1:11434')
args = ap.parse_args()
T0 = time.time(); os.makedirs('logs', exist_ok=True)
LOG = open(f'logs/{time.strftime("%Y%m%d-%H%M%S")}.jsonl', 'w')


def log(kind, **kw):
    kw.update(t=round(time.time() - T0, 3), kind=kind); LOG.write(json.dumps(kw) + '\n'); LOG.flush()


def say(s, c=''):
    col = {'cyan': '\033[96m', 'green': '\033[92m', 'yellow': '\033[93m', 'grey': '\033[37m', 'purple': '\033[95m', 'blue': '\033[94m'}.get(c, '')
    print(f'{col}{s}\033[0m', flush=True)


SYSTEM = ('You control a drone. Reply with ONLY a JSON object {"thought": "...", "action": "..."} plus parameters. Actions: arm_offboard, '
          'follow_me {distance, altitude}, lock_target {target_class}, unlock, rtl, hold.')
RECORDED = {'take off': {'thought': 'The drone is not armed, so we need to arm it first before taking off.', 'action': 'arm_offboard'},
            'follow me': {'thought': '', 'action': 'follow_me', 'distance': 8, 'altitude': 5},
            'stop following': {'thought': '', 'action': 'unlock'}, 'return home': {'thought': '', 'action': 'rtl'}}


def ask_llm(text):
    try:
        body = json.dumps({'model': 'qwen2.5:7b', 'stream': False, 'format': 'json',
                           'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': text}]}).encode()
        out = json.loads(urllib.request.urlopen(urllib.request.Request(args.ollama + '/api/chat', data=body), timeout=60).read())['message']['content']
        return json.loads(out), 'qwen2.5:7b'
    except Exception:
        k = text.strip().lower().rstrip('.!?')
        if k in RECORDED: return dict(RECORDED[k]), 'qwen2.5:7b (recorded reply)'
        if 'lock' in k: return {'thought': '', 'action': 'lock_target', 'target_class': 'person'}, 'keyword parser'
        return {'thought': '', 'action': 'hold'}, 'keyword parser'


# ---------------- ArduPilot
say(f'Connecting to ArduPilot on {args.connect} ...', 'grey')
m = mavutil.mavlink_connection(args.connect, source_system=254)
m.wait_heartbeat(timeout=60)
say(f'Heartbeat from system {m.target_system}: ArduCopter, mode {m.flightmode}', 'green')
m.mav.request_data_stream_send(m.target_system, 1, mavutil.mavlink.MAV_DATA_STREAM_ALL, 10, 1)
st = {'mode': m.flightmode}


def pump():
    while True:
        msg = m.recv_match(blocking=False)
        if msg is None: return
        tp = msg.get_type()
        if tp == 'LOCAL_POSITION_NED': st['pos'] = [msg.x, msg.y, msg.z, msg.vx, msg.vy, msg.vz]
        elif tp == 'GLOBAL_POSITION_INT': st['alt'] = msg.relative_alt / 1000.0
        elif tp == 'HEARTBEAT' and msg.get_srcSystem() == m.target_system and msg.type != mavutil.mavlink.MAV_TYPE_GCS:
            if st.get('mode') != m.flightmode: say(f'  ArduPilot mode -> {m.flightmode}', 'purple'); log('mode', mode=m.flightmode)
            st['mode'] = m.flightmode; st['armed'] = m.motors_armed()
        elif tp == 'STATUSTEXT':
            say(f'  APM: {msg.text}', 'grey'); log('ap', text=msg.text)


def set_mode(n): m.set_mode(m.mode_mapping()[n])


def velocity(fwd, yaw_rate, vz=0.0):
    m.mav.set_position_target_local_ned_send(0, m.target_system, 1, mavutil.mavlink.MAV_FRAME_BODY_OFFSET_NED,
                                             0b0000_0101_1100_0111, 0, 0, 0, fwd, 0, vz, 0, 0, 0, 0, yaw_rate)


# ---------------- camera + detections
cap = cv2.VideoCapture(args.camera); FPS = cap.get(cv2.CAP_PROP_FPS) or 30; NF = int(cap.get(7))
W0, H0 = int(cap.get(3)), int(cap.get(4)); sc = min(640 / W0, 480 / H0); DW, DH = int(W0 * sc) // 2 * 2, int(H0 * sc) // 2 * 2
det_rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); h_, p_ = args.listen.split(':'); det_rx.bind((h_, int(p_))); det_rx.setblocking(False)
det_tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); dh, dp = args.detector.split(':')
cam = {'on': False, 't0': None, 'k': args.camera_start, 'ended': False}
dets = []; dets_k = -1


class Target:
    def __init__(self): self.reset()
    def reset(self): self.on = False; self.mode = None; self.tid = None; self.box = None; self.h_ref = None; self.lost = 0; self.conf = 0

    def update(self, ds):
        ps = [d for d in ds if d['cls'] == 'person' and d['conf'] >= 0.35]
        if not self.on: return
        if self.tid is None:
            if not ps: return
            c = max(ps, key=lambda d: d['conf']); self.tid, self.box, self.conf = c['id'], c['box'], c['conf']; self.h_ref = c['box'][3] - c['box'][1]
            say(f'  Target locked: person id:{c["id"]} (conf {c["conf"]:.2f})', 'green'); log('event', text='locked', id=c['id']); return
        same = [d for d in ps if d['id'] == self.tid]
        if not same and ps:
            cx, cy = (self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2
            n = min(ps, key=lambda d: math.hypot((d['box'][0] + d['box'][2]) / 2 - cx, (d['box'][1] + d['box'][3]) / 2 - cy))
            if math.hypot((n['box'][0] + n['box'][2]) / 2 - cx, (n['box'][1] + n['box'][3]) / 2 - cy) < 0.06 * (1 + min(self.lost, 10) / 3):
                self.tid = n['id']; same = [n]
        if same: self.box, self.conf = same[0]['box'], same[0]['conf']; self.lost = 0
        else: self.lost += 1

    def control(self):
        x1, y1, x2, y2 = self.box; ex = (x1 + x2) / 2 - 0.5; ey = (y1 + y2) / 2 - 0.55; size = (y2 - y1) / self.h_ref
        yaw = max(-0.5, min(0.5, 1.6 * ex)); fwd = max(0.0, min(4.0, 1.2 + 3.0 * (1 - size) - 2.0 * ey)) if self.mode == 'follow' else 0.0
        return fwd, yaw, ex, ey, size


tgt = Target()


def start_camera():
    cam.update(on=True, t0=time.time() - (cam['k'] - args.camera_start) / FPS, ended=False)
    det_tx.sendto(json.dumps({'cmd': 'start', 'clip': os.path.abspath(args.camera), 'fps': FPS, 't0': cam['t0'], 'k0': args.camera_start}).encode(), (dh, int(dp)))


def execute(text):
    log('cmd', text=text)
    if text.lower() in ('quit', 'exit'): return False
    t = time.time(); out, src = ask_llm(text); dt = time.time() - t
    log('llm', action=out, source=src)
    say(f'  [{src}] {out.get("thought") or "(no thought)"}', 'grey')
    say(f'  action: {json.dumps({k: v for k, v in out.items() if k != "thought"})}', 'cyan')
    a = out.get('action')
    if a == 'arm_offboard':
        set_mode('GUIDED')
        for _ in range(20):
            m.arducopter_arm(); time.sleep(1); pump()
            if m.motors_armed(): break
        m.mav.command_long_send(m.target_system, 1, mavutil.mavlink.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, 0, args.alt)
        say(f'  MAVLink: COMMAND_LONG MAV_CMD_NAV_TAKEOFF alt={args.alt:g}', 'blue')
    elif a in ('follow_me', 'lock_target', 'follow_target'):
        set_mode('GUIDED'); tgt.reset(); tgt.on = True; tgt.mode = 'lock' if a == 'lock_target' else 'follow'
        if not cam['on']: start_camera()
        say('  Searching for the person in the camera ...', 'green')
    elif a == 'unlock':
        tgt.reset(); set_mode('GUIDED'); velocity(0, 0); say('  Target released, holding position', 'green')
    elif a == 'rtl':
        tgt.reset(); set_mode('RTL'); say('  Returning to launch', 'green')
    else:
        velocity(0, 0)
    return True


cmds = queue.Queue()
def reader():
    while True:
        try: s = input('\033[1;97mdrone> \033[0m')
        except EOFError: return
        s = ''.join(ch for ch in re.sub(r'\x1b\[[0-9;?]*[A-Za-z]', '', s) if ch.isprintable()).strip()
        if s: cmds.put(s)


cv2.namedWindow('detection', cv2.WINDOW_AUTOSIZE)
blank = np.zeros((DH, DW, 3), np.uint8); cv2.imshow('detection', blank); cv2.waitKey(1)
say('Ready. Commands: take off | follow me | lock the person | stop following | return home | quit', 'yellow')
threading.Thread(target=reader, daemon=True).start()
frame = blank.copy(); kcur = -1; last_send = 0; last_print = 0; running = True
G, R = (60, 220, 60), (40, 40, 235)
while running:
    pump()
    while not cmds.empty(): running = execute(cmds.get())
    try:
        while True:
            msg = json.loads(det_rx.recv(65536)); dets, dets_k = msg['dets'], msg['k']; tgt.update(dets)
            log('det', k=dets_k, n=len(dets), target=tgt.box if tgt.on and tgt.lost == 0 else None, id=tgt.tid)
    except BlockingIOError:
        pass
    if cam['on']:
        k = args.camera_start + int((time.time() - cam['t0']) * FPS)
        if k >= NF:
            cam['on'] = False; cam['ended'] = True; tgt.reset(); set_mode('GUIDED'); velocity(0, 0)
            det_tx.sendto(b'{"cmd":"stop"}', (dh, int(dp))); say('  Camera stream ended, holding position', 'yellow'); log('event', text='camera ended')
        else:
            while kcur < k:
                ok = cap.grab(); kcur += 1
            ok, f = cap.retrieve()
            if ok: frame = cv2.resize(f, (DW, DH), interpolation=cv2.INTER_AREA)
            cam['k'] = k
    view = frame.copy() if (cam['on'] or cam['ended']) else blank.copy()
    if cam['on']:
        for d in dets:
            if tgt.on and d['id'] == tgt.tid: continue
            x1, y1, x2, y2 = int(d['box'][0] * DW), int(d['box'][1] * DH), int(d['box'][2] * DW), int(d['box'][3] * DH)
            cv2.rectangle(view, (x1, y1), (x2, y2), (255, 160, 60), 1)
            cv2.putText(view, f"id:{d['id']} {d['cls']} {d['conf']:.2f}", (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 160, 60), 1)
    p = st.get('pos', [0] * 6)
    if tgt.on and tgt.box is not None and tgt.lost < 5 and cam['on']:
        x1, y1, x2, y2 = int(tgt.box[0] * DW), int(tgt.box[1] * DH), int(tgt.box[2] * DW), int(tgt.box[3] * DH)
        cv2.rectangle(view, (x1, y1), (x2, y2), R, 2)
        lab = f'id:{tgt.tid} person {tgt.conf:.2f}'; (tw, th), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(view, (x1, y1 - th - 8), (x1 + tw + 4, y1), R, -1); cv2.putText(view, lab, (x1 + 2, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        fwd, yaw, ex, ey, size = tgt.control()
        for i, s in enumerate([f'u: {ex:+.2f}', f'v: {ey:+.2f}', f'size: {size:.2f}', f'cmd vx: {fwd:.2f}', f'cmd yaw: {math.degrees(yaw):+.1f}']):
            cv2.putText(view, s, (10, 24 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, G, 1, cv2.LINE_AA)
        if time.time() - last_send > 0.1:
            vz = max(-1.0, min(1.0, -(args.alt - st.get('alt', args.alt)))); velocity(fwd, yaw, vz); last_send = time.time()
            log('ctl', fwd=round(fwd, 2), yaw=round(yaw, 3))
            if time.time() - last_print > 2.0:
                say(f'  MAVLink SET_POSITION_TARGET vx={fwd:.2f} yaw_rate={yaw:+.3f} vz={vz:+.2f}', 'blue'); last_print = time.time()
    for i, s in enumerate([f'x: {p[0]:.2f}', f'y: {p[1]:.2f}', f'z: {p[2]:.2f}']):
        cv2.putText(view, s, (10, DH - 70 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, R, 1, cv2.LINE_AA)
    for i, s in enumerate([f'vx: {p[3]:.2f}', f'vy: {p[4]:.2f}', f'vz: {p[5]:.2f}']):
        cv2.putText(view, s, (DW - 110, 24 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, R, 1, cv2.LINE_AA)
    cv2.putText(view, f"{st.get('mode', '')}", (DW - 110, DH - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, G, 1, cv2.LINE_AA)
    cv2.imshow('detection', view)
    if st.get('pos'): log('tel', pos=p, alt=st.get('alt'), mode=st.get('mode'), armed=st.get('armed'), k=cam['k'] if cam['on'] else None)
    cv2.waitKey(15)
say('bye', 'grey')
