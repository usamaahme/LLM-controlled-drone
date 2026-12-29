"""LLM drone: real drone footage + YOLOv8 lock-and-follow + ArduPilot (ArduCopter SITL) over MAVLink.

Run Mission Planner -> Simulation -> Multirotor first. Mission Planner connects to the
simulator on TCP 5760; this script connects on TCP 5762 (the simulator's second port).

Type commands in this terminal:
  take off | follow me | lock the person | stop following | return home | quit
The command goes to the LLM (local Ollama qwen2.5:7b if it is running, otherwise the
replies recorded from the Colab run, shown as "(recorded)"), and the action it returns is
executed on ArduPilot.

The camera window plays a real drone clip. YOLOv8 + BoT-SORT find people and vehicles,
the drone locks on one person (or click a person to choose), and the follow logic turns the
box into velocity and yaw-rate commands sent to ArduPilot in GUIDED mode.
Everything is logged to runs/<time>/ (log.jsonl, camera.mp4, and screen.mp4 = your screen,
so Mission Planner is recorded too)."""
import argparse, json, math, os, queue, re, subprocess, sys, threading, time
import cv2, numpy as np
from pymavlink import mavutil

ap = argparse.ArgumentParser()
ap.add_argument('--clip', required=True, help='real drone video file')
ap.add_argument('--connect', default='tcp:127.0.0.1:5762')
ap.add_argument('--model', default='yolov8s.pt')
ap.add_argument('--imgsz', type=int, default=1280)
ap.add_argument('--obstacles', action='store_true', help='also show cars, buses, trucks, bikes, traffic lights (+ trees/poles with --world)')
ap.add_argument('--world', action='store_true', help='add YOLO-World for trees and poles')
ap.add_argument('--alt', type=float, default=10.0)
ap.add_argument('--loop', action='store_true', help='loop the clip while following')
ap.add_argument('--no-screen', action='store_true', help='do not record the screen')
ap.add_argument('--ollama', default='http://127.0.0.1:11434')
ap.add_argument('--desktop', action='store_true', help='two windows: Drone feed + YOLO feed (like the original repo)')
ap.add_argument('--clip-start', type=int, default=0, help='first footage frame to play')
ap.add_argument('--start-delay', type=float, default=4.0)
ap.add_argument('--mission', default='', help='run these commands in order, e.g. "take off;follow me;stop following;return home"')
args = ap.parse_args()

RUN = os.path.join('runs', time.strftime('%Y%m%d-%H%M%S')); os.makedirs(RUN, exist_ok=True)
LOG = open(os.path.join(RUN, 'log.jsonl'), 'w')
T0 = time.time()


def log(kind, **kw):
    kw.update(t=round(time.time() - T0, 3), kind=kind)
    LOG.write(json.dumps(kw) + '\n'); LOG.flush()


def say(s, colour=''):
    c = {'cyan': '\033[96m', 'green': '\033[92m', 'yellow': '\033[93m', 'grey': '\033[90m', 'purple': '\033[95m'}.get(colour, '')
    print(f'{c}{s}\033[0m', flush=True)


# ---------------------------------------------------------------- LLM
SYSTEM = """You control a drone. Reply with ONLY a JSON object: {"thought": "...", "action": "..."} plus parameters.
Actions: arm_offboard (arm and take off), follow_me {"distance": m, "altitude": m}, lock_target {"target_class": "person"},
unlock (stop following and hold), rtl (return home and land), hold, report {"answer": "..."}.
The drone has a camera with an object detector. Use the class the user names."""
RECORDED = {   # qwen2.5:7b replies recorded on the Colab run (v4 notebook)
    'take off': {'thought': 'The drone is not armed, so we need to arm it first before taking off.', 'action': 'arm_offboard'},
    'follow me': {'thought': '', 'action': 'follow_me', 'distance': 8, 'altitude': 5},
    'stop following': {'thought': '', 'action': 'unlock'},
    'return home': {'thought': '', 'action': 'rtl'},
}


def ask_llm(text):
    import urllib.request
    try:
        body = json.dumps({'model': 'qwen2.5:7b', 'stream': False, 'format': 'json',
                           'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': 'USER MISSION: ' + text}]}).encode()
        req = urllib.request.Request(args.ollama + '/api/chat', data=body, headers={'Content-Type': 'application/json'})
        out = json.loads(urllib.request.urlopen(req, timeout=60).read())['message']['content']
        return json.loads(out), 'qwen2.5:7b'
    except Exception:
        key = text.strip().lower().rstrip('.!?')
        if key in RECORDED:
            return dict(RECORDED[key]), 'qwen2.5:7b (recorded)'
        if 'lock' in key:
            return {'thought': '', 'action': 'lock_target', 'target_class': 'person'}, 'keyword fallback'
        return {'thought': '', 'action': 'hold'}, 'keyword fallback'


# ---------------------------------------------------------------- ArduPilot link
say(f'Connecting to ArduPilot on {args.connect} ...', 'grey')
m = mavutil.mavlink_connection(args.connect, source_system=254)
m.wait_heartbeat(timeout=60)
say(f'Connected: ArduCopter, system {m.target_system}, mode {m.flightmode}', 'green')
m.mav.request_data_stream_send(m.target_system, 1, mavutil.mavlink.MAV_DATA_STREAM_ALL, 10, 1)
state = {'mode': m.flightmode}


def pump():
    while True:
        msg = m.recv_match(blocking=False)
        if msg is None: return
        tp = msg.get_type()
        if tp == 'LOCAL_POSITION_NED': state['pos'] = [msg.x, msg.y, msg.z, msg.vx, msg.vy, msg.vz]
        elif tp == 'ATTITUDE': state['att'] = [msg.roll, msg.pitch, msg.yaw]
        elif tp == 'GLOBAL_POSITION_INT': state['rel_alt'] = msg.relative_alt / 1000.0
        elif tp == 'HEARTBEAT' and msg.get_srcSystem() == m.target_system and msg.type != mavutil.mavlink.MAV_TYPE_GCS:
            if state.get('mode') != m.flightmode: log('mode', mode=m.flightmode); say(f'  ⚙ ArduPilot mode → {m.flightmode}', 'purple')
            state['mode'] = m.flightmode; state['armed'] = m.motors_armed()
        elif tp == 'STATUSTEXT':
            log('ap', text=msg.text); say(f'  ArduPilot: {msg.text}', 'grey')


def set_mode(name):
    m.set_mode(m.mode_mapping()[name])


def velocity(fwd, yaw_rate, vz=0.0):
    mask = 0b0000_0101_1100_0111          # velocity + yaw rate
    m.mav.set_position_target_local_ned_send(0, m.target_system, 1, mavutil.mavlink.MAV_FRAME_BODY_OFFSET_NED,
                                             mask, 0, 0, 0, fwd, 0, vz, 0, 0, 0, 0, yaw_rate)


# ---------------------------------------------------------------- vision
det = None
OBST = {'car', 'bus', 'truck', 'motorcycle', 'bicycle', 'traffic light', 'stop sign'}
CLASSES = [0] + ([1, 2, 3, 5, 7, 9, 11] if args.obstacles else [])
world = None
if args.world:
    from ultralytics import YOLO
    world = YOLO('yolov8s-worldv2.pt'); world.set_classes(['tree', 'pole'])
COL = {'person': (60, 200, 60), 'car': (255, 170, 60), 'bus': (255, 120, 40), 'truck': (255, 120, 40), 'motorcycle': (200, 120, 255),
       'bicycle': (200, 120, 255), 'traffic light': (60, 220, 255), 'tree': (60, 160, 60), 'pole': (180, 180, 180)}


class Target:
    """Lock on one person and keep the same target across tracker id changes."""
    def __init__(self): self.reset()
    def reset(self):
        self.on = False; self.mode = None; self.tid = None; self.box = None; self.h_ref = None; self.lost = 0; self.pick = None

    def update(self, persons):
        if not self.on: return None
        if self.tid is None:
            if not persons: return None
            if self.pick is not None:     # clicked person
                cand = min(persons, key=lambda d: math.hypot((d['box'][0] + d['box'][2]) / 2 - self.pick[0], (d['box'][1] + d['box'][3]) / 2 - self.pick[1]))
            else:
                cand = max(persons, key=lambda d: d['conf'])
            self.tid = cand['id']; self.box = cand['box']; self.h_ref = cand['box'][3] - cand['box'][1]
            log('event', text=f'Locked person (confidence {cand["conf"]:.2f})'); say(f'  Locked on the person (confidence {cand["conf"]:.2f})', 'green')
            return cand
        same = [d for d in persons if d['id'] == self.tid]
        if not same and persons:
            cx, cy = (self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2
            near = min(persons, key=lambda d: math.hypot((d['box'][0] + d['box'][2]) / 2 - cx, (d['box'][1] + d['box'][3]) / 2 - cy))
            if math.hypot((near['box'][0] + near['box'][2]) / 2 - cx, (near['box'][1] + near['box'][3]) / 2 - cy) < 0.06 * (1 + min(self.lost, 30) / 10):
                self.tid = near['id']; same = [near]          # tracker gave it a new id: same person, keep the lock
        if not same:
            self.lost += 1; return None
        self.lost = 0; self.box = same[0]['box']; return same[0]

    def control(self):
        x1, y1, x2, y2 = self.box
        ex = (x1 + x2) / 2 - 0.5; ey = (y1 + y2) / 2 - 0.55; size = (y2 - y1) / self.h_ref
        yaw_rate = max(-0.5, min(0.5, 1.6 * ex))
        fwd = max(0.0, min(4.0, 1.2 + 3.0 * (1.0 - size) - 2.0 * ey)) if self.mode == 'follow' else 0.0
        return fwd, yaw_rate


tgt = Target()


def analyse(path):
    """Run YOLOv8 + BoT-SORT over every frame once (cached), so playback during the flight is smooth."""
    cache = path + f'.{os.path.splitext(os.path.basename(args.model))[0]}_{args.imgsz}{"_obst" if args.obstacles else ""}{"_world" if args.world else ""}.json'
    if os.path.exists(cache):
        return json.load(open(cache))
    global det
    from ultralytics import YOLO
    det = YOLO(args.model)
    c = cv2.VideoCapture(path); n = int(c.get(cv2.CAP_PROP_FRAME_COUNT)); out = []; t = time.time()
    while True:
        ok, fr = c.read()
        if not ok: break
        h, w = fr.shape[:2]
        r = det.track(fr, imgsz=args.imgsz, conf=0.3, classes=CLASSES, persist=True, tracker='botsort.yaml', verbose=False)[0]
        ds = []
        for b in r.boxes:
            x1, y1, x2, y2 = (float(v) for v in b.xyxy[0])
            ds.append({'id': int(b.id) if b.id is not None else -1, 'cls': r.names[int(b.cls)], 'conf': round(float(b.conf), 3),
                       'box': [x1 / w, y1 / h, x2 / w, y2 / h]})
        if world is not None and len(out) % 3 == 0:
            rw = world.predict(fr, imgsz=args.imgsz, conf=0.2, verbose=False)[0]
            for b in rw.boxes:
                x1, y1, x2, y2 = (float(v) for v in b.xyxy[0])
                ds.append({'id': -1, 'cls': ['tree', 'pole'][int(b.cls)], 'conf': round(float(b.conf), 3), 'box': [x1 / w, y1 / h, x2 / w, y2 / h]})
        elif world is not None and out:
            ds += [d for d in out[-1] if d['cls'] in ('tree', 'pole')]
        out.append(ds); pump()
        done = len(out) / max(n, 1); el = time.time() - t
        print(f'\r  Analysing the clip with YOLO: {done * 100:5.1f}%  ({len(out) / el:.1f} frames/s, {el / done - el:4.0f} s left) ', end='', flush=True)
    print()
    json.dump(out, open(cache, 'w'))
    return out


def on_mouse(ev, x, y, flags, param):
    if ev == cv2.EVENT_LBUTTONDOWN and param['w']:
        tgt.reset(); tgt.on = True; tgt.mode = tgt.mode or 'lock'; tgt.pick = (x / param['w'], y / param['h'])
        log('event', text='Target picked by click'); say('  Target picked by click', 'green')


# ---------------------------------------------------------------- screen recorder (Mission Planner)
# ---------------------------------------------------------------- console input thread
cmds = queue.Queue()


def mission_runner(steps):
    """Type each command into the console like a person would, then wait for the drone to finish that step."""
    time.sleep(args.start_delay)
    raise_mp()
    for step in steps:
        print('\033[97mdrone> ', end='', flush=True)
        for ch in step:
            print(ch, end='', flush=True); time.sleep(0.07)
        print('\033[0m', flush=True); time.sleep(0.3)
        cmds.put(step); low = step.lower()
        time.sleep(1.0)
        if 'take off' in low:
            while state.get('rel_alt', 0) < args.alt - 0.5: time.sleep(0.2)
            time.sleep(3)
        elif 'follow' in low and 'stop' not in low or 'lock' in low:
            while not play['on']: time.sleep(0.1)
            while play['on']: time.sleep(0.2)
            time.sleep(1)
        elif 'return' in low:
            while state.get('armed', True) or state.get('rel_alt', 1) > 0.3: time.sleep(0.3)
            time.sleep(3)
        else:
            time.sleep(4)
    cmds.put('quit')


def reader():
    while True:
        try: s = input()
        except EOFError: return
        s = re.sub(r'\x1b\[[0-9;?]*[A-Za-z]|\^\[\[[0-9;?]*[A-Za-z]', '', s)     # drop terminal reply codes
        s = ''.join(ch for ch in s if ch.isprintable()).strip()
        if s: cmds.put(s)
threading.Thread(target=reader, daemon=True).start() if not args.mission else None


def execute(text):
    log('cmd', text=text)
    if text.lower() in ('quit', 'exit'): return False
    t = time.time(); out, src = ask_llm(text)
    log('llm', thought=out.get('thought', ''), action=out, source=src, seconds=round(time.time() - t, 2))
    if out.get('thought'): say(f'  {src}: {out["thought"]}', 'grey')
    say(f'  → {json.dumps({k: v for k, v in out.items() if k != "thought"})}', 'cyan')
    a = out.get('action')
    if a == 'arm_offboard':
        set_mode('GUIDED')
        for _ in range(20):
            m.arducopter_arm(); time.sleep(1); pump()
            if m.motors_armed(): break
        m.mav.command_long_send(m.target_system, 1, mavutil.mavlink.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, 0, args.alt)
        log('event', text=f'Armed, taking off to {args.alt:g} m'); say(f'  Armed, taking off to {args.alt:g} m', 'green')
    elif a in ('follow_me', 'follow_target', 'lock_target'):
        set_mode('GUIDED'); tgt.reset(); tgt.on = True; tgt.mode = 'lock' if a == 'lock_target' else 'follow'
        global t_play
        play['on'] = True; play['k'] = args.clip_start; t_play = None
        say('  Searching for the person in the camera ...', 'green')
    elif a == 'unlock':
        tgt.reset(); set_mode('GUIDED'); velocity(0, 0); log('event', text='Released the target, holding'); say('  Released the target, holding position', 'green')
    elif a == 'rtl':
        tgt.reset(); play['on'] = False; set_mode('RTL'); log('event', text='Returning home'); say('  Returning home (ArduPilot RTL)', 'green')
    elif a == 'report':
        say(f'  Drone: {out.get("answer", "")}', 'green')
    else:
        velocity(0, 0)
    return True


# ---------------------------------------------------------------- main loop
say('Preparing the camera clip ...', 'grey')
DETS = analyse(args.clip)
cap = cv2.VideoCapture(args.clip); fps = cap.get(cv2.CAP_PROP_FPS) or 30
ok, frame = cap.read(); H0, W0 = frame.shape[:2]
CW, CH = 956, 512     # desktop feed windows (Drone feed / YOLO feed)
if args.desktop:
    scale = min(CW / W0, CH / H0)
else:
    scale = min(1280 / W0, 720 / H0)
DW, DH = int(W0 * scale) // 2 * 2, int(H0 * scale) // 2 * 2


def pad(img):
    c = np.zeros((CH, CW, 3), np.uint8); y, x = (CH - img.shape[0]) // 2, (CW - img.shape[1]) // 2
    c[y:y + img.shape[0], x:x + img.shape[1]] = img; return c


if args.desktop:
    for name, x in (('Drone feed', 0), ('YOLO feed', 962)):
        cv2.namedWindow(name, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL); cv2.imshow(name, np.zeros((CH, CW, 3), np.uint8)); cv2.moveWindow(name, x, 0)
    cv2.waitKey(1)
cv2.namedWindow('Drone camera', cv2.WINDOW_NORMAL) if not args.desktop else None
if not args.desktop: cv2.resizeWindow('Drone camera', DW, DH)
RESTORE = []


def raise_mp():
    """Mission Planner maximised in front, the Claude app minimised, camera window on top."""
    if os.name != 'nt': return
    try:
        import ctypes
        u = ctypes.windll.user32; found = []; hidden = []
        EnumProc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
        def cb(h, _):
            n = u.GetWindowTextLengthW(h)
            if n:
                b = ctypes.create_unicode_buffer(n + 1); u.GetWindowTextW(h, b, n + 1)
                if b.value.startswith('Mission Planner') and u.IsWindowVisible(h): found.append(h)
                elif b.value.startswith('Claude') or b.value.startswith('LLM-controlled'):
                    if u.IsWindowVisible(h) and not u.IsIconic(h): hidden.append(h)
            return True
        u.EnumWindows(EnumProc(cb), 0)
        for h in hidden: u.ShowWindow(h, 6)
        for h in found[:1]:
            u.ShowWindow(h, 3); u.SetForegroundWindow(h)
        cv2.setWindowProperty('Drone camera', cv2.WND_PROP_TOPMOST, 1)
    except Exception:
        pass


if os.name == 'nt':      # keep Mission Planner visible: small camera window bottom-right, console bottom-left
    try:
        import ctypes
        u = ctypes.windll.user32; SW, SH = u.GetSystemMetrics(0), u.GetSystemMetrics(1)
        cw = int(SW * 0.30); ch = int(cw * DH / DW)
        cv2.resizeWindow('Drone camera', cw, ch); cv2.moveWindow('Drone camera', SW - cw - 12, SH - ch - 90)
        cv2.setWindowProperty('Drone camera', cv2.WND_PROP_TOPMOST, 1)
        # Mission Planner in front, maximized; this console minimized (the log keeps everything it prints)
        found = []; hidden = []
        EnumProc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
        def cb(h, _):
            n = u.GetWindowTextLengthW(h)
            if n:
                b = ctypes.create_unicode_buffer(n + 1); u.GetWindowTextW(h, b, n + 1)
                if b.value.startswith('Mission Planner') and u.IsWindowVisible(h): found.append(h)
                elif b.value == 'Claude' and u.IsWindowVisible(h) and not u.IsIconic(h): hidden.append(h)
            return True
        u.EnumWindows(EnumProc(cb), 0)
        hc = ctypes.windll.kernel32.GetConsoleWindow()
        if hc: u.ShowWindow(hc, 6)                       # SW_MINIMIZE
        for h in hidden: u.ShowWindow(h, 6)            # minimise the Claude app while recording
        RESTORE.extend(hidden)
        for h in found[:1]:
            u.ShowWindow(h, 3); u.SetForegroundWindow(h)  # SW_MAXIMIZE
        cv2.waitKey(1); cv2.setWindowProperty('Drone camera', cv2.WND_PROP_TOPMOST, 1)
    except Exception as e:
        print('window placement skipped:', e)
mp = {'w': DW, 'h': DH}
if not args.desktop: cv2.setMouseCallback('Drone camera', on_mouse, mp)
cam_vw = cv2.VideoWriter(os.path.join(RUN, 'camera.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 15, (DW, DH))
cam_ts = open(os.path.join(RUN, 'camera_times.txt'), 'w')
play = {'on': False, 'k': 0}
rec = None
if not args.no_screen:     # separate process so the camera window stays smooth
    rec = subprocess.Popen([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'screen_rec.py'), RUN, str(T0)])
if args.mission: threading.Thread(target=mission_runner, args=([x.strip() for x in args.mission.split(';') if x.strip()],), daemon=True).start()
say('\nReady. Type a command (take off, follow me, lock the person, stop following, return home, quit):', 'yellow')
t_play = None; last_send = 0; k_shown = -1
running = True
while running:
    pump()
    while not cmds.empty():
        running = execute(cmds.get())
    # footage clock: plays in real time while a follow/lock is active
    if play['on']:
        if t_play is None: t_play = time.time() - play['k'] / fps
        k = int((time.time() - t_play) * fps)
        if k != k_shown:
            if k < k_shown: cap.set(cv2.CAP_PROP_POS_FRAMES, k)
            else:
                for _ in range(k - k_shown - 1): cap.grab()      # catch up in order: seeking an MP4 is slow
            ok, fr = cap.read()
            if not ok:
                if args.loop: cap.set(cv2.CAP_PROP_POS_FRAMES, 0); t_play = time.time(); k = 0; ok, fr = cap.read()
                else: play['on'] = False; tgt.reset(); set_mode('GUIDED'); velocity(0, 0); say('  Clip ended: holding position', 'yellow'); log('event', text='Clip ended, holding')
            if ok: frame = fr
            k_shown = k; play['k'] = k
            dets = DETS[min(k, len(DETS) - 1)]
            persons = [d for d in dets if d['cls'] == 'person' and d['conf'] >= 0.35]
            hit = tgt.update(persons)
            log('frame', k=k, dets=dets, target=tgt.box if (tgt.on and tgt.lost == 0) else None, mode=tgt.mode)
    # commands to ArduPilot at 10 Hz
    if tgt.on and tgt.box is not None and tgt.lost < fps and time.time() - last_send > 0.1:
        fwd, yr = tgt.control(); alt = state.get('rel_alt', args.alt)
        vz = max(-1.0, min(1.0, -1.0 * (args.alt - alt)))
        velocity(fwd, yr, vz); last_send = time.time()
        log('ctl', fwd=round(fwd, 2), yaw_rate=round(yr, 3), vz=round(vz, 2), k=play['k'])
    # draw
    view = cv2.resize(frame, (DW, DH), interpolation=cv2.INTER_AREA)
    if play['on'] and 'dets' in dir():
        for d in dets:
            x1, y1, x2, y2 = int(d['box'][0] * DW), int(d['box'][1] * DH), int(d['box'][2] * DW), int(d['box'][3] * DH)
            if d['cls'] == 'person' and tgt.on and tgt.box == d['box']:
                continue
            c = COL.get(d['cls'], (200, 200, 200))
            cv2.rectangle(view, (x1, y1), (x2, y2), c, 1, cv2.LINE_AA)
            if d['cls'] != 'person' or (x2 - x1) > 18:
                cv2.putText(view, d['cls'], (x1, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.38, c, 1, cv2.LINE_AA)
        if tgt.on and tgt.box is not None and tgt.lost == 0:
            x1, y1, x2, y2 = int(tgt.box[0] * DW), int(tgt.box[1] * DH), int(tgt.box[2] * DW), int(tgt.box[3] * DH)
            cv2.rectangle(view, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (60, 60, 240), 2, cv2.LINE_AA)
            lab = ('FOLLOWING' if tgt.mode == 'follow' else 'LOCKED') + ' person'
            (tw, th), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(view, (x1 - 3, y1 - th - 14), (x1 + tw + 6, y1 - 4), (60, 60, 240), -1)
            cv2.putText(view, lab, (x1 + 1, y1 - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.line(view, (DW // 2, DH // 2), ((x1 + x2) // 2, (y1 + y2) // 2), (255, 220, 80), 1, cv2.LINE_AA)
        if args.obstacles:
            n = {}
            for d in dets:
                if d['cls'] != 'person': n[d['cls']] = n.get(d['cls'], 0) + 1
            txt = 'OBSTACLES  ' + '   '.join(f'{v} {k}' for k, v in sorted(n.items(), key=lambda x: -x[1]))
            cv2.rectangle(view, (10, 10), (20 + 9 * len(txt), 38), (0, 0, 0), -1)
            cv2.putText(view, txt, (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 220, 255), 1, cv2.LINE_AA)
    cv2.drawMarker(view, (DW // 2, DH // 2), (255, 255, 255), cv2.MARKER_CROSS, 30, 1)
    hud = f"ArduPilot {state.get('mode', '?')}  |  alt {state.get('rel_alt', 0):.1f} m"
    if tgt.on and tgt.box is not None and tgt.lost == 0:
        fwd, yr = tgt.control(); hud += f"  |  CMD forward {fwd:.1f} m/s  yaw {math.degrees(yr):+.1f} deg/s"
    cv2.rectangle(view, (10, DH - 40), (20 + 10 * len(hud), DH - 10), (0, 0, 0), -1)
    cv2.putText(view, hud, (18, DH - 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 230, 120), 1, cv2.LINE_AA)
    if args.desktop:
        if t_play is None and not play['on'] and play['k'] == 0:      # no video yet
            blank = np.zeros((CH, CW, 3), np.uint8)
            cv2.putText(blank, 'waiting for camera stream ...', (CW // 2 - 190, CH // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (150, 150, 150), 1, cv2.LINE_AA)
            cv2.imshow('Drone feed', blank); cv2.imshow('YOLO feed', blank)
        elif not play['on']:          # clip over: dim the last frame
            last = (pad(cv2.resize(frame, (DW, DH), interpolation=cv2.INTER_AREA)) * 0.35).astype(np.uint8)
            cv2.putText(last, 'end of camera clip', (CW // 2 - 140, CH // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (230, 230, 230), 2, cv2.LINE_AA)
            yl = last.copy(); cv2.putText(yl, hud, (18, CH - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 230, 120), 1, cv2.LINE_AA)
            cv2.imshow('Drone feed', last); cv2.imshow('YOLO feed', yl)
        else:
            cv2.imshow('Drone feed', pad(cv2.resize(frame, (DW, DH), interpolation=cv2.INTER_AREA)))
            cv2.imshow('YOLO feed', pad(view))
    else:
        cv2.imshow('Drone camera', view)
    cam_vw.write(view); cam_ts.write(f'{time.time() - T0:.3f}\n'); cam_ts.flush()
    if state.get('pos') and time.time() - state.get('_lt', 0) > 0.1:
        state['_lt'] = time.time(); log('tel', **{k: state.get(k) for k in ('pos', 'att', 'rel_alt', 'mode', 'armed')})
    if cv2.waitKey(15) & 0xFF == 27: break
open(os.path.join(RUN, 'stop_screen'), 'w').close(); time.sleep(2); cam_vw.release(); cam_ts.close()
for h in RESTORE:
    try: __import__('ctypes').windll.user32.ShowWindow(h, 9)   # SW_RESTORE
    except Exception: pass
say(f'Saved the run to {RUN}', 'yellow')
