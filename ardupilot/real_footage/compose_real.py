"""Portrait video (1080x1350): real drone footage with the YOLOv8 lock and the follow commands,
a ground-station panel drawn from PX4's MAVLink telemetry, and the drone console."""
import bisect, json, math, os, subprocess, sys
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont

R = os.environ.get('WORK_DIR', '.'); OUT = f'{R}/out'; os.makedirs(OUT, exist_ok=True)
W, H, FPS = 1080, 1350, 30
INTER = '/usr/share/fonts/opentype/inter/Inter-{}.otf'
MONO = '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf'
MONO_B = '/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf'
F = lambda w, s: ImageFont.truetype(INTER.format(w), s)
BG = (13, 17, 23); PANEL = (22, 27, 34); LINE = (48, 54, 61); MAPBG = (24, 31, 42)
WHITE = (240, 246, 252); GREY = (139, 148, 158); GREEN = (63, 185, 80); CYAN = (88, 166, 255)
YELLOW = (227, 179, 65); RED = (248, 81, 73); ACCENT = (88, 166, 255); PURPLE = (188, 140, 255)

HEAD = 96; CAM_Y, CAM_H = HEAD, 608; LOW_Y = CAM_Y + CAM_H; LOW_H = 506; SUB_Y = LOW_Y + LOW_H   # 1210
GW = 540

CLIPFILES = {'forest': 'e877c52c-13947025-hd_1920_1080_30fps.mp4', 'rice': '13560476_2160_3840_30fps.mp4',
             'dunes_a': 'b79c5d5c-6573933-hd_1920_1080_24fps.mp4'}
CLIPNAME = {'forest': 'Test 1 · forest road', 'rice': 'Test 2 · rice field', 'dunes_a': 'Test 3 · desert dunes'}

L = [json.loads(l) for l in open(f'{R}/flight_log.jsonl')]
tel = [x for x in L if x['kind'] == 'tel']; tel_t = [x['t'] for x in tel]
ctl = [x for x in L if x['kind'] == 'ctl']; ctl_t = [x['t'] for x in ctl]
clips = {}
for x in L:
    if x['kind'] == 'clip': clips[x['clip']] = [x['t'], None]
    if x['kind'] == 'clip_end': clips[x['clip']][1] = x['t']
cmds = [x for x in L if x['kind'] == 'cmd']
T_END = tel[-1]['t']

# ---------- timeline: (part, title, [(t_a, t_b, speed)]) ----------
c = {k: v for k, v in clips.items()}
PARTS = [
    (1, 'Take off', [(2.3, 5.5, 1), (5.5, 19.0, 3)]),
    (2, 'Follow me · forest road', [(19.0, 23.0, 1), (23.0, c['forest'][1], 2), (c['forest'][1], c['rice'][0], 2)]),
    (3, 'Follow me · rice field', [(c['rice'][0] - 0.3, c['rice'][1], 1), (c['rice'][1], c['dunes_a'][0], 2)]),
    (4, 'Follow me · desert dunes', [(c['dunes_a'][0] - 0.3, c['dunes_a'][1], 1)]),
    (5, 'Stop following · Return home', [(c['dunes_a'][1], 115.0, 1), (115.0, T_END, 8)]),
]
SUBS = {
    1: [(0, 'I type “Take off”. Qwen 2.5 7B answers with an action,\nand the real PX4 autopilot arms and climbs to 10 m.')],
    2: [(0, 'Real drone footage of a forest road.\nYOLOv8 finds the person and the drone locks on.'),
        (6, 'From the box, my follow logic works out the commands\nand sends them to PX4 over MAVLink.'),
        (14, 'PX4 flies them in Offboard mode.\nThe ground station shows every move.')],
    3: [(0, 'Rice field: the person is tiny in the frame,\nbut the lock holds the whole way.'),
        (8, 'The zoom box shows the locked person\nat full camera resolution.')],
    4: [(0, 'Desert dunes, filmed at an angle.\nSame command, same lock and follow.'),
        (9, 'The person turns, so the drone turns with them:\nyaw commands follow the box.')],
    5: [(0, '“Stop following” releases the lock.\n“Return home”: PX4 flies back and lands.')],
}


def at(series, ts, t):
    i = bisect.bisect(ts, t) - 1
    return series[max(i, 0)]


def text(d, xy, s, font, fill, anchor='la', spacing=8):
    d.multiline_text(xy, s, font=font, fill=fill, anchor=anchor, spacing=spacing,
                     align='center' if anchor[0] == 'm' else ('right' if anchor[0] == 'r' else 'left'))


def wrap_px(s, font, width):
    words, lines, cur = s.split(' '), [], ''
    for w in words:
        trial = (cur + ' ' + w).strip()
        if font.getlength(trial) <= width or not cur: cur = trial
        else: lines.append(cur); cur = w
    if cur: lines.append(cur)
    return lines


f_title = F('Bold', 38); f_part = F('SemiBold', 20); f_tag = F('Medium', 19)
f_mono = ImageFont.truetype(MONO, 16); f_mono_b = ImageFont.truetype(MONO_B, 16)
f_sub = F('SemiBold', 33); f_k = F('Medium', 14); f_v = F('Bold', 24); f_lbl = F('Bold', 16); f_small = F('Medium', 15)

# ---------- static background ----------
base = Image.new('RGB', (W, H), BG); bd = ImageDraw.Draw(base)
bd.rectangle([0, 0, W, HEAD], fill=(9, 12, 16))
bd.rectangle([0, LOW_Y, GW, SUB_Y], fill=PANEL); bd.rectangle([GW, LOW_Y, W, SUB_Y], fill=(16, 20, 26))
bd.line([GW, LOW_Y, GW, SUB_Y], fill=LINE, width=2); bd.line([0, SUB_Y, W, SUB_Y], fill=LINE, width=2)
text(bd, (18, LOW_Y + 12), 'GROUND STATION', F('SemiBold', 17), GREY)
text(bd, (GW - 18, LOW_Y + 13), 'PX4 v1.17 · MAVLink', f_small, (110, 118, 128), anchor='ra')
text(bd, (GW + 22, LOW_Y + 12), 'DRONE CONSOLE', F('SemiBold', 17), GREY)
text(bd, (W - 22, LOW_Y + 13), 'drone_cli', ImageFont.truetype(MONO, 15), (90, 98, 108), anchor='ra')
MAP = (12, LOW_Y + 42, GW - 12, LOW_Y + 330)          # map box
bd.rectangle(MAP, fill=MAPBG)
# map scale: fit the whole flight
xs = [x['pos'][0] for x in tel]; ys = [x['pos'][1] for x in tel]
n0, n1, e0, e1 = min(xs) - 12, max(xs) + 12, min(ys) - 12, max(ys) + 12
mw, mh = MAP[2] - MAP[0], MAP[3] - MAP[1]
SC = min(mw / (e1 - e0), mh / (n1 - n0))
cx0 = MAP[0] + (mw - (e1 - e0) * SC) / 2; cy0 = MAP[3] - (mh - (n1 - n0) * SC) / 2
to_px = lambda n, e: (cx0 + (e - e0) * SC, cy0 - (n - n0) * SC)
for g in range(int(n0 // 20) * 20, int(n1) + 20, 20):
    y = to_px(g, 0)[1]
    if MAP[1] < y < MAP[3]: bd.line([MAP[0], y, MAP[2], y], fill=(34, 43, 56))
for g in range(int(e0 // 20) * 20, int(e1) + 20, 20):
    x = to_px(0, g)[0]
    if MAP[0] < x < MAP[2]: bd.line([x, MAP[1], x, MAP[3]], fill=(34, 43, 56))
hx, hy = to_px(0, 0)
bd.ellipse([hx - 11, hy - 11, hx + 11, hy + 11], fill=(36, 120, 60)); text(bd, (hx, hy), 'H', F('Bold', 14), WHITE, anchor='mm')
sb = 20 * SC; bd.line([MAP[0] + 14, MAP[3] - 14, MAP[0] + 14 + sb, MAP[3] - 14], fill=GREY, width=2)
text(bd, (MAP[0] + 14 + sb + 8, MAP[3] - 22), '20 m', f_small, GREY)
text(bd, (MAP[2] - 12, MAP[1] + 10), 'N ↑', f_lbl, GREY, anchor='ra')
BASE = np.asarray(base).copy()
TRACK = [(x['t'],) + to_px(x['pos'][0], x['pos'][1]) for x in tel]


def mode_name(m):
    return {'LOITER': 'HOLD', 'OFFBOARD': 'OFFBOARD', 'TAKEOFF': 'TAKEOFF', 'RTL': 'RETURN', 'LAND': 'LAND'}.get(m, m or '—')


def draw_gcs(img, d, t):
    s = at(tel, tel_t, t)
    n, e, z, vn, ve, vz = s['pos']; roll, pitch, yaw = s['att']
    # track so far
    pts = [(x, y) for tt, x, y in TRACK if tt <= t]
    if len(pts) > 1:
        d.line(pts, fill=(88, 166, 255), width=3, joint='curve')
    px, py = to_px(n, e)
    a = yaw
    tri = [(px + 14 * math.sin(a), py - 14 * math.cos(a)), (px + 9 * math.sin(a + 2.5), py - 9 * math.cos(a + 2.5)),
           (px + 4 * math.sin(a + math.pi), py - 4 * math.cos(a + math.pi)), (px + 9 * math.sin(a - 2.5), py - 9 * math.cos(a - 2.5))]
    d.polygon(tri, fill=(255, 92, 72), outline=WHITE)
    # attitude indicator
    cx, cy, r = 84, LOW_Y + 418, 62
    ai = Image.new('RGBA', (2 * r, 2 * r)); ad = ImageDraw.Draw(ai)
    off = math.degrees(pitch) * 2.2
    big = Image.new('RGBA', (4 * r, 4 * r)); bdd = ImageDraw.Draw(big)
    bdd.rectangle([0, 0, 4 * r, 2 * r + off], fill=(46, 120, 200)); bdd.rectangle([0, 2 * r + off, 4 * r, 4 * r], fill=(120, 84, 48))
    bdd.line([0, 2 * r + off, 4 * r, 2 * r + off], fill=WHITE, width=2)
    big = big.rotate(math.degrees(roll), resample=Image.BICUBIC)
    ai.paste(big.crop((r, r, 3 * r, 3 * r)))
    mask = Image.new('L', (2 * r, 2 * r)); ImageDraw.Draw(mask).ellipse([0, 0, 2 * r - 1, 2 * r - 1], fill=255)
    img.paste(ai, (cx - r, cy - r), mask)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=LINE, width=3)
    d.line([cx - 30, cy, cx - 10, cy], fill=YELLOW, width=4); d.line([cx + 10, cy, cx + 30, cy], fill=YELLOW, width=4)
    d.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=YELLOW)
    # compass
    qx, qy, qr = 226, LOW_Y + 418, 62
    d.ellipse([qx - qr, qy - qr, qx + qr, qy + qr], fill=(18, 23, 30), outline=LINE, width=3)
    for k, lab in enumerate('NESW'):
        ang = math.radians(k * 90) - yaw
        text(d, (qx + 46 * math.sin(ang), qy - 46 * math.cos(ang)), lab, F('Bold', 15), RED if lab == 'N' else GREY, anchor='mm')
    d.polygon([(qx, qy - 30), (qx - 9, qy + 12), (qx, qy + 5), (qx + 9, qy + 12)], fill=(255, 92, 72))
    hdg = (math.degrees(yaw) + 360) % 360
    # values
    mode = mode_name(s.get('mode'))
    mcol = {'OFFBOARD': RED, 'RETURN': YELLOW, 'TAKEOFF': CYAN}.get(mode, GREEN)
    vx0 = 318
    def val(y, k, v, col=WHITE):
        text(d, (vx0, y), k, f_k, GREY); text(d, (vx0, y + 17), v, f_v, col)
    val(LOW_Y + 346, 'FLIGHT MODE', mode, mcol)
    val(LOW_Y + 400, 'ALTITUDE', f'{max(0.0, -z):.1f} m')
    text(d, (vx0 + 112, LOW_Y + 400), 'SPEED', f_k, GREY); text(d, (vx0 + 112, LOW_Y + 417), f'{math.hypot(vn, ve):.1f} m/s', f_v, WHITE)
    text(d, (vx0, LOW_Y + 454), f"HDG {hdg:03.0f}°   BAT {s.get('battery', 0)}%   GPS {s.get('sats', 0)}", f_small, GREY)
    text(d, (vx0, LOW_Y + 474), 'ARMED' if s.get('armed') else 'DISARMED', F('Bold', 15), RED if s.get('armed') else GREY)


CONSOLE = []
prev_mode = None
for x in L:
    if x['kind'] == 'cmd': CONSOLE.append((x['t'], 'cmd', x['text']))
    elif x['kind'] == 'llm':
        if x['thought']: CONSOLE.append((x['t'], 'thought', x['thought']))
        CONSOLE.append((x['t'], 'action', json.dumps(x['action'])))
    elif x['kind'] == 'event':
        CONSOLE.append((x['t'], 'warn' if x['text'].startswith('Re-acq') else 'event', x['text']))
    elif x['kind'] == 'tel' and x.get('mode') != prev_mode and prev_mode is not None:
        CONSOLE.append((x['t'], 'px4', f"PX4 mode → {mode_name(x.get('mode')).title()}"))
    if x['kind'] == 'tel': prev_mode = x.get('mode')
CONSOLE.sort(key=lambda r: r[0])


def draw_console(d, t):
    x0, y0, x1, y1 = GW + 22, LOW_Y + 44, W - 18, SUB_Y - 12
    width = x1 - x0; rows = []
    pending = None
    for tl, kind, s in CONSOLE:
        if kind == 'cmd':
            if tl - 1.0 > t: break
            n = len(s) if t >= tl else int(len(s) * max(0.0, t - (tl - 1.0)))
            rows.append(('drone> ' + s[:n] + ('▌' if t < tl else ''), WHITE, f_mono_b)); pending = tl
            continue
        if tl > t:
            if pending is not None and kind in ('thought', 'action') and t >= pending:
                rows.append(('  Qwen 2.5 7B thinking…', GREY, f_mono))
            break
        pending = None
        col, pre = {'thought': (GREY, 'Qwen: '), 'action': (CYAN, '→ '), 'warn': (YELLOW, '! '),
                    'px4': (PURPLE, '⚙ '), 'event': (GREEN, '')}[kind]
        for ln in wrap_px(pre + s, f_mono, width): rows.append((ln, col, f_mono))
    lh = 22; rows = rows[-((y1 - y0) // lh):]
    for i, (s, cl, fn) in enumerate(rows): d.text((x0, y0 + i * lh), s, font=fn, fill=cl)


class Reader:
    def __init__(self, clip):
        self.cap = cv2.VideoCapture(os.path.join(os.environ.get('CLIPS_DIR', 'clips'), CLIPFILES[clip])); self.k = -1; self.fr = None

    def get(self, k):
        while self.k < k:
            ok, fr = self.cap.read()
            if not ok: break
            self.fr = fr; self.k += 1
        return self.fr


readers = {}
blurbg = {}


def camera(t):
    """BGR 1080x608 camera panel and the control record shown on it (or None)."""
    clip = next((k for k, (a, b) in clips.items() if a <= t <= b + 0.05), None)
    if clip is None:
        # holding between tests or before/after: last footage frame, dimmed, or a dark card
        prev = [k for k, (a, b) in clips.items() if b < t]
        if prev and t < max(b for a, b in clips.values()) + 0.1 and prev[-1] in readers:
            k = prev[-1]; fr = fit(readers[k].fr, k)
            return (fr * 0.45).astype(np.uint8), None, k, 'HOLDING POSITION'
        return None, None, None, None
    r = at(ctl, ctl_t, t)
    if r.get('clip') != clip: r = None
    if clip not in readers: readers[clip] = Reader(clip)
    k = r['frame'] if r else 0
    fr = readers[clip].get(k)
    return fit(fr, clip), r, clip, None


def fit(fr, clip):
    h, w = fr.shape[:2]
    if w / h > 1.5:
        return cv2.resize(fr, (W, CAM_H), interpolation=cv2.INTER_AREA)
    # portrait clip: blurred fill behind, sharp frame centred
    small = cv2.resize(fr, (W // 8, CAM_H // 8), interpolation=cv2.INTER_AREA)
    bg = cv2.resize(cv2.GaussianBlur(small, (0, 0), 3), (W, CAM_H)); bg = (bg * 0.55).astype(np.uint8)
    nw = int(w * CAM_H / h); fg = cv2.resize(fr, (nw, CAM_H), interpolation=cv2.INTER_AREA)
    x = (W - nw) // 2; bg[:, x:x + nw] = fg
    return bg


def box_px(box, clip, fr_shape=None):
    """Normalised box in the source frame → pixels in the camera panel."""
    x1, y1, x2, y2 = box
    if clip == 'rice':
        nw = int(1080 * CAM_H / 1920); x = (W - nw) // 2
        return int(x + x1 * nw), int(y1 * CAM_H), int(x + x2 * nw), int(y2 * CAM_H)
    return int(x1 * W), int(y1 * CAM_H), int(x2 * W), int(y2 * CAM_H)


def frame_at(t, part, title, speed, ts):
    img = BASE.copy()
    cam, r, clip, note = camera(t)
    if cam is None:
        cam = np.full((CAM_H, W, 3), (23, 17, 13), np.uint8)
    else:
        if r and r.get('box'):
            x1, y1, x2, y2 = box_px(r['box'], clip)
            ccx, ccy = W // 2, CAM_H // 2
            cv2.line(cam, (ccx - 26, ccy), (ccx + 26, ccy), (255, 255, 255), 1, cv2.LINE_AA)
            cv2.line(cam, (ccx, ccy - 26), (ccx, ccy + 26), (255, 255, 255), 1, cv2.LINE_AA)
            bx, by = (x1 + x2) // 2, (y1 + y2) // 2
            cv2.line(cam, (ccx, ccy), (bx, by), (80, 220, 255), 1, cv2.LINE_AA)
            pad = 4
            cv2.rectangle(cam, (x1 - pad, y1 - pad), (x2 + pad, y2 + pad), (73, 81, 248), 2, cv2.LINE_AA)
    img[CAM_Y:CAM_Y + CAM_H] = cv2.cvtColor(cam, cv2.COLOR_BGR2RGB)
    # zoom inset of the locked person at source resolution
    if r and r.get('box') and clip in readers:
        src = readers[clip].fr; h, w = src.shape[:2]
        x1, y1, x2, y2 = r['box']; cx, cy = (x1 + x2) / 2 * w, (y1 + y2) / 2 * h
        half = max((y2 - y1) * h, (x2 - x1) * w) * 0.9 + 20
        a0, a1 = int(max(0, cx - half)), int(min(w, cx + half)); b0, b1 = int(max(0, cy - half)), int(min(h, cy + half))
        crop = src[b0:b1, a0:a1]
        if crop.size:
            z = cv2.resize(crop, (190, 190), interpolation=cv2.INTER_CUBIC)
            img[CAM_Y + 60:CAM_Y + 250, W - 210:W - 20] = cv2.cvtColor(z, cv2.COLOR_BGR2RGB)
    im = Image.fromarray(img); d = ImageDraw.Draw(im)
    if cam is not None and clip is None and note is None:
        text(d, (W // 2, CAM_Y + CAM_H // 2 - 14), 'CAMERA', F('Bold', 22), GREY, anchor='mm')
        text(d, (W // 2, CAM_Y + CAM_H // 2 + 18), 'Real drone footage plays during each Follow me test', f_small, (110, 118, 128), anchor='mm')
    if note:
        text(d, (W // 2, CAM_Y + CAM_H // 2), note, F('Bold', 30), WHITE, anchor='mm')
    # header
    d.text((40, 14), f'PART {part} / 5', font=f_part, fill=ACCENT); d.text((40, 40), title, font=f_title, fill=WHITE)
    text(d, (W - 40, 22), 'Qwen 2.5 7B  ·  YOLOv8', f_tag, GREY, anchor='ra')
    text(d, (W - 40, 50), 'PX4 autopilot  ·  MAVLink', f_tag, GREY, anchor='ra')
    # camera labels
    def label(x, y, s, bg=(0, 0, 0)):
        tw = f_lbl.getlength(s); d.rounded_rectangle([x, y, x + tw + 20, y + 28], 6, fill=bg); d.text((x + 10, y + 5), s, font=f_lbl, fill=WHITE)
    if clip:
        label(18, CAM_Y + 16, f'REAL FOOTAGE  ·  {CLIPNAME[clip]}')
    elif note:
        label(18, CAM_Y + 16, 'REAL FOOTAGE')
    if speed > 1:
        s = f'FAST-FORWARD {speed}×'; tw = f_lbl.getlength(s)
        d.rounded_rectangle([W - 40 - tw, CAM_Y + 16, W - 20, CAM_Y + 44], 6, fill=(190, 60, 50)); d.text((W - 30 - tw, CAM_Y + 21), s, font=f_lbl, fill=WHITE)
    if r and r.get('box'):
        x1, y1, x2, y2 = box_px(r['box'], clip)
        lab = f"FOLLOWING person #{r['id']}"
        tw = f_lbl.getlength(lab); yy = max(CAM_Y + y1 - 34, CAM_Y + 50)
        d.rounded_rectangle([x1 - 4, yy, x1 + tw + 12, yy + 26], 5, fill=(248, 81, 73)); d.text((x1 + 4, yy + 4), lab, font=f_lbl, fill=WHITE)
        d.rectangle([W - 211, CAM_Y + 59, W - 19, CAM_Y + 251], outline=(248, 81, 73), width=2)
        label(W - 210, CAM_Y + 256, 'LOCKED · ZOOM', (150, 40, 36))
        # follow command readout
        yawd = math.degrees(r['yaw_rate'])
        cmdtxt = f"FOLLOW CMD → PX4   forward {r['fwd']:.1f} m/s   yaw {yawd:+.1f}°/s   hold 10 m"
        tw = F('SemiBold', 18).getlength(cmdtxt)
        d.rounded_rectangle([18, CAM_Y + CAM_H - 46, 38 + tw, CAM_Y + CAM_H - 14], 6, fill=(0, 0, 0))
        d.text((28, CAM_Y + CAM_H - 41), cmdtxt, font=F('SemiBold', 18), fill=(120, 220, 255))
    draw_gcs(im, d, t)
    draw_console(d, t)
    cur = [s for a, s in SUBS[part] if ts >= a]
    if cur: text(d, (W // 2, SUB_Y + 70), cur[-1], f_sub, WHITE, anchor='mm', spacing=10)
    return np.asarray(im)


def card(lines, foot=None):
    im = Image.new('RGB', (W, H), BG); d = ImageDraw.Draw(im); y = 400
    for s, fnt, col, gap in lines:
        text(d, (W // 2, y), s, fnt, col, anchor='ma', spacing=12)
        y = d.multiline_textbbox((W // 2, y), s, font=fnt, anchor='ma', spacing=12, align='center')[3] + gap
    if foot: text(d, (W // 2, H - 150), foot, F('Medium', 21), GREY, anchor='ma', spacing=10)
    return np.asarray(im)


class Enc:
    def __init__(self, name):
        self.tmp = f'{OUT}/{name}.tmp.mp4'; self.dst = f'{OUT}/{name}.mp4'
        self.p = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
                                   '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-crf', '20', '-preset', 'veryfast',
                                   '-pix_fmt', 'yuv420p', self.tmp], stdin=subprocess.PIPE)
    def put(self, a): self.p.stdin.write(np.ascontiguousarray(a, np.uint8).tobytes())
    def close(self):
        self.p.stdin.close()
        if self.p.wait() == 0: os.replace(self.tmp, self.dst)


def fade(a, k): return (a.astype(np.float32) * k + np.array(BG, np.float32) * (1 - k)).astype(np.uint8)


def render_card(name, img, secs):
    e = Enc(name); n = int(secs * FPS)
    for j in range(n): e.put(fade(img, max(0.0, min(1.0, j / 12, (n - 1 - j) / 12))))
    e.close()


def part_times(segs):
    out = []
    for a, b, k in segs:
        m = int(round((b - a) / k * FPS))
        out += [(a + (b - a) * i / m, k) for i in range(m)]
    return out


def main(which):
    if 'intro' in which:
        render_card('s0_intro', card([
            ('Real footage. Real autopilot.', F('Bold', 54), WHITE, 30),
            ('Type a command  →  a local LLM decides\n→  YOLOv8 locks on the person in real drone footage\n→  the follow commands fly the PX4 autopilot',
             F('Medium', 30), GREY, 56),
            ('Take off  ·  Follow me  ·  Stop following  ·  Return home', F('SemiBold', 28), ACCENT, 0)],
            foot='Qwen 2.5 7B (Ollama)  ·  YOLOv8 + ByteTrack  ·  PX4 v1.17  ·  MAVLink'), 4.5)
    if 'outro' in which:
        render_card('s9_outro', card([
            ('Result', F('Bold', 54), WHITE, 30),
            ('3 real clips, lock held on every control step\nPX4 flew 267 m in Offboard and Return mode\nLanded back at home',
             F('Medium', 32), GREY, 64),
            ('Questions or ideas?\nLet’s talk in the comments.', F('Bold', 44), ACCENT, 0)],
            foot='Footage: Pexels (free licence), not filmed by this drone.\nLLM replies recorded from a Qwen 2.5 7B run on Google Colab.\nPX4 v1.17 autopilot with its built-in simulator (SIH).'), 5.5)
    for part, title, segs in PARTS:
        if str(part) not in which: continue
        e = Enc(f's{part}_part'); times = part_times(segs)
        for j, (t, k) in enumerate(times):
            a = frame_at(t, part, title, k, j / FPS)
            if j < 8: a = fade(a, (j + 1) / 8)
            e.put(a)
        e.close(); print('part', part, len(times), flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'still':
        part = int(sys.argv[2]); ts = float(sys.argv[3])
        p = next(x for x in PARTS if x[0] == part); times = part_times(p[2])
        # advance readers through earlier parts so footage frames line up
        j = min(int(ts * FPS), len(times) - 1); t, k = times[j]
        Image.fromarray(frame_at(t, part, p[1], k, ts)).save(f'/tmp/r_{part}_{ts}.jpg', quality=90)
    else:
        main(sys.argv[1:])
