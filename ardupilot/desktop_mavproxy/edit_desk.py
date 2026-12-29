"""Edit one desktop recording into the final 1920x1080 video: intro card, the real desktop
(sped up where nothing happens), captions inside the Drone feed window, outro card."""
import json, os, subprocess, sys
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont

REC, RUN, NAME, OFFSET = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
INTRO = json.loads(os.environ['INTRO']); OUTRO = json.loads(os.environ['OUTRO']); CAPS = json.loads(os.environ['CAPS'])
W, H, FPS = 1920, 1080, 30
F = lambda w, s: ImageFont.truetype(f'/usr/share/fonts/opentype/inter/Inter-{w}.otf', s)
BG = (13, 17, 23)
L = [json.loads(l) for l in open(f'{RUN}/log.jsonl') if l.strip()]
cmd = [x['t'] for x in L if x['kind'] == 'cmd' and x['text'] != 'quit']
ev = lambda s: next(x['t'] for x in L if x['kind'] == 'event' and x['text'].startswith(s))
land = next((x['t'] for x in L if x['kind'] == 'tel' and x['t'] > cmd[3] + 5 and not x.get('armed')), L[-1]['t'])
r = lambda t: t - OFFSET                     # log time -> recording time
SEGS = [(r(cmd[0]) - 1.5, r(cmd[0]) + 3, 1), (r(cmd[0]) + 3, r(cmd[1]) - 1.5, 3),
        (r(cmd[1]) - 1.5, r(ev('Clip ended')) + 1.5, 1), (r(ev('Clip ended')) + 1.5, r(cmd[3]) + 3, 1.5),
        (r(cmd[3]) + 3, r(land) + 2, 4)]
cap = cv2.VideoCapture(REC); RF = cap.get(5) or 15; cur = -1; img = None


def at(t):
    global cur, img
    j = int(t * RF)
    while cur < j:
        ok, f = cap.read()
        if not ok: break
        img = f; cur += 1
    return img


def text(d, xy, s, font, fill, anchor='la', spacing=10):
    d.multiline_text(xy, s, font=font, fill=fill, anchor=anchor, spacing=spacing, align='center' if anchor[0] == 'm' else 'left')


class Enc:
    def __init__(self, name):
        self.tmp = f'{os.path.dirname(REC)}/{NAME}_{name}.tmp.mp4'; self.dst = self.tmp.replace('.tmp', '')
        self.p = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                                   '-c:v', 'libx264', '-crf', '20', '-preset', 'veryfast', '-pix_fmt', 'yuv420p', self.tmp], stdin=subprocess.PIPE)
    def put(self, a): self.p.stdin.write(np.ascontiguousarray(a, np.uint8).tobytes())
    def close(self):
        self.p.stdin.close()
        if self.p.wait() == 0: os.replace(self.tmp, self.dst)


def fade(a, k): return (a.astype(np.float32) * k + np.array(BG, np.float32) * (1 - k)).astype(np.uint8)


def card(lines, foot):
    im = Image.new('RGB', (W, H), BG); d = ImageDraw.Draw(im); y = 330
    for s, fnt, col, gap in lines:
        text(d, (W // 2, y), s, fnt, col, anchor='ma', spacing=14)
        y = d.multiline_textbbox((W // 2, y), s, font=fnt, anchor='ma', spacing=14, align='center')[3] + gap
    text(d, (W // 2, H - 120), foot, F('Medium', 24), (139, 148, 158), anchor='ma')
    return np.asarray(im)


def render_card(name, a, secs):
    e = Enc(name); n = int(secs * FPS)
    for j in range(n): e.put(fade(a, max(0.0, min(1.0, j / 12, (n - 1 - j) / 12))))
    e.close()


render_card('0', card([(INTRO[0], F('Bold', 64), (240, 246, 252), 34), (INTRO[1], F('Medium', 34), (139, 148, 158), 50),
                      (INTRO[2], F('SemiBold', 32), (88, 166, 255), 0)], INTRO[3]), 4.5)
e = Enc('1'); n_out = 0
fcap, fbadge = F('SemiBold', 25), F('Bold', 20)
for a, b, k in SEGS:
    m = int(round((b - a) / k * FPS))
    for i in range(m):
        t = a + (b - a) * i / m
        f = at(max(t, 0))
        im = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(im, 'RGBA')
        tl = t + OFFSET
        cur_cap = [c for c in CAPS if r(cmd[c[0]]) + c[1] <= t]
        if cur_cap:
            s = cur_cap[-1][2]
            bb = d.multiline_textbbox((478, 0), s, font=fcap, anchor='ma', spacing=8, align='center')
            hgt = bb[3] - bb[1]
            d.rounded_rectangle([478 - (bb[2] - bb[0]) // 2 - 22, 505 - hgt - 26, 478 + (bb[2] - bb[0]) // 2 + 22, 520], 10, fill=(0, 0, 0, 200))
            d.multiline_text((478, 505 - hgt - 12), s, font=fcap, fill=(255, 255, 255), anchor='ma', spacing=8, align='center')
        if k > 1:
            s = f'FAST-FORWARD {k:g}×'; tw = fbadge.getlength(s)
            d.rounded_rectangle([W - 40 - tw - 24, 1040, W - 40, 1076], 8, fill=(190, 60, 50, 235)); d.text((W - 52 - tw, 1046), s, font=fbadge, fill=(255, 255, 255))
        a_ = np.asarray(im)
        if n_out < 10: a_ = fade(a_, (n_out + 1) / 10)
        e.put(a_); n_out += 1
e.close()
render_card('2', card([(OUTRO[0], F('Bold', 60), (240, 246, 252), 34), (OUTRO[1], F('Medium', 36), (139, 148, 158), 60),
                      ('Questions or ideas?  Let’s talk in the comments.', F('Bold', 46), (88, 166, 255), 0)], OUTRO[2]), 5.5)
open(f'{os.path.dirname(REC)}/{NAME}_list.txt', 'w').write(''.join(f"file '{os.path.dirname(REC)}/{NAME}_{p}.mp4'\n" for p in '012'))
print('done', n_out / FPS, 's of desktop')
