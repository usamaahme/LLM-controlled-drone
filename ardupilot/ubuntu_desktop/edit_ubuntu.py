"""Final edit of the Ubuntu-desktop take: intro card, the raw desktop (sped up only while
waiting), outro card. No captions over the windows, like a real screen recording."""
import json, os, subprocess, sys
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
REC, LOGF, NAME, SHIFT = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])   # rec_time = log_time + SHIFT
INTRO = json.loads(os.environ['INTRO']); OUTRO = json.loads(os.environ['OUTRO'])
W, H, FPS = 1920, 1080, 30
F = lambda w, s: ImageFont.truetype(f'/usr/share/fonts/opentype/inter/Inter-{w}.otf', s)
BG = (13, 17, 23)
L = [json.loads(l) for l in open(LOGF) if l.strip()]
c = {x['text']: x['t'] + SHIFT for x in L if x['kind'] == 'cmd'}
ev = lambda s: next(x['t'] for x in L if (x['kind'] == 'event' and x.get('text') == s) or (x['kind'] == 'ap' and s in x.get('text', ''))) + SHIFT
first_cmd = c[next(iter(c))]
SEGS = [(1.5, first_cmd + 3, 1.5), (first_cmd + 3, c[list(c)[1]] - 2, 4), (c[list(c)[1]] - 2, ev('camera ended') + 2, 1),
        (ev('camera ended') + 2, c[list(c)[3]] + 3, 1), (c[list(c)[3]] + 3, ev('Disarming') + 3, 4)]
print([(round(a, 1), round(b, 1), k) for a, b, k in SEGS])
cap = cv2.VideoCapture(REC); RF = cap.get(5); cur = -1; img = None


def at(t):
    global cur, img
    j = int(t * RF)
    while cur < j:
        ok, f = cap.read()
        if not ok: break
        img = f; cur += 1
    return img


class Enc:
    def __init__(self, part):
        self.tmp = f'{os.path.dirname(os.path.abspath(REC))}/{NAME}_{part}.tmp.mp4'; self.dst = self.tmp.replace('.tmp', '')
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
        d.multiline_text((W // 2, y), s, font=fnt, fill=col, anchor='ma', spacing=14, align='center')
        y = d.multiline_textbbox((W // 2, y), s, font=fnt, anchor='ma', spacing=14, align='center')[3] + gap
    d.multiline_text((W // 2, H - 130), foot, font=F('Medium', 24), fill=(139, 148, 158), anchor='ma', spacing=10, align='center')
    return np.asarray(im)


def render_card(part, a, secs):
    e = Enc(part); n = int(secs * FPS)
    for j in range(n): e.put(fade(a, max(0.0, min(1.0, j / 12, (n - 1 - j) / 12))))
    e.close()


render_card('0', card([(INTRO[0], F('Bold', 64), (240, 246, 252), 34), (INTRO[1], F('Medium', 34), (139, 148, 158), 50),
                      (INTRO[2], F('SemiBold', 32), (88, 166, 255), 0)], INTRO[3]), 4.0)
e = Enc('1'); n = 0; fb = F('Bold', 20)
for a, b, k in SEGS:
    m = int(round((b - a) / k * FPS))
    for i in range(m):
        f = at(a + (b - a) * i / m)
        im = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        if k > 1:
            d = ImageDraw.Draw(im, 'RGBA'); s = f'FAST-FORWARD {k:g}×'; tw = fb.getlength(s)
            d.rounded_rectangle([W // 2 - tw // 2 - 14, 1036, W // 2 + tw // 2 + 14, 1072], 8, fill=(190, 60, 50, 235))
            d.text((W // 2 - tw // 2, 1042), s, font=fb, fill=(255, 255, 255))
        a_ = np.asarray(im)
        if n < 10: a_ = fade(a_, (n + 1) / 10)
        e.put(a_); n += 1
e.close()
render_card('2', card([(OUTRO[0], F('Bold', 60), (240, 246, 252), 34), (OUTRO[1], F('Medium', 36), (139, 148, 158), 60),
                      ('Questions or ideas?  Let’s talk in the comments.', F('Bold', 46), (88, 166, 255), 0)], OUTRO[2]), 5.5)
d = os.path.dirname(os.path.abspath(REC))
open(f'{d}/{NAME}_list.txt', 'w').write(''.join(f"file '{d}/{NAME}_{p}.mp4'\n" for p in '012'))
print('desktop seconds', round(n / FPS, 1))
