"""Run YOLOv8n + ByteTrack on every frame of the chosen real clips, save boxes per frame."""
import cv2, json, os, sys, time
from ultralytics import YOLO
CLIPS = {'forest': 'e877c52c-13947025-hd_1920_1080_30fps.mp4', 'rice': '13560476_2160_3840_30fps.mp4',
         'dunes_a': 'b79c5d5c-6573933-hd_1920_1080_24fps.mp4', 'dunes_b': 'ab57fe5b-6573936-hd_1920_1080_24fps.mp4'}
for name, fn in CLIPS.items():
    m = YOLO('../../weights/yolov8n.pt')
    cap = cv2.VideoCapture(os.path.join(os.environ.get('CLIPS_DIR', 'clips'), fn)); out = []; t = time.time()
    while True:
        ok, fr = cap.read()
        if not ok: break
        h, w = fr.shape[:2]
        if max(h, w) > 1920: fr = cv2.resize(fr, (w // 2, h // 2), interpolation=cv2.INTER_AREA); h, w = fr.shape[:2]
        r = m.track(fr, imgsz=1280, conf=0.25, classes=[0, 2, 7], persist=True, tracker='bytetrack.yaml', verbose=False)[0]
        dets = []
        for b in r.boxes:
            x1, y1, x2, y2 = (float(v) for v in b.xyxy[0])
            dets.append({'id': int(b.id) if b.id is not None else -1, 'cls': r.names[int(b.cls)], 'conf': round(float(b.conf), 3),
                         'box': [round(x1 / w, 4), round(y1 / h, 4), round(x2 / w, 4), round(y2 / h, 4)]})
        out.append(dets)
    json.dump(out, open(f'det_{name}.json', 'w'))
    print(name, len(out), 'frames', round(time.time() - t), 's', flush=True)
