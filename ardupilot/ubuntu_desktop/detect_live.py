#!/usr/bin/env -S python3 -u
"""Live YOLOv8 + BoT-SORT on the drone camera stream.

Waits for the camera stream to start (drone_cli sends the start message when a follow / lock
command is given), then runs the detector on the newest frame as fast as it can, like a live
camera, and publishes the detections to drone_cli over UDP. Ultralytics prints its usual
per-frame log line for every inference."""
import argparse, json, socket, time
import cv2
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument('--model', default='yolov8n.pt')
ap.add_argument('--imgsz', type=int, default=1280)
ap.add_argument('--conf', type=float, default=0.3)
ap.add_argument('--classes', default='person', help='comma list: person,car,bus,truck,motorcycle,bicycle')
ap.add_argument('--listen', default='127.0.0.1:9870')
ap.add_argument('--publish', default='127.0.0.1:9871')
args = ap.parse_args()

model = YOLO(args.model)
names = {v: k for k, v in model.names.items()}
classes = [names[c.strip()] for c in args.classes.split(',')]
host, port = args.listen.split(':'); rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); rx.bind((host, int(port)))
ph, pp = args.publish.split(':'); tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
print(f'Loaded {args.model} ({len(model.names)} classes), tracking: BoT-SORT, classes: {args.classes}', flush=True)

while True:
    print(f'Waiting for camera stream on udp://{args.listen} ...', flush=True)
    msg = json.loads(rx.recv(65536))
    if msg.get('cmd') != 'start':
        continue
    cap = cv2.VideoCapture(msg['clip']); fps = msg['fps']; t0 = msg['t0']; k0 = msg.get('k0', 0)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cur = -1; frame = None
    print(f'Camera stream started: {int(cap.get(3))}x{int(cap.get(4))} @ {fps:.0f} fps', flush=True)
    rx.setblocking(False)
    while True:
        try:
            if json.loads(rx.recv(65536)).get('cmd') == 'stop':
                break
        except BlockingIOError:
            pass
        k = k0 + int((time.time() - t0) * fps)
        if k >= n:
            break
        while cur < k:
            ok = cap.grab(); cur += 1
            if not ok: break
        ok, frame = cap.retrieve()
        if not ok:
            break
        h, w = frame.shape[:2]
        r = model.track(frame, imgsz=args.imgsz, conf=args.conf, classes=classes, persist=True, tracker='botsort.yaml', verbose=True)[0]
        dets = [{'id': int(b.id) if b.id is not None else -1, 'cls': r.names[int(b.cls)], 'conf': round(float(b.conf), 3),
                 'box': [float(b.xyxy[0][0]) / w, float(b.xyxy[0][1]) / h, float(b.xyxy[0][2]) / w, float(b.xyxy[0][3]) / h]} for b in r.boxes]
        tx.sendto(json.dumps({'k': cur, 'dets': dets}).encode(), (ph, int(pp)))
    rx.setblocking(True)
    print('Camera stream ended.', flush=True)
