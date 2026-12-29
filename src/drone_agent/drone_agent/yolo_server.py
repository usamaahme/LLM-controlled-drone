#!/usr/bin/env python3
"""Standalone YOLO inference server (no ROS needed).

Run it with any Python that has `ultralytics` and, ideally, a CUDA GPU:

    python yolo_server.py --model yolov8n.pt --port 8765

The ROS detector sends it JPEG frames when its `inference_url` parameter is set,
e.g. inference_url:=http://127.0.0.1:8765 . This moves YOLO off the CPU that
Gazebo and PX4 need, which matters on small machines such as Google Colab.

POST /detect?conf=0.5&track=1&imgsz=640&classes=person,car   body: JPEG bytes   ->   JSON list of detections
GET  /health                                         ->   {"device": "..."}
"""

import argparse
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vision import SimpleTracker, run_yolo  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', default='yolov8n.pt')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--device', default='', help="'' = auto (GPU if available), 'cpu', '0', ...")
    args = ap.parse_args()

    from ultralytics import YOLO
    import torch

    device = args.device or ('0' if torch.cuda.is_available() else 'cpu')
    model = YOLO(args.model)
    tracker = SimpleTracker()
    lock = threading.Lock()  # one tracker state, so one frame at a time

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith('/health'):
                name = torch.cuda.get_device_name(0) if device != 'cpu' else 'cpu'
                self._send(200, {'device': name})
            else:
                self._send(404, {'error': 'not found'})

        def do_POST(self):
            url = urlparse(self.path)
            if url.path != '/detect':
                return self._send(404, {'error': 'not found'})
            q = parse_qs(url.query)
            data = self.rfile.read(int(self.headers.get('Content-Length', 0)))
            frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                return self._send(400, {'error': 'body is not an image'})
            with lock:
                dets = run_yolo(model, frame,
                                conf=float(q.get('conf', ['0.5'])[0]),
                                tracker=tracker if q.get('track', ['1'])[0] == '1' else None,
                                device=device,
                                imgsz=int(q.get('imgsz', ['640'])[0]),
                                classes=[c for c in q.get('classes', [''])[0].split(',') if c])
            self._send(200, dets)

        def log_message(self, *a):
            pass

    print(f'YOLO server on http://{args.host}:{args.port} using {device}', flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
