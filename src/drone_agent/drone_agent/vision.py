#!/usr/bin/env python3
"""YOLO inference helpers shared by the ROS detector and the standalone GPU server.

This module has no ROS imports, so yolo_server.py can use it from any Python
that has `ultralytics` installed (for example Colab's own Python with CUDA).
"""

import time

import cv2

# Box colours (BGR)
GREEN = (0, 200, 0)
RED = (0, 0, 255)


class SimpleTracker:
    """Gives each detection an ID that stays the same while the object stays in view.

    Matches boxes of the same class between frames by overlap, then by distance.
    Unlike ByteTrack it reports every detection at once, which suits low frame
    rates (a few per second) and a moving camera.
    """

    def __init__(self, max_missed: int = 15, max_jump: float = 0.15):
        self.tracks = {}      # id -> {'class', 'bbox', 'missed'}
        self.next_id = 1
        self.max_missed = max_missed
        self.max_jump = max_jump

    @staticmethod
    def _iou(a, b):
        ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = ix * iy
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / union if union > 0 else 0.0

    def assign(self, detections: list) -> list:
        pairs = []
        for di, d in enumerate(detections):
            cx, cy = (d['bbox'][0] + d['bbox'][2]) / 2, (d['bbox'][1] + d['bbox'][3]) / 2
            for tid, t in self.tracks.items():
                if t['class'] != d['class']:
                    continue
                iou = self._iou(d['bbox'], t['bbox'])
                tx, ty = (t['bbox'][0] + t['bbox'][2]) / 2, (t['bbox'][1] + t['bbox'][3]) / 2
                dist = ((cx - tx) ** 2 + (cy - ty) ** 2) ** 0.5
                if iou > 0.1 or dist < self.max_jump:
                    pairs.append((-iou, dist, di, tid))
        used_d, used_t = set(), set()
        for _, _, di, tid in sorted(pairs):
            if di in used_d or tid in used_t:
                continue
            used_d.add(di)
            used_t.add(tid)
            detections[di]['id'] = tid
        for di, d in enumerate(detections):
            if di not in used_d:
                d['id'] = self.next_id
                self.next_id += 1
            self.tracks[d['id']] = {'class': d['class'], 'bbox': d['bbox'], 'missed': 0}
        for tid in list(self.tracks):
            if tid not in {d['id'] for d in detections}:
                self.tracks[tid]['missed'] += 1
                if self.tracks[tid]['missed'] > self.max_missed:
                    del self.tracks[tid]
        return detections


def run_yolo(model, frame, conf: float = 0.5, tracker: 'SimpleTracker | None' = None,
             device=None, imgsz: int = 640, classes=None) -> list:
    """Run YOLO and return detection dicts (with tracking IDs when a tracker is given).

    Each detection has:
        id           tracking ID, stable while the object stays in view (or None)
        class        YOLO class name
        confidence   0..1
        bbox         [x1, y1, x2, y2] normalised to 0..1 (origin top-left)
        bbox_center  [cx, cy] normalised (kept for the original brain/LLM code)
        bbox_area    box area as a fraction of the image
    """
    kwargs = {'verbose': False, 'conf': conf, 'imgsz': int(imgsz)}
    if device not in (None, ''):
        kwargs['device'] = device
    if classes:   # only look for these class names, e.g. ['person', 'car']
        kwargs['classes'] = [i for i, n in model.names.items() if n in set(classes)]
    result = model(frame, **kwargs)[0]

    h, w = frame.shape[:2]
    detections = []
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        detections.append({
            'id': None,
            'class': result.names[int(box.cls[0])],
            'confidence': round(float(box.conf[0]), 2),
            'bbox': [round(x1 / w, 4), round(y1 / h, 4), round(x2 / w, 4), round(y2 / h, 4)],
            'bbox_center': [round((x1 + x2) / (2 * w), 2), round((y1 + y2) / (2 * h), 2)],
            'bbox_area': round(((x2 - x1) * (y2 - y1)) / (w * h), 4),
        })
    if tracker is not None:
        tracker.assign(detections)
    return detections


def draw_detections(frame, detections: list, locked_id=None, lock_label: str = 'LOCKED'):
    """Draw boxes on a copy of the frame. The locked object is drawn in red."""
    out = frame.copy()
    h, w = out.shape[:2]
    for d in detections:
        x1, y1, x2, y2 = (int(d['bbox'][0] * w), int(d['bbox'][1] * h),
                          int(d['bbox'][2] * w), int(d['bbox'][3] * h))
        locked = locked_id is not None and d.get('id') == locked_id
        colour = RED if locked else GREEN
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, 3 if locked else 2)
        tag = f"#{d['id']} " if d.get('id') is not None else ''
        text = f"{lock_label} {tag}{d['class']}" if locked else f"{tag}{d['class']} {d['confidence']:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(out, (x1, max(0, y1 - th - 6)), (x1 + tw, y1), colour, -1)
        cv2.putText(out, text, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255) if locked else (0, 0, 0), 1, cv2.LINE_AA)
    return out


def stamp_now() -> float:
    """Wall-clock time used to match a frame with the drone pose at that moment."""
    return time.time()
