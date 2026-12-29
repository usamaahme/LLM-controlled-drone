#!/usr/bin/env python3
"""YOLO detection ROS2 node.

Subscribes to /camera images from Gazebo (via ros_gz_bridge),
runs YOLOv8 and gives every object an ID that stays the same while it is in view,
and publishes structured detections as JSON on /yolo/detections.

Inference runs in this process by default. Set `inference_url` to send frames
to yolo_server.py instead (for example one running on a GPU).

The object locked by brain_node (/drone/lock) is drawn in red on
/yolo/image_annotated.
"""

import json
import threading
import urllib.request

import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge

from drone_agent.vision import SimpleTracker, run_yolo, draw_detections, stamp_now


class YoloDetector(Node):
    def __init__(self):
        super().__init__('yolo_detector')

        # Parameters
        self.declare_parameter('model_path', 'yolov8n.pt')
        self.declare_parameter('confidence_threshold', 0.5)
        self.declare_parameter('camera_topic', '/camera')
        self.declare_parameter('skip_frames', 2)
        self.declare_parameter('tracking', True)       # object IDs for lock/follow
        self.declare_parameter('device', '')           # '' auto, 'cpu', '0' (GPU)
        self.declare_parameter('inference_url', '')    # e.g. http://127.0.0.1:8765
        self.declare_parameter('ignore_classes', '')   # comma-separated, e.g. 'airplane'
        self.declare_parameter('imgsz', 640)           # bigger finds smaller objects, slower
        self.declare_parameter('classes', '')          # comma-separated names to look for; '' = all 80

        model_path = self.get_parameter('model_path').value
        self.conf_threshold = self.get_parameter('confidence_threshold').value
        camera_topic = self.get_parameter('camera_topic').value
        self.skip_frames = self.get_parameter('skip_frames').value
        self.tracking = self.get_parameter('tracking').value
        self.device = self.get_parameter('device').value
        self.inference_url = self.get_parameter('inference_url').value.rstrip('/')
        self.imgsz = int(self.get_parameter('imgsz').value)
        self.classes = [c.strip() for c in self.get_parameter('classes').value.split(',') if c.strip()]
        self.ignore = {c.strip() for c in self.get_parameter('ignore_classes').value.split(',') if c.strip()}

        self.model = None
        if self.inference_url:
            self.get_logger().info(f'Sending frames to YOLO server: {self.inference_url}')
        else:
            from ultralytics import YOLO
            self.get_logger().info(f'Loading YOLO model: {model_path}')
            self.model = YOLO(model_path)

        self.bridge = CvBridge()
        self.tracker = SimpleTracker() if self.tracking else None
        self.frame_count = 0
        self.latest_detections = []
        self.locked_id = None
        self.lock_label = 'LOCKED'

        # Only the newest frame is processed; older ones are dropped while busy
        self._pending = None
        self._cv = threading.Condition()

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        self.sub = self.create_subscription(
            Image, camera_topic, self.image_callback, sensor_qos
        )
        self.create_subscription(String, '/drone/lock', self._lock_cb, 10)
        self.pub = self.create_publisher(String, '/yolo/detections', 10)
        # Annotated image with bounding boxes — view with:
        #   ros2 run rqt_image_view rqt_image_view   (select /yolo/image_annotated)
        self.img_pub = self.create_publisher(Image, '/yolo/image_annotated', sensor_qos)

        threading.Thread(target=self._worker, daemon=True).start()
        self.get_logger().info('YOLO detector node started')

    def _lock_cb(self, msg: String):
        try:
            data = json.loads(msg.data) if msg.data else {}
        except json.JSONDecodeError:
            data = {}
        self.locked_id = data.get('id')
        self.lock_label = {'follow': 'FOLLOWING', 'orbit': 'ORBITING'}.get(data.get('mode'), 'LOCKED')

    def image_callback(self, msg: Image):
        # Skip frames to reduce CPU load
        self.frame_count += 1
        if self.frame_count % (self.skip_frames + 1) != 0:
            return
        with self._cv:
            self._pending = (msg, stamp_now())
            self._cv.notify()

    def _worker(self):
        while rclpy.ok():
            with self._cv:
                while self._pending is None:
                    self._cv.wait(timeout=1.0)
                    if not rclpy.ok():
                        return
                msg, t_img = self._pending
                self._pending = None
            try:
                self._process(msg, t_img)
            except Exception as e:  # keep the node alive on a bad frame
                self.get_logger().error(f'Detection failed: {e}')

    def _detect(self, frame):
        if not self.inference_url:
            return run_yolo(self.model, frame, self.conf_threshold, self.tracker, self.device,
                            self.imgsz, self.classes)
        ok, jpg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        url = (f'{self.inference_url}/detect?conf={self.conf_threshold}'
               f'&track={1 if self.tracking else 0}&imgsz={self.imgsz}'
               f'&classes={",".join(self.classes)}')
        req = urllib.request.Request(url, data=jpg.tobytes(),
                                     headers={'Content-Type': 'image/jpeg'})
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read())

    def _process(self, msg: Image, t_img: float):
        frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        detections = [d for d in self._detect(frame) if d['class'] not in self.ignore]
        # Wall-clock time the frame arrived: brain_node matches it to the drone pose
        for d in detections:
            d['t'] = round(t_img, 3)

        self.latest_detections = detections
        out = String()
        out.data = json.dumps(detections)
        self.pub.publish(out)

        if detections:
            labels = [f"{d['class']}#{d['id']}" if d.get('id') is not None else d['class']
                      for d in detections]
            self.get_logger().info(f'Detected: {labels}')

        annotated = draw_detections(frame, detections, self.locked_id, self.lock_label)
        img_msg = self.bridge.cv2_to_imgmsg(annotated, 'bgr8')
        img_msg.header = msg.header
        self.img_pub.publish(img_msg)


def main(args=None):
    rclpy.init(args=args)
    node = YoloDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
