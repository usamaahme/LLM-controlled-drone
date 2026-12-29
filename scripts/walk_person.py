#!/usr/bin/env python3
"""Walk a person model around a loop in Gazebo, for testing "follow me" and lock/follow.

Static models such as Gazebo Fuel's "Walking person" look realistic but cannot
move by themselves. This script moves one along a path with Gazebo's set_pose
service, facing the way it walks.

    python3 scripts/walk_person.py --world drone_follow --model person

The path is in metres in the drone's NED frame (north, east), matching the
coordinates the drone and LLM use. Needs Gazebo's Python bindings (gz.transport13).
"""

import argparse
import json
import math
import time

from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.pose_pb2 import Pose
from gz.transport13 import Node

DEFAULT_PATH = '8,0 30,0 30,20 8,20'   # north,east pairs: a 22 m x 20 m loop


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--world', default='drone_follow')
    ap.add_argument('--model', default='person')
    ap.add_argument('--path', default=DEFAULT_PATH, help='"north,east north,east ..." in metres (loops)')
    ap.add_argument('--speed', type=float, default=1.1, help='walking speed, m/s')
    ap.add_argument('--rate', type=float, default=15.0, help='pose updates per second')
    ap.add_argument('--yaw-offset', type=float, default=0.0,
                    help='degrees to add so the model faces its walking direction')
    ap.add_argument('--pause', type=float, default=1.0, help='seconds to stand at each corner')
    ap.add_argument('--log', help='write the true position (north, east) as JSON lines here')
    args = ap.parse_args()

    pts = [tuple(float(v) for v in p.split(',')) for p in args.path.split()]
    if len(pts) < 2:
        ap.error('the path needs at least two points')
    legs = list(zip(pts, pts[1:] + pts[:1]))

    node = Node()
    service = f'/world/{args.world}/set_pose'
    log = open(args.log, 'a', buffering=1) if args.log else None

    def place(n, e, heading):
        req = Pose()
        req.name = args.model
        # Gazebo is ENU: x = east, y = north; yaw is counter-clockwise from east
        req.position.x, req.position.y, req.position.z = e, n, 0.0
        yaw = math.pi / 2 - heading + math.radians(args.yaw_offset)
        req.orientation.z, req.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        ok, _ = node.request(service, req, Pose, Boolean, 1000)
        if log:
            log.write(json.dumps([time.time(), round(n, 2), round(e, 2)]) + '\n')
        return ok

    print(f'Walking "{args.model}" around {len(pts)} points at {args.speed} m/s', flush=True)
    dt = 1.0 / args.rate
    while True:
        for (n0, e0), (n1, e1) in legs:
            heading = math.atan2(e1 - e0, n1 - n0)   # NED: 0 = north, 90° = east
            length = math.hypot(n1 - n0, e1 - e0)
            steps = max(1, int(length / args.speed / dt))
            for i in range(steps + 1):
                f = i / steps
                if not place(n0 + f * (n1 - n0), e0 + f * (e1 - e0), heading):
                    print(f'set_pose failed: is the world "{args.world}" running with a model '
                          f'named "{args.model}"?', flush=True)
                    time.sleep(2)
                time.sleep(dt)
            end = time.time() + args.pause
            while time.time() < end:
                place(n1, e1, heading)
                time.sleep(dt)


if __name__ == '__main__':
    main()
