#!/usr/bin/env python3
"""Tilt the x500_mono_cam camera down, so the drone keeps a person in view up close.

The stock camera looks straight ahead, so a person near or below the drone
drops out of view. A 25° tilt keeps them in frame while following.

    python3 scripts/tilt_camera.py ~/PX4-Autopilot --degrees 25

Then launch with the same angle so positions are worked out correctly:

    ros2 launch drone_agent drone_agent.launch.py camera_pitch_deg:=25
"""

import argparse
import math
import os
import re


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('px4_dir', help='PX4-Autopilot folder')
    ap.add_argument('--degrees', type=float, default=25.0, help='tilt down (0 = straight ahead)')
    args = ap.parse_args()

    path = os.path.join(args.px4_dir, 'Tools/simulation/gz/models/x500_mono_cam/model.sdf')
    sdf = open(path).read()
    pitch = math.radians(args.degrees)   # Gazebo model frame: positive pitch = nose down
    # Both the camera include and the joint carry the mount pose ".12 .03 .242 r p y"
    new, n = re.subn(r'(<pose[^>]*>\s*\.12 \.03 \.242 )[-\d.e]+ [-\d.e]+ [-\d.e]+(\s*</pose>)',
                     lambda m: f'{m.group(1)}0 {pitch:.4f} 0{m.group(2)}', sdf)
    if n == 0:
        raise SystemExit(f'Camera mount pose not found in {path}')
    open(path, 'w').write(new)
    print(f'Camera tilted {args.degrees:g}° down in {path} ({n} poses)')


if __name__ == '__main__':
    main()
