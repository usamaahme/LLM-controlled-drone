"""Records the whole screen (Mission Planner included) at 10 fps, half size, until RUN/stop_screen exists."""
import os, sys, time
import cv2, mss, numpy as np
run, t0 = sys.argv[1], float(sys.argv[2])
with mss.mss() as sct:
    mon = sct.monitors[1]; w, h = mon['width'] // 4 * 2, mon['height'] // 4 * 2
    vw = cv2.VideoWriter(os.path.join(run, 'screen.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 10, (w, h))
    ts = open(os.path.join(run, 'screen_times.txt'), 'w'); nxt = time.time()
    while not os.path.exists(os.path.join(run, 'stop_screen')):
        img = np.asarray(sct.grab(mon))[:, :, :3]
        vw.write(cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)); ts.write(f'{time.time() - t0:.3f}\n'); ts.flush()
        nxt += 0.1; time.sleep(max(0, nxt - time.time()))
    vw.release(); ts.close()
