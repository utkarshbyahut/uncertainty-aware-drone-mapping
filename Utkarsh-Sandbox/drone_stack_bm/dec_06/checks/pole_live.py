#!/usr/bin/env python3
"""Live pole viewer: what the MAP says vs what the CAMERA sees, side by side.

Start with the drone on the pad facing the pole (same handoff as the flights),
then carry it anywhere. Twice a second it prints one line:

  yaw +40.6  TURNING RIGHT   | map: pole 89 deg RIGHT 4.4 m | camera: 2 deg LEFT 4.5 m, 24 deg RIGHT 7.9 m

  - TURNING LEFT/RIGHT comes from the tracker's yaw. Turn the drone right and
    read it: if it says LEFT, the yaw sign is flipped.
  - map: where the taught pole should be, from the tracker's position + yaw.
  - camera: every narrow tower-like object the depth camera sees right now
    (anything 0.15-0.8 m wide standing in front of what's behind it),
    nearest first. No map involved.

Type p + Enter to save a picture (snapshots/): green line = where the map says
the pole is, red boxes = towers the camera sees. Ctrl-C to stop.

Read-only: nothing is sent to PX4.
"""
import math
import os
import select
import sys
import time

import numpy as np
import pyzed.sl as sl

from core import studio_config as cfg
from core.fence import Fence
from core.pole_detect import column_depths
from core.zed_utils import handoff_start, open_camera, pose_to_map, wrap_deg

try:
    import cv2
except Exception:
    cv2 = None


def words(deg):
    if abs(deg) < 5:
        return "AHEAD"
    return f"{abs(deg):.0f} deg {'RIGHT' if deg > 0 else 'LEFT'}"


def towers(col, fx, cx, dmin=1.0, dmax=10.0):
    """Narrow objects standing in front of their background, from per-column depth.
    Returns [(rel_deg, depth, width_m, u_lo, u_hi)] nearest first."""
    w = len(col)
    c = np.where(np.isfinite(col) & (col > dmin) & (col < dmax), col, np.nan)
    # background = a wide running high-percentile of depth around each column
    bg = np.full(w, np.nan)
    k = 60
    for u in range(0, w, 4):
        seg = c[max(0, u - k):min(w, u + k)]
        if np.isfinite(seg).sum() > 10:
            bg[u:u + 4] = np.nanpercentile(seg, 80)
    fg = np.isfinite(c) & np.isfinite(bg) & (c < bg - 0.7)
    out, u = [], 0
    while u < w:
        if not fg[u]:
            u += 1
            continue
        lo, gap, hi = u, 0, u
        while u < w and gap <= 12:
            if fg[u]:
                hi, gap = u, 0
            else:
                gap += 1
            u += 1
        d = float(np.nanpercentile(c[lo:hi + 1], 15))
        width = (hi - lo + 1) * d / fx
        if 0.15 <= width <= 0.8:
            mid = 0.5 * (lo + hi)
            out.append((math.degrees(math.atan2(mid - cx, fx)), d, width, lo, hi))
    return sorted(out, key=lambda t: t[1])


def main():
    fence = Fence.load()
    print(f"Taught pole at ({fence.pole[0]:+.2f}, {fence.pole[1]:+.2f}).")
    print("Drone ON THE PAD, facing the pole, still. Starting...\n")
    zed = open_camera()
    cam = zed.get_camera_information().camera_configuration.calibration_parameters.left_cam
    fx, cx, cy = float(cam.fx), float(cam.cx), float(cam.cy)
    reader, _ = handoff_start(zed, cfg.AREA_FILE)
    reader.stop()

    os.makedirs("snapshots", exist_ok=True)
    runtime = sl.RuntimeParameters()
    pose_s, depth, image = sl.Pose(), sl.Mat(), sl.Mat()
    prev = None
    last_print = 0.0
    print("\nCarry it around. Turn RIGHT and check it says TURNING RIGHT.")
    print("p + Enter = save a picture. Ctrl-C = stop.\n")
    try:
        while True:
            if zed.grab(runtime) != sl.ERROR_CODE.SUCCESS:
                continue
            ok = zed.get_position(pose_s, sl.REFERENCE_FRAME.WORLD) == sl.POSITIONAL_TRACKING_STATE.OK
            now = time.time()
            if not ok or now - last_print < 0.5:
                continue
            x, y, z, yaw = pose_to_map(pose_s)
            turning = ""
            if prev is not None:
                rate = wrap_deg(yaw - prev[0]) / (now - prev[1])
                if rate > 8:
                    turning = "TURNING RIGHT"
                elif rate < -8:
                    turning = "TURNING LEFT"
            prev = (yaw, now)
            last_print = now

            zed.retrieve_measure(depth, sl.MEASURE.DEPTH)
            col = column_depths(depth.get_data(), cy)
            seen = towers(col, fx, cx)
            bearing = math.degrees(math.atan2(fence.pole[1] - y, fence.pole[0] - x))
            rel = wrap_deg(bearing - yaw)
            dist = max(0.0, math.hypot(fence.pole[0] - x, fence.pole[1] - y) - cfg.POLE_HALF_WIDTH_M)
            cam_txt = ", ".join(f"{words(r)} {d:.1f} m" for r, d, *_ in seen[:3]) or "nothing tower-like"
            print(f"({x:+5.2f},{y:+5.2f}) yaw {yaw:+6.1f} {turning:13s} | map: pole {words(rel):14s} {dist:3.1f} m "
                  f"| camera: {cam_txt}", flush=True)

            key = None
            while select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline()
                if not line:
                    break
                key = line.strip().lower()
            if key == "p":
                if cv2 is None:
                    print("  (no OpenCV - can't save pictures)")
                    continue
                zed.retrieve_image(image, sl.VIEW.LEFT)
                img = np.ascontiguousarray(image.get_data()[:, :, :3])
                h = img.shape[0]
                if abs(rel) < 45:
                    u = int(cx + fx * math.tan(math.radians(rel)))
                    cv2.line(img, (u, 0), (u, h - 1), (0, 255, 0), 3)
                    cv2.putText(img, f"MAP pole {dist:.1f} m", (max(5, u - 90), 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                else:
                    side = "RIGHT" if rel > 0 else "LEFT"
                    cv2.putText(img, f"MAP pole is off-screen, {abs(rel):.0f} deg {side}", (20, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                for r, d, wm, lo, hi in seen:
                    cv2.rectangle(img, (lo, int(cy) - 80), (hi, int(cy) + 80), (0, 0, 255), 2)
                    cv2.putText(img, f"{d:.1f} m", (lo, int(cy) - 90), cv2.FONT_HERSHEY_SIMPLEX,
                                0.7, (0, 0, 255), 2)
                cv2.putText(img, f"({x:+.2f},{y:+.2f}) yaw {yaw:+.1f}", (20, h - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                path = f"snapshots/pole_live_{time.strftime('%H%M%S')}.jpg"
                cv2.imwrite(path, img)
                print(f"  saved {path}")
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        zed.close()


if __name__ == "__main__":
    main()
