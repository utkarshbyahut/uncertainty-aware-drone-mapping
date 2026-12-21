#!/usr/bin/env python3
"""Stereo geometry probe.  PROPS OFF, drone sitting still (in the jig is fine).  Changes nothing.

Why: drone A's VIO measures distances ~5 % short in flight, B's doesn't, and every software /
PX4 / IMU / mounting cause has been excluded. VIO gets its scale from the stereo pair
(baseline + rectification). If the lenses of A's camera have moved since its factory
calibration, two things show up on the ground, with the drone not moving at all:

 1) Rectification: on the rectified left/right images a point must sit on the SAME row in both.
    Matched features are fitted as  dy = a + b*(x-cx) + c*(y-cy)  (pixels):
      a = vertical offset, b = relative roll, c = vertical scale between the two images.
    A healthy ZED: |a| and the spread well under 0.5 px.
 2) Depth scale (optional, --target D): a flat, textured board (poster, printed box, checker)
    standing straight in front of the camera, D metres from the LENS by tape. Reports the ZED
    depth at the image centre, and the depth triangulated from the matched features with the
    calibrated baseline, against D. A wrong baseline / convergence shows as a ratio != 1.
    Doing it at 2-3 distances separates a pure scale error (same ratio at every distance)
    from a disparity offset (error grows with distance).

    ./run stereo_probe                       rectification only (anything textured in view)
    ./run stereo_probe --target 2.00         + depth to a board 2.00 m from the lens
    ./run stereo_probe --frames 60           more frames (default 30)
"""
import argparse
import math

import numpy as np
import pyzed.sl as sl

from core.zed_utils import open_camera

try:
    import cv2
except Exception:          # pragma: no cover
    cv2 = None


def _gray(mat):
    a = mat.get_data()
    return cv2.cvtColor(a, cv2.COLOR_BGRA2GRAY) if a.ndim == 3 else a


def match_rows(gl, gr, det, max_dy=8.0):
    """Feature matches between rectified left/right: arrays xL, yL, dy (=yR-yL), disparity (=xL-xR)."""
    kl, dl = det.detectAndCompute(gl, None)
    kr, dr = det.detectAndCompute(gr, None)
    if dl is None or dr is None or len(kl) < 10 or len(kr) < 10:
        return np.empty((0, 4))
    norm = cv2.NORM_L2 if dl.dtype == np.float32 else cv2.NORM_HAMMING
    knn = cv2.BFMatcher(norm).knnMatch(dl, dr, k=2)
    out = []
    for m in knn:
        if len(m) < 2 or m[0].distance > 0.7 * m[1].distance:
            continue
        pl, pr = kl[m[0].queryIdx].pt, kr[m[0].trainIdx].pt
        dy, disp = pr[1] - pl[1], pl[0] - pr[0]
        if disp > 0.5 and abs(dy) < max_dy:
            out.append((pl[0], pl[1], dy, disp))
    return np.array(out) if out else np.empty((0, 4))


def fit_rows(m, cx, cy):
    """Robust fit dy = a + b*(x-cx) + c*(y-cy): two passes, dropping > 3*MAD outliers."""
    x, y, dy = m[:, 0] - cx, m[:, 1] - cy, m[:, 2]
    keep = np.ones(len(dy), bool)
    for _ in range(2):
        A = np.c_[np.ones(keep.sum()), x[keep], y[keep]]
        coef, *_ = np.linalg.lstsq(A, dy[keep], rcond=None)
        res = dy - (coef[0] + coef[1] * x + coef[2] * y)
        mad = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep])))
        keep = np.abs(res) < max(3 * mad, 0.3)
    return coef, res[keep], keep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", type=float, default=None, help="tape distance lens -> board (m)")
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--roi", type=int, default=40, help="half size (px) of the centre window for --target")
    args = ap.parse_args()
    if cv2 is None:
        raise SystemExit("needs OpenCV (cv2)")

    zed = open_camera()
    info = zed.get_camera_information()
    cal = info.camera_configuration.calibration_parameters
    fx, cx, cy = float(cal.left_cam.fx), float(cal.left_cam.cx), float(cal.left_cam.cy)
    base = float(cal.get_camera_baseline())             # metres (UNIT.METER)
    print(f"S/N {info.serial_number}: baseline {base * 1000:.2f} mm, fx {fx:.1f} px, "
          f"centre ({cx:.1f}, {cy:.1f})")

    det = cv2.SIFT_create(nfeatures=3000) if hasattr(cv2, "SIFT_create") else cv2.ORB_create(4000)
    rt = sl.RuntimeParameters()
    L, R, D = sl.Mat(), sl.Mat(), sl.Mat()
    all_m, zed_depth, tri_depth = [], [], []
    got = 0
    try:
        for _ in range(15):                               # let auto-exposure settle
            zed.grab(rt)
        while got < args.frames:
            if zed.grab(rt) != sl.ERROR_CODE.SUCCESS:
                continue
            got += 1
            zed.retrieve_image(L, sl.VIEW.LEFT)
            zed.retrieve_image(R, sl.VIEW.RIGHT)
            m = match_rows(_gray(L), _gray(R), det)
            if len(m):
                all_m.append(m)
            if args.target:
                zed.retrieve_measure(D, sl.MEASURE.DEPTH)
                d = D.get_data()
                r = args.roi
                win = d[int(cy) - r:int(cy) + r, int(cx) - r:int(cx) + r]
                win = win[np.isfinite(win) & (win > 0.2)]
                if win.size:
                    zed_depth.append(float(np.median(win)))
                if len(m):
                    c = (np.abs(m[:, 0] - cx) < r) & (np.abs(m[:, 1] - cy) < r)
                    if c.sum() >= 3:
                        tri_depth.append(float(np.median(fx * base / m[c, 3])))
            print(f"\r  frame {got}/{args.frames}: {len(m)} matches", end="", flush=True)
    finally:
        zed.close()
    print()

    if not all_m:
        raise SystemExit("no left/right matches - point the camera at something textured")
    m = np.vstack(all_m)
    coef, res, keep = fit_rows(m, cx, cy)
    a, b, c = coef
    sd = float(np.std(res))
    p90 = float(np.percentile(np.abs(m[keep, 2]), 90))
    print(f"\n1) Rectification ({keep.sum()} of {len(m)} matches over {got} frames)")
    print(f"   vertical offset a = {a:+.2f} px      (healthy: |a| < 0.5)")
    print(f"   relative roll   b = {b * 1000:+.2f} px per 1000 px   ({math.degrees(math.atan(b)):+.3f} deg)")
    print(f"   vertical scale  c = {c * 1000:+.2f} px per 1000 px")
    print(f"   spread after fit = {sd:.2f} px, |dy| p90 = {p90:.2f} px")
    worst = max(abs(a), abs(b) * 640, abs(c) * 360)       # largest row error at the image edge
    print("   -> " + ("rows line up: rectification matches this camera" if worst < 0.5 and sd < 0.6 else
                      f"rows do NOT line up (up to {worst:.1f} px at the edges): the calibration "
                      "no longer matches this camera's lenses"))

    if args.target:
        print(f"\n2) Depth to the board, tape {args.target:.3f} m (centre {2 * args.roi} px window)")
        for name, v in (("ZED depth map", zed_depth), ("triangulated (fx*B/disp)", tri_depth)):
            if v:
                med = float(np.median(v))
                print(f"   {name:26s} {med:.3f} m  ratio {med / args.target:.4f} "
                      f"({(med / args.target - 1) * 100:+.1f} %), frame spread {np.std(v) * 100:.1f} cm")
            else:
                print(f"   {name:26s} no valid depth in the centre window (board textured? in the centre?)")
        print("   B reads ~1.000 and A ~0.95 -> A's stereo geometry is the cause of its VIO scale.")


if __name__ == "__main__":
    main()
