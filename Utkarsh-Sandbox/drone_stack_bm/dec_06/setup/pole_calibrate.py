#!/usr/bin/env python3
"""Calibrate the pole's center WITH THE CAMERA (instead of by touch).  PROPS OFF.

Start with the drone on the pad facing the pole. At each spot (pad, left stool,
right stool, ...), set the drone down FACING THE POLE, hold still, press Enter.
Each spot gives an independent estimate of the pole center; they're averaged,
their agreement is shown, and (if you say yes) studio_fence.json is updated
(old file backed up).

    ./run pole_calibrate
"""
import json
import math
import os
import shutil
import time

import numpy as np
import pyzed.sl as sl

from core import studio_config as cfg
from core.fence import Fence
from core.pole_detect import column_depths, find_pole, pole_center_from
from core.studio_flight import pole_expectation
from core.zed_utils import current_transform, handoff_start, open_camera


def measure(zed, intr, pole_guess):
    got = current_transform(zed, frames=15)
    if got is None:
        return None, "no pose"
    pose = got[1]
    exp = pole_expectation(pose, pole_guess, intr, max_rel_deg=60)
    depth = sl.Mat()
    dets = []
    for _ in range(5):                       # 5 frames, take the median
        zed.grab(sl.RuntimeParameters())
        zed.retrieve_measure(depth, sl.MEASURE.DEPTH)
        col = column_depths(depth.get_data(), intr["cy"])
        det = find_pole(col, intr, exp["u"], exp["depth"], window_deg=15.0, tol_m=1.2)
        if det["found"]:
            dets.append(det)
    if len(dets) < 3:
        return None, f"pole not found reliably ({len(dets)}/5 frames)"
    det = {k: float(np.median([d[k] for d in dets])) for k in ("u", "depth", "width_m", "rel_deg")}
    c = pole_center_from(pose, det)
    return {"pose": pose, "det": det, "center": c,
            "pred_u": exp["u"], "pred_depth": exp["depth"]}, None


def main():
    fence = Fence.load()
    guess = tuple(fence.pole)
    zed = open_camera()
    cam = zed.get_camera_information().camera_configuration.calibration_parameters.left_cam
    intr = {"fx": float(cam.fx), "cx": float(cam.cx), "cy": float(cam.cy)}
    samples = []
    try:
        input("Drone on the pad, facing the pole, props off. Enter to start... ")
        reader, _ = handoff_start(zed, cfg.AREA_FILE)
        reader.stop()
        print(f"Taught pole center: ({guess[0]:+.3f}, {guess[1]:+.3f})\n")
        n = 0
        while True:
            cmd = input(f"Spot {n + 1}: set the drone down FACING THE POLE, hold still, Enter "
                        f"(or 'q' to finish): ").strip().lower()
            if cmd == "q":
                break
            # keep the tracker fed while the user was moving
            for _ in range(10):
                zed.grab(sl.RuntimeParameters())
            m, err = measure(zed, intr, guess)
            if err:
                print(f"  x {err} - try again (closer / facing the pole squarely)")
                continue
            p, d, c = m["pose"], m["det"], m["center"]
            print(f"  drone at ({p[0]:+.2f},{p[1]:+.2f}) yaw {p[3]:+.1f}: pole seen {d['rel_deg']:+.1f} deg, "
                  f"face {d['depth']:.2f} m, {d['width_m']:.2f} m wide  ->  center ({c[0]:+.3f}, {c[1]:+.3f})"
                  f"   [old prediction was u {m['pred_u'] - d['u']:+.0f} px off, depth "
                  f"{m['pred_depth'] - d['depth']:+.2f} m off]")
            samples.append(c)
            n += 1
        if not samples:
            print("No samples.")
            return
        cx = sum(s[0] for s in samples) / len(samples)
        cy = sum(s[1] for s in samples) / len(samples)
        spread = max(math.dist((cx, cy), s) for s in samples)
        move = math.dist((cx, cy), guess)
        print(f"\nCamera-measured pole center: ({cx:+.3f}, {cy:+.3f}) from {len(samples)} spot(s), "
              f"spread {spread:.2f} m")
        print(f"Taught center was ({guess[0]:+.3f}, {guess[1]:+.3f}) -> difference {move:.2f} m")
        if len(samples) < 2:
            print("Only one spot - measure from at least 2 (pad + a stool) before saving.")
            return
        if spread > 0.25:
            print("Spots disagree by more than 0.25 m - not saving. Re-measure, facing the pole squarely.")
            return
        if input("Save this as the pole center in studio_fence.json? (y/N): ").strip().lower() != "y":
            print("Not saved.")
            return
        bak = cfg.FENCE_FILE.replace(".json", time.strftime("_%Y%m%d_%H%M%S.json"))
        shutil.copy2(cfg.FENCE_FILE, bak)
        with open(cfg.FENCE_FILE) as fh:
            data = json.load(fh)
        data["pole_touch_taught"] = data.get("pole_touch_taught", data["pole"])
        data["pole"] = [cx, cy]
        data["pole_calibration"] = {"when": time.strftime("%Y-%m-%d %H:%M:%S"),
                                    "samples": [list(s) for s in samples], "spread_m": spread}
        with open(cfg.FENCE_FILE, "w") as fh:
            json.dump(data, fh, indent=2)
        print(f"Saved. Old fence backed up to {bak}\nNext: ./run fence   and   ./run loiter --selftest")
    finally:
        zed.disable_positional_tracking()
        zed.close()


if __name__ == "__main__":
    main()
