#!/usr/bin/env python3
"""Step 3 - Teach the fence.  NO FLIGHT, PROPS OFF.

Starts exactly like a flight: drone on the pad, map loaded, relocalized,
then handed off to full-speed tracking without the map. Then records
(1 s average each):
  pad        drone on the pad, facing the pole
  corner 1-4 drone touching the net at each inner net corner, ~flight height,
             walking around the studio in order (either direction)
  pole A, B  drone touching the pole, then touching it on the OPPOSITE side
             (the midpoint becomes the pole center)
  pad again  back on the pad - measures how much tracking drifted while teaching
Writes maps/studio_fence.json (old one backed up). Margins live in
studio_config.py, so you can change them later without re-teaching.

    ./run teach_fence
"""
import json
import math
import os
import shutil
import sys
import time

from core import studio_config as cfg
cfg.set_start_mode("map")   # map tool: teaches poses in the studio.area map frame (frozen baseline)
from core.fence import Fence, order_ccw


def take(reader, prompt):
    while True:
        input(f"\n{prompt}\n  Hold still, press Enter to record... ")
        avg = reader.average()
        if avg is None:
            print("  ! tracking not OK - try again")
            continue
        print(f"  x={avg['x']:+.2f} y={avg['y']:+.2f} z={avg['z']:+.2f} yaw={avg['yaw']:+.1f}  "
              f"(mem={avg['spatial']}, moved {avg['spread']:.2f} m)")
        if avg["spread"] > 0.05:
            print("  ! you moved while recording")
        if input("  Enter = keep, r = redo: ").strip().lower() != "r":
            return avg


def interior_angles(poly):
    n = len(poly)
    out = []
    for i in range(n):
        a, b, c = poly[i - 1], poly[i], poly[(i + 1) % n]
        v1 = (a[0] - b[0], a[1] - b[1])
        v2 = (c[0] - b[0], c[1] - b[1])
        cosang = (v1[0] * v2[0] + v1[1] * v2[1]) / (math.hypot(*v1) * math.hypot(*v2))
        out.append(math.degrees(math.acos(max(-1.0, min(1.0, cosang)))))
    return out


def validate(corners, pole, pole_a, pole_b, pad):
    warnings = []
    net = order_ccw(corners)
    sides = [math.dist(net[i], net[(i + 1) % 4]) for i in range(4)]
    mean = sum(sides) / 4
    print(f"\nNet sides: {', '.join(f'{s:.2f}' for s in sides)} m  (expected roughly 19-22)")
    if not 15.0 <= mean <= 24.0:
        warnings.append(f"mean side {mean:.2f} m is outside 15-24 m")
    if max(abs(s - mean) for s in sides) > 1.5:
        warnings.append("sides differ by more than 1.5 m - a corner may be off")
    angles = interior_angles(net)
    print(f"Corner angles: {', '.join(f'{a:.1f}' for a in angles)} deg  (expected ~90)")
    if any(abs(a - 90) > 10 for a in angles):
        warnings.append("a corner angle is more than 10 deg from square")
    cx = sum(p[0] for p in net) / 4
    cy = sum(p[1] for p in net) / 4
    off = math.dist((cx, cy), pole)
    print(f"Pole is {off:.2f} m from the center of the net square")
    if off > 2.0:
        warnings.append("pole is > 2 m from the middle - check the pole samples")
    ab = math.dist(pole_a, pole_b)
    print(f"Pole A-B distance {ab:.2f} m (pole width + drone width)")
    if ab > 1.5:
        warnings.append("pole A/B are > 1.5 m apart - were they on opposite sides?")
    try:
        f = Fence(net, pole, pad)
    except ValueError as e:
        sys.exit(f"\nCannot build a fence from these samples: {e}\nRe-run teach_fence.py.")
    print(f.describe())
    if f.breach(pad["x"], pad["y"], pad["z"]) or f.pole_distance(pad["x"], pad["y"]) < f.pole_keepout:
        warnings.append("pad is inside a keep-out zone")
    return net, warnings


def main():
    if not os.path.exists(cfg.AREA_FILE):
        sys.exit(f"No map at {cfg.AREA_FILE} - run map_studio.py first.")
    from core.zed_utils import handoff_start, open_camera

    print(__doc__)
    input("Drone on the pad, facing the pole, hands off. Press Enter to start... ")
    zed = open_camera()
    reader = None
    try:
        reader, _ = handoff_start(zed, cfg.AREA_FILE)
        print("Tracking at full speed in studio coordinates. Pick the drone up when prompted.")
        raw = {}
        raw["pad"] = take(reader, "PAD: drone on the pad, facing the pole.")
        for i in range(1, 5):
            raw[f"corner{i}"] = take(reader, f"CORNER {i}/4: drone touching the net at an inner net corner "
                                             "(go around the studio in order).")
        raw["pole_a"] = take(reader, "POLE A: drone touching the pole.")
        raw["pole_b"] = take(reader, "POLE B: drone touching the pole on the OPPOSITE side.")
        raw["pad_end"] = take(reader, "PAD AGAIN: back on the pad, facing the pole (drift check).")
    finally:
        if reader:
            reader.stop()
        zed.disable_positional_tracking()
        zed.close()

    pad = {k: raw["pad"][k] for k in ("x", "y", "z", "yaw")}
    corners = [(raw[f"corner{i}"]["x"], raw[f"corner{i}"]["y"]) for i in range(1, 5)]
    pole_a = (raw["pole_a"]["x"], raw["pole_a"]["y"])
    pole_b = (raw["pole_b"]["x"], raw["pole_b"]["y"])
    pole = ((pole_a[0] + pole_b[0]) / 2, (pole_a[1] + pole_b[1]) / 2)

    net, warnings = validate(corners, pole, pole_a, pole_b, pad)
    drift = math.hypot(raw["pad_end"]["x"] - pad["x"], raw["pad_end"]["y"] - pad["y"])
    print(f"Drift during teaching (pad start vs end): {drift:.2f} m")
    if drift > 0.4:
        warnings.append(f"tracking drifted {drift:.2f} m during teaching - corners may be off by up to that")
    if warnings:
        print("\nWARNINGS:")
        for w in warnings:
            print("  -", w)
        if input("Save anyway? (y/N): ").strip().lower() != "y":
            sys.exit("Not saved. Re-run teach_fence.py.")

    if os.path.exists(cfg.FENCE_FILE):
        bak = cfg.FENCE_FILE.replace(".json", time.strftime("_%Y%m%d_%H%M%S.json"))
        shutil.move(cfg.FENCE_FILE, bak)
        print(f"Old fence moved to {bak}")
    out = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "area_file": cfg.AREA_FILE,
        "frame": "ZED map frame: x fwd (pad arrow), y right, z down, yaw deg CW",
        "pad": pad,
        "net_corners": [list(p) for p in net],
        "pole": list(pole),
        "raw_samples": raw,
    }
    with open(cfg.FENCE_FILE, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nSaved {cfg.FENCE_FILE}\nNext: ./run fence   then   ./run fence --watch")


if __name__ == "__main__":
    main()
