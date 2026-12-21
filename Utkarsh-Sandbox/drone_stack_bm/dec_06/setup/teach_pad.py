#!/usr/bin/env python3
"""Teach an extra take-off / landing pad (props OFF).

    ./run teach_pad pad_b          # drone on pad B, facing the way it will take off
    ./run teach_pad pad_b --show   # just print what is taught, change nothing

A pad is just a taught pose in the map frame (the same frame as the fence,
stations and pole). The drone relocalizes against maps/studio.area exactly like
at flight start, the pose is averaged while it sits still, and it is saved as
pads.<name> in maps/studio_fence.json (a timestamped backup is written first).
The original pad ("pad" = pad_a, the map origin) is never touched.

Then, on the drone that uses it, add to studio_config.py:   PAD = "pad_b"
"""
import json
import math
import os
import shutil
import sys
import time

from core import studio_config as cfg
cfg.set_start_mode("map")   # map tool: teaches poses in the studio.area map frame (frozen baseline)
STEADY_MAX_M = 0.02      # pose spread while averaging (drone must sit still)
AVG_S = 2.0
FLOOR_TOL_M = 0.10       # new pad height must match pad_a's (same floor)


def check_pad(fence_dict, name, s):
    """Sanity checks for a candidate pad. Returns (problems, info_lines). Pure: testable."""
    from core.fence import Fence, contains
    pad_a = fence_dict["pad"]
    f = Fence(fence_dict["net_corners"], fence_dict["pole"], s)
    problems, info = [], []
    d_a = math.dist((s["x"], s["y"]), (pad_a["x"], pad_a["y"]))
    d_pole = f.pole_distance(s["x"], s["y"])
    d_net = f.net_distance(s["x"], s["y"])
    info.append(f"{name} at x={s['x']:+.3f} y={s['y']:+.3f} z={s['z']:+.3f} yaw={s['yaw']:+.1f}")
    info.append(f"  -> pad_a {d_a:.2f} m, pole {d_pole:.2f} m, net line {d_net:.2f} m inside")
    if s.get("spread", 0.0) > STEADY_MAX_M:
        problems.append(f"pose not steady: spread {s['spread'] * 100:.1f} cm (> {STEADY_MAX_M * 100:.0f} cm)")
    if not contains(f.soft, (s["x"], s["y"])):
        problems.append(f"outside the soft fence (must be >= {cfg.NET_MARGIN_M} m inside the net line)")
    if d_pole < cfg.POLE_KEEPOUT_M:
        problems.append(f"inside the pole keep-out ({d_pole:.2f} m < {cfg.POLE_KEEPOUT_M} m)")
    if d_a < 1.0:
        problems.append(f"only {d_a:.2f} m from pad_a - is the drone really on the new pad?")
    if abs(s["z"] - pad_a["z"]) > FLOOR_TOL_M:
        problems.append(f"height differs from pad_a by {abs(s['z'] - pad_a['z']):.2f} m (same floor?)")
    return problems, info


def save_pad(path, name, s, now=None):
    """Write pads.<name> into the fence JSON (backup first). Returns the backup path."""
    with open(path) as fh:
        d = json.load(fh)
    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(now))
    backup = f"{path}.bak_{stamp}"
    shutil.copy2(path, backup)
    entry = {k: float(s[k]) for k in ("x", "y", "z", "yaw")}
    entry["taught"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now))
    entry["raw_sample"] = {k: s[k] for k in s}
    d.setdefault("pads", {})[name] = entry
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(d, fh, indent=2)
    os.replace(tmp, path)
    return backup


def show(path):
    with open(path) as fh:
        d = json.load(fh)
    p = d["pad"]
    print(f"pad_a (map origin): x={p['x']:+.3f} y={p['y']:+.3f} yaw={p['yaw']:+.1f}")
    for n, p in sorted(d.get("pads", {}).items()):
        print(f"{n}: x={p['x']:+.3f} y={p['y']:+.3f} yaw={p['yaw']:+.1f}  (taught {p.get('taught', '?')})")
    print(f"this drone uses: {getattr(cfg, 'PAD', 'pad')}")


def teach(name):
    from core.zed_utils import ZedPoseReader, enable_tracking, open_camera, StatusPrinter
    with open(cfg.FENCE_FILE) as fh:
        d = json.load(fh)
    if name in d.get("pads", {}):
        p = d["pads"][name]
        print(f"NOTE: {name} is already taught at x={p['x']:+.3f} y={p['y']:+.3f} yaw={p['yaw']:+.1f} - "
              f"it will be replaced if you confirm.")
    input(f"\nDrone ON {name}, facing its take-off heading, props off, hands off. Enter to start... ")
    zed = open_camera()
    reader = None
    try:
        enable_tracking(zed, cfg.AREA_FILE)          # map ON: same relocalization as flight start
        reader = ZedPoseReader(zed)
        reader.start()
        printer = StatusPrinter(reader)
        printer.start()
        t_end = time.time() + 60.0
        while reader.reloc_time is None and time.time() < t_end:
            time.sleep(0.2)
        time.sleep(2.0)                              # let the pose settle after the relocalization snap
        printer.stop()
        if reader.reloc_time is None:
            raise SystemExit("Did not relocalize within 60 s - the map may not cover this spot well. "
                             "Try better light / a slightly different heading.")
        if reader.jumps:
            print(f"  (relocalization snapped the pose {len(reader.jumps)}x: "
                  f"{', '.join(f'{m:.2f} m' for _, m in reader.jumps)} - normal once)")
        s = reader.average(AVG_S)
        if s is None:
            raise SystemExit("Tracking not OK while averaging.")
    finally:
        if reader:
            reader.stop()
        try:
            zed.disable_positional_tracking()
            zed.close()
        except Exception:
            pass
    problems, info = check_pad(d, name, s)
    print("\n" + "\n".join(info))
    print(f"  steady: {s['spread'] * 100:.1f} cm over {s['n']} poses, memory {s['spatial']}, "
          f"relocalized after {reader.reloc_time:.1f} s")
    if problems:
        print("\nNOT SAVED:\n  - " + "\n  - ".join(problems))
        sys.exit(1)
    if input(f"\nSave this as {name}? [y/N] ").strip().lower() != "y":
        print("Not saved.")
        return
    backup = save_pad(cfg.FENCE_FILE, name, s)
    print(f"Saved {name} to {cfg.FENCE_FILE}  (backup: {backup})")
    print(f'On the drone that takes off here, add to studio_config.py:   PAD = "{name}"')
    print("Tip: run this twice (lift the drone, put it back) - the two results should agree within ~3 cm.")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--show" in sys.argv:
        show(cfg.FENCE_FILE)
    elif len(args) != 1 or args[0] in ("pad", "pad_a"):
        print(__doc__)
        sys.exit(2)
    else:
        teach(args[0])
