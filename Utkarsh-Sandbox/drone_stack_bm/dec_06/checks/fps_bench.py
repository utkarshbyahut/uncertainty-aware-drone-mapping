#!/usr/bin/env python3
"""Frame-rate benchmark: what is slowing tracking down?  NO FLIGHT, PROPS OFF.

Leave the drone still on the pad, facing the pole, and run:
    ./run fps_bench | tee maps/fps_bench.txt

Each test opens the camera with one configuration, grabs for ~10 s, and
reports the real tracking rate. Takes ~3 minutes. Run it after `sudo jetson_clocks`. Tests that this SDK
doesn't support are skipped and reported, not fatal.
"""
import os
import time

import pyzed.sl as sl

from core import studio_config as cfg
RUN_S = 10.0

# (label, resolution, camera fps, depth mode name, tracking, map file or None)
M = cfg.MAP_DIR
TESTS = [
    ("camera only",                  "HD720", 30, "NEURAL_LIGHT", False, None),
    ("tracking, no map (Baseline)",  "HD720", 30, "NEURAL_LIGHT", True,  None),
    ("map 139 MB (current)",         "HD720", 30, "NEURAL_LIGHT", True,  os.path.join(M, "studio.area")),
    ("map 105 MB (before 5b)",       "HD720", 30, "NEURAL_LIGHT", True,  os.path.join(M, "studio_20261120_082743.area")),
    ("map 73 MB (inner + outer-in)", "HD720", 30, "NEURAL_LIGHT", True,  os.path.join(M, "studio_20261120_074107.area")),
    ("map 51 MB (inner ring only)",  "HD720", 30, "NEURAL_LIGHT", True,  os.path.join(M, "studio_20261120_073423.area")),
    ("map 9.5 MB (mini)",            "HD720", 30, "NEURAL_LIGHT", True,  os.path.join(M, "studio_20261120_063416.area")),
]


def name(v):
    return str(v).split(".")[-1]


def run_test(label, res, fps, depth, tracking, map_file):
    if map_file and not os.path.exists(map_file):
        return f"skipped: {os.path.basename(map_file)} not found"
    if not hasattr(sl.DEPTH_MODE, depth):
        return f"skipped: DEPTH_MODE.{depth} not in this SDK"
    zed = sl.Camera()
    init = sl.InitParameters()
    init.camera_resolution = getattr(sl.RESOLUTION, res)
    init.camera_fps = fps
    init.coordinate_units = sl.UNIT.METER
    init.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Z_UP_X_FWD
    init.depth_mode = getattr(sl.DEPTH_MODE, depth)
    err = zed.open(init)
    if err != sl.ERROR_CODE.SUCCESS:
        return f"camera open failed: {err}"
    try:
        if tracking:
            tp = sl.PositionalTrackingParameters()
            tp.set_gravity_as_origin = True
            tp.enable_area_memory = True
            if map_file:
                tp.area_file_path = map_file
            err = zed.enable_positional_tracking(tp)
            if err != sl.ERROR_CODE.SUCCESS:
                return f"tracking failed to start: {err}"
        runtime = sl.RuntimeParameters()
        pose = sl.Pose()
        # warm-up (map loading, first frames)
        t_end = time.time() + 3.0
        while time.time() < t_end:
            zed.grab(runtime)
        frames, ok_frames, mem = 0, 0, "-"
        t0 = time.time()
        while time.time() - t0 < RUN_S:
            if zed.grab(runtime) != sl.ERROR_CODE.SUCCESS:
                continue
            frames += 1
            if tracking:
                st = zed.get_position(pose, sl.REFERENCE_FRAME.WORLD)
                if st == sl.POSITIONAL_TRACKING_STATE.OK:
                    ok_frames += 1
        dt = time.time() - t0
        if tracking:
            try:
                mem = name(zed.get_positional_tracking_status().spatial_memory_status)
            except Exception:
                pass
        return (f"{frames / dt:5.1f} fps   tracking OK {ok_frames}/{frames}   mem={mem}"
                if tracking else f"{frames / dt:5.1f} fps")
    finally:
        if tracking:
            zed.disable_positional_tracking()
        zed.close()
        time.sleep(2.0)  # let the camera settle before the next open


def main():
    print(__doc__)
    try:
        mode = os.popen("nvpmodel -q 2>/dev/null").read().split("\n")[0]
    except Exception:
        mode = "?"
    print(f"Power: {mode or '? (run with the mode you set)'}\n")
    results = []
    for t in TESTS:
        label = t[0]
        print(f"--- {label} ...", flush=True)
        try:
            r = run_test(*t)
        except Exception as e:  # keep going whatever happens
            r = f"error: {e}"
        print(f"    {r}\n", flush=True)
        results.append((label, r))
        if "open failed" in r:
            print("Camera failed to open - stopping. Replug the ZED (or reboot) and re-run.")
            break
        time.sleep(1.0)
    print("================ RESULTS ================")
    for label, r in results:
        print(f"{label:<32} {r}")
    print("=========================================")


if __name__ == "__main__":
    main()
