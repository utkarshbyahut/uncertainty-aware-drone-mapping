#!/usr/bin/env python3
"""Step 1 - Map the studio in SHORT sessions.  NO FLIGHT, PROPS OFF.

The ZED SDK (5.4, GEN 3) has crashed while saving after long (20+ min) walks,
so the map is built up from short walks, each saved safely:

    python3 map_studio.py --new      # start a brand-new map (origin = the pad)
    python3 map_studio.py --extend   # load maps/studio.area, add one more section

Every session: drone on the pad facing the pole -> walk ONE section for 3-4 min
-> back on the pad facing the pole -> Enter -> HOLD STILL 10 s.
In --extend mode the drone must first relocalize on the pad (mem=KNOWN_MAP).

Safe save: the map is written to maps/studio_saving.area, checked for the MCAP
end marker, and only then swapped into maps/studio.area (old one backed up).
If the SDK crashes while saving, maps/studio.area is untouched - you lose only
this one short walk.
"""
import math
import os
import shutil
import sys
import time

import studio_config as cfg
from zed_utils import (StatusPrinter, ZedPoseReader, check_area_file, enable_tracking, enum_name,
                       open_camera, wrap_deg)

TMP_FILE = os.path.join(cfg.MAP_DIR, "studio_saving.area")
WARN_S = 240   # status line says "head back to the pad"
SAVE_S = 360   # status line says "SAVE NOW"


def save_safely(zed):
    """Write the map to TMP_FILE, verify it, then swap it in. Call with NO other
    thread using `zed`. Returns True if tracking was closed by the fallback path."""
    import pyzed.sl as sl
    if os.path.exists(TMP_FILE):
        os.remove(TMP_FILE)
    print("Saving map (to a temporary file first)", end="", flush=True)
    err = zed.save_area_map(TMP_FILE)
    st = "?"
    if err == sl.ERROR_CODE.SUCCESS:
        t0 = time.time()
        while time.time() - t0 < 120:
            st = enum_name(zed.get_area_export_state())
            if st in ("SUCCESS", "FILE_EMPTY", "FILE_ERROR", "SPATIAL_MEMORY_DISABLED"):
                break
            print(".", end="", flush=True)
            time.sleep(0.5)
    else:
        st = f"save_area_map returned {err}"

    closed = False
    ok, msg = check_area_file(TMP_FILE)
    if not ok:
        time.sleep(5.0)  # export may still be flushing
        ok, msg = check_area_file(TMP_FILE)
    if not ok:
        print(f"\n  export '{st}', {msg} - trying disable_positional_tracking(path)...")
        zed.disable_positional_tracking(TMP_FILE)
        closed = True
        ok, msg = check_area_file(TMP_FILE)
    print(f"\n{msg}")
    if not ok:
        raise RuntimeError("New map is incomplete. maps/studio.area was NOT changed.")

    if os.path.exists(cfg.AREA_FILE):
        bak = cfg.AREA_FILE.replace(".area", time.strftime("_%Y%m%d_%H%M%S.area"))
        shutil.copy2(cfg.AREA_FILE, bak)
        print(f"Previous map backed up to {bak}")
    os.replace(TMP_FILE, cfg.AREA_FILE)
    print(f"Saved {cfg.AREA_FILE} ({os.path.getsize(cfg.AREA_FILE) / 1e6:.1f} MB)")
    return closed


def wait_for_pose(reader, timeout=15):
    t_end = time.time() + timeout
    time.sleep(3.0)
    while reader.snapshot()["pose"] is None and time.time() < t_end:
        time.sleep(0.2)
    s = reader.snapshot()
    if s["pose"] is None:
        raise RuntimeError(f"Tracking never reached OK (state {s['state']}). Check the camera view.")


def wait_for_reloc(reader, timeout=60):
    print("Waiting to relocalize on the pad (mem=KNOWN_MAP)...")
    printer = StatusPrinter(reader)
    printer.start()
    t_end = time.time() + timeout
    while reader.reloc_time is None and time.time() < t_end:
        time.sleep(0.2)
    time.sleep(1.0)
    printer.stop()
    if reader.reloc_time is None:
        raise RuntimeError("Did not relocalize within 60 s. Is the drone on the pad facing the pole? "
                           "Nothing was changed.")
    print(f"Relocalized after {reader.reloc_time:.1f} s.")


def main():
    extend = "--extend" in sys.argv
    new = "--new" in sys.argv
    if extend == new:
        sys.exit("Use exactly one of:\n  python3 map_studio.py --new      (start a new map)\n"
                 "  python3 map_studio.py --extend   (add a section to maps/studio.area)")
    os.makedirs(cfg.MAP_DIR, exist_ok=True)
    before_mb = None
    if extend:
        ok, msg = check_area_file(cfg.AREA_FILE)
        if not ok:
            sys.exit(f"Can't extend: {msg}")
        before_mb = os.path.getsize(cfg.AREA_FILE) / 1e6
    elif os.path.exists(cfg.AREA_FILE):
        if input(f"{cfg.AREA_FILE} exists. Start a NEW map anyway? It will be backed up "
                 "(y/N): ").strip().lower() != "y":
            sys.exit("Nothing changed. Use --extend to add to the existing map.")

    print(__doc__)
    input("Drone on the pad, facing the pole, props off. Press Enter to start the camera... ")

    zed = open_camera()
    reader = None
    closed = False
    try:
        enable_tracking(zed, cfg.AREA_FILE if extend else None)
        track = os.path.join(cfg.MAP_DIR, time.strftime("mapping_track_%Y%m%d_%H%M%S.csv"))
        reader = ZedPoseReader(zed, track_csv=track)
        reader.start()

        print("Hold still - tracking settling...")
        wait_for_pose(reader)
        if extend:
            wait_for_reloc(reader)
        start = reader.average(1.0)
        print(f"Start pose: x={start['x']:+.2f} y={start['y']:+.2f} z={start['z']:+.2f} "
              f"yaw={start['yaw']:+.1f}")
        if extend and math.hypot(start["x"], start["y"]) > 0.3:
            if input("  Pad doesn't read near (0, 0). Continue anyway? (y/N): ").strip().lower() != "y":
                raise RuntimeError("Stopped. Nothing was changed.")

        walk_t0 = reader.snapshot()["t"]

        def extra(s):
            el = s["t"] - walk_t0
            tag = "  SAVE NOW - back to pad!" if el > SAVE_S else (
                "  head back to the pad" if el > WARN_S else "")
            dist = f"from pad: {math.hypot(s['pose'][0], s['pose'][1]):5.1f} m" if s["pose"] else ""
            return f"{dist}  walk {int(el // 60)}:{int(el % 60):02d}{tag}"

        printer = StatusPrinter(reader, show_reloc=extend, extra=extra)
        print("\nWalk ONE section now (3-4 min). Back on the pad facing the pole -> press Enter.\n")
        printer.start()
        input()
        printer.stop()

        print("Hold still on the pad - letting the loop close (10 s)...")
        jumps_before = len(reader.jumps)
        for i in range(10):
            time.sleep(1.0)
            p = reader.snapshot()["pose"]
            if p:
                print(f"  {i + 1:2d}s  x={p[0]:+.2f} y={p[1]:+.2f} z={p[2]:+.2f} yaw={p[3]:+.1f}")
        if len(reader.jumps) > jumps_before:
            print(f"  loop closed while on the pad ({len(reader.jumps) - jumps_before} jump(s))")

        end = reader.average(1.0)
        if end:
            d = math.hypot(end["x"] - start["x"], end["y"] - start["y"])
            dz = abs(end["z"] - start["z"])
            dyaw = abs(wrap_deg(end["yaw"] - start["yaw"]))
            print(f"Loop closure check: back on pad reads {d:.2f} m horizontal, {dz:.2f} m vertical, "
                  f"{dyaw:.1f} deg from start.  (good: < 0.30 m / 0.20 m / 3 deg)")
        print(f"Pose jumps seen during walk: {len(reader.jumps)}")
        if not end or d > 0.30 or dz > 0.20 or dyaw > 3.0:
            print("\n  ! Closure is OUTSIDE target - this session's drift was not corrected.")
            print("    Check the drone is exactly on the pad. If it is, don't save: redo this section.")
            try:
                ans = input("    Save this session anyway? (y/N): ").strip().lower()
            except EOFError:
                ans = ""
            if ans != "y":
                raise SystemExit("Not saved. maps/studio.area is unchanged - redo this section.")

        reader.stop()
        if reader.is_alive():
            raise RuntimeError("Grab thread did not stop - not saving.")
        closed = save_safely(zed)
        if before_mb is not None:
            print(f"Map size: {before_mb:.1f} MB -> {os.path.getsize(cfg.AREA_FILE) / 1e6:.1f} MB")
        print(f"Walk track: {track}")
        print("\nNext: quick check from the pad:  python3 -u reloc_check.py   (wait for RELOC OK, q)")
    finally:
        if reader:
            reader.stop()
        if not closed:
            zed.disable_positional_tracking()
        zed.close()


if __name__ == "__main__":
    main()
