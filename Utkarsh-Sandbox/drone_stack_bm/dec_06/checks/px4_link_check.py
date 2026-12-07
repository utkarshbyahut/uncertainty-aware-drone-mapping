#!/usr/bin/env python3
"""PX4 vision-link check (test variant - changes nothing else).  PROPS OFF.

Streams ZED vision to PX4 exactly like studio_flight.py, then polls PX4's
health every 0.5 s for up to 40 s and reports WHEN each flag turns OK.

    ./run px4_link_check              # handoff startup, like the new flight code
    ./run px4_link_check --baseline   # plain tracking, no map - like Baseline/vision_drone.py
"""
import math
import sys
import threading
import time

import pyzed.sl as sl
from mavsdk import ComponentType, Configuration, Mavsdk
from mavsdk.plugins.mocap import AngleBody, Covariance, Mocap, PositionBody, VisionPositionEstimate
from mavsdk.plugins.telemetry import Telemetry

from core import studio_config as cfg
from core.zed_utils import enable_tracking, handoff_start, open_camera

stats = {"sent": 0, "errors": 0, "last_err": "", "pose": None, "running": True}


def stream(zed, mocap):
    runtime, pose = sl.RuntimeParameters(), sl.Pose()
    cov = Covariance([float("nan")] * 21)
    while stats["running"]:
        if zed.grab(runtime) != sl.ERROR_CODE.SUCCESS:
            continue
        if zed.get_position(pose, sl.REFERENCE_FRAME.WORLD) != sl.POSITIONAL_TRACKING_STATE.OK:
            continue
        tx, ty, tz = pose.get_translation().get()
        from core.zed_utils import zed_rpy
        roll, pitch, yaw = zed_rpy(pose)
        x, y, z = float(tx), float(-ty), float(-tz)
        stats["pose"] = (x, y, z, math.degrees(-float(yaw)))
        try:
            mocap.set_vision_position_estimate(VisionPositionEstimate(
                0, PositionBody(x, y, z), AngleBody(float(roll), float(-pitch), float(-yaw)), cov, 0))
            stats["sent"] += 1
        except Exception as e:
            stats["errors"] += 1
            stats["last_err"] = str(e)


def flags(h):
    out = {}
    for name in dir(h):
        if name.startswith("is_"):
            try:
                out[name] = bool(getattr(h, name))
            except Exception:
                pass
    return out


def main():
    baseline = "--baseline" in sys.argv
    zed = open_camera()
    if baseline:
        enable_tracking(zed, None)
        print("Baseline-style tracking (no map). Hold still 2 s...")
        for _ in range(60):
            zed.grab()
    else:
        reader, _ = handoff_start(zed, cfg.AREA_FILE)
        reader.stop()

    mav = Mavsdk(Configuration.create_with_component_type(ComponentType.GROUND_STATION))
    mav.add_any_connection(cfg.CONNECTION_URL)
    drone = mav.first_autopilot(5.0)
    mocap, telem = Mocap(drone), Telemetry(drone)

    th = threading.Thread(target=stream, args=(zed, mocap), daemon=True)
    th.start()
    t0 = time.time()
    first_ok, last_flags = {}, None
    try:
        while time.time() - t0 < 40:
            time.sleep(0.5)
            t = time.time() - t0
            try:
                f = flags(telem.health())
            except Exception as e:
                print(f"[{t:5.1f}s] health() failed: {e}")
                continue
            for k, v in f.items():
                if v and k not in first_ok:
                    first_ok[k] = t
            if f != last_flags:
                print(f"[{t:5.1f}s] sent {stats['sent']} vision msgs ({stats['sent'] / t:.0f}/s), "
                      f"errors {stats['errors']}  " +
                      "  ".join(f"{k[3:]}={'OK' if v else '--'}" for k, v in sorted(f.items())))
                last_flags = f
            if f.get("is_local_position_ok") and t > 3:
                time.sleep(3.0)   # make sure it stays OK
                ok_still = flags(telem.health()).get("is_local_position_ok")
                print(f"\nlocal position OK after {first_ok['is_local_position_ok']:.1f} s "
                      f"({'and stayed OK' if ok_still else 'BUT dropped again'})")
                break
        else:
            print("\nlocal position NEVER became OK in 40 s.")
        p = stats["pose"]
        print(f"vision: {stats['sent']} msgs sent, {stats['errors']} errors"
              f"{' (last: ' + stats['last_err'] + ')' if stats['errors'] else ''}; "
              f"last pose x={p[0]:+.2f} y={p[1]:+.2f} z={p[2]:+.2f} yaw={p[3]:+.1f}" if p else "no pose")
        print("first OK times: " + ", ".join(f"{k[3:]} {v:.1f}s" for k, v in sorted(first_ok.items(), key=lambda x: x[1])))
    finally:
        stats["running"] = False
        th.join(timeout=2)
        zed.disable_positional_tracking()
        zed.close()


if __name__ == "__main__":
    main()
