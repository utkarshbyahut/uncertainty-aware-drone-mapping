#!/usr/bin/env python3
"""Mocap coverage check: does Motive track this drone at every heading on a spot?

  ./run mocap_coverage                 this drone's rigid body (cfg.MOCAP_RB_ID)
  ./run mocap_coverage --id 2          another rigid body (e.g. drone B, from drone A)

Put the drone on the pad, stand where you will stand during flights, start this, then turn
the drone slowly by hand through a full circle (pause ~3 s at each 45 deg). Ctrl-C prints a
table per 45-deg heading sector: how often it was tracked, the longest dropout, and the
marker error. Nothing is sent to PX4; the ZED is not used.

Pass: every sector you will take off from shows 100 % tracked and no dropout.
"""
import argparse
import math
import time

from core import studio_config as cfg
from core.mocap import MocapReader

SECTORS = 8                       # 45 deg each, centred on 0, 45, ... RELATIVE to the start heading (+ anticlockwise)


def sector_of(yaw_deg):
    return int(((yaw_deg + 22.5) % 360.0) // (360.0 / SECTORS))


def summarize(samples, period):
    """samples: list of (t, ok, yaw or None, err_mm or None). Returns per-sector rows."""
    rows = {k: {"n": 0, "ok": 0, "err": [], "gap": 0.0} for k in range(SECTORS)}
    last_yaw, run_start, run_sector, yaw0 = None, None, None, None
    for t, ok, yaw, err in samples:
        if yaw is not None:
            if yaw0 is None:
                yaw0 = yaw
            last_yaw = yaw - yaw0
        if last_yaw is None:
            continue                                  # nothing tracked yet: no heading to file it under
        k = sector_of(last_yaw)
        r = rows[k]
        r["n"] += 1
        if ok:
            r["ok"] += 1
            if err is not None:
                r["err"].append(err)
            if run_start is not None:                 # a dropout just ended
                rows[run_sector]["gap"] = max(rows[run_sector]["gap"], t - run_start)
                run_start = None
        elif run_start is None:
            run_start, run_sector = t - period, k
    if run_start is not None and samples:
        rows[run_sector]["gap"] = max(rows[run_sector]["gap"], samples[-1][0] - run_start)
    return rows


def print_table(rows, period):
    print("\n  heading (from start, + anticlockwise)")
    print("  heading   time    tracked   longest dropout   marker error (median / max)")
    for k in range(SECTORS):
        r = rows[k]
        c = k * 360 // SECTORS
        if r["n"] == 0:
            print(f"  {c:>4} deg     --   (not visited)")
            continue
        pct = 100.0 * r["ok"] / r["n"]
        e = sorted(r["err"])
        err = f"{e[len(e) // 2]:.2f} / {e[-1]:.2f} mm" if e else "--"
        flag = "" if pct >= 99.9 and r["gap"] == 0 else "   <-- check"
        print(f"  {c:>4} deg  {r['n'] * period:5.1f} s  {pct:6.1f} %   {r['gap']:6.2f} s          {err}{flag}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", type=int, default=None, help="rigid body Streaming ID (default cfg.MOCAP_RB_ID)")
    ap.add_argument("--rate", type=float, default=20.0, help="samples per second (default 20)")
    ap.add_argument("--stale-ms", type=float, default=100.0, help="pose older than this counts as lost")
    a = ap.parse_args()
    rb = a.id if a.id is not None else cfg.MOCAP_RB_ID
    if rb is None:
        print("no rigid body id: set MOCAP_RB_ID in drones/<host>.py or pass --id")
        return 2
    try:
        r = MocapReader()
    except RuntimeError as e:
        print(e)
        return 2
    if not r.start():
        print("NO CONNECTION: Motive did not answer (streaming on? Live mode? Local Interface 192.168.0.229?)")
        r.stop()
        return 2
    period = 1.0 / a.rate
    print(f"{cfg.DRONE_NAME}: watching rigid body {rb}. Turn the drone slowly through 360 deg, Ctrl-C when done.\n")
    samples, last_print, t0, yaw0 = [], 0.0, time.time(), None
    try:
        while True:
            time.sleep(period)
            now = time.time()
            v = r.latest(rb)
            fresh = v is not None and (now - v["t_rx"]) * 1000.0 < a.stale_ms
            ok = bool(fresh and v["valid"])
            yaw = v["yaw_deg"] if (v is not None and v["valid"]) else None
            samples.append((now - t0, ok, yaw, v["err_mm"] if ok else None))
            if now - last_print > 0.5:
                last_print = now
                if v is None:
                    print(f"  {now - t0:6.1f} s  rigid body {rb} not in the stream yet")
                else:
                    if yaw0 is None and v["valid"]:
                        yaw0 = v["yaw_deg"]
                    rel = ((v["yaw_deg"] - yaw0 + 180.0) % 360.0) - 180.0 if yaw0 is not None else float("nan")
                    lost = "ok  " if ok else ("LOST (stale)" if v["valid"] else "LOST")
                    print(f"  {now - t0:6.1f} s  turned {rel:+7.1f}  {lost}  "
                          f"err {v['err_mm']:4.2f} mm  ({(now - v['t_rx']) * 1000:4.0f} ms old)")
    except KeyboardInterrupt:
        pass
    finally:
        r.stop()
    rows = summarize(samples, period)
    print_table(rows, period)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
