#!/usr/bin/env python3
"""Drift report for one flight: compares the camera (ZED -> PX4) against sensors that do NOT use the camera.

  python3 drift_report.py ~/F15_px4                       folder made by getlog.py
  python3 drift_report.py ~/F15_px4 --tape 0.10 -0.35     + the tape-measured landing offset from the pad mark,
                                                          metres NORTH and EAST (negative = south / west)

Checks (all from the PX4 log, over the armed period):
  HEIGHT   camera height vs rangefinder (H-Flow ToF) and barometer        -> did the camera's height drift?
  HEADING  camera heading vs flight-controller gyro (integrated)         -> did the camera's heading drift?
  POSITION camera displacement vs H-Flow displacement (gyro heading)     -> did the camera's position drift?
  LANDING  camera's landing point vs the tape measurement (if given)
  CAMERA   frame rate from flight.csv (drops below 20 fps)
Only reads files. Prints a table every ~10 s plus a summary.
"""
import bisect
import csv
import glob
import math
import os
import sys

RANGE_OFFSET_M = 0.106      # rangefinder - camera height on the F13 hand carry (sd 0.019)


def load(folder, topic):
    f = glob.glob(os.path.join(folder, f"*_{topic}_0.csv"))
    return list(csv.DictReader(open(f[0]))) if f else []


class Series:
    def __init__(self, rows):
        self.rows = rows
        self.t = [int(r["timestamp"]) for r in rows]

    def at(self, t):
        return self.rows[min(bisect.bisect_left(self.t, t), len(self.rows) - 1)] if self.rows else None

    def between(self, a, b):
        return self.rows[bisect.bisect_left(self.t, a):bisect.bisect_left(self.t, b)]


def euler(r):
    w, x, y, z = (float(r[f"q[{i}]"]) for i in range(4))
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def f(r, k):
    try:
        v = float(r[k])
        return v if v == v else 0.0
    except (KeyError, ValueError, TypeError):
        return 0.0


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    folder = os.path.expanduser(sys.argv[1])
    tape = None
    if "--tape" in sys.argv:
        i = sys.argv.index("--tape")
        tape = (float(sys.argv[i + 1]), float(sys.argv[i + 2]))

    st = load(folder, "vehicle_status")
    armed = [int(r["timestamp"]) for r in st if r.get("arming_state") == "2"]
    if not armed:
        sys.exit("No armed period in vehicle_status - is this a flight log?")
    ta, tb = armed[0], armed[-1]
    P = Series(load(folder, "vehicle_local_position"))
    A = Series(load(folder, "vehicle_attitude"))
    D = Series(load(folder, "distance_sensor"))
    B = Series(load(folder, "vehicle_air_data"))
    F = Series(load(folder, "vehicle_optical_flow"))
    G = Series(load(folder, "sensor_combined"))
    missing = [n for n, s in (("local_position", P), ("attitude", A), ("distance_sensor", D), ("air_data", B),
                              ("optical_flow", F), ("sensor_combined", G)) if not s.rows]
    print(f"Armed {(tb - ta) / 1e6:.0f} s.  " + (f"MISSING topics: {', '.join(missing)}" if missing else "All topics present."))

    # --- gyro heading: integrate body rates with attitude roll/pitch, start at the camera heading at arming ---
    gyro = []
    if G.rows and A.rows:
        psi = euler(A.at(ta))[2]
        prev = None
        for r in G.between(ta, tb):
            t = int(r["timestamp"])
            if prev is not None:
                dt = (t - prev) / 1e6
                ro, pi, _ = euler(A.at(t))
                q, rr = f(r, "gyro_rad[1]"), f(r, "gyro_rad[2]")
                psi += (q * math.sin(ro) + rr * math.cos(ro)) / max(0.2, math.cos(pi)) * dt
                gyro.append((t, psi))
            prev = t
    Gt = [g[0] for g in gyro]

    def gyro_at(t):
        return gyro[min(bisect.bisect_left(Gt, t), len(gyro) - 1)][1] if gyro else None

    # --- flow displacement in NED with the gyro heading (falls back to the camera heading) ---
    fx = fy = 0.0
    flow_path = []
    p0 = P.at(ta)
    for r in F.between(ta, tb):
        t = int(r["timestamp"])
        d = D.at(t)
        rng = f(d, "current_distance") if d else 0.0
        if not 0.15 < rng < 5.0:
            continue
        bx = (f(r, "pixel_flow[1]") - f(r, "delta_angle[1]")) * rng
        by = -(f(r, "pixel_flow[0]") - f(r, "delta_angle[0]")) * rng
        hd = gyro_at(t) if gyro else f(P.at(t), "heading")
        fx += bx * math.cos(hd) - by * math.sin(hd)
        fy += bx * math.sin(hd) + by * math.cos(hd)
        flow_path.append((t, fx, fy))
    Ft = [p[0] for p in flow_path]

    def flow_at(t):
        if not flow_path:
            return None
        i = min(bisect.bisect_left(Ft, t), len(flow_path) - 1)
        return flow_path[i][1], flow_path[i][2]

    b0 = sum(f(r, "baro_alt_meter") for r in B.between(ta - 3e6, ta)) / max(1, len(B.between(ta - 3e6, ta))) \
        if B.rows else 0.0
    if B.rows and not B.between(ta - 3e6, ta):
        b0 = f(B.at(ta), "baro_alt_meter")

    print("\n   t   | cam_h  range-off  baro  | cam_hdg gyro_hdg  diff | cam N,E        flow N,E       diff")
    print("  (s)  |  (m)     (m)      (m)  |  (deg)   (deg)   (deg) |   (m)            (m)          (m)")
    worst = {"h_rng": 0.0, "h_baro": 0.0, "hdg": 0.0, "pos": 0.0}
    t = ta
    step = 10e6
    while t <= tb:
        p = P.at(t)
        ch = -f(p, "z")
        d = D.at(t)
        rng = f(d, "current_distance") - RANGE_OFFSET_M if d else float("nan")
        bh = f(B.at(t), "baro_alt_meter") - b0 if B.rows else float("nan")
        cy = euler(A.at(t))[2] if A.rows else 0.0
        gy = gyro_at(t)
        cn, ce = f(p, "x") - f(p0, "x"), f(p, "y") - f(p0, "y")
        fl = flow_at(t)
        airborne = rng > 0.3
        if airborne:
            worst["h_rng"] = max(worst["h_rng"], abs(rng - ch))
            worst["h_baro"] = max(worst["h_baro"], abs(bh - ch))
        hdiff = math.degrees(wrap(cy - gy)) if gy is not None else float("nan")
        if gy is not None:
            worst["hdg"] = max(worst["hdg"], abs(hdiff))
        pd = math.hypot(fl[0] - cn, fl[1] - ce) if fl else float("nan")
        if fl:
            worst["pos"] = max(worst["pos"], pd)
        print(f" {(t - ta) / 1e6:5.0f} | {ch:5.2f}   {rng:5.2f}   {bh:5.2f} | {math.degrees(cy):6.1f}  "
              f"{(math.degrees(wrap(gy)) if gy is not None else float('nan')):6.1f}  {hdiff:+5.1f} | "
              f"({cn:+5.2f},{ce:+5.2f})  " + (f"({fl[0]:+5.2f},{fl[1]:+5.2f})  {pd:4.2f}" if fl else "   n/a"))
        t += step

    # --- landing / end of flight ---
    pe = P.at(tb)
    cn, ce = f(pe, "x") - f(p0, "x"), f(pe, "y") - f(p0, "y")
    fl = flow_at(tb)
    print("\nEnd of flight (relative to take-off):")
    print(f"  camera says   ({cn:+.2f} N, {ce:+.2f} E)")
    if fl:
        print(f"  H-Flow says   ({fl[0]:+.2f} N, {fl[1]:+.2f} E)   (flow integrated with the gyro heading; ~10 % of path)")
    if tape:
        print(f"  tape says     ({tape[0]:+.2f} N, {tape[1]:+.2f} E)   -> camera error "
              f"{math.hypot(tape[0] - cn, tape[1] - ce):.2f} m")

    # --- camera frame rate ---
    fc = os.path.join(folder, "flight.csv")
    if os.path.isfile(fc):
        rows = [r for r in csv.DictReader(open(fc)) if r.get("flying") == "1"]
        if rows:
            low = sum(1 for r in rows if float(r["fps"]) < 20)
            print(f"\nCamera: {len(rows)} airborne rows, min fps {min(float(r['fps']) for r in rows):.0f}, "
                  f"{100.0 * low / len(rows):.0f} % of rows below 20 fps")

    print("\nWorst disagreement while airborne:")
    print(f"  height  camera vs rangefinder {worst['h_rng']:.2f} m   (vs barometer {worst['h_baro']:.2f} m; baro noise ~0.2)")
    print(f"  heading camera vs gyro        {worst['hdg']:.1f} deg")
    print(f"  position camera vs H-Flow     {worst['pos']:.2f} m   (flow error grows ~10 % of distance flown)")


if __name__ == "__main__":
    main()
