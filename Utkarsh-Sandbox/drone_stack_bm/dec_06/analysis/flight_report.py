#!/usr/bin/env python3
"""Numbers from one flight log (the CSV fly_test.py writes).

  ./run flight_report flight_logs/2026-11-21/F03_loiter-inner        (a flight folder)
  ./run flight_report flight_logs/loiter_inner_20261120_150501.csv   (or a CSV)

Reports: airborne time, max height, faults, how closely the drone followed its
setpoints (position and heading), each HOLD (setpoint still for > 2 s: stations,
scans, hover) with how far off it settled, and where it landed vs the pad.
"""
import csv
import glob
import json
import math
import os
import sys


def _wrap(d):
    return (d + 180.0) % 360.0 - 180.0


def _pct(vals, p):
    if not vals:
        return float("nan")
    v = sorted(vals)
    return v[min(len(v) - 1, int(round(p / 100.0 * (len(v) - 1))))]


def load_rows(path):
    rows = []
    with open(path) as fh:
        for r in csv.DictReader(fh):
            try:
                rows.append({
                    "t": float(r["t"]), "fps": float(r["fps"] or 0),
                    "x": float(r["x"]), "y": float(r["y"]), "z": float(r["z"]), "yaw": float(r["yaw"]),
                    "sx": float(r["sp_x"]), "sy": float(r["sp_y"]), "sz": float(r["sp_z"]),
                    "syaw": float(r["sp_yaw"]),
                    "clamped": int(float(r.get("clamped") or 0)),
                    "breach": (r.get("breach") or "").strip(), "fault": (r.get("fault") or "").strip(),
                    "flying": int(float(r.get("flying") or 0)),
                })
            except (KeyError, ValueError):
                continue
    return rows


def _pad():
    """This drone's pad (PAD in drones/<hostname>.py: "pad" = pad A, else pads[PAD]) -> (name, x, y, z)."""
    try:
        from core import studio_config as cfg
        name = getattr(cfg, "PAD", "pad") or "pad"
        with open(cfg.FENCE_FILE) as fh:
            d = json.load(fh)
        p = d["pad"] if name in ("pad", "pad_a") else d["pads"][name]
        return name, float(p["x"]), float(p["y"]), float(p.get("z", 0.0))
    except Exception:
        return "pad", 0.0, 0.0, 0.0


def mocap_summary(path):
    """How much of the flight has OptiTrack ground truth (None if the CSV has no mocap columns)."""
    with open(path) as fh:
        rd = csv.DictReader(fh)
        if "mc_ok" not in (rd.fieldnames or []):
            return None
        n = ok = 0
        ages = []
        for r in rd:
            n += 1
            if r.get("mc_ok") == "1":
                ok += 1
                try:
                    ages.append(float(r["mc_age_ms"]))
                except (TypeError, ValueError):
                    pass
    if n == 0:
        return None
    return {"rows_tracked_pct": round(100.0 * ok / n, 1),
            "age_ms_p50": round(_pct(ages, 50), 1) if ages else None,
            "age_ms_p95": round(_pct(ages, 95), 1) if ages else None}


def summarize(path):
    rows = load_rows(path)
    if not rows:
        return {"error": "no rows"}
    pad_name, px, py, pz = _pad()
    fly = [r for r in rows if r["flying"]]
    s = {"csv": path, "rows": len(rows), "pad": pad_name}
    # takeoff spot = the last pose before the drone was flying (heights are measured from its ground
    # reading, like the flight code does); no flying rows -> the first pose
    i0 = next((i for i, r in enumerate(rows) if r["flying"]), 0)
    takeoff = rows[max(0, i0 - 1)]
    pz = takeoff["z"]
    s["airborne_s"] = round(fly[-1]["t"] - fly[0]["t"], 1) if fly else 0.0
    s["max_alt_m"] = round(max(pz - r["z"] for r in rows), 2)
    s["min_fps"] = int(min(r["fps"] for r in rows[30:] or rows))
    faults = []
    for r in rows:
        if r["fault"] and (not faults or faults[-1] != r["fault"]):
            faults.append(r["fault"])
    s["faults"] = faults
    s["breach_rows"] = sum(1 for r in rows if r["breach"])
    s["clamped_rows"] = sum(r["clamped"] for r in rows)
    if fly:
        perr = [math.dist((r["x"], r["y"], r["z"]), (r["sx"], r["sy"], r["sz"])) for r in fly]
        yerr = [abs(_wrap(r["syaw"] - r["yaw"])) for r in fly]
        s["track_err_m"] = {"mean": round(sum(perr) / len(perr), 3), "p95": round(_pct(perr, 95), 3),
                            "max": round(max(perr), 3)}
        s["yaw_err_deg"] = {"mean": round(sum(yerr) / len(yerr), 1), "p95": round(_pct(yerr, 95), 1),
                            "max": round(max(yerr), 1)}
        # holds: setpoint (position) unchanged for > 2 s
        holds, start = [], 0
        for i in range(1, len(fly) + 1):
            moved = i == len(fly) or math.dist((fly[i]["sx"], fly[i]["sy"], fly[i]["sz"]),
                                               (fly[start]["sx"], fly[start]["sy"], fly[start]["sz"])) > 0.02
            if moved:
                seg = fly[start:i]
                if seg and seg[-1]["t"] - seg[0]["t"] > 2.0:
                    last = seg[-1]
                    holds.append({
                        "at": [round(last["sx"], 2), round(last["sy"], 2), round(pz - last["sz"], 2)],
                        "secs": round(seg[-1]["t"] - seg[0]["t"], 1),
                        "settled_err_m": round(math.dist((last["x"], last["y"], last["z"]),
                                                         (last["sx"], last["sy"], last["sz"])), 3),
                        "horiz_err_m": round(math.hypot(last["x"] - last["sx"], last["y"] - last["sy"]), 3),
                    })
                start = i
        s["holds"] = holds
    last = rows[-1]
    s["landing_offset_m"] = round(math.hypot(last["x"] - px, last["y"] - py), 3)            # from this drone's pad
    s["landing_from_takeoff_m"] = round(math.hypot(last["x"] - takeoff["x"], last["y"] - takeoff["y"]), 3)
    try:
        m = mocap_summary(path)
        if m is not None:
            s["mocap"] = m
    except Exception:
        pass
    return s


def print_report(s):
    if "error" in s:
        print("  ", s["error"])
        return
    print(f"  airborne {s['airborne_s']} s, max height {s['max_alt_m']} m, min fps {s['min_fps']}")
    print(f"  faults: {', '.join(s['faults']) if s['faults'] else 'none'}   "
          f"breach rows: {s['breach_rows']}   clamped setpoints: {s['clamped_rows']}")
    if "track_err_m" in s:
        t, y = s["track_err_m"], s["yaw_err_deg"]
        print(f"  position vs setpoint: mean {t['mean']:.2f} m, 95% {t['p95']:.2f} m, max {t['max']:.2f} m")
        print(f"  heading  vs setpoint: mean {y['mean']:.1f} deg, 95% {y['p95']:.1f} deg, max {y['max']:.1f} deg")
        for h in s.get("holds", []):
            print(f"    hold at ({h['at'][0]:+.2f},{h['at'][1]:+.2f}) h {h['at'][2]:.2f} m for {h['secs']:5.1f} s"
                  f" -> settled {h['horiz_err_m']:.2f} m off sideways ({h['settled_err_m']:.2f} m 3D)")
    print(f"  landed {s.get('landing_from_takeoff_m', float('nan')):.2f} m from the takeoff spot, "
          f"{s['landing_offset_m']:.2f} m from {s.get('pad', 'the pad')}")
    m = s.get("mocap")
    if m:
        age = (f", pose age median {m['age_ms_p50']:.0f} ms / 95% {m['age_ms_p95']:.0f} ms"
               if m["age_ms_p50"] is not None else "")
        print(f"  mocap: {m['rows_tracked_pct']:.0f}% of rows tracked{age}  (./run mocap_align --check <folder>)")


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for arg in sys.argv[1:]:
        path = arg
        if os.path.isdir(arg):
            found = [p for p in [os.path.join(arg, "flight.csv")] if os.path.exists(p)] \
                or sorted(glob.glob(os.path.join(arg, "*.csv")))
            if not found:
                print(f"{arg}: no CSV")
                continue
            path = found[0]
        print(f"\n{path}")
        print_report(summarize(path))


if __name__ == "__main__":
    main()
