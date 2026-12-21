#!/usr/bin/env python3
"""Score a flight's VIO pose against the mocap referee (studio frame), and save its error trace.

  ./run referee_check <flight folder> [<folder> ...]     e.g. ../data/flight_logs/2026-12-21/F02_hover
  ./run referee_check --day 2026-12-21                     every flight folder of that day

Needs pad-start flights (x, y, z, yaw and mc_s* in the same studio frame). For --start map flights
the VIO pose is in the map frame and is skipped (convert first).

Prints per flight:
  start    VIO vs mocap on the pad before takeoff = placement error (jig) + survey error
  flight   horizontal error e_xy over the airborne part: mean / p95 / max / at landing,
           growth per metre flown (least squares of e_xy on distance), heading and height error
  referee  share of airborne rows with a mocap pose (the dataset rule needs >= 90 %)
  sigma    the ZED's own covariance: median 1-sigma horizontal, and how often e_xy exceeds
           2.45 sigma (the 95 % 2-D Gaussian radius) - a first look at the covariance baseline

Writes <folder>/referee_trace.csv: t, airborne, d_m (distance flown, mocap path), e_x, e_y, e_xy,
e_z, e_yaw_deg, sigma_xy_m, mc_age_ms. This is the input to the certificate.
"""
import argparse
import csv
import glob
import math
import os
import sys

from core import studio_config as cfg

PATH_STEP_S = 0.2       # distance flown is measured on the mocap path resampled at this period
K95_2D = 2.4477         # sqrt(chi2_2(0.95))


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def pct(vals, q):
    if not vals:
        return float("nan")
    v = sorted(vals)
    k = (len(v) - 1) * q
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def analyse(folder):
    path = os.path.join(folder, "flight.csv") if os.path.isdir(folder) else folder
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    if not rows or "mc_sx" not in rows[0]:
        return {"folder": folder, "skip": "no referee columns (flown before Dec 20 code)"}
    modes = {r.get("start_mode") for r in rows}
    if "map" in modes:
        return {"folder": folder, "skip": "map-start flight: VIO is in the map frame (not comparable here)"}
    out, ground, air = [], [], []
    d, last_p, last_t = 0.0, None, None
    n_air = n_air_ref = 0
    for r in rows:
        t = _f(r["t"])
        flying = r.get("flying") == "1"
        x, y, z, yaw = (_f(r[k]) for k in ("x", "y", "z", "yaw"))
        mx, my, mz, myaw = (_f(r[k]) for k in ("mc_sx", "mc_sy", "mc_sz", "mc_syaw"))
        if flying:
            n_air += 1
        if None in (t, x, y, z, yaw) or None in (mx, my, mz, myaw):
            continue
        if flying:
            n_air_ref += 1
        if flying and (last_t is None or t - last_t >= PATH_STEP_S):
            if last_p is not None:
                d += math.dist((mx, my), last_p)
            last_p, last_t = (mx, my), t
        ex, ey = x - mx, y - my
        cxx, cyy = _f(r.get("cov_xx")), _f(r.get("cov_yy"))
        sig = math.sqrt(max(cxx, cyy)) if cxx is not None and cyy is not None else None
        e = {"t": t, "airborne": int(flying), "d_m": d, "e_x": ex, "e_y": ey, "e_xy": math.hypot(ex, ey),
             "e_z": z - mz, "e_yaw_deg": wrap(yaw - myaw), "sigma_xy_m": sig, "mc_age_ms": _f(r.get("mc_age_ms"))}
        out.append(e)
        (air if flying else ground).append(e)
    res = {"folder": folder, "rows": len(rows), "air_rows": n_air,
           "ref_share": (n_air_ref / n_air) if n_air else float("nan")}
    pre = [e for e in ground if not air or e["t"] < air[0]["t"]][-30:]       # last ~1 s on the pad
    if pre:
        res["start_xy"] = sum(e["e_xy"] for e in pre) / len(pre)
        res["start_dx"] = sum(e["e_x"] for e in pre) / len(pre)
        res["start_dy"] = sum(e["e_y"] for e in pre) / len(pre)
        res["start_yaw"] = sum(e["e_yaw_deg"] for e in pre) / len(pre)
    if air:
        exy = [e["e_xy"] for e in air]
        res.update({"d_total": air[-1]["d_m"], "mean": sum(exy) / len(exy), "p95": pct(exy, 0.95),
                    "max": max(exy), "end": exy[-1],
                    "yaw_p95": pct([abs(e["e_yaw_deg"]) for e in air], 0.95),
                    "z_p95": pct([abs(e["e_z"]) for e in air], 0.95)})
        ds = [e["d_m"] for e in air]
        if ds[-1] > 1.0:     # e = a + b d, least squares
            n = len(ds); md = sum(ds) / n; me = sum(exy) / n
            sxx = sum((v - md) ** 2 for v in ds)
            res["growth_cm_per_m"] = 100.0 * sum((ds[i] - md) * (exy[i] - me) for i in range(n)) / sxx if sxx else float("nan")
        sig = [e for e in air if e["sigma_xy_m"]]
        if sig:
            res["sigma_med"] = pct([e["sigma_xy_m"] for e in sig], 0.5)
            res["k95_miss"] = sum(1 for e in sig if e["e_xy"] > K95_2D * e["sigma_xy_m"]) / len(sig)
    if os.path.isdir(folder):
        with open(os.path.join(folder, "referee_trace.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out[0].keys()) if out else ["t"])
            w.writeheader()
            for e in out:
                w.writerow({k: (f"{v:.5f}" if isinstance(v, float) else ("" if v is None else v)) for k, v in e.items()})
    return res


def show(r):
    print(f"\n{r['folder']}")
    if "skip" in r:
        print(f"  skipped: {r['skip']}")
        return
    if "start_xy" in r:
        print(f"  start    {r['start_xy'] * 100:5.1f} cm (dx {r['start_dx'] * 100:+.1f}, dy {r['start_dy'] * 100:+.1f}), "
              f"heading {r['start_yaw']:+.2f} deg   (placement + survey)")
    if "mean" not in r:
        print("  no airborne rows with a referee pose")
        return
    print(f"  flight   {r['d_total']:5.1f} m flown: e_xy mean {r['mean'] * 100:.1f} / p95 {r['p95'] * 100:.1f} / "
          f"max {r['max'] * 100:.1f} / landing {r['end'] * 100:.1f} cm"
          + (f", growth {r['growth_cm_per_m']:+.2f} cm/m" if "growth_cm_per_m" in r else ""))
    print(f"           heading p95 {r['yaw_p95']:.2f} deg, height p95 {r['z_p95'] * 100:.1f} cm")
    flag = "" if r["ref_share"] >= 0.90 else "   <-- below 90 %: excluded by the dataset rule"
    print(f"  referee  {r['ref_share'] * 100:.0f} % of airborne rows have a mocap pose{flag}")
    if "sigma_med" in r:
        print(f"  sigma    ZED 1-sigma {r['sigma_med'] * 100:.1f} cm (median); e_xy beyond 2.45 sigma on "
              f"{r['k95_miss'] * 100:.0f} % of rows (a calibrated 95 % bound would be ~5 %)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="*")
    ap.add_argument("--day")
    a = ap.parse_args()
    folders = list(a.folders)
    if a.day:
        folders += sorted(glob.glob(os.path.join(cfg.LOG_DIR, a.day, "F*")))
    if not folders:
        ap.print_help()
        sys.exit(1)
    for f in folders:
        try:
            show(analyse(f))
        except Exception as e:
            print(f"\n{f}\n  failed: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
