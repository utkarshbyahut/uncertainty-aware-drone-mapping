#!/usr/bin/env python3
"""OptiTrack ground truth vs the ZED: align the two frames once, then score any flight.

  ./run mocap_align --fit F03 F04 F05 F06 F07 --first   learn Motive -> map + camera offset (saves JSON)
  ./run mocap_align --check <flight folder>              ZED error vs ground truth over the flight
  ./run mocap_align --fit F01 F02 F03 --first --no-offset  same, with the Motive pivot moved onto the ZED lens
  ./run mocap_align --fit ... --scale                     also fit the map's scale vs metric mocap

Calibration = several SHORT ground runs, one per spot/heading, using only the moment right after the
handoff (the ZED has just relocalized into the map - the most map-accurate pose it ever has):
  for each of: pad A at 0 / 90 / 180 deg, pad B at its arrow / +90 deg  (drone placed BEFORE starting)
      ./fly.sh ground --no-px4      wait for "Connected", keep still 5 s, Ctrl-C
Why not one long walk: the ZED drifts while carried (and loses height when turned by hand), and the
fit would bake that drift into the alignment. A walk still works with --stops to pick clean stops.

Model (all at rest, so timing between the two clocks cannot bias it):
  map position of the ZED pose = M(theta) * (p_mocap + R_mocap * d) + t
     M(theta) = yaw rotation theta * diag(1,-1,-1)   (Motive: Z up, yaw + anticlockwise;
                                                     map: z down, yaw + clockwise)
     d        = ZED pose point (camera) relative to the rigid-body pivot, rigid-body axes
  map yaw     = theta - mocap_yaw + delta            (delta = drone nose vs rigid-body x axis)
theta is searched (0.01 deg), t and d by least squares. d_z cannot be separated from t_z without
tilt, so it is fixed at 0 (t_z absorbs it); use the tape for the vertical lever arm.

Output: data/maps/mocap_align_<hostname>.json (per drone: the camera offset is per rigid body).
Redo it if Motive is recalibrated, the rigid body is re-made, or the studio map is re-recorded.
"""
import argparse
import csv
import glob
import json
import math
import os
import sys
import time

import numpy as np

from core import studio_config as cfg

ALIGN_FILE = os.path.join(cfg.MAP_DIR, f"mocap_align_{cfg.DRONE_NAME}.json")


# ---------------------------------------------------------------- loading
def find_csv(path):
    if os.path.isdir(path):
        p = os.path.join(path, "flight.csv")
        if os.path.exists(p):
            return p
        c = sorted(glob.glob(os.path.join(path, "*.csv")))
        if not c:
            sys.exit(f"{path}: no CSV")
        return c[0]
    return path


def load(path):
    """Rows with both a ZED pose and a valid, fresh mocap pose -> dict of numpy arrays."""
    cols = {k: [] for k in ("t", "x", "y", "z", "yaw", "mx", "my", "mz", "qx", "qy", "qz", "qw",
                            "myaw", "age", "flying")}
    with open(path) as fh:
        rd = csv.DictReader(fh)
        if "mc_ok" not in (rd.fieldnames or []):
            sys.exit(f"{path}: no mocap columns (flown before mocap logging, or MOCAP_ENABLE off)")
        n_all = 0
        for r in rd:
            n_all += 1
            try:
                if r["mc_ok"] != "1" or float(r["mc_age_ms"]) > 50.0:
                    continue
                v = [float(r[k]) for k in ("t", "x", "y", "z", "yaw", "mc_x", "mc_y", "mc_z",
                                            "mc_qx", "mc_qy", "mc_qz", "mc_qw", "mc_yaw", "mc_age_ms")]
            except (KeyError, ValueError, TypeError):
                continue
            if not all(math.isfinite(a) for a in v):
                continue
            for k, a in zip(("t", "x", "y", "z", "yaw", "mx", "my", "mz", "qx", "qy", "qz", "qw",
                             "myaw", "age"), v):
                cols[k].append(a)
            cols["flying"].append(int(float(r.get("flying") or 0)))
    d = {k: np.array(v, dtype=float) for k, v in cols.items()}
    d["n_all"] = n_all
    return d


# ---------------------------------------------------------------- geometry
def quat_rot(qx, qy, qz, qw):
    """Rotation matrices (N,3,3) from Motive quaternions (x, y, z, w)."""
    n = np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    R = np.empty((len(x), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z); R[:, 0, 1] = 2 * (x * y - z * w); R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w); R[:, 1, 1] = 1 - 2 * (x * x + z * z); R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w); R[:, 2, 1] = 2 * (y * z + x * w); R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def M_of(theta_deg):
    c, s = math.cos(math.radians(theta_deg)), math.sin(math.radians(theta_deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ np.diag([1.0, -1.0, -1.0])


def wrap(a):
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def circ_mean_deg(a):
    a = np.radians(a)
    return math.degrees(math.atan2(np.sin(a).mean(), np.cos(a).mean()))


def to_map(al, p, R, myaw):
    """Mocap (Motive frame) -> where the ZED pose point should be in the map, and map yaw."""
    M = M_of(al["theta_deg"])
    d = np.array(al["d_rb_m"])
    pos = al.get("scale", 1.0) * (M @ (p + R @ d).T).T + np.array(al["t_m"])
    yaw = wrap(al["theta_deg"] - myaw + al["delta_deg"])
    return pos, yaw


# ---------------------------------------------------------------- stops (drone at rest)
def stops(d, min_s=1.5, edge_s=0.3, win_s=0.5, pos_tol=0.01, yaw_tol=1.0):
    """Medians of every stretch where mocap AND the ZED both say the drone is still."""
    t = d["t"]
    if len(t) < 10:
        return []
    still = np.zeros(len(t), bool)
    j = 0
    for i in range(len(t)):
        while t[i] - t[j] > win_s:
            j += 1
        dm = math.dist((d["mx"][i], d["my"][i], d["mz"][i]), (d["mx"][j], d["my"][j], d["mz"][j]))
        dz = math.dist((d["x"][i], d["y"][i], d["z"][i]), (d["x"][j], d["y"][j], d["z"][j]))
        dy = abs(wrap(d["myaw"][i] - d["myaw"][j]))
        still[i] = t[i] - t[j] > 0.8 * win_s and dm < pos_tol and dz < 2 * pos_tol and dy < yaw_tol
    out, i = [], 0
    while i < len(t):
        if not still[i]:
            i += 1
            continue
        k = i
        while k + 1 < len(t) and still[k + 1] and t[k + 1] - t[k] < 0.3:
            k += 1
        a, b = t[i] - win_s + edge_s, t[k] - edge_s      # still[i] looks back one window
        if b - a >= min_s:
            m = (t >= a) & (t <= b)
            q = np.array([np.median(d[c][m]) for c in ("qx", "qy", "qz", "qw")])
            q /= np.linalg.norm(q)
            out.append({
                "t0": float(a), "t1": float(b), "n": int(m.sum()),
                "zed": np.array([np.median(d[c][m]) for c in ("x", "y", "z")]),
                "zed_yaw": circ_mean_deg(d["yaw"][m]),
                "mc": np.array([np.median(d[c][m]) for c in ("mx", "my", "mz")]),
                "q": q, "mc_yaw": circ_mean_deg(d["myaw"][m]),
            })
        i = k + 1
    return out


# ---------------------------------------------------------------- fit
def _solve(theta, P, R, Z, no_offset=False, scale=False):
    """Least squares at a fixed theta. Returns (t, d, rms, s).
    Model: Z = s * M (P + R d) + t.
    no_offset: the Motive pivot sits on the ZED left lens, so d = 0.
    scale:     also fit s (the ZED map's scale vs metric mocap); otherwise s = 1.
    With scale, s*d is solved linearly and d recovered as (s*d)/s."""
    M = M_of(theta)
    n = len(P)
    cols = 3 + (0 if no_offset else 2) + (1 if scale else 0)
    A = np.zeros((3 * n, cols))
    b = np.zeros(3 * n)
    for i in range(n):
        MR = M @ R[i]
        MP = M @ P[i]
        A[3 * i:3 * i + 3, 0:3] = np.eye(3)
        c = 3
        if not no_offset:
            A[3 * i:3 * i + 3, c:c + 2] = MR[:, 0:2]
            c += 2
        if scale:
            A[3 * i:3 * i + 3, c] = MP
            b[3 * i:3 * i + 3] = Z[i]
        else:
            b[3 * i:3 * i + 3] = Z[i] - MP
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    res = A @ x - b
    s = float(x[-1]) if scale else 1.0
    if s <= 0.5 or s >= 1.5:                      # mirror solution (theta + 180, s < 0) or nonsense
        return x[0:3], np.zeros(3), float("inf"), s
    d = np.zeros(3) if no_offset else np.array([x[3] / s, x[4] / s, 0.0])
    return x[0:3], d, float(np.sqrt(np.mean(res ** 2))), s


def fit(st, no_offset=False, scale=False):
    P = np.array([s["mc"] for s in st])
    Z = np.array([s["zed"] for s in st])
    q = np.array([s["q"] for s in st])
    R = quat_rot(q[:, 0], q[:, 1], q[:, 2], q[:, 3])
    best = min((_solve(th, P, R, Z, no_offset, scale)[2], th) for th in np.arange(-180.0, 180.0, 1.0))
    lo, hi = best[1] - 1.0, best[1] + 1.0
    for _ in range(60):                                       # golden-section refine
        m1, m2 = lo + (hi - lo) * 0.382, lo + (hi - lo) * 0.618
        if _solve(m1, P, R, Z, no_offset, scale)[2] < _solve(m2, P, R, Z, no_offset, scale)[2]:
            hi = m2
        else:
            lo = m1
    theta = (lo + hi) / 2.0
    t, d, rms, sc = _solve(theta, P, R, Z, no_offset, scale)
    mc_yaw = np.array([s["mc_yaw"] for s in st])
    zed_yaw = np.array([s["zed_yaw"] for s in st])
    delta = circ_mean_deg(wrap(zed_yaw - (theta - mc_yaw)))
    al = {"theta_deg": float(wrap(theta)), "t_m": [float(v) for v in t], "d_rb_m": [float(v) for v in d],
          "delta_deg": float(delta), "no_offset": bool(no_offset), "scale": float(sc)}
    # camera offset in DRONE axes (forward, right, down) from the pivot, averaged over the stops
    pos, yaw = to_map(al, P, R, mc_yaw)
    piv, _ = to_map({**al, "d_rb_m": [0.0, 0.0, 0.0]}, P, R, mc_yaw)
    # offset reported in metres of the MAP frame (pos - piv is already scaled)
    frd = []
    for i in range(len(st)):
        c, s_ = math.cos(math.radians(yaw[i])), math.sin(math.radians(yaw[i]))
        v = pos[i] - piv[i]
        frd.append([c * v[0] + s_ * v[1], -s_ * v[0] + c * v[1], v[2]])
    al["cam_from_pivot_frd_m"] = [float(v) for v in np.mean(frd, axis=0)]
    al["fit_rms_m"] = rms
    return al, pos, yaw


def heading_spread(st):
    """Largest gap-free span of rigid-body headings over the stops (deg)."""
    a = sorted(float(wrap(s["mc_yaw"])) % 360.0 for s in st)
    if len(a) < 2:
        return 0.0
    gaps = [(a[(i + 1) % len(a)] - a[i]) % 360.0 for i in range(len(a))]
    return 360.0 - max(gaps)


def _vel(t, p, half=0.15):
    """Central-difference velocity over +-half seconds (smooths 30 Hz jitter)."""
    lo = np.searchsorted(t, t - half)
    hi = np.minimum(np.searchsorted(t, t + half), len(t) - 1)
    dt = np.maximum(t[hi] - t[lo], 1e-3)
    return (p[hi] - p[lo]) / dt[:, None]


def estimate_lag(t, zed, gt, span=0.3, step=0.005):
    """Best time shift (s) of mocap that matches the ZED velocity; negative = ZED lags."""
    vz, vg = _vel(t, zed), _vel(t, gt)
    mov = np.linalg.norm(vg, axis=1) > 0.1
    if mov.sum() < 50:
        return None
    best = None
    for lag in np.arange(-span, span + step / 2, step):
        g = np.stack([np.interp(t + lag, t, vg[:, k]) for k in range(3)], 1)
        ok = mov & (t + lag >= t[0]) & (t + lag <= t[-1])
        err = float(np.sqrt(np.mean(np.sum((vz[ok] - g[ok]) ** 2, 1))))
        if best is None or err < best[0]:
            best = (err, float(lag))
    return best


def parse_stops(spec, n):
    """'1,3,5-8' -> 0-based indices (1-based in the printout)."""
    keep = set()
    for part in spec.split(","):
        a, _, b = part.strip().partition("-")
        lo, hi = int(a), int(b or a)
        keep.update(range(lo - 1, hi))
    return sorted(i for i in keep if 0 <= i < n)


# ---------------------------------------------------------------- commands
def cmd_fit(args):
    st = []
    for folder in args.folders:
        path = find_csv(folder)
        d = load(path)
        s = stops(d)
        if args.first and s:
            if s[0]["t0"] - d["t"][0] > 15.0:
                print(f"  WARNING: {path}: first stop starts {s[0]['t0'] - d['t'][0]:.0f} s in - not the handoff moment?")
            s = s[:1]
        for x in s:
            x["run"] = os.path.basename(os.path.dirname(os.path.abspath(path)))
        print(f"{path}\n  {d['n_all']} rows, {len(d['t'])} with fresh mocap, {len(s)} resting stop(s) used")
        st += s
    path = find_csv(args.folders[0])
    if args.stops:
        idx = parse_stops(args.stops, len(st))
        print(f"  using stops {', '.join(str(i + 1) for i in idx)} of {len(st)}")
        st = [st[i] for i in idx]
    if len(st) < 3:
        sys.exit("  need >= 3 stops (rest >= 1.5 s each) - redo the calibration walk")
    spread = heading_spread(st)
    span = max(math.dist(a["mc"][:2], b["mc"][:2]) for a in st for b in st)
    if spread < 60.0:
        print(f"  WARNING: headings only span {spread:.0f} deg - the camera offset is poorly determined")
    if span < 2.0:
        print(f"  WARNING: stops only {span:.1f} m apart - the frame rotation is poorly determined")
    al, pos, yaw = fit(st, no_offset=args.no_offset, scale=args.scale)
    print(f"\n  stop  run               secs   ZED map (x, y, z)        ZED yaw   error after fit (horiz / vert / yaw)")
    for i, s in enumerate(st):
        e = s["zed"] - pos[i]
        print(f"  {i + 1:>3}  {s.get('run', '')[:16]:<16} {s['t1'] - s['t0']:4.1f}   "
              f"({s['zed'][0]:+6.2f},{s['zed'][1]:+6.2f},{s['zed'][2]:+6.2f})  {s['zed_yaw']:+7.1f}   "
              f"{math.hypot(e[0], e[1]) * 100:5.1f} cm  {e[2] * 100:+5.1f} cm  {wrap(s['zed_yaw'] - yaw[i]):+5.1f} deg")
    # scale: ZED distance vs true (mocap) distance between the two stops furthest apart
    i, j = max(((a, b) for a in range(len(st)) for b in range(a + 1, len(st))),
               key=lambda ab: math.dist(pos[ab[0]][:2], pos[ab[1]][:2]))
    true_d = math.dist(pos[i][:2], pos[j][:2])
    if true_d > 2.0:
        zed_d = math.dist(st[i]["zed"][:2], st[j]["zed"][:2])
        al["zed_scale_far_stops"] = zed_d / true_d
        print(f"\n  scale:  stops {i + 1}-{j + 1}: ZED says {zed_d:.3f} m, mocap says {true_d:.3f} m "
              f"-> ZED x{zed_d / true_d:.4f} ({(zed_d / true_d - 1) * 100:+.1f} %)")
    f = al["cam_from_pivot_frd_m"]
    print(f"\n  frame:  Motive -> map rotation {al['theta_deg']:+.2f} deg, shift "
          f"({al['t_m'][0]:+.3f}, {al['t_m'][1]:+.3f}, {al['t_m'][2]:+.3f}) m")
    print(f"  body:   ZED pose point is {f[0] * 100:+.1f} cm forward, {f[1] * 100:+.1f} cm right of the "
          f"rigid-body pivot; nose is {al['delta_deg']:+.1f} deg from the rigid body's "
          f"{getattr(cfg, 'MOCAP_NOSE_AXIS', '+x')} axis (MOCAP_NOSE_AXIS; ~0 = set right)")
    if args.scale:
        print(f"  scale:  ZED map distance = {al['scale']:.4f} x true (mocap) distance "
              f"({(al['scale'] - 1) * 100:+.2f} %)")
    print(f"  fit:    rms {al['fit_rms_m'] * 100:.1f} cm over {len(st)} stops, headings span {spread:.0f} deg, "
          f"stops up to {span:.1f} m apart")
    al.update({"made": time.strftime("%Y-%m-%d %H:%M:%S"), "source": os.path.abspath(path),
               "drone": cfg.DRONE_NAME, "rigid_body_id": cfg.MOCAP_RB_ID, "mocap_scale": cfg.MOCAP_SCALE,
               "nose_axis": getattr(cfg, "MOCAP_NOSE_AXIS", "+x"),
               "runs": [os.path.abspath(f) for f in args.folders], "first_stop_only": args.first,
               "stops": len(st), "heading_span_deg": spread, "stop_span_m": span})
    if args.dry:
        print("\n  (--dry: not saved)")
        return
    os.makedirs(os.path.dirname(ALIGN_FILE), exist_ok=True)
    with open(ALIGN_FILE, "w") as fh:
        json.dump(al, fh, indent=2)
    print(f"\n  saved {ALIGN_FILE}")


def cmd_check(args):
    path = find_csv(args.folder)
    if not os.path.exists(args.align):
        sys.exit(f"no alignment at {args.align} - run --fit on a calibration walk first")
    with open(args.align) as fh:
        al = json.load(fh)
    d = load(path)
    if len(d["t"]) < 10:
        sys.exit(f"{path}: only {len(d['t'])} rows with fresh mocap")
    P = np.stack([d["mx"], d["my"], d["mz"]], 1)
    R = quat_rot(d["qx"], d["qy"], d["qz"], d["qw"])
    gt, gyaw = to_map(al, P, R, d["myaw"])
    zed = np.stack([d["x"], d["y"], d["z"]], 1)
    e = zed - gt
    eh = np.hypot(e[:, 0], e[:, 1])
    ey = wrap(d["yaw"] - gyaw)
    dist = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(gt, axis=0), axis=1))])
    fly = d["flying"] == 1
    t = d["t"] - d["t"][0]
    print(f"{path}\n  {d['n_all']} rows, {len(t)} with fresh mocap ({100.0 * len(t) / max(1, d['n_all']):.0f}%), "
          f"alignment from {al.get('made', '?')}")
    print(f"  travelled {dist[-1]:.1f} m (mocap), {t[-1]:.0f} s\n")

    def line(name, m):
        if m.sum() == 0:
            return
        print(f"  {name:<9} horiz median {np.median(eh[m]) * 100:5.1f} cm  95% {np.percentile(eh[m], 95) * 100:5.1f} cm  "
              f"max {eh[m].max() * 100:5.1f} cm | vert median {np.median(e[m, 2]) * 100:+5.1f} cm | "
              f"yaw median {np.median(ey[m]):+5.1f} deg  95% |{np.percentile(np.abs(ey[m]), 95):4.1f}| deg")
    line("all", np.ones(len(t), bool))
    line("flying", fly)
    n0 = max(1, min(len(t) // 10, 60))
    s0, s1 = eh[:n0].mean(), eh[-n0:].mean()
    print(f"\n  start error {s0 * 100:.1f} cm -> end error {s1 * 100:.1f} cm "
          f"(growth {(s1 - s0) * 100:+.1f} cm over {dist[-1]:.1f} m = {100 * (s1 - s0) / max(dist[-1], 1e-6):+.2f} %)")
    print(f"  yaw: start {np.mean(ey[:n0]):+.1f} deg -> end {np.mean(ey[-n0:]):+.1f} deg over {t[-1] / 60:.1f} min")
    # time offset between the streams, from VELOCITIES (slow drift cancels): shift mocap in time,
    # keep the shift where the ZED and mocap velocities agree best while moving
    lag = estimate_lag(t, zed, gt)
    if lag is not None:
        print(f"  timing: ZED pose matches mocap from {lag[1] * 1000:+.0f} ms "
              f"({'ZED lags' if lag[1] < 0 else 'ZED leads'}; velocity rms {lag[0]:.3f} m/s at that shift)")
    out = os.path.join(os.path.dirname(path), "mocap_check.csv")
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t", "flying", "dist_m", "gt_x", "gt_y", "gt_z", "gt_yaw", "zed_x", "zed_y", "zed_z", "zed_yaw",
                    "err_h_m", "err_z_m", "err_yaw_deg"])
        for i in range(len(t)):
            w.writerow([f"{t[i]:.3f}", int(fly[i]), f"{dist[i]:.3f}", *(f"{a:.4f}" for a in gt[i]), f"{gyaw[i]:.2f}",
                        *(f"{a:.4f}" for a in zed[i]), f"{d['yaw'][i]:.2f}",
                        f"{eh[i]:.4f}", f"{e[i, 2]:.4f}", f"{ey[i]:.2f}"])
    print(f"\n  per-row errors: {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--fit", metavar="FOLDER", nargs="+", help="calibration run(s) -> save alignment")
    g.add_argument("--check", metavar="FOLDER", help="score a flight against ground truth")
    ap.add_argument("--align", default=ALIGN_FILE, help=f"alignment JSON (default {ALIGN_FILE})")
    ap.add_argument("--dry", action="store_true", help="--fit: print, do not save")
    ap.add_argument("--stops", default=None, help="--fit: only these stops, e.g. 1-9 (numbers as printed)")
    ap.add_argument("--first", action="store_true", help="--fit: only the first stop of each run (the handoff)")
    ap.add_argument("--scale", action="store_true",
                    help="--fit: also fit the ZED map's scale (map metres per true metre)")
    ap.add_argument("--no-offset", action="store_true",
                    help="--fit: Motive pivot is on the ZED left lens -> camera offset fixed at 0 (fit rotation+shift only)")
    a = ap.parse_args()
    a.folders = a.fit or []
    a.folder = a.check
    (cmd_fit if a.fit else cmd_check)(a)


if __name__ == "__main__":
    main()
