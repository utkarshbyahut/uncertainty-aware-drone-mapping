#!/usr/bin/env python3
"""Survey the take-off pads with mocap, ONCE. The results are constants: flights never read mocap.

Props OFF, drone sitting on its pad in the jig, still. Motive running, rigid body tracked.

  on A:  ./run survey_pads --body          write mocap_body_jetson.json (nose offset, from A's Dec 10 calibration)
  on B:  ./run survey_pads --body          same for B (mocap_body_droneb.json)
  on A:  ./run survey_pads pad_a           A on pad A: DEFINES the studio frame (origin = A's lens, x = A's nose),
                                           and writes studio_fence_mocap.json (net + pole carried over from the
                                           map fence with A's map calibration; pad_a = 0,0,0,0)
  on B:  ./run survey_pads pad_b           B on pad B: adds pads.pad_b   (copy studio_frame.json and
                                           studio_fence_mocap.json from A to B first - see the printout)
  any:   ./run survey_pads --pole          drone held with its NOSE square against one pole face, still:
                                           records one sample (do the face toward pad A AND the face toward
                                           pad B; all 4 faces is better). Any tracked drone works.
  any:   ./run survey_pads --pole-solve    pole centre = mean of the samples (opposite faces cancel the
                                           unknown nose-to-lens distance) -> writes "pole" into
                                           studio_fence_mocap.json; then scp the file to the other drone
  any:   ./run survey_pads --pole-tape DA DB W
                                           pole centre from a tape measure (metres), drones in their jigs:
                                           DA = A's ZED lens -> nearest pole face, DB = B's lens -> nearest
                                           face, W = pole thickness along the A-B line. Checks DA + W + DB
                                           against the mocap lens-to-lens distance; keeps the pole's y.
  any:   ./run survey_pads --pad-from-repeat
                                           move THIS drone's pad constant to the mean of its --repeat rounds
                                           (the jig's own placement; the studio frame itself is not changed)
  any:   ./run survey_pads --show          print what is surveyed
  any:   ./run survey_pads --repeat        drone on its pad: how far is it from its pad constant?
                                           (placement repeatability of the jig - run it a few times;
                                            this is a measurement, not a correction)

Redo pad_a (and then pad_b) only if Motive is recalibrated / its ground plane is reset, or the pads move.
Redoing pad_a changes the studio frame: re-survey pad_b after it.
"""
import argparse
import json
import math
import os
import shutil
import sys
import time

from core import studio_config as cfg
cfg.set_start_mode("pad")
from core import studio_frame as sf

AVG_S = 3.0
# Stillness = no DRIFT between the first and second half of the window, and low scatter (std).
# Not the max spread: single-frame marker noise on a small rigid body reaches ~0.5 deg / 3-4 mm
# peak even when nothing moves, and averaging hundreds of frames removes it.
STILL_DRIFT_M = 0.002     # first-half vs second-half mean position
STILL_DRIFT_DEG = 0.2     # ... and heading
STILL_STD_M = 0.002       # per-frame scatter
STILL_STD_DEG = 0.3


def collect(seconds=AVG_S):
    """Average this drone's rigid body over `seconds` (Motive frame). Exits on any problem."""
    from core.mocap import MocapReader
    if cfg.MOCAP_RB_ID is None:
        sys.exit("MOCAP_RB_ID is not set for this drone (drones/<hostname>.py).")
    r = MocapReader()
    if not r.start(timeout=3.0):
        r.stop()
        sys.exit(f"Motive is not answering at {cfg.MOCAP_SERVER}.")
    try:
        t_end = time.time() + 10.0
        while r.latest(cfg.MOCAP_RB_ID) is None and time.time() < t_end:
            time.sleep(0.05)
        rows, last = [], None
        t_end = time.time() + seconds
        while time.time() < t_end:
            v = r.latest(cfg.MOCAP_RB_ID)
            if v and v["frame"] != last:
                last = v["frame"]
                if not v["valid"]:
                    sys.exit("Rigid body not tracked (valid = 0). Check Motive, then retry.")
                rows.append(v)
            time.sleep(0.005)
    finally:
        r.stop()
    if len(rows) < 30:
        sys.exit(f"Only {len(rows)} mocap frames in {seconds:.0f} s - is rigid body {cfg.MOCAP_RB_ID} streaming?")
    n = len(rows)
    x, y, z = (sum(v[k] for v in rows) / n for k in ("x", "y", "z"))
    yaw = math.degrees(math.atan2(sum(math.sin(math.radians(v["yaw_deg"])) for v in rows),
                                  sum(math.cos(math.radians(v["yaw_deg"])) for v in rows)))
    spread = max(math.dist((x, y, z), (v["x"], v["y"], v["z"])) for v in rows)
    yspread = max(abs(sf.wrap_deg(v["yaw_deg"] - yaw)) for v in rows)
    std = math.sqrt(sum(math.dist((x, y, z), (v["x"], v["y"], v["z"])) ** 2 for v in rows) / n)
    ystd = math.sqrt(sum(sf.wrap_deg(v["yaw_deg"] - yaw) ** 2 for v in rows) / n)
    h = n // 2
    def _mean(rs):
        return (sum(v["x"] for v in rs) / len(rs), sum(v["y"] for v in rs) / len(rs), sum(v["z"] for v in rs) / len(rs),
                math.degrees(math.atan2(sum(math.sin(math.radians(v["yaw_deg"])) for v in rs),
                                        sum(math.cos(math.radians(v["yaw_deg"])) for v in rs))))
    m1, m2 = _mean(rows[:h]), _mean(rows[h:])
    drift = math.dist(m1[:3], m2[:3])
    ydrift = abs(sf.wrap_deg(m2[3] - m1[3]))
    err = sum(v["err_mm"] for v in rows) / n
    print(f"  mocap: {n} frames, rigid body {cfg.MOCAP_RB_ID} at x={x:+.4f} y={y:+.4f} z={z:+.4f} yaw={yaw:+.2f}\n"
          f"         scatter (std) {std * 1000:.1f} mm / {ystd:.2f} deg, drift {drift * 1000:.1f} mm / {ydrift:.2f} deg, "
          f"peak {spread * 1000:.1f} mm / {yspread:.2f} deg, marker error {err:.2f} mm")
    if drift > STILL_DRIFT_M or ydrift > STILL_DRIFT_DEG:
        sys.exit("The drone moved while averaging (drift) - let it settle, nobody touching it, and retry.")
    if std > STILL_STD_M or ystd > STILL_STD_DEG:
        sys.exit("Mocap too noisy on this rigid body (scatter) - check markers / camera view in Motive, retry.")
    return (x, y, z, yaw), {"n": n, "spread_m": spread, "yaw_spread_deg": yspread, "std_m": std,
                            "yaw_std_deg": ystd, "drift_m": drift, "yaw_drift_deg": ydrift, "marker_err_mm": err}


def backup(path):
    if os.path.exists(path):
        b = path.replace(".json", time.strftime("_%Y%m%d_%H%M%S.json"))
        shutil.copy2(path, b)
        print(f"  (backup: {b})")


def write(path, d):
    backup(path)
    with open(path, "w") as fh:
        json.dump(d, fh, indent=2)
    print(f"Saved {path}")


def cmd_body():
    al = os.path.join(cfg.MAP_DIR, f"mocap_align_{cfg.DRONE_NAME}.json")
    try:
        a = json.load(open(al))
    except (OSError, ValueError):
        sys.exit(f"No {al}: this drone has no map-based calibration to take the nose offset from.")
    b = {"delta_deg": float(a["delta_deg"]), "pivot": "ZED left lens (Motive pivot)",
         "from": os.path.basename(al), "written": time.strftime("%Y-%m-%d %H:%M:%S"),
         "rb_id": cfg.MOCAP_RB_ID, "nose_axis": cfg.MOCAP_NOSE_AXIS}
    if not a.get("no_offset", False) and any(abs(v) > 0.01 for v in a.get("d_rb_m", [0, 0, 0])):
        print(f"  WARNING: that calibration has a camera offset {a['d_rb_m']} - the studio frame assumes the "
              f"Motive pivot is ON the ZED lens. Re-fit with --no-offset or move the pivot.")
    print(f"  nose offset (ZED vs rigid body): {b['delta_deg']:+.2f} deg")
    write(cfg.MOCAP_BODY_FILE, b)


def cmd_pad_a():
    if (getattr(cfg, "PAD", "pad") or "pad") not in ("pad", "pad_a"):
        sys.exit(f"This drone's pad is {cfg.PAD}. Survey pad_a with drone A (its studio frame origin).")
    body = sf.load_body()
    if body is None:
        sys.exit("No nose offset for this drone - run ./run survey_pads --body first.")
    al_path = os.path.join(cfg.MAP_DIR, f"mocap_align_{cfg.DRONE_NAME}.json")
    try:
        al = json.load(open(al_path))
    except (OSError, ValueError):
        sys.exit(f"Need {al_path} to carry the net corners and pole over from the map fence.")
    print("Drone A on pad A, props off, still. Averaging mocap ...")
    pa, stats = collect()
    frame = sf.define_frame(pa, body["delta_deg"])
    frame.update({"surveyed": time.strftime("%Y-%m-%d %H:%M:%S"), "by": cfg.DRONE_NAME,
                  "rb_id": cfg.MOCAP_RB_ID, "delta_deg_used": body["delta_deg"], "pad_a_motive": list(pa),
                  "stats": stats,
                  "convention": "studio = M(theta) @ motive + t; yaw = theta - motive_yaw + delta_body; "
                                "M = Rz(theta) @ diag(1,-1,-1); x fwd (A nose on pad A), y right, z down"})
    # fence geometry from the map fence (taught by walking, map frame) -> Motive -> studio
    mf = json.load(open(cfg.FENCE_FILE_MAP))
    def conv(pt):
        m = sf.map_to_motive(al, pt[0], pt[1], 0.0)
        s = sf.studio_point(frame, m)
        return [round(s[0], 4), round(s[1], 4)]
    fence = {
        "frame": "studio frame, mocap-surveyed (see studio_frame.json): x fwd, y right, z down, yaw deg CW",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "from_map_fence": {"file": os.path.basename(cfg.FENCE_FILE_MAP), "calibration": os.path.basename(al_path),
                           "note": "net corners and pole carried over with the map calibration (2% map scale "
                                   "removed); verify the pole with the pole check from each pad"},
        "net_corners": [conv(c) for c in mf["net_corners"]],
        "pole": conv(mf["pole"]),
        "pad": {"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0, "surveyed": frame["surveyed"]},
        "pads": {},
    }
    if "pole_touch_taught" in mf:
        fence["pole_touch_taught"] = conv(mf["pole_touch_taught"])
    old = None
    if os.path.exists(cfg.FENCE_FILE_PAD):
        old = json.load(open(cfg.FENCE_FILE_PAD))
    print(f"\nStudio frame: theta {frame['theta_deg']:+.3f} deg, t = ({frame['t_m'][0]:+.4f}, "
          f"{frame['t_m'][1]:+.4f}, {frame['t_m'][2]:+.4f})")
    print(f"  pole: map {mf['pole']} -> studio {fence['pole']}")
    for a, b in zip(mf["net_corners"], fence["net_corners"]):
        print(f"  net corner: map ({a[0]:+.2f}, {a[1]:+.2f}) -> studio ({b[0]:+.2f}, {b[1]:+.2f})")
    if old and old.get("pads"):
        print("  NOTE: pad_b from the old survey is DROPPED (the frame changed) - re-survey pad_b with B.")
    write(cfg.FRAME_FILE, frame)
    write(cfg.FENCE_FILE_PAD, fence)
    print("\nNext: copy both files to B, then on B (on pad B):  ./run survey_pads pad_b")
    print(f"  scp {cfg.FRAME_FILE} {cfg.FENCE_FILE_PAD} jetson@droneb.local:{cfg.MAP_DIR}/")


def cmd_pad(name):
    if (getattr(cfg, "PAD", "pad") or "pad") != name:
        sys.exit(f"This drone takes off from {cfg.PAD}, not {name}. Survey each pad with the drone that uses it.")
    frame, body = sf.load_frame(), sf.load_body()
    if frame is None:
        sys.exit(f"No {cfg.FRAME_FILE}: survey pad_a with drone A first and copy it here.")
    if body is None:
        sys.exit("No nose offset for this drone - run ./run survey_pads --body first.")
    try:
        fence = json.load(open(cfg.FENCE_FILE_PAD))
    except (OSError, ValueError):
        sys.exit(f"No {cfg.FENCE_FILE_PAD}: copy it from A (written by survey_pads pad_a).")
    print(f"Drone {cfg.DRONE_NAME} on {name}, props off, still. Averaging mocap ...")
    pm, stats = collect()
    s = sf.motive_to_studio(frame, body, *pm)
    entry = {"x": s[0], "y": s[1], "z": s[2], "yaw": s[3], "surveyed": time.strftime("%Y-%m-%d %H:%M:%S"),
             "by": cfg.DRONE_NAME, "motive": list(pm), "stats": stats}
    print(f"\n{name}: x={s[0]:+.4f} y={s[1]:+.4f} z={s[2]:+.4f} yaw={s[3]:+.2f}  "
          f"({math.hypot(s[0], s[1]):.2f} m from pad_a)")
    old = (fence.get("pads") or {}).get(name)
    if old:
        print(f"  previous survey: x={old['x']:+.4f} y={old['y']:+.4f} yaw={old['yaw']:+.2f} "
              f"-> moved {math.hypot(s[0] - old['x'], s[1] - old['y']) * 100:.1f} cm")
    fence.setdefault("pads", {})[name] = entry
    write(cfg.FENCE_FILE_PAD, fence)
    print(f"Copy it back to A:  scp {cfg.FENCE_FILE_PAD} jetson@jetson.local:{cfg.MAP_DIR}/")


def cmd_repeat():
    """Where is the drone now vs its pad constant? Placement repeatability of the jig (data only)."""
    from core.fence import Fence
    frame, body = sf.load_frame(), sf.load_body()
    if frame is None or body is None:
        sys.exit("Need studio_frame.json and the nose offset (survey first).")
    pad = Fence.load().pad
    pm, _ = collect(2.0)
    s = sf.motive_to_studio(frame, body, *pm)
    d = math.hypot(s[0] - pad["x"], s[1] - pad["y"])
    dy = sf.wrap_deg(s[3] - pad["yaw"])
    print(f"\nPlacement vs pad constant: {d * 100:.1f} cm (dx {(s[0] - pad['x']) * 100:+.1f}, "
          f"dy {(s[1] - pad['y']) * 100:+.1f}), heading {dy:+.2f} deg")
    log = os.path.join(cfg.MAP_DIR, f"pad_repeat_{cfg.DRONE_NAME}.csv")
    new = not os.path.exists(log)
    with open(log, "a") as fh:
        if new:
            fh.write("time,pad,dx_m,dy_m,dyaw_deg\n")
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{getattr(cfg, 'PAD', 'pad')},{s[0] - pad['x']:.4f},"
                 f"{s[1] - pad['y']:.4f},{dy:.3f}\n")
    print(f"  appended to {log}")


POLE_SAMPLES = os.path.join(cfg.MAP_DIR, "pole_samples.json")


def cmd_pole():
    frame, body = sf.load_frame(), sf.load_body()
    if frame is None or body is None:
        sys.exit("Need studio_frame.json and this drone's nose offset first.")
    print("Drone held still with its nose square against a pole face. Averaging mocap ...")
    pm, stats = collect(2.0)
    s = sf.motive_to_studio(frame, body, *pm)
    try:
        samples = json.load(open(POLE_SAMPLES))
    except (OSError, ValueError):
        samples = []
    samples.append({"x": s[0], "y": s[1], "z": s[2], "yaw": s[3], "by": cfg.DRONE_NAME,
                    "time": time.strftime("%Y-%m-%d %H:%M:%S")})
    with open(POLE_SAMPLES, "w") as fh:
        json.dump(samples, fh, indent=2)
    print(f"Sample {len(samples)}: lens at x={s[0]:+.3f} y={s[1]:+.3f}, facing {s[3]:+.1f} deg  -> {POLE_SAMPLES}")
    print("Do the opposite face next (then --pole-solve). Start over: delete that file.")


def solve_pole(samples):
    """Pole centre from nose-against-face samples. Pure: testable. Returns (cx, cy, reach_m, balance)."""
    n = len(samples)
    cx = sum(p["x"] for p in samples) / n
    cy = sum(p["y"] for p in samples) / n
    ux = sum(math.cos(math.radians(p["yaw"])) for p in samples) / n
    uy = sum(math.sin(math.radians(p["yaw"])) for p in samples) / n
    # each lens sits at centre - reach * heading: the mean is biased by reach * mean heading.
    # reach (lens -> pole centre along the nose) from the spread of the samples:
    reach = sum((cx - p["x"]) * math.cos(math.radians(p["yaw"])) + (cy - p["y"]) * math.sin(math.radians(p["yaw"]))
                for p in samples) / n
    reach = reach / max(1e-6, 1.0 - (ux * ux + uy * uy))
    return cx + reach * ux, cy + reach * uy, reach, math.hypot(ux, uy)


def cmd_pole_solve():
    try:
        samples = json.load(open(POLE_SAMPLES))
    except (OSError, ValueError):
        sys.exit("No pole samples yet (./run survey_pads --pole).")
    if len(samples) < 2:
        sys.exit("Need at least 2 samples, on opposite faces.")
    cx, cy, reach, bal = solve_pole(samples)
    if bal > 0.5:
        sys.exit(f"Samples are not around the pole (headings too one-sided, balance {bal:.2f}): add the opposite face.")
    if not 0.1 < reach < 0.6:
        sys.exit(f"Implausible lens-to-centre distance {reach:.2f} m - check the samples in {POLE_SAMPLES}.")
    for p in samples:
        r = math.hypot(cx - p["x"], cy - p["y"])
        print(f"  sample {p['x']:+.3f},{p['y']:+.3f} facing {p['yaw']:+.1f}: {r:.3f} m from the centre")
    fz = json.load(open(cfg.FENCE_FILE_PAD))
    old = fz["pole"]
    print(f"\nPole centre: ({cx:+.3f}, {cy:+.3f})  (was ({old[0]:+.3f}, {old[1]:+.3f}) from the map: "
          f"moved {math.hypot(cx - old[0], cy - old[1]) * 100:.0f} cm), lens-to-centre {reach:.3f} m")
    fz["pole_from_map"] = old
    fz["pole"] = [round(cx, 4), round(cy, 4)]
    fz["pole_surveyed"] = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "samples": len(samples),
                           "reach_m": reach, "balance": bal}
    write(cfg.FENCE_FILE_PAD, fz)
    other = "droneb.local" if cfg.DRONE_NAME == "jetson" else "jetson.local"
    print(f"Copy to the other drone:  scp {cfg.FENCE_FILE_PAD} jetson@{other}:{cfg.MAP_DIR}/")


def pole_from_tape(pad_a, pad_b, da, db, w):
    """Pole centre x along the pad A -> pad B line from the tape. Pure: testable.
    Returns (x_from_a, x_from_b, x_mean, closure_m): closure = DA + W + DB - lens-to-lens distance."""
    L = math.hypot(pad_b["x"] - pad_a["x"], pad_b["y"] - pad_a["y"])
    xa = da + w / 2.0
    xb = L - db - w / 2.0
    return xa, xb, (xa + xb) / 2.0, da + w + db - L


def cmd_pole_tape(da, db, w):
    fz = json.load(open(cfg.FENCE_FILE_PAD))
    pa, pb = fz["pad"], (fz.get("pads") or {}).get("pad_b")
    if pb is None:
        sys.exit("pad_b is not surveyed yet.")
    xa, xb, xm, closure = pole_from_tape(pa, pb, da, db, w)
    L = math.hypot(pb["x"] - pa["x"], pb["y"] - pa["y"])
    print(f"Tape: DA {da:.3f} + W {w:.3f} + DB {db:.3f} = {da + w + db:.3f} m vs lens-to-lens {L:.3f} m (mocap): "
          f"closure {closure * 100:+.1f} cm")
    print(f"  pole centre along A->B: {xa:.3f} m (from A), {xb:.3f} m (from B) -> {xm:.3f} m")
    if abs(closure) > 0.15:
        sys.exit("Closure worse than 15 cm - re-measure (tape level and straight, lens to face).")
    ux, uy = (pb["x"] - pa["x"]) / L, (pb["y"] - pa["y"]) / L
    old = fz["pole"]
    lateral = -(old[0] - pa["x"]) * uy + (old[1] - pa["y"]) * ux       # keep the old sideways offset
    cx, cy = pa["x"] + xm * ux - lateral * uy, pa["y"] + xm * uy + lateral * ux
    print(f"Pole centre: ({cx:+.3f}, {cy:+.3f})  (was ({old[0]:+.3f}, {old[1]:+.3f}): "
          f"moved {math.hypot(cx - old[0], cy - old[1]) * 100:.0f} cm)")
    fz.setdefault("pole_from_map", old)
    fz["pole"] = [round(cx, 4), round(cy, 4)]
    fz["pole_surveyed"] = {"method": "tape", "time": time.strftime("%Y-%m-%d %H:%M:%S"), "DA_m": da, "DB_m": db,
                           "W_m": w, "closure_m": closure, "x_from_a": xa, "x_from_b": xb,
                           "note": "mocap cannot see the drone next to the pole (occlusion); y kept from the map"}
    write(cfg.FENCE_FILE_PAD, fz)
    other = "droneb.local" if cfg.DRONE_NAME == "jetson" else "jetson.local"
    print(f"Copy to the other drone:  scp {cfg.FENCE_FILE_PAD} jetson@{other}:{cfg.MAP_DIR}/")


def mean_offset(rows):
    """Mean (dx, dy, dyaw) of --repeat rows. Pure: testable."""
    n = len(rows)
    dx = sum(r[0] for r in rows) / n
    dy = sum(r[1] for r in rows) / n
    dyaw = math.degrees(math.atan2(sum(math.sin(math.radians(r[2])) for r in rows) / n,
                                   sum(math.cos(math.radians(r[2])) for r in rows) / n))
    return dx, dy, dyaw


def cmd_pad_from_repeat():
    pad = getattr(cfg, "PAD", "pad") or "pad"
    log = os.path.join(cfg.MAP_DIR, f"pad_repeat_{cfg.DRONE_NAME}.csv")
    try:
        lines = [l.strip().split(",") for l in open(log)][1:]
    except OSError:
        sys.exit(f"No {log}: run --repeat a few times first.")
    rows = [(float(l[2]), float(l[3]), float(l[4])) for l in lines if len(l) >= 5 and l[1] == pad]
    if len(rows) < 3:
        sys.exit(f"Only {len(rows)} --repeat rounds for {pad}: do at least 3 (4 is better).")
    dx, dy, dyaw = mean_offset(rows)
    spread_xy = max(math.hypot(r[0] - dx, r[1] - dy) for r in rows)
    spread_yaw = max(abs(sf.wrap_deg(r[2] - dyaw)) for r in rows)
    print(f"{len(rows)} rounds on {pad}: mean offset dx {dx * 100:+.2f} cm, dy {dy * 100:+.2f} cm, heading {dyaw:+.2f} deg")
    print(f"  jig repeatability (max from the mean): {spread_xy * 100:.2f} cm, {spread_yaw:.2f} deg")
    fz = json.load(open(cfg.FENCE_FILE_PAD))
    entry = fz["pad"] if pad in ("pad", "pad_a") else fz["pads"][pad]
    old = {k: entry[k] for k in ("x", "y", "yaw")}
    entry["x"] += dx
    entry["y"] += dy
    entry["yaw"] = sf.wrap_deg(entry["yaw"] + dyaw)
    entry["from_repeat"] = {"rounds": len(rows), "dx": dx, "dy": dy, "dyaw": dyaw, "spread_m": spread_xy,
                            "spread_deg": spread_yaw, "before": old, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    print(f"  {pad}: ({old['x']:+.4f}, {old['y']:+.4f}, {old['yaw']:+.2f}) -> "
          f"({entry['x']:+.4f}, {entry['y']:+.4f}, {entry['yaw']:+.2f})")
    write(cfg.FENCE_FILE_PAD, fz)
    os.replace(log, log.replace(".csv", time.strftime("_applied_%Y%m%d_%H%M%S.csv")))
    print("  (repeat rounds archived; new --repeat rounds now measure against the updated constant)")
    other = "droneb.local" if cfg.DRONE_NAME == "jetson" else "jetson.local"
    print(f"Copy to the other drone:  scp {cfg.FENCE_FILE_PAD} jetson@{other}:{cfg.MAP_DIR}/")


def cmd_show():
    fr = sf.load_frame()
    print(f"frame ({cfg.FRAME_FILE}): " + (f"theta {fr['theta_deg']:+.3f} deg, t {fr['t_m']}, "
                                           f"surveyed {fr.get('surveyed')}" if fr else "NOT SURVEYED"))
    b = sf.load_body()
    print(f"nose offset ({cfg.MOCAP_BODY_FILE}): " + (f"{b['delta_deg']:+.2f} deg ({b.get('source', b.get('from'))})"
                                                     if b else "none"))
    try:
        f = json.load(open(cfg.FENCE_FILE_PAD))
    except (OSError, ValueError):
        print(f"fence ({cfg.FENCE_FILE_PAD}): NOT SURVEYED")
        return
    print(f"pole {f['pole']}, net corners {f['net_corners']}")
    print(f"pad_a {f['pad']}")
    for k, v in (f.get("pads") or {}).items():
        print(f"{k} x={v['x']:+.4f} y={v['y']:+.4f} z={v['z']:+.4f} yaw={v['yaw']:+.2f} ({v.get('surveyed')})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pad", nargs="?", choices=["pad_a", "pad_b"])
    ap.add_argument("--body", action="store_true", help="write this drone's nose offset file")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--repeat", action="store_true", help="placement vs the pad constant (jig repeatability)")
    ap.add_argument("--pole", action="store_true", help="record one nose-against-pole-face sample")
    ap.add_argument("--pole-solve", action="store_true", help="pole centre from the samples -> fence file")
    ap.add_argument("--pad-from-repeat", action="store_true", help="pad constant = mean jig placement")
    ap.add_argument("--pole-tape", nargs=3, type=float, metavar=("DA", "DB", "W"),
                    help="pole centre from a tape measure, metres")
    a = ap.parse_args()
    if a.body:
        cmd_body()
    elif a.show:
        cmd_show()
    elif a.repeat:
        cmd_repeat()
    elif a.pole:
        cmd_pole()
    elif a.pole_solve:
        cmd_pole_solve()
    elif a.pad_from_repeat:
        cmd_pad_from_repeat()
    elif a.pole_tape:
        cmd_pole_tape(*a.pole_tape)
    elif a.pad == "pad_a":
        cmd_pad_a()
    elif a.pad:
        cmd_pad(a.pad)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
