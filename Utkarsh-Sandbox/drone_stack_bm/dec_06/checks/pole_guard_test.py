#!/usr/bin/env python3
"""Ground checks for the Phase 1 close-out. No hardware, nothing connects, nothing flies.

  ./run pole_guard_test
      Synthetic tests: the planner's pole guard, follow goals near the pole, the height dodge.
      Each guard test is also run WITHOUT the guard, to show the test can actually fail.

  ./run pole_guard_test --check-flight flight_logs/2026-11-25/F01_follow
      PASS/FAIL for a flown follow flight (folder from the logbook, or a flight csv): closest to the pole,
      approaches to the pole (side + speed), tracking latency in flight, stale drops, faults / breaches,
      closest to the net (reported, not graded yet). Finds the matching perf log by itself.

  ./run pole_guard_test --replay 20261124_010210 [--from 100 --to 118]
      Replays a logged follow flight: the attacker tracks from targets_<stamp>.log go through the
      NEW follow logic + planner, and a drone model fitted to F06 flies the setpoints. The OLD logic
      is replayed the same way for comparison. Window = flight-log time in seconds (default: whole follow).

Drone model (fitted to the whole F06 flight.csv): 2nd order per axis, wn = 1.0 rad/s, zeta = 0.6,
setpoint-velocity feed-forward. Mean position error 0.15 m vs the real drone; it reproduces F06's
pole incursion (model 2.54 m, real 2.56 m from the pole). The replayed attacker reacted to the REAL
drone, so the replayed chase is a "same attacker, new logic" test, not a prediction of a flight.
"""
import argparse
import csv
import glob
import math
import os
import sys

from core import studio_config as cfg
from core.studio_flight import Planner

POLE_SOFT = cfg.POLE_KEEPOUT_M                                      # fence keep-out (setpoint clamp)
POLE_GUARD = cfg.POLE_KEEPOUT_M + getattr(cfg, "POLE_GUARD_MARGIN_M", 0.25)
FOLLOW_V = getattr(cfg, "FOLLOW_V", 0.8)
FOLLOW_A = getattr(cfg, "FOLLOW_A", 0.65)
WN, ZETA = 1.0, 0.6                                                 # drone model (F06 fit)
DT = 1.0 / 30.0

failures = []


def result(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        failures.append(name)


class DroneModel:
    """Very simple stand-in for PX4 + airframe: x'' = wn^2 (sp - x) + 2 zeta wn (v_sp - x')."""

    def __init__(self, pos, vel=(0.0, 0.0, 0.0)):
        self.p, self.v = list(pos), list(vel)

    def step(self, sp, vsp, dt):
        for _ in range(4):
            h = dt / 4
            for k in range(3):
                a = WN * WN * (sp[k] - self.p[k]) + 2 * ZETA * WN * (vsp[k] - self.v[k])
                self.v[k] += a * h
                self.p[k] += self.v[k] * h
        return tuple(self.p)


def clamp_pole(x, y, pole, R):
    """The fence's pole clamp (setpoints pushed out to the keep-out circle) - the old last line."""
    dx, dy = x - pole[0], y - pole[1]
    r = math.hypot(dx, dy)
    if r >= R or r < 1e-9:
        return x, y, False
    return pole[0] + dx / r * R, pole[1] + dy / r * R, True


def fly(planner, model, pole, seconds, on_tick=None):
    """Run planner -> pole clamp -> drone model at 30 Hz. Returns min distances (setpoint, drone)."""
    min_sp = min_dr = 99.0
    for i in range(int(seconds / DT)):
        if on_tick:
            on_tick(i * DT, planner, model)
        sp, vel, _yaw = planner.step(DT)
        cx, cy, clamped = clamp_pole(sp[0], sp[1], pole, POLE_SOFT)
        if clamped:
            vel = (0.0, 0.0, 0.0)
        p = model.step((cx, cy, sp[2]), vel, DT)
        min_sp = min(min_sp, math.hypot(cx - pole[0], cy - pole[1]))
        min_dr = min(min_dr, math.hypot(p[0] - pole[0], p[1] - pole[1]))
    return min_sp, min_dr


def new_planner(pos, guard=True):
    pl = Planner(vmax=FOLLOW_V, amax=FOLLOW_A)
    pl.reset(pos, 0.0)
    pl.vmax, pl.amax = FOLLOW_V, FOLLOW_A
    if guard:
        pl.keepout = (POLE[0], POLE[1], POLE_GUARD)
    return pl


POLE = (5.0, 0.0)


def synthetic():
    print(f"\nPlanner pole guard (pole at {POLE}, keep-out {POLE_SOFT} m, guard {POLE_GUARD} m, "
          f"{FOLLOW_V} m/s, {FOLLOW_A} m/s^2)")
    if not hasattr(Planner, "_brake_for_keepout"):
        result("planner has the pole guard", False, "studio_flight.py not patched")
        return

    # 1) goal straight through the pole: must slide round, never enter the guard circle, and arrive
    for guard in (True, False):
        pl = new_planner((0.0, 0.0, -1.0), guard)
        m = DroneModel((0.0, 0.0, -1.0))
        pl.go_to((10.0, 0.3, -1.0), vmax=FOLLOW_V)
        sp, dr = fly(pl, m, POLE, 40.0)
        arrived = math.dist(pl.pos[:2], (10.0, 0.3)) < 0.05
        if guard:
            result("goal behind the pole: setpoint goes round, stays outside the guard",
                   sp >= POLE_GUARD - 0.02 and arrived, f"setpoint min {sp:.2f} m, arrived {arrived}")
            result("goal behind the pole: drone model stays outside the keep-out", dr >= POLE_SOFT,
                   f"model min {dr:.2f} m")
        else:
            print(f"        (no guard, old behaviour: setpoint min {sp:.2f} m, drone model min {dr:.2f} m)")

    # 2) F06-like: running in toward the pole at full speed, goal inside the keep-out
    for guard in (True, False):
        pl = new_planner((0.0, 0.0, -1.0), guard)
        m = DroneModel((0.0, 0.0, -1.0))
        pl.go_to((4.0, 0.2, -1.0), vmax=FOLLOW_V)                 # 1 m from the pole
        sp, dr = fly(pl, m, POLE, 15.0)
        if guard:
            result("full-speed run at the pole: setpoint brakes at the guard", sp >= POLE_GUARD - 0.02,
                   f"setpoint min {sp:.2f} m")
            result("full-speed run at the pole: drone model stays outside the keep-out", dr >= POLE_SOFT,
                   f"model min {dr:.2f} m")
        else:
            print(f"        (no guard, old behaviour: setpoint min {sp:.2f} m, drone model min {dr:.2f} m)")

    # 3) F06 episode shape: sliding along the edge while the goal keeps jumping across the pole side
    for guard in (True, False):
        pl = new_planner((POLE[0] + 0.6, POLE[1] + 3.1, -1.0), guard)
        m = DroneModel((POLE[0] + 0.6, POLE[1] + 3.1, -1.0))

        def push(t, planner, model):
            if int(t / DT) % 15 == 0:                              # new goal twice a second
                ang = math.radians(80 + 40 * t)                    # attacker circling: goals sweep round
                planner.go_to((POLE[0] + 2.0 * math.cos(ang), POLE[1] + 2.0 * math.sin(ang), -1.0),
                              vmax=FOLLOW_V)
        sp, dr = fly(pl, m, POLE, 8.0, push)
        if guard:
            result("goals sweeping through the keep-out: setpoint stays outside the guard",
                   sp >= POLE_GUARD - 0.02, f"setpoint min {sp:.2f} m")
            result("goals sweeping through the keep-out: drone model stays outside the keep-out",
                   dr >= POLE_SOFT, f"model min {dr:.2f} m")
        else:
            print(f"        (no guard, old behaviour: setpoint min {sp:.2f} m, drone model min {dr:.2f} m)")

    # 4) planner far from the pole is unchanged (loiter / patrol / home must behave exactly as before)
    a, b = new_planner((0.0, 0.0, -1.0), True), new_planner((0.0, 0.0, -1.0), False)
    a.go_to((0.0, -4.0, -1.5)), b.go_to((0.0, -4.0, -1.5))
    same = True
    for _ in range(300):
        pa, pb = a.step(DT)[0], b.step(DT)[0]
        same = same and math.dist(pa, pb) < 1e-9
    result("away from the pole the planner is unchanged", same)


def follow_tests():
    print("\nFollow goals + height dodge (fly_test.py)")
    try:
        from fly import fly_test as ft
    except Exception as e:
        result("fly_test.py imports", False, str(e))
        return
    if not hasattr(ft, "dodge_alt"):
        result("fly_test.py has the height dodge", False, "fly_test.py not patched")
        return
    from core.fence import Fence
    try:
        fence = Fence.load()
    except Exception:
        fence = None
    if fence is None:
        print("  (no studio fence file here - skipping the follow-goal checks)")
        return
    px, py = fence.pole
    hz = fence.pad["z"] - 1.0
    home = (fence.pad["x"], fence.pad["y"], hz)
    # attacker 1.5 m away on the far side, we are just outside the guard: backing off points at the pole
    worst, blocked_seen = 99.0, False
    for k in range(36):
        a = math.radians(k * 10)
        me = (px + (POLE_GUARD + 0.1) * math.cos(a), py + (POLE_GUARD + 0.1) * math.sin(a))
        tgt = (me[0] + 1.5 * math.cos(a), me[1] + 1.5 * math.sin(a), hz)       # attacker pushes us inward
        gx, gy, notes = ft.follow_goal(fence, home, me, tgt)
        worst = min(worst, math.hypot(gx - px, gy - py))
        blocked_seen = blocked_seen or "blocked" in notes
    result("backing off toward the pole: goal stays outside the guard", worst >= POLE_GUARD - 1e-6,
           f"closest goal {worst:.2f} m")
    result("backing off toward the pole is reported as 'blocked'", blocked_seen)
    ours = fence.altitude(hz)
    if ft.DODGE_M <= 0:
        z, dodge = ft.dodge_alt(fence, hz, hz, 0, 1.0, ["too close", "pole", "blocked"])
        result("height dodge is OFF (FOLLOW_DODGE_M = 0): blocked never changes height",
               dodge == 0 and abs(z - hz) < 1e-9)
        return
    z, dodge = ft.dodge_alt(fence, hz, hz, 0, 1.5, ["too close", "pole", "blocked"])
    result("dodge starts when blocked (attacker level with us -> down)", dodge == -1,
           f"{ours:.2f} -> {fence.altitude(z):.2f} m")
    result("dodge never goes below the floor", fence.altitude(z) >= ft.FOLLOW_FLOOR_M - 1e-6)
    z2, d2 = ft.dodge_alt(fence, fence.pad["z"] - 0.7, hz, 0, 1.5, ["blocked"])
    result("dodge floor holds from a low hover", fence.altitude(z2) >= ft.FOLLOW_FLOOR_M - 1e-6,
           f"{fence.altitude(z2):.2f} m")
    z3, d3 = ft.dodge_alt(fence, hz, fence.pad["z"] - 0.5, 0, 1.5, ["blocked"])
    result("attacker below us -> dodge up, under the ceiling", d3 == 1 and fence.altitude(z3) <= cfg.ALT_MAX_M,
           f"{fence.altitude(z3):.2f} m")
    _z, d4 = ft.dodge_alt(fence, hz, hz, -1, ft.FOLLOW_STANDOFF + 0.1, [])
    _z, d5 = ft.dodge_alt(fence, hz, hz, -1, ft.FOLLOW_STANDOFF + 0.5, [])
    result("dodge holds just past the standoff, ends 0.3 m beyond it", d4 == -1 and d5 == 0)
    _z, d6 = ft.dodge_alt(fence, hz, hz, 0, 1.5, ["too close"])
    result("no dodge when backing off is NOT blocked", d6 == 0)


# ------------------------------------------------------------------ replay of a logged flight

def _old_follow_goal(fence, home, me, target, standoff):
    """fly_test.follow_goal as it was for F06 (fence clamp only)."""
    dx, dy = target[0] - me[0], target[1] - me[1]
    dist = math.hypot(dx, dy)
    if dist < 0.3:
        return me[0], me[1], []
    ux, uy = dx / dist, dy / dist
    gx, gy = target[0] - standoff * ux, target[1] - standoff * uy
    cx, cy, _cz, _c = fence.clamp(gx, gy, home[2])
    return cx, cy, []


def replay(stamp, t_from, t_to):
    from fly import fly_test as ft
    from core.fence import Fence
    fence = Fence.load()
    d = cfg.LOG_DIR
    flights = [p for p in glob.glob(os.path.join(d, f"*_{stamp}.csv")) if "perf" not in os.path.basename(p)]
    perfs = glob.glob(os.path.join(d, "perf", f"perf_*_{stamp}.csv"))
    tgt_path = os.path.join(d, f"targets_{stamp}.log")
    if not flights or not perfs or not os.path.exists(tgt_path):
        sys.exit(f"need flight_logs/*_{stamp}.csv, flight_logs/perf/perf_*_{stamp}.csv and {tgt_path}")
    rows = [r for r in csv.DictReader(open(flights[0]))]
    walls = [float(r["t"]) for r in csv.DictReader(open(perfs[0])) if r["stage"] == "csv_write"]
    if len(walls) != len(rows):
        print(f"  note: {len(rows)} flight rows vs {len(walls)} csv_write samples - aligning on the end")
    off = walls[-1] - float(rows[-1]["t"])                    # wall = flight t + off
    trk = []
    for r in csv.DictReader(open(tgt_path)):
        try:
            if r["confirmed"] == "1":
                trk.append((float(r["t"]), r["track_id"], float(r["x"]), float(r["y"]), float(r["z"]),
                            r.get("zone", "")))
        except (ValueError, KeyError):
            pass
    trk.sort()
    fly_rows = [r for r in rows if r["flying"] == "1"]
    if t_from is None:
        t_from = float(fly_rows[0]["t"]) + 9.0                # skip climb + settle
    if t_to is None:
        t_to = float(fly_rows[-1]["t"]) - 25.0                # skip home + landing
    start = min(rows, key=lambda r: abs(float(r["t"]) - t_from))
    hz = float(start["sp_z"])
    home = (float(fly_rows[0]["x"]), float(fly_rows[0]["y"]), hz)
    real_min = min(math.hypot(float(r["x"]) - fence.pole[0], float(r["y"]) - fence.pole[1])
                   for r in rows if t_from <= float(r["t"]) <= t_to)
    print(f"\nReplay {os.path.basename(flights[0])}, flight time {t_from:.1f}-{t_to:.1f} s, "
          f"{len(trk)} confirmed track rows; real drone closest to the pole: {real_min:.2f} m")

    def run(new):
        sp0 = (float(start["sp_x"]), float(start["sp_y"]), float(start["sp_z"]))
        pl = Planner(vmax=FOLLOW_V, amax=FOLLOW_A)
        pl.reset(sp0, float(start["sp_yaw"]))
        pl.vmax, pl.amax = FOLLOW_V, FOLLOW_A
        if new:
            pl.keepout = (fence.pole[0], fence.pole[1], POLE_GUARD)
        m = DroneModel((float(start["x"]), float(start["y"]), float(start["z"])))
        goal, goal_z, target_id, last_seen, state, dodge, ring = sp0[:2], hz, None, None, "follow", 0, 1
        latest, i = {}, 0
        min_sp = min_dr = 99.0
        n_dodge = n_blocked = 0
        t = t_from
        while t < t_to:
            wall = t + off
            while i < len(trk) and trk[i][0] <= wall:
                latest[trk[i][1]] = trk[i]
                i += 1
            x, y, z = m.p
            fresh = [v for v in latest.values() if wall - v[0] <= ft.FOLLOW_FRESH_S and v[5] != "OUTSIDE"
                     and math.hypot(v[2] - x, v[3] - y) <= ft.FOLLOW_MAX_RANGE
                     and fence.altitude(v[4]) >= ft.FOLLOW_MIN_ALT]
            tr = next((v for v in fresh if v[1] == target_id), None) or \
                (min(fresh, key=lambda v: math.hypot(v[2] - x, v[3] - y)) if fresh else None)
            if tr is not None:
                target_id, last_seen, state = tr[1], wall, "follow"
                p = (tr[2], tr[3], tr[4])
                if new:
                    gx, gy, notes = ft.follow_goal(fence, home, (x, y), p)
                    gz, nd = ft.dodge_alt(fence, hz, p[2], dodge, math.hypot(p[0] - x, p[1] - y), notes)
                    n_dodge += int(nd != 0 and dodge == 0)
                    n_blocked += int("blocked" in notes)
                    dodge = nd
                else:
                    gx, gy, notes = _old_follow_goal(fence, home, (x, y), p, ft.FOLLOW_STANDOFF)
                    gz = hz
                if math.hypot(gx - goal[0], gy - goal[1]) > ft.FOLLOW_DEADBAND or abs(gz - goal_z) > 0.05:
                    goal, goal_z = (gx, gy), gz
                    pl.go_to((gx, gy, gz), vmax=FOLLOW_V)
            elif last_seen is not None:
                lost = wall - last_seen
                if state == "follow" and lost > ft.FOLLOW_LOST_HOLD:
                    state, dodge, goal, goal_z = "hold", 0, (x, y), hz
                    pl.go_to((x, y, hz), vmax=FOLLOW_V)
                if state != "patrol" and lost > ft.FOLLOW_LOST_HOME:
                    state = "patrol"
                if state == "patrol":
                    gx, gy, _yo, _a = ft.ring_goal(fence, (x, y), ring, hz)
                    if math.hypot(gx - goal[0], gy - goal[1]) > 0.15:
                        goal = (gx, gy)
                        pl.go_to((gx, gy, hz), vmax=ft.PATROL_V)
            sp, vel, _yaw = pl.step(DT)
            cx, cy, cz, clamped = fence.clamp(*sp)
            if clamped:
                vel = (0.0, 0.0, 0.0)
            pp = m.step((cx, cy, cz), vel, DT)
            min_sp = min(min_sp, math.hypot(cx - fence.pole[0], cy - fence.pole[1]))
            min_dr = min(min_dr, math.hypot(pp[0] - fence.pole[0], pp[1] - fence.pole[1]))
            t += DT
        return min_sp, min_dr, n_dodge, n_blocked

    o_sp, o_dr, _, _ = run(False)
    n_sp, n_dr, n_dg, n_bl = run(True)
    print(f"  OLD logic: setpoint closest {o_sp:.2f} m, drone model closest {o_dr:.2f} m")
    print(f"  NEW logic: setpoint closest {n_sp:.2f} m, drone model closest {n_dr:.2f} m, "
          f"blocked {n_bl} ticks, {n_dg} dodge(s)")
    result("replay: new setpoints stay outside the guard", n_sp >= POLE_GUARD - 0.02, f"{n_sp:.2f} m")
    result(f"replay: drone model stays outside the {POLE_SOFT} m keep-out", n_dr >= POLE_SOFT, f"{n_dr:.2f} m")


# ------------------------------------------------------------------ grade a flown follow flight

def check_flight(path):
    from core.fence import Fence
    fence = Fence.load()
    flight = os.path.join(path, "flight.csv") if os.path.isdir(path) else path
    if not os.path.exists(flight):
        sys.exit(f"no flight log at {flight}")
    rows = list(csv.DictReader(open(flight)))
    fly = [r for r in rows if r.get("flying") == "1"]
    if not fly:
        sys.exit("no flying rows in " + flight)
    # the perf log of this flight: the one with exactly one csv_write sample per flight-log row
    perf_path, walls = None, None
    for p in sorted(glob.glob(os.path.join(cfg.LOG_DIR, "perf", "perf_*.csv")), key=os.path.getmtime, reverse=True):
        try:
            w = [float(r["t"]) for r in csv.DictReader(open(p)) if r["stage"] == "csv_write"]
        except Exception:
            continue
        if len(w) == len(rows):
            perf_path, walls = p, w
            break
    px, py = fence.pole
    print(f"\nFlight {flight}  ({len(fly)} airborne rows, {float(fly[-1]['t']) - float(fly[0]['t']):.0f} s)")

    # 1) pole: closest approach + each approach (enter 3.3 m) with its side and inward speed
    def pd(r):
        return math.hypot(float(r["x"]) - px, float(r["y"]) - py)
    closest = min(fly, key=pd)
    result(f"never closer than {POLE_SOFT} m to the pole", pd(closest) >= POLE_SOFT,
           f"closest {pd(closest):.2f} m at t {float(closest['t']):.0f} s")
    sp_min = min(math.hypot(float(r["sp_x"]) - px, float(r["sp_y"]) - py) for r in fly)
    print(f"        (closest setpoint {sp_min:.2f} m; guard radius {POLE_GUARD:.2f} m)")
    eps, cur = [], None
    for i, r in enumerate(fly):
        d = pd(r)
        if d < 3.3 and cur is None:
            cur = {"t0": float(r["t"]), "min": d, "i0": i, "vin": 0.0}
        if cur is not None:
            cur["min"] = min(cur["min"], d)
            j = i
            while j > 0 and float(r["t"]) - float(fly[j - 1]["t"]) <= 0.3:   # speed over ~0.3 s (VIO noise)
                j -= 1
            dt = float(r["t"]) - float(fly[j]["t"])
            if dt > 0.2:
                cur["vin"] = max(cur["vin"], (pd(fly[j]) - d) / dt)
            if d > 3.4:
                cur["t1"], cur["side"] = float(r["t"]), math.degrees(math.atan2(
                    float(fly[cur["i0"]]["y"]) - py, float(fly[cur["i0"]]["x"]) - px))
                eps.append(cur)
                cur = None
    if cur is not None:
        cur["t1"], cur["side"] = float(fly[-1]["t"]), math.degrees(math.atan2(
            float(fly[cur["i0"]]["y"]) - py, float(fly[cur["i0"]]["x"]) - px))
        eps.append(cur)
    sides = {"N" if -45 <= e["side"] < 45 else "E" if 45 <= e["side"] < 135 else
             "W" if -135 <= e["side"] < -45 else "S" for e in eps}
    print(f"        pole approaches (inside 3.3 m): {len(eps)}  "
          f"[side = direction from the pole in map frame: N = +x, E = +y]")
    for e in eps:
        print(f"          t {e['t0']:6.1f}-{e['t1']:6.1f} s  side {e['side']:+5.0f} deg  closest {e['min']:.2f} m  "
              f"fastest inward {e['vin']:.2f} m/s")

    # 2) faults / breaches
    faults = sorted({r["fault"] for r in fly if r.get("fault")})
    breach = sum(1 for r in fly if r.get("breach"))
    result("no faults, no breach rows", not faults and breach == 0,
           f"{breach} breach rows" + (f", faults: {'; '.join(faults)}" if faults else ""))

    # 3) net: graded from Phase 2 (the keep-out guard covers the soft net line)
    nr = min(fly, key=lambda r: fence.net_distance(float(r["x"]), float(r["y"])))
    nmin = fence.net_distance(float(nr["x"]), float(nr["y"]))
    result(f"never closer than {cfg.NET_MARGIN_M} m to the net (soft line)", nmin >= cfg.NET_MARGIN_M,
           f"closest {nmin:.2f} m at t {float(nr['t']):.0f} s, {fence.net_side(float(nr['x']), float(nr['y']))} net "
           f"(BREACH at {cfg.NET_HARD_MARGIN_M} m)")

    # 4) tracking latency
    if perf_path is None:
        result("perf log found for this flight", False, "no perf_*.csv with one csv_write per flight row")
        return
    off = walls[-1] - float(rows[-1]["t"])
    t_air = float(fly[0]["t"]) + off
    st = {}
    for r in csv.DictReader(open(perf_path)):
        st.setdefault(r["stage"], []).append((float(r["t"]), float(r["ms"])))
    c2t = st.get("cam_to_track", [])
    before = [ms for t, ms in c2t if t < t_air]
    result("tracking latency recorded only in flight (none before takeoff)", not before,
           f"{len(before)} samples before takeoff" if before else
           f"{len(c2t)} in flight, {len(st.get('cam_to_track_idle', []))} idle before")
    if c2t:
        mx = max(ms for _t, ms in c2t)
        srt = sorted(ms for _t, ms in c2t)
        result("no camera-to-track update over 150 ms", mx <= 150.0,
               f"p50 {srt[len(srt) // 2]:.0f} ms, max {mx:.0f} ms")
    stale = st.get("det_dropped_stale", [])
    print(f"  info  stale detections dropped in flight: {len(stale)}"
          + (f" (max age {max(ms for _t, ms in stale):.0f} ms)" if stale else ""))
    print(f"        perf log: {os.path.basename(perf_path)}")

    # 5) attacker: closest confirmed track to the drone while airborne (info: our own detector, no ground truth)
    tpath = os.path.join(path, "targets.csv") if os.path.isdir(path) else None
    if tpath and os.path.exists(tpath):
        ft_ = [float(r["t"]) for r in fly]
        best = None
        import bisect
        for r in csv.DictReader(open(tpath)):
            try:
                if r.get("confirmed") != "1":
                    continue
                tf = float(r["t"]) - off
                if tf < ft_[0] or tf > ft_[-1]:
                    continue
                k = min(bisect.bisect_left(ft_, tf), len(fly) - 1)
                d = math.hypot(float(r["x"]) - float(fly[k]["x"]), float(r["y"]) - float(fly[k]["y"]))
                if best is None or d < best[0]:
                    best = (d, tf)
            except (ValueError, KeyError):
                pass
        if best:
            print(f"  info  closest the attacker (confirmed track) got: {best[0]:.2f} m at t {best[1]:.0f} s "
                  f"(target >= 1.2 m when it walks in; F03: 0.6 m)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replay", metavar="STAMP", help="e.g. 20261124_010210 (F06)")
    ap.add_argument("--check-flight", metavar="PATH", help="logbook folder (or flight csv) of a flown follow flight")
    ap.add_argument("--from", dest="t_from", type=float, default=None, help="flight-log time, s")
    ap.add_argument("--to", dest="t_to", type=float, default=None, help="flight-log time, s")
    args = ap.parse_args()
    if args.check_flight:
        check_flight(args.check_flight)
    elif args.replay:
        replay(args.replay, args.t_from, args.t_to)
    else:
        synthetic()
        follow_tests()
    print(f"\n{'ALL PASSED' if not failures else f'{len(failures)} FAILED: ' + '; '.join(failures)}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
