#!/usr/bin/env python3
"""Staged flight tests for the studio. Do them IN ORDER; don't skip ahead.

 PROPS OFF
  1) ./run fly_test ground                 full startup, carry it around: watchdog + fence live
  2) ./run fly_test ground-tour            carry it station to station; pole check at each

 PROPS ON (pilot on the RC: kill switch + mode switch out of OFFBOARD)
  3) ./run fly_test hover                  1.0 m, hold 15 s, land
  4) ./run fly_test scan                   hover, face the pole, gate, slow 360, gate, land
  5) ./run fly_test loiter --tour station  pad -> nearest inner station -> look-around -> home
  6) ./run fly_test loiter --tour inner    the 4 inner stations, quarter arcs round the pole
  7) ./run fly_test loiter --tour all      inner ring, then the 4 outer corners
     ./run fly_test loiter --tour half     own half only (HALF in drones/<hostname>.py):
                                                    own 2 inner + 2 outer stations, never past the pole line
     ./run fly_test loiter --tour half-end only the last two of those (outer 2, inner 2), then home
     ./run fly_test loiter --tour half-meet  'half', then hold at the tight-margin meet point, then home
                                          (needs DRONE_MEET_GAP_M; see studio_config "Tight-margin demo")

Options: --alt 1.0   --hold 15   --rounds 1   --no-px4 (ground modes only)
Ctrl-C once = land, twice = kill motors. Any watchdog fault or failed gate = hold, then land.
Switching out of OFFBOARD on the RC = the script stops commanding (vision keeps streaming).
"""
from core.status_light import StatusLight
import argparse
import math
import os
import signal
import sys
import time

from core import studio_config as cfg
from core import loiter
from core.loiter import Turn, bearing_to
from core.studio_flight import FlightAbort, PilotOverride, StudioDrone, wrap_deg


# ---------------------------------------------------------------- safety net
# 1) Printing must never crash anything. If the terminal / SSH / tee dies,
#    print() would raise BrokenPipeError - inside the camera thread that would
#    stop vision mid-flight. Swallow output errors instead.
class _SafeOut:
    def __init__(self, stream):
        self._s = stream

    def write(self, text):
        try:
            return self._s.write(text)
        except Exception:
            return len(text)

    def flush(self):
        try:
            self._s.flush()
        except Exception:
            pass

    def __getattr__(self, name):
        return getattr(self._s, name)


sys.stdout = _SafeOut(sys.stdout)
sys.stderr = _SafeOut(sys.stderr)


# 2) Terminal closed / SSH dropped / `kill` = same as Ctrl-C: hold and land.
def _signal_to_ctrl_c(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


for _name in ("SIGTERM", "SIGHUP"):
    if hasattr(signal, _name):
        signal.signal(getattr(signal, _name), _signal_to_ctrl_c)


# 3) If the camera/vision thread ever dies (any error inside it), the main
#    thread notices on its next tick (0.1 s) and lands.
_orig_loop = StudioDrone._loop
_orig_tick = StudioDrone._tick


def _guarded_loop(self):
    try:
        _orig_loop(self)
    except Exception as e:
        self.fault = self.fault or f"vision thread crashed: {e}"
        print(f"\n  !!! FAULT: vision thread crashed: {e}")


def _guarded_tick(self, label, wake=None):
    t = getattr(self, "_thread", None)
    if self.flying and t is not None and not t.is_alive():
        raise FlightAbort(self.fault or "vision thread stopped")
    _orig_tick(self, label, wake=wake)          # pass the "new detection" wake-up through


StudioDrone._loop = _guarded_loop
StudioDrone._tick = _guarded_tick


# 4) Soft landing: never hand a hovering drone to PX4 land from height (that
#    drops at PX4's land speed). We fly it down ourselves, slowing to a crawl
#    near the floor, let it settle on its legs, and only then call PX4 land
#    (which then just detects the touchdown and disarms).
SOFT_LAND_SLOW_ALT = getattr(cfg, "SOFT_LAND_SLOW_ALT_M", 0.40)   # start crawling below this
SOFT_LAND_VZ = getattr(cfg, "SOFT_LAND_VZ", 0.08)                  # m/s crawl speed
SOFT_LAND_TARGET = getattr(cfg, "SOFT_LAND_TARGET_M", -0.10)       # aim a little below the pad


def _soft_land(self):
    print("\nLanding: smooth descent, crawl the last %.0f cm, settle, then PX4 land." % (SOFT_LAND_SLOW_ALT * 100))
    pad_z = self.ground_z()          # the drone's own ground reading at arming, not the taught pad z
    x, y, _ = self.planner.pos
    old_vz = self.planner.vzmax
    try:
        # 1) normal smooth descent to the crawl height
        self.planner.go_to((x, y, pad_z - SOFT_LAND_SLOW_ALT))
        self.wait_done(30, "descend")
        # 2) crawl down, aiming slightly below the pad, until it is sitting still
        self.planner.vzmax = SOFT_LAND_VZ
        self.planner.go_to((x, y, pad_z - SOFT_LAND_TARGET))
        t_end = time.time() + SOFT_LAND_SLOW_ALT / SOFT_LAND_VZ + 8.0
        hist = []
        while time.time() < t_end:
            self._tick("touchdown")
            if self.pose:
                alt = self.alt_of(self.pose[2])
                hist.append((time.time(), alt))
                hist = [h for h in hist if h[0] > time.time() - 1.0]
                # On the ground = told to go lower but the height has stopped changing.
                # (The height READING drifts 10-16 cm over a loop, so no fixed threshold.)
                sp_alt = self.alt_of(self.planner.pos[2])
                if (len(hist) > 5 and max(h[1] for h in hist) - min(h[1] for h in hist) < 0.01
                        and alt - sp_alt > 0.05 and alt < SOFT_LAND_SLOW_ALT):
                    print(f"\n  on the ground (descent stopped at reading {alt:+.2f} m), handing over to PX4 land")
                    break
    except FlightAbort as e:
        print(f"\n  ({e}) - handing over to PX4 land now")
    finally:
        self.planner.vzmax = old_vz
    self.action.land()
    self.commanding = False
    self.flying = False
    self.wait_disarmed(20.0)
    print("\nLanded.")


StudioDrone.land = _soft_land


def _needs_landing(d):
    """True only if the drone is flying or PX4 says it is armed (never send land on the ground)."""
    if d.flying:
        return True
    try:
        return d.telemetry.armed() is True
    except Exception:
        return False


# ------------------------------------------------------------ plain-language guidance

def turn_words(deg):
    """Signed turn (our yaw: + = clockwise = right) -> words a human can follow."""
    if abs(deg) < 12:
        return "AHEAD"
    return f"{abs(deg):.0f} deg to your {'RIGHT' if deg > 0 else 'LEFT'}"


def where_from_pad(fence, p):
    """Describe a point relative to the pad, as seen standing on the pad facing the pole."""
    dx, dy = p[0] - fence.pad["x"], p[1] - fence.pad["y"]
    fb = f"{abs(dx):.1f} m {'toward' if dx >= 0 else 'away from'} the pole"
    lr = f"{abs(dy):.1f} m {'RIGHT' if dy >= 0 else 'LEFT'} of the pad"
    return f"{lr}, {fb}"


def station_name(fence, p):
    """NEAR/FAR (pad side of the pole or past it) + LEFT/RIGHT (as seen from the pad facing the pole)."""
    nf = "NEAR" if p[0] < fence.pole[0] else "FAR"
    lr = "LEFT" if p[1] < fence.pad["y"] else "RIGHT"
    return f"{nf}-{lr}"


def ascii_map(fence, stations, width=41, height=21):
    """Top-down map: pole direction UP, right = right (as seen from the pad facing the pole)."""
    xs = [c[0] for c in fence.net]
    ys = [c[1] for c in fence.net]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    grid = [[" "] * width for _ in range(height)]

    def put(x, y, ch):
        col = int(round((y - y0) / (y1 - y0) * (width - 1)))
        row = int(round((x1 - x) / (x1 - x0) * (height - 1)))
        if 0 <= row < height and 0 <= col < width:
            grid[row][col] = ch

    n = len(fence.net)
    for i in range(n):
        a, b = fence.net[i], fence.net[(i + 1) % n]
        for k in range(60):
            t = k / 60
            put(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, ".")
    put(*fence.pole, "O")
    put(fence.pad["x"], fence.pad["y"], "P")
    for i, st in enumerate(stations):
        put(st[0], st[1], str(i + 1))
    print("\n  Top-down map (stand on the pad P facing the pole O: up is toward the pole)")
    for row in grid:
        print("   " + "".join(row))
    print()


# ------------------------------------------------------------ ground modes (no arming)

def _ground_drone(args, tag):
    d = StudioDrone(use_px4=not args.no_px4, armable=False, tag=tag)
    d.connect()
    try:
        d.preflight()
    except RuntimeError as e:
        print(f"(as a flight this would NOT arm: {e})")
    r = d.check_pole()
    print(f"Pole check from the pad: {'PASS' if r.get('ok') else 'FAIL'} - {r.get('why')}")
    d.flying = True          # watchdog logic on (no motors: armable=False)
    return d


def ground(args):
    d, faults = None, []
    try:
        d = _ground_drone(args, "ground")
        print("\nPROPS OFF. Carry the drone around. Watch: ~30 fps, no JUMP / TRACKING LOST, "
              "BREACH where expected. Ctrl-C to finish.\n")
        in_breach = False
        while True:
            br = d.fence.breach(*d.pose[:3])
            if d.fault:
                is_breach = d.fault.startswith("BREACH")
                if not (is_breach and in_breach):          # one report per breach episode
                    faults.append(d.fault)
                    print(f"\n  (ground test: recorded '{d.fault}', continuing)")
                in_breach = in_breach or is_breach
                d.fault = None
                d.planner.reset(d.pose[:3], d.pose[3])
            if not br:
                in_breach = False
            print(f"\r[ground    ] {d.status_line()}  {'BREACH ' + '; '.join(br) if br else 'OK'}".ljust(160),
                  end="", flush=True)
            time.sleep(0.1)
    except KeyboardInterrupt:
        print(f"\n\nGround test finished. Faults seen: {len(faults)}")
        for f in faults:
            print("  -", f)
    finally:
        if d:
            d.flying = False
            d.close()


def ground_tour(args):
    d, faults, results = None, [], []
    try:
        d = _ground_drone(args, "groundtour")
        d.flying = False     # carrying it past nets/pole is expected here: no breach faults (jumps still caught)
        steps, stations, env = loiter.plan(d.fence, args.tour, 1, args.alt, reverse=getattr(args, "reverse", False))
        loiter.describe(d.fence)
        ascii_map(d.fence, stations)
        for i, st in enumerate(stations):
            print(f"  Station {i + 1} = {station_name(d.fence, st):10s} {where_from_pad(d.fence, st)}")
        print("\nPROPS OFF. Hold the drone with its CAMERA POINTING WHERE YOU WALK (chest height).")
        print("The screen says which way to turn: LEFT / RIGHT / AHEAD. At the station, turn to face")
        print("the pole and hold still - the pole check runs by itself.")
        print("Key: s + Enter = skip to the next station.   Ctrl-C = stop\n")
        import select
        import sys

        def read_key():
            """Non-blocking: returns the last line typed, or None."""
            key = None
            try:
                while select.select([sys.stdin], [], [], 0)[0]:
                    line = sys.stdin.readline()
                    if not line:
                        break
                    key = line.strip().lower()
            except Exception:
                return None
            return key
        for i, st in enumerate(stations):
            name = station_name(d.fence, st)
            label = f"station {i + 1}/{len(stations)} {name}"
            t_ok = None
            arrived = False      # latched: once within 0.35 m, stay "here" until > 0.8 m away
            while True:
                if d.fault:
                    faults.append(d.fault)
                    print(f"\n  (recorded fault '{d.fault}', continuing)")
                    d.fault = None
                    d.planner.reset(d.pose[:3], d.pose[3])
                x, y, _, yaw = d.pose
                dist = math.hypot(st[0] - x, st[1] - y)
                to_station = wrap_deg(math.degrees(math.atan2(st[1] - y, st[0] - x)) - yaw)
                to_pole = wrap_deg(bearing_to(d.fence.pole, (x, y)) - yaw)
                key = read_key()
                if key == "s":
                    print(f"\n  {label}: SKIPPED")
                    results.append((label, {"ok": False, "why": "skipped"}))
                    break
                if dist <= 0.35:
                    arrived = True
                elif dist > 0.8:
                    arrived = False
                if not arrived:
                    t_ok = None
                    if dist > 1.0:
                        msg = f"go to {name}: {dist:4.1f} m, {turn_words(to_station)}"
                    else:     # close in, the direction to a point swings wildly: give a step instead
                        c, sn = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
                        fwd = (st[0] - x) * c + (st[1] - y) * sn
                        right = -(st[0] - x) * sn + (st[1] - y) * c
                        steps = []
                        if abs(fwd) > 0.15:
                            steps.append(f"{abs(fwd):.1f} m {'FORWARD' if fwd > 0 else 'BACK'}")
                        if abs(right) > 0.15:
                            steps.append(f"{abs(right):.1f} m {'RIGHT' if right > 0 else 'LEFT'}")
                        msg = f"{name} is close: step " + " and ".join(steps or ["a little"])
                elif abs(to_pole) > 10:
                    t_ok = None
                    msg = f"HERE. Now face the pole: {turn_words(to_pole)}"
                else:
                    msg = "HERE, facing the pole - hold still..."
                    t_ok = t_ok or time.time()
                    if time.time() - t_ok > 1.2 and d.steady()[0]:
                        r = d.check_pole()
                        results.append((label, r))
                        print(f"\n  {label}: pole check {'PASS' if r.get('ok') else 'FAIL'} - {r.get('why')}")
                        break
                if (dist <= 0.6 and hasattr(d, "find_tower_anywhere")
                        and time.time() - getattr(d, "_last_wide", 0) > 0.7):
                    d._last_wide = time.time()
                    w = d.find_tower_anywhere()
                    det = w.get("det")
                    seen = (f"camera sees a tower {turn_words(det['rel_deg'])} at {det['depth']:.1f} m"
                            if det else "camera sees NO tower in view")
                    exp_dir = turn_words(w["rel_deg"]) if abs(w["rel_deg"]) < 170 else "BEHIND you"
                    print(f"\n  [camera check] {seen} | map says the pole is {exp_dir} "
                          f"at {max(0.0, w['dist'] - cfg.POLE_HALF_WIDTH_M):.1f} m")
                print(f"\r[{label}] {d.status_line()}  {msg}".ljust(180), end="", flush=True)
                time.sleep(0.1)
        print("\n\nTour complete.")
    except KeyboardInterrupt:
        print("\n\nStopped.")
    finally:
        checked = [r for _, r in results if r.get("why") != "skipped"]
        print(f"Pole checks: {sum(1 for r in checked if r.get('ok'))}/{len(checked)} passed "
              f"({len(results) - len(checked)} skipped); "
              f"faults: {len(faults)}")
        for f in faults:
            print("  -", f)
        if d:
            d.flying = False
            d.close()


# ------------------------------------------------------------ flights

def scan_plan(d, alt):
    z = d.ground_z() - alt
    home = (d.fence.pad["x"], d.fence.pad["y"], z)
    b = bearing_to(d.fence.pole, home[:2])
    return [Turn(home, d.fence.pad["yaw"], b, cfg.SCAN_TURN_DPS),
            "gate",
            Turn(home, b, wrap_deg(b + 180), cfg.SCAN_TURN_DPS, direction=+1),
            Turn(home, wrap_deg(b + 180), b, cfg.SCAN_TURN_DPS, direction=+1),
            "gate"]


def point_at_targets(d, ts, seconds):
    """Hover in place and keep the camera on the tracked target: yaw only, position fixed.
    Target lost > 3 s -> turn back to the starting heading."""
    hx, hy, hz = d.planner.pos
    home_yaw = d.planner.yaw
    goal_yaw = home_yaw
    lead_s = 0.15                       # aim slightly ahead: detection lag
    print(f"\nPOINT: hovering at ({hx:+.2f},{hy:+.2f}) for {seconds:.0f} s, turning to face the target.")
    t_end = time.time() + seconds
    last_seen = time.time()
    last_note = 0.0
    ts.measuring = True                 # tracking-latency stats count from here (not the READY prompt / climb)
    try:
        _point_loop(d, ts, t_end, hx, hy, hz, home_yaw, goal_yaw, lead_s, last_seen, last_note)
    finally:
        ts.measuring = False


def _point_loop(d, ts, t_end, hx, hy, hz, home_yaw, goal_yaw, lead_s, last_seen, last_note):
    while time.time() < t_end:
        now = ts.update()
        x, y, z, yaw = d.pose
        tr = ts.tracker.best(now, (x, y, z))
        if tr is not None:
            p = tr.pos_at(now + lead_s)
            if math.hypot(p[0] - x, p[1] - y) > 0.5:          # too close = bearing meaningless
                want = math.degrees(math.atan2(p[1] - y, p[0] - x))
                if abs(wrap_deg(want - goal_yaw)) > 3.0:        # small deadband: no jitter
                    goal_yaw = want
                    d.planner.go_to((hx, hy, hz), yaw=goal_yaw)
            last_seen = now
            if now - last_note > 1.0:
                s = tr.summary(now)
                print(f"\n  target #{s['id']} at ({s['pos'][0]:+.2f},{s['pos'][1]:+.2f}) "
                      f"{s['range']:.1f} m [{s['how']}] speed {s['speed']:.2f} m/s -> yaw {goal_yaw:+.0f}")
                last_note = now
        elif now - last_seen > 3.0 and abs(wrap_deg(goal_yaw - home_yaw)) > 3.0:
            goal_yaw = home_yaw
            d.planner.go_to((hx, hy, hz), yaw=goal_yaw)
            print("\n  target lost > 3 s: back to the starting heading")
        d._tick("point", wake=ts.det.new_result)


# ------------------------------------------------------------ follow

FOLLOW_STANDOFF = getattr(cfg, "FOLLOW_STANDOFF_M", 3.0)    # keep this far from the target
FOLLOW_V = getattr(cfg, "FOLLOW_V", 0.3)                     # m/s cap while following
FOLLOW_A = getattr(cfg, "FOLLOW_A", 0.3)                     # m/s^2 cap while following
FOLLOW_LEASH = getattr(cfg, "FOLLOW_LEASH_M", 2.5)           # never further than this from the start point
FOLLOW_DEADBAND = getattr(cfg, "FOLLOW_DEADBAND_M", 0.2)     # ignore goal changes smaller than this
FOLLOW_LOST_HOLD = getattr(cfg, "FOLLOW_LOST_HOLD_S", 2.0)   # target lost: hold this long...
FOLLOW_LOST_HOME = getattr(cfg, "FOLLOW_LOST_HOME_S", 5.0)   # ...then go back to the start point
FOLLOW_VEL_HITS = 8                                          # trust a track's velocity after this many hits
FOLLOW_MAX_RANGE = getattr(cfg, "FOLLOW_MAX_RANGE_M", 8.0)   # ignore tracks further than this (far false hits)


FOLLOW_MIN_ALT = getattr(cfg, "FOLLOW_MIN_ALT_M", 0.35)     # ignore things sitting on the floor
PATROL_R = getattr(cfg, "PATROL_R_M", getattr(cfg, "INNER_STATION_R_M", 4.25))   # ring around the pole
PATROL_V = getattr(cfg, "PATROL_V", 0.35)                    # m/s along the ring
PATROL_LOOK = 0.8                                            # m: aim this far ahead along the ring


def followable(tr, now, x, y, fence):
    """Only chase what is flying, inside the net and within FOLLOW_MAX_RANGE of us."""
    p = tr.pos_at(now)
    if math.hypot(p[0] - x, p[1] - y) > FOLLOW_MAX_RANGE:
        return False
    if fence.altitude(p[2]) < FOLLOW_MIN_ALT:
        return False
    return tr.summary(now).get("zone") != "OUTSIDE"


def ring_goal(fence, me, direction, z):
    """Next point on the patrol ring around the pole, PATROL_LOOK ahead of us in
    `direction` (+1 / -1), and the heading that looks straight out from the pole.
    Returns (gx, gy, yaw_out, angle_of_us)."""
    px, py = fence.pole
    ang = math.atan2(me[1] - py, me[0] - px)
    ga = ang + direction * PATROL_LOOK / PATROL_R
    gx, gy = px + PATROL_R * math.cos(ga), py + PATROL_R * math.sin(ga)
    gx, gy, _z, _c = fence.clamp(gx, gy, z)
    return gx, gy, math.degrees(ga), ang


def ring_dir(fence, me, toward):
    """+1 / -1: the shorter way round the pole from `me` to the bearing of `toward`."""
    px, py = fence.pole
    a = math.atan2(me[1] - py, me[0] - px)
    b = math.atan2(toward[1] - py, toward[0] - px)
    return 1 if math.remainder(b - a, 2 * math.pi) >= 0 else -1


def ring_home(d, timeout=90.0):
    """If the straight line home passes the pole, go round on the ring first."""
    px, py = d.fence.pole
    x, y, z = d.planner.pos
    hx, hy = d.home[0], d.home[1]
    # closest approach of the segment (x,y)->(hx,hy) to the pole
    sx, sy = hx - x, hy - y
    L2 = sx * sx + sy * sy
    t = 0.0 if L2 < 1e-6 else max(0.0, min(1.0, ((px - x) * sx + (py - y) * sy) / L2))
    if math.hypot(x + t * sx - px, y + t * sy - py) > d.fence.pole_keepout + 0.5:
        return
    print("\nGoing home round the pole on the ring (not through the keep-out).")
    direction = ring_dir(d.fence, (x, y), (hx, hy))
    home_ang = math.atan2(hy - py, hx - px)
    goal, end = None, time.time() + timeout
    while time.time() < end:
        x, y, _, _ = d.pose
        gx, gy, yaw_out, ang = ring_goal(d.fence, (x, y), direction, z)
        if abs(math.remainder(home_ang - ang, 2 * math.pi)) < PATROL_LOOK / PATROL_R:
            return
        if goal is None or math.hypot(gx - goal[0], gy - goal[1]) > 0.15:
            goal = (gx, gy)
            d.planner.go_to((gx, gy, z), yaw=yaw_out, vmax=PATROL_V)
        d._tick("ring home")


FOLLOW_FRESH_S = 0.4        # a track not seen for longer than this is "coasting"
FOLLOW_MAX_COAST_S = 0.3    # never extrapolate further than this past the last detection
FOLLOW_MAX_PRED_V = 1.0     # m/s cap on the velocity used for prediction (range noise spikes it)
FOLLOW_LEAD_S = 0.3                                          # aim this far ahead (detection lag)
GUARD_MARGIN = getattr(cfg, "POLE_GUARD_MARGIN_M", 0.25)    # follow goals stay this far clear of pole / soft net line
POLE_GUARD = cfg.POLE_KEEPOUT_M + GUARD_MARGIN               # (pole circle radius incl. the margin)
SIDESTEP_M = getattr(cfg, "FOLLOW_SIDESTEP_M", 3.0)          # blocked: slide at most this far along the obstacle (0 = off)
SIDESTEP_EARLY_M = 0.5                                       # start when the attacker is inside standoff + this...
SIDESTEP_LOOKAHEAD_S = 2.0
SIDESTEP_LOOKAHEAD_MAX_M = 1.0                               # ...but never plan more than this extra back-off                                   # ...or will be within this time at its closing speed
SIDESTEP_MIN_M = 0.3                                         # a side that can't move this far is a dead end
SIDESTEP_RELEASE_M = 0.3                                     # sidestep ends this far beyond the standoff
DODGE_M = getattr(cfg, "FOLLOW_DODGE_M", 0.4)               # height change to get clear of a close attacker
DODGE_RELEASE_M = 0.3                                        # ...undone once it is this much beyond the standoff
FOLLOW_FLOOR_M = getattr(cfg, "FOLLOW_FLOOR_M", 0.6)        # never dodge below this height above the pad


_KO_CACHE = {}


def _keepout(fence):
    """The fence's KeepOut (pole circle + soft net line), built once per fence."""
    k = _KO_CACHE.get(id(fence))
    if k is None:
        from core.fence import KeepOut
        k = _KO_CACHE[id(fence)] = KeepOut.from_fence(fence)
    return k


def follow_goal(fence, home, me, target, keepout=None):
    """Where to be: FOLLOW_STANDOFF short of the target on the line from us to it,
    pulled inside the leash circle around `home`, then inside the fence and outside the pole
    (+ the planner's margin, so the planner doesn't have to move it again).
    Returns (gx, gy, notes)."""
    keepout = keepout or _keepout(fence)
    dx, dy = target[0] - me[0], target[1] - me[1]
    dist = math.hypot(dx, dy)
    if dist < 0.3:
        return me[0], me[1], ["target on top of us: hold"]
    ux, uy = dx / dist, dy / dist
    gx, gy = target[0] - FOLLOW_STANDOFF * ux, target[1] - FOLLOW_STANDOFF * uy
    notes = []
    if dist < FOLLOW_STANDOFF:
        notes.append(f"too close ({dist:.1f} m): backing off")
    lx, ly = gx - home[0], gy - home[1]
    ld = math.hypot(lx, ly)
    if ld > FOLLOW_LEASH:
        gx, gy = home[0] + lx * FOLLOW_LEASH / ld, home[1] + ly * FOLLOW_LEASH / ld
        notes.append("leash")
    want = (gx, gy)
    kinds = {k for d, _nx, _ny, k in keepout.constraints(gx, gy) if d < GUARD_MARGIN - 1e-9}
    cx, cy = keepout.project(gx, gy, GUARD_MARGIN)
    if "net" in kinds:
        notes.append("fence")
    if "pole" in kinds:
        notes.append("pole")
    if dist < FOLLOW_STANDOFF and math.hypot(cx - want[0], cy - want[1]) > 0.3:
        notes.append("blocked")             # can't back off as far as we want: fence / pole in the way
    return cx, cy, notes


def _walk_along(keepout, me, s, fut, need):
    """Walk along the nearest obstacle from `me` in direction s (+1 = CCW in x/y), 0.25 m at a time, up
    to SIDESTEP_M; stop at the first point that is `need` from `fut`. Returns (x, y, path_len, ok)."""
    x, y, walked = me[0], me[1], 0.0
    while walked < SIDESTEP_M - 1e-9:
        _d, nx, ny, _k = keepout.clearance(x, y)
        x2, y2 = keepout.project(x + s * 0.25 * -ny, y + s * 0.25 * nx, GUARD_MARGIN)
        step = math.hypot(x2 - x, y2 - y)
        if step < 0.05:                     # stuck: corner / dead end
            break
        x, y, walked = x2, y2, walked + step
        if math.hypot(x - fut[0], y - fut[1]) >= need:
            return x, y, walked, True
    return x, y, walked, False


def sidestep(keepout, me, target, tvel, side, dist, notes):
    """Backing off is blocked (pole / net behind us) and the attacker is close: slide ALONG the obstacle
    instead of standing still. Returns (goal or None, side); side in {-1, 0, +1} (0 = not sidestepping).
      - starts when the attacker is inside standoff + SIDESTEP_EARLY_M (+ up to SIDESTEP_LOOKAHEAD_MAX_M
        more if it is closing fast) and backing straight away to that distance would be cut short by the
        pole / net by more than 0.3 m
      - goal: the nearest point along the obstacle that is a standoff from where the attacker will be
        in 1 s (it walks round the pole / along the net, turning corners), at most SIDESTEP_M away
      - picks the side that gets clear soonest (dead ends - a net corner - lose); keeps that side
        unless it becomes a dead end (no flip-flopping)
      - ends once the attacker is SIDESTEP_RELEASE_M beyond the start distance and no longer closing
        (or the target is lost)"""
    if SIDESTEP_M <= 0:
        return None, 0
    if dist < 1e-6:
        return None, side
    ux, uy = (me[0] - target[0]) / dist, (me[1] - target[1]) / dist
    closing = max(0.0, tvel[0] * ux + tvel[1] * uy)                          # attacker speed toward us
    ahead = min(closing * SIDESTEP_LOOKAHEAD_S, SIDESTEP_LOOKAHEAD_MAX_M)      # extra back-off it will need
    start_r = FOLLOW_STANDOFF + SIDESTEP_EARLY_M + ahead                     # start inside this...
    if side != 0:
        # ...end only well outside it, and only once it has stopped coming (F05: started at 3.5 m,
        # ended at 2.3 m -> on/off every tick)
        if dist > FOLLOW_STANDOFF + SIDESTEP_EARLY_M + SIDESTEP_RELEASE_M and closing < 0.2:
            return None, 0
    else:
        if dist >= start_r:
            return None, 0
        want = start_r - dist                                                 # how far we'd back off
        bx, by = me[0] + ux * want, me[1] + uy * want
        px, py = keepout.project(bx, by, GUARD_MARGIN)
        if math.hypot(px - bx, py - by) <= 0.3:
            return None, 0                  # backing off works: no sidestep
    fut = (target[0] + tvel[0], target[1] + tvel[1])
    need = FOLLOW_STANDOFF + 0.2
    c = {s_: _walk_along(keepout, me, s_, fut, need) for s_ in (-1, 1)}

    def alive(s_):
        return c[s_][3] or c[s_][2] >= SIDESTEP_MIN_M          # gets clear, or can at least move

    def score(s_):
        x, y, walked, ok = c[s_]
        return (alive(s_), ok, -walked if ok else math.hypot(x - fut[0], y - fut[1]))
    if side == 0 or not alive(side):
        side = max((-1, 1), key=score)
    x, y, _w, _ok = c[side]
    return (x, y), side


def follow_decide(fence, keepout, home, me, p, tvel, side):
    """One follow decision (shared by the flight loop and the ground tests).
    me = our (x, y); p = predicted attacker (x, y, z); tvel = attacker (vx, vy).
    Returns (gx, gy, notes, side)."""
    gx, gy, notes = follow_goal(fence, home, me, p, keepout)
    tdist = math.hypot(p[0] - me[0], p[1] - me[1])
    g, new_side = sidestep(keepout, me, p, tvel, side, tdist, notes)
    if g is not None:
        gx, gy = g
        if not any(n in notes for n in ("pole", "fence")):     # boxed in by what's coming, not yet reached
            _d, _nx, _ny, kind = keepout.clearance(*me)
            notes.append(("fence" if kind == "net" else kind) + " ahead")
        notes.append("sidestep")            # the loop shows it as a room direction, fixed at the start
    return gx, gy, notes, new_side


def sidestep_words(keepout, me, g):
    """Room words for a sidestep that is starting: e.g. 'EAST along the south net' / 'NORTH round the pole'.
    Map frame (N = +x, E = +y), so it names the room, not the drone's left/right."""
    from core.fence import compass
    what = keepout.nearest_name(*me)
    way = compass(g[0] - me[0], g[1] - me[1]).upper()
    return f"{way} round the pole" if what == "pole" else f"{way} along the {what}"


def show_notes(notes, keepout, me, goal, side_txt=""):
    """Internal note tokens -> what the pilot reads: 'fence' -> 'south net', 'fence ahead' -> 'south net ahead',
    'sidestep' -> 'sidestep EAST along the south net' (the words fixed when the sidestep started)."""
    out = []
    for n in notes:
        if n == "fence":
            out.append(keepout.net_name(*goal) or n)
        elif n == "fence ahead":
            out.append((keepout.net_name(*me) or "net") + " ahead")
        elif n == "sidestep":
            out.append("sidestep " + side_txt if side_txt else n)
        else:
            out.append(n)
    return out


def side_word(me, p, g):
    """'left' / 'right' as seen by the drone looking at the attacker (studio frame: x fwd, y right, z down)."""
    fx, fy = p[0] - me[0], p[1] - me[1]
    return "left" if (g[0] - me[0]) * fy - (g[1] - me[1]) * fx > 0 else "right"


def dodge_alt(fence, hz, target_z, dodge, dist, notes):
    """Height change when a close attacker has us boxed in against the pole / fence.
    Returns (z_setpoint, dodge) with dodge in {-1, 0, +1} (+1 = up). Starts only when backing off
    is blocked, keeps its direction, ends once the attacker is back beyond the standoff (+ margin).
    Hold / patrol always fly at hz, so a lost target also ends it. FOLLOW_DODGE_M = 0 turns it off."""
    if DODGE_M <= 0:
        return hz, 0
    if dodge == 0 and "blocked" in notes:
        ours, theirs = fence.altitude(hz), fence.altitude(target_z)
        dodge = -1 if theirs >= ours else +1          # go the other way from the attacker
    elif dodge != 0 and dist > FOLLOW_STANDOFF + DODGE_RELEASE_M:
        dodge = 0
    alt = fence.altitude(hz) + dodge * DODGE_M
    alt = max(FOLLOW_FLOOR_M, min(cfg.ALT_MAX_M, alt))
    return fence.pad["z"] - alt, dodge


def follow_targets(d, ts, seconds, dry=False, light=None):
    """Follow the tracked target. dry=True: compute and print goals only (drone unarmed)."""
    hx, hy, hz = d.planner.pos if not dry else (d.pose[0], d.pose[1], d.pose[2])
    home = (hx, hy, hz)
    goal = (hx, hy)
    goal_yaw = d.planner.yaw if not dry else d.pose[3]
    sent_yaw = goal_yaw
    old = (d.planner.vmax, d.planner.amax)
    if not dry:
        d.planner.vmax, d.planner.amax = FOLLOW_V, FOLLOW_A
    print(f"\nFOLLOW{' (DRY RUN - not moving)' if dry else ''}: start ({hx:+.2f},{hy:+.2f}), standoff "
          f"{FOLLOW_STANDOFF} m, leash {FOLLOW_LEASH} m, max {FOLLOW_V} m/s, {seconds:.0f} s")
    t_end = time.time() + seconds
    last_seen, last_note, target_id = time.time(), 0.0, None
    state, last_p, ring = "search", None, 1
    dodge, goal_z, side, side_txt = 0, hz, 0, ""
    ts.measuring = True                 # tracking-latency stats count from here (not the READY prompt / climb)
    try:
        while time.time() < t_end:
            now = ts.update()
            x, y, z, yaw = d.pose
            # stick with the same target while it is fresh; drop a coasting one if another
            # confirmed track is actually being seen; otherwise the nearest confirmed one
            conf = [t for t in ts.tracker.tracks if t.confirmed and followable(t, now, x, y, d.fence)]
            fresh = [t for t in conf if now - t.last_seen <= FOLLOW_FRESH_S]
            tr = next((t for t in conf if t.id == target_id), None)
            if tr is None or (now - tr.last_seen > FOLLOW_FRESH_S and fresh):
                pool = fresh or conf
                tr = min(pool, key=lambda t: math.hypot(t.pos_at(now)[0] - x, t.pos_at(now)[1] - y)) \
                    if pool else None
            if tr is not None and now - tr.last_seen <= FOLLOW_FRESH_S:
                last_seen = now                     # "lost" timer counts from the last real sighting
            if tr is not None:
                target_id, state = tr.id, "follow"
                # predict at most FOLLOW_MAX_COAST_S past the last detection, and with a capped speed
                t_pred = min(now + (FOLLOW_LEAD_S if tr.hits >= FOLLOW_VEL_HITS else 0.0),
                             tr.last_seen + FOLLOW_MAX_COAST_S)
                v = tr.x[3:6].copy()
                sp = math.hypot(v[0], v[1])
                if sp > FOLLOW_MAX_PRED_V:
                    v[0:2] *= FOLLOW_MAX_PRED_V / sp
                p = tr.x[0:3] + v * max(0.0, t_pred - tr.t)
                last_p = (float(p[0]), float(p[1]))
                gx, gy, notes, new_side = follow_decide(d.fence, d.planner.keepout, home, (x, y), p,
                                                        (float(v[0]), float(v[1])), side)
                if new_side != side:
                    if new_side and not side:
                        side_txt = sidestep_words(d.planner.keepout, (x, y), (gx, gy))
                    boxed = show_notes([n for n in notes if n in ('pole', 'fence', 'pole ahead', 'fence ahead')],
                                       d.planner.keepout, (x, y), (gx, gy))
                    print(f"\n  {'sidestep ' + side_txt if new_side else 'sidestep over'}"
                          f": attacker {math.hypot(p[0] - x, p[1] - y):.1f} m away"
                          f"{', boxed in by ' + '/'.join(boxed) if new_side else ''}")
                    side = new_side
                tdist = math.hypot(p[0] - x, p[1] - y)
                gz, new_dodge = dodge_alt(d.fence, hz, float(p[2]), dodge, tdist, notes)
                if new_dodge != dodge:
                    print(f"\n  {'dodge ' + ('UP' if new_dodge > 0 else 'DOWN') if new_dodge else 'dodge over'}"
                          f": attacker {tdist:.1f} m away{', boxed in by ' + '/'.join(show_notes([n for n in notes if n in ('pole', 'fence')], d.planner.keepout, (x, y), (gx, gy))) if new_dodge else ''}"
                          f" -> height {d.fence.altitude(gz):.2f} m")
                    dodge = new_dodge
                if dodge:
                    notes.append("dodge " + ("up" if dodge > 0 else "down"))
                if not dry and d.planner.guard_hits:
                    notes.append("GUARD braking: " + "/".join(sorted(set(d.planner.guard_hits))))
                if tdist > 0.5:
                    goal_yaw = math.degrees(math.atan2(p[1] - y, p[0] - x))
                if (math.hypot(gx - goal[0], gy - goal[1]) > FOLLOW_DEADBAND or abs(gz - goal_z) > 0.05
                        or abs(wrap_deg(goal_yaw - sent_yaw)) > 3.0):
                    goal, goal_z, sent_yaw = (gx, gy), gz, goal_yaw
                    if not dry:
                        d.planner.go_to((gx, gy, gz), yaw=goal_yaw, vmax=FOLLOW_V)
                if now - last_note > 1.0:
                    s = tr.summary(now)
                    print(f"\n  target #{s['id']} at ({p[0]:+.2f},{p[1]:+.2f}) "
                          f"{math.hypot(p[0] - x, p[1] - y):.1f} m away, {s['speed']:.2f} m/s, {s['zone']}"
                          f" -> {'would go' if dry else 'go'} to ({gx:+.2f},{gy:+.2f}) yaw {goal_yaw:+.0f}"
                          f"{'  [' + ', '.join(show_notes(notes, d.planner.keepout, (x, y), (gx, gy), side_txt)) + ']' if notes else ''}")
                    last_note = now
            else:
                lost = now - last_seen
                if state == "follow" and lost > FOLLOW_LOST_HOLD:
                    state = "hold"
                    goal, goal_z = (x, y), hz
                    if side:
                        print("\n  sidestep over: target lost")
                        side = 0
                    if dodge:
                        print("\n  dodge over: target lost, back to the normal height")
                        dodge = 0
                    if not dry:
                        d.planner.go_to((x, y, hz), yaw=goal_yaw, vmax=FOLLOW_V)
                    print(f"\n  target lost {lost:.1f} s: holding here")
                if state != "patrol" and lost > FOLLOW_LOST_HOME:
                    state = "patrol"
                    ring = ring_dir(d.fence, (x, y), last_p) if last_p else 1
                    print(f"\n  nothing seen for {lost:.0f} s: patrolling the ring round the pole "
                          f"({'counter-' if ring < 0 else ''}clockwise), facing out")
                if state == "patrol":
                    gx, gy, yaw_out, _a = ring_goal(d.fence, (x, y), ring, hz)
                    if (math.hypot(gx - goal[0], gy - goal[1]) > 0.15
                            or abs(wrap_deg(yaw_out - sent_yaw)) > 3.0):
                        goal, sent_yaw, goal_yaw = (gx, gy), yaw_out, yaw_out
                        if not dry:
                            d.planner.go_to((gx, gy, hz), yaw=yaw_out, vmax=PATROL_V)
            if light is not None:
                light.activity("follow" if state == "follow" else "patrol")
            if dry:
                print(f"\r[follow dry] {d.status_line()}  {state}".ljust(150), end="", flush=True)
                ts.det.new_result.wait(0.1)
                ts.det.new_result.clear()
            else:
                d._tick("follow", wake=ts.det.new_result)
    finally:
        ts.measuring = False
        if not dry:
            d.planner.vmax, d.planner.amax = old


def follow_dry(args):
    """Props off, unarmed: run the detector + follow logic and print where it WOULD fly."""
    d = ts = None
    try:
        d = StudioDrone(use_px4=not args.no_px4, armable=False, tag="followdry")
        from core.target_tracker import TargetSystem
        log = os.path.join(cfg.LOG_DIR, time.strftime("targets_%Y%m%d_%H%M%S.log"))
        print(f"Loading the detector ({os.path.basename(args.model)}) before the PX4 link starts ...")
        ts = TargetSystem(os.path.expanduser(args.model), rate=args.det_rate, log_path=log)
        ts.preload()                       # one-time load/GC pauses happen before any pose is streamed
        d.connect()
        try:
            d.preflight()
        except RuntimeError as e:
            print(f"(as a flight this would NOT arm: {e})")
        d.zed = ts.attach(d.zed)
        follow_targets(d, ts, args.hold if args.hold != 15.0 else 120.0, dry=True)
        print("\n\nDry run finished.")
    except KeyboardInterrupt:
        print("\n\nStopped.")
    finally:
        if ts:
            ts.close()
        if d:
            d.close()


def fly(args):
    light = StatusLight()               # blink(1): green / amber countdown / red going home
    d = StudioDrone(tag=args.cmd if args.cmd != "loiter" else f"loiter_{args.tour}")
    try:
        steps = None
        if args.cmd == "loiter":
            steps, stations, env = loiter.plan(d.fence, args.tour, args.rounds, args.alt, reverse=getattr(args, "reverse", False))
            loiter.describe(d.fence)
            t = sum(s[1].duration for s in steps)
            print(f"Station turns: {'ON' if cfg.STATION_TURNS else 'OFF'}")
            print(f"Plan: tour '{args.tour}', {len(stations)} station visits, ~{t / 60:.1f} min + gates")
        if args.cmd == "follow" and d.half:
            raise RuntimeError(f"follow patrols the ring round the pole - not allowed with HALF {d.half.side}")
        ts = None
        if args.cmd in ("point", "follow"):
            if not args.model or not os.path.exists(os.path.expanduser(args.model)):
                raise RuntimeError("point needs --model PATH (or TARGET_MODEL in studio_config.py)")
            from core.target_tracker import TargetSystem
            log = os.path.join(cfg.LOG_DIR, time.strftime("targets_%Y%m%d_%H%M%S.log"))
            print(f"Loading the detector ({os.path.basename(args.model)}) before the PX4 link starts ...")
            ts = TargetSystem(os.path.expanduser(args.model), rate=args.det_rate, log_path=log)
            ts.preload()                       # one-time load/GC pauses happen before any pose is streamed
        d.connect()
        d.preflight()
        if ts is not None:
            d.zed = ts.attach(d.zed)          # camera loop now feeds the detector (never waits for it)
            t_end = time.time() + 5
            while time.time() < t_end:
                ts.update()
                d._tick("detector")
            print(f"\nDetector running ({ts.det.infer_ms:.0f} ms per frame), tracking {d.fps:.0f} fps. Log: {log}")
            if d.fps < cfg.MIN_FPS:
                raise RuntimeError(f"tracking only {d.fps:.0f} fps with the detector on - not taking off")
        if args.cmd in ("scan", "loiter"):
            r = d.check_pole()
            print(f"Pole check from the pad: {'PASS' if r.get('ok') else 'FAIL'} - {r.get('why')}")
            if not r.get("ok"):
                raise RuntimeError("pole check failed on the pad - not taking off")
        input(f"\nREADY: {args.cmd}{' ' + args.tour if args.cmd == 'loiter' else ''}. Pilot on the RC, "
              f"area clear. Press Enter to ARM AND TAKE OFF (Ctrl-C to cancel)... ")
        d.takeoff(args.alt)
        timed = args.hold if args.hold != 15.0 or args.cmd == "hover" else 60.0
        light.set("patrol" if args.cmd == "follow" else "go")
        if args.cmd in ("hover", "point", "follow"):
            light.countdown(timed)      # activity colour, then amber beeps for the last 10%
        if args.cmd == "hover":
            d.wait(args.hold, "hover")
        elif args.cmd == "scan":
            for item in scan_plan(d, args.alt):
                if item == "gate":
                    loiter.gate(d, "scan")
                else:
                    d.planner.play(item)
                    d.wait_done(item.duration * 1.5 + 10, "scan")
        elif args.cmd == "loiter":
            # re-plan at the height reference measured at arming (same legs, z from home)
            steps, _st, _env = loiter.plan(d.fence, args.tour, args.rounds, args.alt,
                                           reverse=getattr(args, "reverse", False), ground_z=d.ground_z())
            loiter.fly_plan(d, steps)
        elif args.cmd == "point":
            point_at_targets(d, ts, timed)
            ts.close()
        elif args.cmd == "follow":
            follow_targets(d, ts, timed, light=light)
            ts.close()
        light.set("home")
        if args.cmd == "follow":
            ring_home(d)
        d.return_home()
        d.wait(2.0, "hold")
        d.land()
    except PilotOverride as e:
        light.set("off")
        d.commanding = False
        d.flying = False
        print(f"\nPILOT OVERRIDE ({e}): script stopped commanding. Pilot has control.")
        print("Vision is STILL streaming to PX4. It stops once the drone is landed and disarmed.")
        try:
            d.wait_disarmed(timeout=900.0, label="pilot")
        except KeyboardInterrupt:
            pass
    except FlightAbort as e:
        light.set("home")
        d.abort_land(str(e))
    except KeyboardInterrupt:
        light.set("home")
        print("\nCtrl-C: landing. (Ctrl-C again = KILL MOTORS)")
        try:
            if _needs_landing(d):
                d.abort_land("operator Ctrl-C")
        except KeyboardInterrupt:
            d.kill()
    except Exception as e:
        light.set("home")
        print(f"\nERROR: {e}")
        if _needs_landing(d):
            d.abort_land(f"error: {e}")
    finally:
        light.close()
        if getattr(d, "running", False):
            d.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["ground", "ground-tour", "hover", "scan", "loiter", "point", "follow"])
    ap.add_argument("--dry", action="store_true", help="follow: props off, unarmed - print where it WOULD fly")
    ap.add_argument("--model", default=getattr(cfg, "TARGET_MODEL", None),
                    help="point: detector model (.engine/.pt). Default: TARGET_MODEL in studio_config.py")
    ap.add_argument("--det-rate", type=float, default=8.0, help="point: detections per second")
    ap.add_argument("--tour", choices=["station", "inner", "outer", "all", "half", "half-end", "half-meet"], default="station")
    ap.add_argument("--alt", type=float, default=cfg.TAKEOFF_ALT_M)
    ap.add_argument("--hold", type=float, default=15.0)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--no-px4", action="store_true")
    ap.add_argument("--reverse", action="store_true", help="loiter: go round the pole the other way")
    ap.add_argument("--quick", action="store_true", help="logbook: skip the questions (reuse names)")
    ap.add_argument("--no-log", action="store_true", help="don't file this run in the logbook")
    ap.add_argument("--start", choices=["pad", "map"], default=cfg.START_MODE,
                    help="pad = map-free start from the surveyed pad constant (paper flights); "
                         "map = relocalize in studio.area (frozen Dec 10 baseline, ablation)")
    ap.add_argument("--campaign", default="",
                    help="data campaign tag for the run registry, e.g. cert / mapstart / shakedown")
    args = ap.parse_args()
    cfg.set_start_mode(args.start)          # before anything loads the fence
    if not 0.5 <= args.alt <= cfg.ALT_MAX_M:
        sys.exit(f"--alt must be between 0.5 and {cfg.ALT_MAX_M} m")
    if args.cmd not in ("ground", "ground-tour") and args.no_px4 and not (args.cmd == "follow" and args.dry):
        sys.exit("--no-px4 is only for the ground modes")
    print(__doc__)

    book = None
    if not args.no_log:
        from core.flight_logbook import Logbook
        kind = args.cmd + (f"-{args.tour}" if args.cmd == "loiter" else "") + ("-rev" if getattr(args, "reverse", False) else "") + ("-dry" if getattr(args, "dry", False) else "") + ("-mapstart" if args.start == "map" else "")
        book = Logbook(kind, args)
        book.ask_before(quick=args.quick)
    outcome = "ok"
    try:
        if args.cmd == "ground":
            ground(args)
        elif args.cmd == "ground-tour":
            ground_tour(args)
        elif args.cmd == "follow" and args.dry:
            if not args.model:
                sys.exit("follow needs --model PATH (or TARGET_MODEL in studio_config.py)")
            follow_dry(args)
        else:
            fly(args)
    except KeyboardInterrupt:
        outcome = "stopped (Ctrl-C)"
    except SystemExit as e:
        outcome = f"exit: {e}"
        raise
    except Exception as e:
        outcome = f"error: {e}"
        raise
    finally:
        if book is not None:
            try:
                from analysis.flight_report import summarize
                import glob
                if outcome == "ok":
                    newest = [p for p in glob.glob(os.path.join(cfg.LOG_DIR, "*.csv"))
                              if os.path.getmtime(p) >= book.t_start - 1 and not p.endswith("index.csv")]
                    if newest:
                        f = summarize(max(newest, key=os.path.getmtime)).get("faults") or []
                        if f:
                            outcome = "fault: " + f[0]
                book.finish(outcome)
            except Exception as e:
                print(f"(logbook failed: {e})")


if __name__ == "__main__":
    main()
