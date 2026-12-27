#!/usr/bin/env python3
"""Station loiter ("guard") mode.

Geometry (option A): every planned path stays PATH_BUFFER_M (1.5 m) away from
every BREACH line - i.e. >= NET_HARD + 1.5 m inside the taught line and
>= POLE_HARD + 1.5 m from the pole center. The fence clamp stays underneath
as a backstop the drone should never touch.

Stations: 4 inner (on the pole's diagonals, INNER_STATION_R_M from its center)
and 4 outer (the envelope's corners, pulled in OUTER_STATION_INSET_M).

Motion: each leg is a curve (arc around the pole, or a straight line) flown
with a raised-cosine S-curve speed profile: acceleration ramps on and off
smoothly, and braking takes BRAKE_STRETCH x longer than speeding up - it starts
early and glides in. Speed also drops in tight curves (ALAT_MAX).

At each station: settle, a quarter-turn look-around ending FACING THE POLE,
then a confidence gate before moving on:
  - steady: pose spread < GATE_STEADY_M over GATE_STEADY_S
  - tracking: drone within GATE_TRACK_ERR_M of the commanded point
  - pole check: the depth image shows the pole exactly where the pose says
    it should be (independent of the tracking itself)
If the gate keeps failing for GATE_RETRY_S -> abort: hold, land straight down.

Offline self-test against your fence (no camera, no PX4):
    ./run loiter --selftest
"""
import math
import sys

from core import studio_config as cfg
from core.fence import Fence, closest_on_boundary, contains, offset_inward, wrap_deg
from core.halves import Half


# ---------------------------------------------------------------- envelope

class Envelope:
    def __init__(self, fence, buffer=cfg.PATH_BUFFER_M):
        self.fence = fence
        self.poly = offset_inward(fence.net, cfg.NET_HARD_MARGIN_M + buffer)
        self.pole = tuple(fence.pole)
        self.pole_r = cfg.POLE_HARD_M + buffer
        self.alt_max = cfg.ALT_HARD_M - buffer

    def inside(self, x, y, eps=1e-6):
        return contains(self.poly, (x, y), eps) and math.dist((x, y), self.pole) >= self.pole_r - eps

    def clearance(self, x, y):
        _, d_edge = closest_on_boundary(self.poly, (x, y))
        if not contains(self.poly, (x, y)):
            d_edge = -d_edge
        return min(d_edge, math.dist((x, y), self.pole) - self.pole_r)


def make_stations(env, r_in=cfg.INNER_STATION_R_M, inset=cfg.OUTER_STATION_INSET_M):
    """Returns (inner, outer): lists of (x, y), sorted by angle around the pole
    (counter-clockwise in the x-fwd / y-right frame), inner[k] and outer[k]
    on the same diagonal."""
    px, py = env.pole
    pairs = []
    for c in env.poly:
        dx, dy = c[0] - px, c[1] - py
        d = math.hypot(dx, dy)
        ux, uy = dx / d, dy / d
        outer = (c[0] - ux * inset * math.sqrt(2), c[1] - uy * inset * math.sqrt(2))
        inner = (px + ux * r_in, py + uy * r_in)
        pairs.append((math.atan2(dy, dx), inner, outer))
    pairs.sort()
    return [p[1] for p in pairs], [p[2] for p in pairs]


# ---------------------------------------------------------------- paths

def _smoothstep(u):
    return u * u * (3 - 2 * u)


def polar_arc(p0, p1, center, step=0.02, direction=None):
    """Arc around `center` from p0 to p1; the radius blends smoothly between the
    two. direction: +1 / -1 / None (= the shorter way)."""
    cx, cy = center
    r0, r1 = math.dist(p0, center), math.dist(p1, center)
    t0 = math.atan2(p0[1] - cy, p0[0] - cx)
    t1 = math.atan2(p1[1] - cy, p1[0] - cx)
    dt = math.radians(wrap_deg(math.degrees(t1 - t0)))
    if direction is not None and dt * direction < 0:
        dt += 2 * math.pi * direction
    length = max(abs(dt) * max(r0, r1), abs(r1 - r0), 1e-6)
    n = max(2, int(length / step) + 1)
    pts = []
    for i in range(n + 1):
        u = i / n
        r = r0 + (r1 - r0) * _smoothstep(u)
        th = t0 + dt * u
        pts.append((cx + r * math.cos(th), cy + r * math.sin(th)))
    return pts


def line(p0, p1, step=0.02):
    n = max(2, int(math.dist(p0, p1) / step) + 1)
    return [(p0[0] + (p1[0] - p0[0]) * i / n, p0[1] + (p1[1] - p0[1]) * i / n) for i in range(n + 1)]


# ---------------------------------------------------------------- trajectories

class Trajectory:
    """Base: duration + sample(t) -> (pos, vel, acc, yaw_deg)."""
    duration = 0.0


class Hold(Trajectory):
    def __init__(self, pos, yaw, seconds):
        self.pos, self.yaw, self.duration = tuple(pos), yaw, seconds

    def sample(self, t):
        return self.pos, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), self.yaw


class Turn(Trajectory):
    """Yaw-only move, raised-cosine profile (smooth start and stop)."""
    def __init__(self, pos, yaw0, yaw1, rate_dps, direction=None):
        self.pos, self.yaw0 = tuple(pos), yaw0
        d = wrap_deg(yaw1 - yaw0)
        if direction is not None and d * direction < 0:
            d += 360.0 * direction
        self.delta = d
        self.duration = max(0.2, abs(d) * math.pi / (2 * rate_dps))   # peak rate = rate_dps

    def sample(self, t):
        u = min(1.0, max(0.0, t / self.duration))
        return self.pos, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), \
            wrap_deg(self.yaw0 + self.delta * (1 - math.cos(math.pi * u)) / 2)


class Leg(Trajectory):
    """Fly along a 2D path at height z with a raised-cosine S-curve speed profile.
    Heading: keep facing the pole (smooth, and keeps the best landmark in view)."""

    def __init__(self, pts, z, pole, v=cfg.LOITER_V, a=cfg.LOITER_A, k=cfg.BRAKE_STRETCH,
                 alat=cfg.ALAT_MAX):
        self.pts, self.z, self.pole = pts, z, pole
        self.s = [0.0]
        for i in range(1, len(pts)):
            self.s.append(self.s[-1] + math.dist(pts[i - 1], pts[i]))
        self.L = self.s[-1]
        kmax = self._max_curvature()
        V = v if kmax < 1e-6 else min(v, math.sqrt(alat / kmax))
        ta = V * math.pi / (2 * a)
        td = k * ta
        if self.L < V * (ta + td) / 2:                      # short leg: never reaches cruise
            V = math.sqrt(4 * a * self.L / (math.pi * (1 + k)))
            ta, td = V * math.pi / (2 * a), k * V * math.pi / (2 * a)
        self.V, self.ta, self.td = V, ta, td
        self.tc = max(0.0, (self.L - V * (ta + td) / 2) / V) if V > 0 else 0.0
        self.duration = ta + self.tc + td

    def _max_curvature(self, w=15):
        km = 0.0
        p = self.pts
        for i in range(w, len(p) - w, 3):
            a, b, c = p[i - w], p[i], p[i + w]
            ab, bc, ca = math.dist(a, b), math.dist(b, c), math.dist(c, a)
            area2 = abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
            if ab * bc * ca > 1e-9:
                km = max(km, 2 * area2 / (ab * bc * ca))
        return km

    def _profile(self, t):
        V, ta, tc, td = self.V, self.ta, self.tc, self.td
        t = min(max(t, 0.0), self.duration)
        if t < ta:
            s = V / 2 * (t - ta / math.pi * math.sin(math.pi * t / ta))
            v = V / 2 * (1 - math.cos(math.pi * t / ta))
            a = V * math.pi / (2 * ta) * math.sin(math.pi * t / ta)
        elif t < ta + tc:
            s = V * ta / 2 + V * (t - ta)
            v, a = V, 0.0
        else:
            tau = t - ta - tc
            s = V * ta / 2 + V * tc + V / 2 * (tau + td / math.pi * math.sin(math.pi * tau / td))
            v = V / 2 * (1 + math.cos(math.pi * tau / td))
            a = -V * math.pi / (2 * td) * math.sin(math.pi * tau / td)
        return min(s, self.L), v, a

    def _at(self, s):
        s = min(max(s, 0.0), self.L)
        lo, hi = 0, len(self.s) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if self.s[mid] <= s:
                lo = mid
            else:
                hi = mid
        seg = self.s[hi] - self.s[lo]
        u = 0.0 if seg <= 0 else (s - self.s[lo]) / seg
        p0, p1 = self.pts[lo], self.pts[hi]
        return (p0[0] + (p1[0] - p0[0]) * u, p0[1] + (p1[1] - p0[1]) * u)

    def sample(self, t):
        s, v, a = self._profile(t)
        h = 0.05
        pa, pb, pc = self._at(s - h), self._at(s), self._at(s + h)
        tx, ty = pc[0] - pa[0], pc[1] - pa[1]
        n = math.hypot(tx, ty)
        tx, ty = (tx / n, ty / n) if n > 1e-9 else (0.0, 0.0)
        # second derivative of the path (curvature vector) for the centripetal term,
        # over a wider window so the polyline's tiny kinks don't show up as noise
        H = 0.3
        if H < s < self.L - H:
            qa, qc = self._at(s - H), self._at(s + H)
            cxv = (qc[0] - 2 * pb[0] + qa[0]) / (H * H)
            cyv = (qc[1] - 2 * pb[1] + qa[1]) / (H * H)
        else:
            cxv = cyv = 0.0
        vel = (tx * v, ty * v, 0.0)
        acc = (tx * a + cxv * v * v, ty * a + cyv * v * v, 0.0)
        yaw = math.degrees(math.atan2(self.pole[1] - pb[1], self.pole[0] - pb[0]))
        return (pb[0], pb[1], self.z), vel, acc, yaw


def bearing_to(pole, p):
    return math.degrees(math.atan2(pole[1] - p[1], pole[0] - p[0]))


def scan_at(pos, pole):
    """Quarter-turn look-around ending facing the pole: turn away to (pole bearing
    - SCAN_DEG), then sweep slowly back to face the pole."""
    b = bearing_to(pole, pos)
    if not cfg.STATION_TURNS:       # just settle, facing the pole (see STATION_TURNS)
        return [Hold(pos, b, cfg.SETTLE_S)]
    away = wrap_deg(b - cfg.SCAN_DEG)
    return [Hold(pos, b, cfg.SETTLE_S),
            Turn(pos, b, away, cfg.SCAN_TURN_DPS, direction=-1),
            Turn(pos, away, b, cfg.SCAN_SWEEP_DPS, direction=+1)]


# ---------------------------------------------------------------- missions

LEAD_CLEAR_M = 0.10     # lead-in ends this far inside the envelope


def entry_point(env, home, step=0.05):
    """Pad hover point outside the envelope (pad B: 1.8 m from the net, envelope needs 2.5 m):
    the first point on the straight line toward the pole that is LEAD_CLEAR_M inside it."""
    px, py = env.pole
    d = math.dist(home, env.pole)
    ux, uy = (px - home[0]) / d, (py - home[1]) / d
    s = 0.0
    while s < d - env.pole_r:
        p = (home[0] + ux * s, home[1] + uy * s)
        if env.inside(*p) and env.clearance(*p) >= LEAD_CLEAR_M:
            return p
        s += step
    return None


def meet_point(env, half, gap=None, side=None, r=None):
    """Tight-margin meet point for this drone: on the circle of the inner stations, gap/2 inside
    its own half, on the MEET_SIDE end of the half line. Both drones' meet points are gap apart."""
    gap = cfg.MEET_GAP_M if gap is None else gap
    side = cfg.MEET_SIDE if side is None else side
    r = cfg.INNER_STATION_R_M if r is None else r
    if gap <= 0:
        raise ValueError("tour 'half-meet' needs a gap: DRONE_MEET_GAP_M=<metres>")
    if side not in (1, -1):
        raise ValueError(f"DRONE_MEET_SIDE must be 1 or -1, not {side}")
    h = gap / 2
    if h < half.soft:
        raise ValueError(f"gap {gap:.2f} m is below 2 x HALF_SOFT_M ({2 * half.soft:.2f} m)")
    if h >= r:
        raise ValueError(f"gap {gap:.2f} m is too large for the station circle (r {r:.2f} m)")
    nx, ny = half.n
    mx, my = -ny, nx
    R = math.sqrt(r * r - h * h)
    px, py = env.pole
    return (px + half.sgn * h * nx + side * R * mx, py + half.sgn * h * ny + side * R * my)


def plan(fence, tour, rounds, alt, reverse=False, ground_z=None):
    """Returns (steps, stations_used, env). steps = list of ("leg"|"scan"|"turn", payload, label).
    Starts and ends at the hover point above the pad, facing the pole.
    ground_z: height reference (the drone's own ground reading at arming); default the taught pad z.
    If the pad hover point is outside the envelope, a straight lead-in / lead-out leg toward the pole
    joins it (checked against the soft fence instead of the envelope).
    If this drone has a HALF (drones/<hostname>.py), every leg must stay in it: use tour 'half'."""
    env = Envelope(fence)
    half = Half.from_config(fence)
    if alt > env.alt_max + 1e-9:
        raise ValueError(f"alt {alt} m is above the loiter ceiling {env.alt_max:.2f} m")
    inner, outer = make_stations(env)
    for p in inner + outer:
        if not env.inside(*p):
            raise ValueError(f"station ({p[0]:+.2f},{p[1]:+.2f}) is outside the envelope")
    z = (fence.pad["z"] if ground_z is None else ground_z) - alt
    pole = env.pole
    pad_pt = (fence.pad["x"], fence.pad["y"])
    lead = None
    if not env.inside(*pad_pt):
        lead = entry_point(env, pad_pt)
        if lead is None:
            raise ValueError("the pad hover point is outside the envelope and no lead-in was found")
    home = lead or pad_pt       # where the tour itself starts and ends
    a_home = math.atan2(home[1] - pole[1], home[0] - pole[0])
    k0 = min(range(4), key=lambda k: abs(wrap_deg(math.degrees(
        math.atan2(inner[k][1] - pole[1], inner[k][0] - pole[0]) - a_home))))
    if reverse:   # exact mirror: start at the station on the OTHER side of the pad, go round the other way
        order = [(k0 - 1 - i) % 4 for i in range(4)]
    else:         # from the station nearest the pad
        order = [(k0 + i) % 4 for i in range(4)]
    arc_dir = -1 if reverse else +1

    steps, used = [], []
    pos = pad_pt
    steps.append(("turn", Turn((*pad_pt, z), fence.pad["yaw"], bearing_to(pole, pad_pt), cfg.SCAN_TURN_DPS),
                  "face pole"))

    def go(path, label):
        nonlocal pos
        steps.append(("leg", Leg(path, z, pole), label))
        pos = path[-1]

    if lead:
        go(line(pad_pt, home), "lead-in")

    def visit(p, label):
        for i, tr in enumerate(scan_at((*p, z), pole)):
            steps.append(("scan", tr, f"{label} scan" if i else f"{label} settle"))
        used.append(p)

    if tour == "station":
        s = inner[k0]
        go(polar_arc(pos, s, pole), "to inner 1")
        visit(s, "inner 1")
        go(polar_arc(pos, home, pole), "home")
    elif tour in ("inner", "all"):
        for rnd in range(rounds):
            for j, k in enumerate(order):
                go(polar_arc(pos, inner[k], pole, direction=arc_dir if pos != home else None),
                   f"r{rnd + 1} to inner {j + 1}")
                visit(inner[k], f"inner {j + 1}")
            if tour == "all":
                k = order[0]
                go(line(pos, outer[k]), f"r{rnd + 1} out to outer 1")
                visit(outer[k], "outer 1")
                for j, kk in enumerate(order[1:] + order[:1]):
                    go(line(pos, outer[kk]), f"r{rnd + 1} to outer {(j + 1) % 4 + 1}")
                    visit(outer[kk], f"outer {(j + 1) % 4 + 1}")
                go(line(pos, inner[k]), f"r{rnd + 1} back in")
        go(polar_arc(pos, home, pole), "home")
    elif tour in ("half", "half-end", "half-meet"):
        if half is None:
            raise ValueError(f"tour '{tour}' needs HALF = 'A' or 'B' in drones/<hostname>.py")
        own = [k for k in range(4) if half.depth(*inner[k]) >= half.soft and half.depth(*outer[k]) >= half.soft]
        if len(own) != 2:
            raise ValueError(f"expected 2 station diagonals in half {half.side}, found {len(own)}")
        ang = lambda p: math.atan2(p[1] - pole[1], p[0] - pole[0])
        k1 = min(own, key=lambda k: abs(math.remainder(ang(inner[k]) - a_home, 2 * math.pi)))
        k2 = own[1] if own[0] == k1 else own[0]
        if reverse:
            k1, k2 = k2, k1
        if tour == "half-end":     # only the LAST two stations of 'half': outer 2, then inner 2, then home
            for rnd in range(rounds):
                if rnd == 0:
                    go(polar_arc(pos, inner[k2], pole), "to inner 2")
                go(line(pos, outer[k2]), f"r{rnd + 1} out to outer 2")
                visit(outer[k2], "outer 2")
                go(line(pos, inner[k2]), f"r{rnd + 1} in to inner 2")
                visit(inner[k2], "inner 2")
            go(polar_arc(pos, home, pole), "home")
        for rnd in range(rounds if tour in ("half", "half-meet") else 0):
            go(polar_arc(pos, inner[k1], pole), f"r{rnd + 1} to inner 1")
            visit(inner[k1], "inner 1")
            go(line(pos, outer[k1]), f"r{rnd + 1} out to outer 1")
            visit(outer[k1], "outer 1")
            go(line(pos, outer[k2]), f"r{rnd + 1} to outer 2")
            visit(outer[k2], "outer 2")
            go(line(pos, inner[k2]), f"r{rnd + 1} in to inner 2")
            visit(inner[k2], "inner 2")
        if tour == "half-meet":
            meet = meet_point(env, half)
            if not env.inside(*meet):
                raise ValueError(f"meet point ({meet[0]:+.2f},{meet[1]:+.2f}) is outside the envelope")
            go(polar_arc(pos, meet, pole), "to meet")
            # No look-around here: turning moves the drone (Dec 22 stops: median 0.24 m on A, 0.13 m on B),
            # and this is where the two drones are close. The stations keep theirs, as in the cert flights.
            steps.append(("scan", Hold((*meet, z), bearing_to(pole, meet), cfg.SETTLE_S + cfg.MEET_HOLD_S), "meet hold"))
            used.append(meet)
        if tour in ("half", "half-meet"):
            go(polar_arc(pos, home, pole), "home")
    elif tour == "outer":
        k = order[0]
        go(polar_arc(pos, inner[k], pole), "to inner 1")
        go(line(pos, outer[k]), "out to outer 1")
        for rnd in range(rounds):
            visit(outer[k], "outer 1")
            for j, kk in enumerate(order[1:] + order[:1]):
                go(line(pos, outer[kk]), f"r{rnd + 1} to outer {(j + 1) % 4 + 1}")
                visit(outer[kk], f"outer {(j + 1) % 4 + 1}")
        go(line(pos, inner[k]), "back in")
        go(polar_arc(pos, home, pole), "home")
    else:
        raise ValueError(f"unknown tour {tour}")
    if lead:
        go(line(home, pad_pt), "lead-out")

    # every point of every leg must be inside the envelope (lead-in / lead-out: inside the soft
    # fence), and inside this drone's half
    for kind, tr, label in steps:
        if kind == "leg":
            for p in tr.pts:
                if label in ("lead-in", "lead-out"):
                    if not contains(fence.soft, p, 1e-3):
                        raise ValueError(f"leg '{label}' leaves the soft fence at ({p[0]:+.2f},{p[1]:+.2f})")
                elif not env.inside(*p, eps=1e-3):
                    raise ValueError(f"leg '{label}' leaves the envelope at ({p[0]:+.2f},{p[1]:+.2f})")
                if half and half.depth(*p) < half.soft - 1e-3:
                    raise ValueError(f"leg '{label}' leaves half {half.side} at ({p[0]:+.2f},{p[1]:+.2f}) "
                                     f"- use --tour half")
    return steps, used, env


def describe(fence):
    env = Envelope(fence)
    inner, outer = make_stations(env)
    print(f"Loiter envelope: {cfg.PATH_BUFFER_M} m from every breach line -> "
          f">= {cfg.NET_HARD_MARGIN_M + cfg.PATH_BUFFER_M:.2f} m inside the taught line, "
          f">= {env.pole_r:.2f} m from the pole center, ceiling {env.alt_max:.2f} m")
    half = Half.from_config(fence)
    if half:
        print(half.describe())
    for name, pts in (("inner", inner), ("outer", outer)):
        print(f"  {name} stations: " + ", ".join(f"({x:+.2f},{y:+.2f})" for x, y in pts))


# ---------------------------------------------------------------- confidence gate (needs a StudioDrone)

def gate(d, label, check_tracking=True):
    """Block until steady + on track + pole confirmed, or abort after GATE_RETRY_S."""
    import time
    from core.studio_flight import FlightAbort
    end = time.time() + cfg.GATE_RETRY_S
    last = ""
    while True:
        ok_s, msg_s = d.steady()
        err = math.dist(d.pose[:3], d.planner.pos) if d.pose else 99.0
        ok_t = (not check_tracking) or err <= cfg.GATE_TRACK_ERR_M
        dist_pole = math.dist(d.pose[:2], d.fence.pole) if d.pose else 99.0
        max_d = getattr(cfg, "POLE_CHECK_MAX_DIST_M", 5.5)
        if dist_pole > max_d:     # lattice truss too thin to measure from here
            pole = {"ok": True, "why": f"pole check skipped ({dist_pole:.1f} m away > {max_d} m)"}
        else:
            pole = d.check_pole()
        if ok_s and ok_t and pole.get("ok"):
            print(f"\n  GATE OK [{label}]: {msg_s}, track err {err * 100:.0f} cm, {pole['why']}")
            return pole
        last = (f"steady={'ok' if ok_s else msg_s}, track err {err * 100:.0f} cm"
                f"{'' if ok_t else ' (too far)'}, pole: {pole.get('why')}")
        if time.time() > end:
            raise FlightAbort(f"GATE FAILED at {label}: {last}")
        print(f"\n  gate waiting [{label}]: {last}")
        d.wait(0.7, "gate")


def fly_plan(d, steps):
    for kind, tr, label in steps:
        if kind == "leg":
            gate(d, f"before {label}")
            print(f"\n-> {label}: {tr.L:.1f} m in {tr.duration:.0f} s (peak {tr.V:.2f} m/s)")
        d.planner.play(tr)
        d.wait_done(tr.duration * 1.5 + 15, label[:10])


# ---------------------------------------------------------------- offline self-test

def selftest():
    try:
        fence = Fence.load()
        print("Using your taught fence.")
    except FileNotFoundError:
        fence = Fence([(-5.5, -10.6), (15.4, -10.6), (15.5, 10.4), (-5.4, 10.5)], (4.9, 0.0),
                      {"x": 0, "y": 0, "z": 0, "yaw": 0})
        print("No taught fence - synthetic one.")
    describe(fence)
    alt = min(cfg.TAKEOFF_ALT_M, Envelope(fence).alt_max)
    ok = True
    dt = 1 / 30
    half = Half.from_config(fence)
    for tour in ("station", "inner", "outer", "all", "half") + (("half-meet",) if cfg.MEET_GAP_M > 0 else ()):
        try:
            steps, used, env = plan(fence, tour, 1, alt)
        except ValueError as e:
            if tour in ("half", "half-meet") and half:      # the one tour that must work on a drone with a half
                print(f"tour {tour:<8}: FAIL ({e})")
                ok = False
                continue
            if half or tour == "half":       # whole-room tours cross the line; 'half' needs HALF set
                print(f"tour {tour:<8}: not available here ({e})")
                continue
            raise
        t_total, max_v, max_a, max_yr, min_clear = 0.0, 0.0, 0.0, 0.0, 99.0
        prev = None
        cont = 0.0
        for kind, tr, label in steps:
            p0 = tr.sample(0.0)
            if prev is not None:   # continuity between steps (position + yaw)
                cont = max(cont, math.dist(prev[0], p0[0]), abs(wrap_deg(prev[3] - p0[3])) / 10)
            n = max(2, int(tr.duration / dt))
            last = tr.sample(0.0)
            for i in range(1, n + 1):
                smp = tr.sample(i * tr.duration / n)
                h = tr.duration / n
                max_v = max(max_v, math.hypot(*smp[1][:2]))
                max_a = max(max_a, math.hypot(*smp[2][:2]))
                max_yr = max(max_yr, abs(wrap_deg(smp[3] - last[3])) / h)
                if kind == "leg" and label not in ("lead-in", "lead-out"):   # lead legs: checked vs the soft fence in plan()
                    min_clear = min(min_clear, env.clearance(*smp[0][:2]))
                last = smp
            prev = last
            t_total += tr.duration
        good = (max_v <= cfg.LOITER_V + 1e-6 and max_a <= cfg.LOITER_A + 0.03
                and max_yr <= max(cfg.SCAN_TURN_DPS, cfg.YAW_RATE_DPS) * 1.05 and cont < 0.02
                and min_clear >= -1e-3)
        ok &= good
        legs = sum(1 for s in steps if s[0] == "leg")
        print(f"tour {tour:<8}: {legs:2d} legs, {len(used)} station visits, {t_total / 60:4.1f} min, "
              f"peak {max_v:.2f} m/s, peak accel {max_a:.2f} m/s^2, peak yaw {max_yr:.0f} deg/s, "
              f"min clearance {min_clear:.2f} m, continuity {cont:.3f} -> {'OK' if good else 'FAIL'}")

    # pole prediction sanity (pad pose, typical intrinsics)
    from core.studio_flight import pole_expectation
    intr = {"fx": 530.0, "cx": 640.0, "cy": 360.0}
    e = pole_expectation((fence.pad["x"], fence.pad["y"], 0.0, fence.pad["yaw"]), fence.pole, intr)
    print(f"pole seen from the pad: bearing {e['rel_deg']:+.1f} deg, pixel u={e['u']:.0f}, "
          f"expected depth {e['depth']:.2f} m, in view: {e['in_view']}")
    ok &= e["in_view"]
    print("\nLOITER SELF-TEST", "PASSED" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(0 if selftest() else 1)
    print(__doc__)
