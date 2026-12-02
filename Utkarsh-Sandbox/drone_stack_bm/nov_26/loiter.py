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
    python3 loiter.py --selftest
"""
import math
import sys

import studio_config as cfg
from fence import Fence, closest_on_boundary, contains, offset_inward, wrap_deg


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
    away = wrap_deg(b - cfg.SCAN_DEG)
    return [Hold(pos, b, cfg.SETTLE_S),
            Turn(pos, b, away, cfg.SCAN_TURN_DPS, direction=-1),
            Turn(pos, away, b, cfg.SCAN_SWEEP_DPS, direction=+1)]


# ---------------------------------------------------------------- missions

def plan(fence, tour, rounds, alt, reverse=False):
    """Returns (steps, stations_used). steps = list of ("leg"|"scan"|"turn", payload, label).
    Starts and ends at the hover point above the pad, facing the pole."""
    env = Envelope(fence)
    if alt > env.alt_max + 1e-9:
        raise ValueError(f"alt {alt} m is above the loiter ceiling {env.alt_max:.2f} m")
    inner, outer = make_stations(env)
    for p in inner + outer:
        if not env.inside(*p):
            raise ValueError(f"station ({p[0]:+.2f},{p[1]:+.2f}) is outside the envelope")
    z = fence.pad["z"] - alt
    pole = env.pole
    home = (fence.pad["x"], fence.pad["y"])
    if not env.inside(*home):
        raise ValueError("the pad hover point is outside the envelope")
    a_home = math.atan2(home[1] - pole[1], home[0] - pole[0])
    k0 = min(range(4), key=lambda k: abs(wrap_deg(math.degrees(
        math.atan2(inner[k][1] - pole[1], inner[k][0] - pole[0]) - a_home))))
    if reverse:   # exact mirror: start at the station on the OTHER side of the pad, go round the other way
        order = [(k0 - 1 - i) % 4 for i in range(4)]
    else:         # from the station nearest the pad
        order = [(k0 + i) % 4 for i in range(4)]
    arc_dir = -1 if reverse else +1

    steps, used = [], []
    pos = home
    steps.append(("turn", Turn((*home, z), fence.pad["yaw"], bearing_to(pole, home), cfg.SCAN_TURN_DPS),
                  "face pole"))

    def go(path, label):
        nonlocal pos
        steps.append(("leg", Leg(path, z, pole), label))
        pos = path[-1]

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

    # every point of every leg must be inside the envelope
    for kind, tr, label in steps:
        if kind == "leg":
            for p in tr.pts:
                if not env.inside(*p, eps=1e-3):
                    raise ValueError(f"leg '{label}' leaves the envelope at ({p[0]:+.2f},{p[1]:+.2f})")
    return steps, used, env


def describe(fence):
    env = Envelope(fence)
    inner, outer = make_stations(env)
    print(f"Loiter envelope: {cfg.PATH_BUFFER_M} m from every breach line -> "
          f">= {cfg.NET_HARD_MARGIN_M + cfg.PATH_BUFFER_M:.2f} m inside the taught line, "
          f">= {env.pole_r:.2f} m from the pole center, ceiling {env.alt_max:.2f} m")
    for name, pts in (("inner", inner), ("outer", outer)):
        print(f"  {name} stations: " + ", ".join(f"({x:+.2f},{y:+.2f})" for x, y in pts))


# ---------------------------------------------------------------- confidence gate (needs a StudioDrone)

def gate(d, label, check_tracking=True):
    """Block until steady + on track + pole confirmed, or abort after GATE_RETRY_S."""
    import time
    from studio_flight import FlightAbort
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
    for tour in ("station", "inner", "outer", "all"):
        steps, used, env = plan(fence, tour, 1, alt)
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
                if kind == "leg":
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
    from studio_flight import pole_expectation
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
