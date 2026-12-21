#!/usr/bin/env python3
"""Studio fence: convex net polygon + pole keep-out + altitude ceiling.

Used by flight code:
    fence = Fence.load()
    x, y, z, clamped = fence.clamp(x, y, z)      # every setpoint, before sending
    reasons = fence.breach(x, y, z)              # every pose; non-empty -> hold/land
    ok, msg = fence.pad_check(x, y, z, yaw)      # before arming

CLI (Step 4):
    ./run fence            # self-test (synthetic fence, plus your real fence if taught)
    ./run fence --watch    # props off: carry the drone around, see OK / BREACH live

No pyzed import at module level, so this can be tested anywhere.
"""
import json
import math
import random
import sys
import time

from core import studio_config as cfg
def wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


# ---------------- 2D geometry (convex polygons, CCW) ----------------

def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1])


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def signed_area(poly):
    return 0.5 * sum(_cross(poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly)))


def order_ccw(points):
    cx = sum(p[0] for p in points) / len(points)
    cy = sum(p[1] for p in points) / len(points)
    pts = sorted(points, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
    return pts if signed_area(pts) > 0 else pts[::-1]


def offset_inward(poly, m):
    """Shrink a CCW convex polygon by distance m."""
    n = len(poly)
    lines = []
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        d = _sub(b, a)
        L = math.hypot(*d)
        nrm = (-d[1] / L, d[0] / L)  # left normal = inward for CCW
        lines.append(((a[0] + m * nrm[0], a[1] + m * nrm[1]), d))
    out = []
    for i in range(n):
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]
        den = _cross(d1, d2)
        if abs(den) < 1e-9:
            raise ValueError("Degenerate fence polygon (corners too close together / in a line)")
        t = _cross(_sub(p2, p1), d2) / den
        out.append((p1[0] + t * d1[0], p1[1] + t * d1[1]))
    if signed_area(out) <= 0:
        raise ValueError(f"Margin {m} m collapses the fence polygon")
    return out


def contains(poly, p, eps=1e-9):
    n = len(poly)
    return all(_cross(_sub(poly[(i + 1) % n], poly[i]), _sub(p, poly[i])) >= -eps for i in range(n))


def closest_on_boundary(poly, p):
    best, best_d = None, float("inf")
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        ab = _sub(b, a)
        t = max(0.0, min(1.0, ((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / (ab[0] ** 2 + ab[1] ** 2)))
        q = (a[0] + t * ab[0], a[1] + t * ab[1])
        d = math.dist(p, q)
        if d < best_d:
            best, best_d = q, d
    return best, best_d


# ---------------- side names (map frame: N = +x, E = +y) ----------------

def compass(dx, dy):
    """'north' / 'south' / 'east' / 'west' for a map-frame direction (N = +x, E = +y), dominant axis wins.
    Used to name net sides and sidestep directions by the ROOM, never by the drone's left/right."""
    if abs(dx) >= abs(dy):
        return "north" if dx > 0 else "south"
    return "east" if dy > 0 else "west"


def edge_side(a, b):
    """Room side of a net edge a->b of a CCW polygon: the compass direction of its OUTWARD normal."""
    return compass(b[1] - a[1], -(b[0] - a[0]))


# ---------------- KeepOut (Phase 2) ----------------

class KeepOut:
    """The lines the drone must stay on the safe side of, as simple shapes:
      circles: (cx, cy, R)  - stay OUTSIDE (the pole keep-out)
      inside:  convex CCW polygon - stay INSIDE (the soft net line)
    Everything that guards against the pole / net (planner braking, follow goals, sidestep) asks
    this one object, so the pole and the net can't drift apart."""

    def __init__(self, circles=(), inside=None):
        self.circles = [tuple(c) for c in circles]
        self.edges = []
        self.edge_names = []
        if inside:
            poly = list(inside)
            if signed_area(poly) <= 0:
                poly = poly[::-1]
            n = len(poly)
            for i in range(n):
                a, b = poly[i], poly[(i + 1) % n]
                d = _sub(b, a)
                L = math.hypot(*d)
                self.edges.append((a, (-d[1] / L, d[0] / L)))      # point on edge, inward unit normal
                self.edge_names.append(edge_side(a, b) + " net")

    @classmethod
    def from_fence(cls, fence):
        return cls(circles=[(fence.pole[0], fence.pole[1], fence.pole_keepout)], inside=fence.soft)

    def constraints(self, x, y):
        """[(clearance, nx, ny, kind)]: clearance = distance to the line, + on the safe side;
        (nx, ny) = unit direction toward the safe side."""
        out = []
        for cx, cy, R in self.circles:
            dx, dy = x - cx, y - cy
            r = math.hypot(dx, dy)
            nx, ny = (dx / r, dy / r) if r > 1e-9 else (1.0, 0.0)
            out.append((r - R, nx, ny, "pole"))
        for (ax, ay), (nx, ny) in self.edges:
            out.append(((x - ax) * nx + (y - ay) * ny, nx, ny, "net"))
        return out

    def names(self):
        """Human names, in the same order as constraints(): 'pole', then e.g. 'south net'."""
        return ["pole"] * len(self.circles) + list(self.edge_names)

    def net_name(self, x, y, within=0.3):
        """Which net side(s) (x, y) is up against: the nearest net edge, plus any other within `within` m of
        it (a corner gives e.g. 'south/west net'). '' if there is no net shape."""
        nets = [(d, nm) for (d, _nx, _ny, k), nm in zip(self.constraints(x, y), self.names()) if k == "net"]
        if not nets:
            return ""
        dmin = min(d for d, _ in nets)
        sides = sorted({nm[:-4] for d, nm in nets if d <= dmin + within})
        return "/".join(sides) + " net"

    def nearest_name(self, x, y):
        """Name of the closest line: 'pole' or '<side> net'."""
        d, _nx, _ny, k = self.clearance(x, y)
        return "pole" if k == "pole" else self.net_name(x, y)

    def clearance(self, x, y):
        c = self.constraints(x, y)
        return min(c, key=lambda k: k[0]) if c else (float("inf"), 0.0, 0.0, "")

    def project(self, x, y, margin=0.0):
        """Move (x, y) the least amount so every clearance is >= margin."""
        for _ in range(6):
            moved = False
            for d, nx, ny, _k in self.constraints(x, y):
                if d < margin - 1e-9:
                    x, y, moved = x + (margin - d) * nx, y + (margin - d) * ny, True
            if not moved:
                break
        return x, y


# ---------------- Fence ----------------

class Fence:
    def __init__(self, net_corners, pole, pad,
                 net_margin=cfg.NET_MARGIN_M, net_hard=cfg.NET_HARD_MARGIN_M,
                 pole_keepout=cfg.POLE_KEEPOUT_M, pole_hard=cfg.POLE_HARD_M,
                 alt_max=cfg.ALT_MAX_M, alt_hard=cfg.ALT_HARD_M):
        self.net = order_ccw([tuple(c) for c in net_corners])
        if len(self.net) < 3 or signed_area(self.net) < 1.0:
            raise ValueError("Fence polygon is degenerate (area < 1 m^2) - re-teach the corners")
        self.soft = offset_inward(self.net, net_margin)
        self.hard = offset_inward(self.net, net_hard)
        self.pole = tuple(pole)
        self.pad = dict(pad)  # x, y, z, yaw
        self.pole_keepout, self.pole_hard = pole_keepout, pole_hard
        self.alt_max, self.alt_hard = alt_max, alt_hard

    @classmethod
    def load(cls, path=None, pad_name=None, **kw):
        """pad_name (default cfg.PAD, else "pad"): which taught pad this drone uses.
        "pad" / "pad_a" = the original pad (the map origin); others live in d["pads"]
        (taught with teach_pad.py). Everything that uses fence.pad follows it.
        path (default cfg.FENCE_FILE, read at call time so --start can switch it)."""
        path = path or cfg.FENCE_FILE
        with open(path) as fh:
            d = json.load(fh)
        name = pad_name or getattr(cfg, "PAD", "pad") or "pad"
        if name in ("pad", "pad_a"):
            pad = d["pad"]
        else:
            pads = d.get("pads", {})
            if name not in pads:
                raise KeyError(f"Pad '{name}' is not taught in {path} (taught: pad_a"
                               f"{', ' + ', '.join(sorted(pads)) if pads else ''}). Run teach_pad.py {name}.")
            pad = pads[name]
        f = cls(d["net_corners"], d["pole"], pad, **kw)
        f.pad_name = "pad_a" if name == "pad" else name
        return f

    def altitude(self, z):
        """Height above the pad (z is down)."""
        return self.pad["z"] - z

    def net_distance(self, x, y):
        """Signed distance to the taught net line: + inside, - outside."""
        _, d = closest_on_boundary(self.net, (x, y))
        return d if contains(self.net, (x, y)) else -d

    def net_side(self, x, y):
        """Room side ('south' / 'west' / ...) of the taught net edge nearest to (x, y)."""
        best, best_d = "", float("inf")
        n = len(self.net)
        for i in range(n):
            a, b = self.net[i], self.net[(i + 1) % n]
            _q, d = closest_on_boundary([a, b], (x, y))
            if d < best_d:
                best, best_d = edge_side(a, b), d
        return best

    def pole_distance(self, x, y):
        return math.dist((x, y), self.pole)

    def clamp(self, x, y, z):
        """Pull a setpoint into the safe zone. Returns (x, y, z, was_clamped)."""
        p, changed = (x, y), False
        for _ in range(4):
            inside = contains(self.soft, p)
            r = math.dist(p, self.pole)
            if inside and r >= self.pole_keepout - 1e-9:
                break
            if not inside:
                p, _ = closest_on_boundary(self.soft, p)
                changed = True
                continue
            dx, dy = p[0] - self.pole[0], p[1] - self.pole[1]
            if r < 1e-6:  # exactly on the pole: push toward the pad side
                dx, dy = self.pad["x"] - self.pole[0], self.pad["y"] - self.pole[1]
                r = math.hypot(dx, dy) or 1.0
                if r == 1.0 and dx == 0 and dy == 0:
                    dx = 1.0
            p = (self.pole[0] + dx / r * self.pole_keepout, self.pole[1] + dy / r * self.pole_keepout)
            changed = True
        if self.altitude(z) > self.alt_max:
            z = self.pad["z"] - self.alt_max
            changed = True
        return p[0], p[1], z, changed

    def breach(self, x, y, z):
        """Reasons the DRONE (not the setpoint) is somewhere unsafe. Empty list = OK."""
        reasons = []
        if not contains(self.hard, (x, y)):
            reasons.append(f"net: {self.net_distance(x, y):.2f} m from the {self.net_side(x, y)} net line")
        r = self.pole_distance(x, y)
        if r < self.pole_hard:
            reasons.append(f"pole: {r:.2f} m from pole")
        alt = self.altitude(z)
        if alt > self.alt_hard:
            reasons.append(f"altitude {alt:.2f} m")
        return reasons

    def pad_check(self, x, y, z, yaw):
        d = math.hypot(x - self.pad["x"], y - self.pad["y"])
        dyaw = abs(wrap_deg(yaw - self.pad["yaw"]))
        ok = d <= cfg.PAD_POS_TOL_M and dyaw <= cfg.PAD_YAW_TOL_DEG
        return ok, (f"pad offset {d:.2f} m (tol {cfg.PAD_POS_TOL_M}), "
                    f"yaw offset {dyaw:.1f} deg (tol {cfg.PAD_YAW_TOL_DEG})")

    def describe(self):
        n = len(self.net)
        sides = [math.dist(self.net[i], self.net[(i + 1) % n]) for i in range(n)]
        lines = ["Fence:",
                 f"  net sides (m): {', '.join(f'{s:.2f}' for s in sides)}",
                 f"  soft area: {signed_area(self.soft):.0f} m^2   (net {signed_area(self.net):.0f} m^2)",
                 f"  pole at ({self.pole[0]:+.2f}, {self.pole[1]:+.2f}), keep-out {self.pole_keepout} m",
                 f"  pad  at ({self.pad['x']:+.2f}, {self.pad['y']:+.2f}), yaw {self.pad['yaw']:+.1f}"
                 f"   [{getattr(self, 'pad_name', 'pad_a')}]",
                 f"  pad -> net {self.net_distance(self.pad['x'], self.pad['y']):.2f} m, "
                 f"pad -> pole {self.pole_distance(self.pad['x'], self.pad['y']):.2f} m"]
        return "\n".join(lines)


# ---------------- Self-test ----------------

def _close(a, b, tol=1e-6):
    return abs(a - b) <= tol


def _property_test(f, name, n=20000):
    xs = [p[0] for p in f.net]
    ys = [p[1] for p in f.net]
    w = max(xs) - min(xs)
    rng = random.Random(0)
    for _ in range(n):
        x = rng.uniform(min(xs) - w, max(xs) + w)
        y = rng.uniform(min(ys) - w, max(ys) + w)
        z = -rng.uniform(-1, 6) + f.pad["z"]
        cx, cy, cz, _ = f.clamp(x, y, z)
        assert contains(f.soft, (cx, cy), eps=1e-6), (name, x, y, cx, cy)
        assert math.dist((cx, cy), f.pole) >= f.pole_keepout - 1e-6, (name, x, y, cx, cy)
        assert f.altitude(cz) <= f.alt_max + 1e-9
        assert not f.breach(cx, cy, cz), (name, cx, cy, f.breach(cx, cy, cz))
    print(f"  {name}: {n} random setpoints -> all clamped into the safe zone, none breach")


def self_test():
    print("Synthetic fence (pad at origin, pole 5 m ahead, 18.6 m square around the pole)")
    pole = (5.0, 0.0)
    h = 9.3
    corners = [(pole[0] - h, pole[1] - h), (pole[0] - h, pole[1] + h),
               (pole[0] + h, pole[1] + h), (pole[0] + h, pole[1] - h)]  # given clockwise on purpose
    f = Fence(corners, pole, {"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0},
              net_margin=1.0, net_hard=0.4, pole_keepout=2.0, pole_hard=1.2, alt_max=2.0, alt_hard=2.5)
    edge = pole[0] + h - 1.0  # 13.3

    x, y, z, c = f.clamp(0.0, 0.0, -1.0)
    assert (x, y, z, c) == (0.0, 0.0, -1.0, False), "safe point must not change"
    x, y, z, c = f.clamp(30.0, 0.0, -1.0)
    assert c and _close(x, edge) and _close(y, 0.0), (x, y)
    x, y, z, c = f.clamp(30.0, 30.0, -1.0)
    assert c and _close(x, edge) and _close(y, h - 1.0), (x, y)
    x, y, z, c = f.clamp(5.0, 0.0, -1.0)  # on the pole -> pushed toward pad
    assert c and _close(x, 3.0) and _close(y, 0.0), (x, y)
    x, y, z, c = f.clamp(5.5, 0.0, -1.0)
    assert c and _close(x, 7.0), (x, y)
    x, y, z, c = f.clamp(0.0, 0.0, -5.0)
    assert c and _close(z, -2.0), z
    assert f.breach(pole[0] + h - 0.3, 0.0, -1.0), "0.3 m from net must breach"
    assert not f.breach(pole[0] + h - 0.6, 0.0, -1.0), "0.6 m from net is inside hard limit"
    assert f.breach(5.5, 0.0, -1.0), "0.5 m from pole must breach"
    assert f.breach(0.0, 0.0, -3.0), "3 m altitude must breach"
    assert f.pad_check(0.1, 0.05, 0.0, 2.0)[0]
    assert not f.pad_check(0.4, 0.0, 0.0, 0.0)[0]
    assert not f.pad_check(0.0, 0.0, 0.0, 10.0)[0]
    assert not f.pad_check(0.0, 0.0, 0.0, 179.0)[0]
    print("  fixed cases: OK")
    _property_test(f, "synthetic")

    try:
        real = Fence.load()
    except FileNotFoundError:
        print(f"\nNo taught fence at {cfg.FENCE_FILE} yet - run teach_fence.py, then re-run this.")
        return
    print("\nYour taught fence")
    print(real.describe())
    _property_test(real, "studio_fence.json")
    if not contains(real.soft, (real.pad["x"], real.pad["y"])):
        print("  ! WARNING: the pad is outside the soft fence - move the pad or reduce NET_MARGIN_M")
    if real.pole_distance(real.pad["x"], real.pad["y"]) < real.pole_keepout:
        print("  ! WARNING: the pad is inside the pole keep-out")
    print("\nSELF-TEST PASSED")


# ---------------- Live watch (Step 4, props off) ----------------

def watch():
    from core.zed_utils import start_tracking, open_camera
    f = Fence.load()
    print(f.describe())
    input("\nDrone on the pad, facing the pole, hands off. Press Enter to start (handoff like a flight)... ")
    zed = open_camera()
    reader = None
    try:
        reader, _ = start_tracking(zed)
        print("\nProps off. Carry the drone toward the nets / pole / up high and watch for BREACH. "
              "Ctrl-C to stop.\n")
        was_breach = False
        while True:
            s = reader.snapshot()
            p = s["pose"]
            if p is None:
                line = f"TRACKING NOT OK (state={s['state']})"
            else:
                x, y, z, yaw = p
                reasons = f.breach(x, y, z)
                cx, cy, cz, clamped = f.clamp(x, y, z)
                pad_ok, _ = f.pad_check(x, y, z, yaw)
                line = (f"x={x:+6.2f} y={y:+6.2f} alt={f.altitude(z):4.2f}  "
                        f"net {f.net_distance(x, y):5.2f} m  pole {f.pole_distance(x, y):5.2f} m  "
                        f"{'BREACH: ' + '; '.join(reasons) if reasons else 'OK':<40}"
                        f"{' setpoint here -> clamped' if clamped else ''}"
                        f"{'  [ON PAD]' if pad_ok else ''}")
                if bool(reasons) != was_breach:
                    print()  # keep the transition line visible
                    was_breach = bool(reasons)
            print("\r" + line.ljust(150), end="", flush=True)
            time.sleep(0.2)
    except KeyboardInterrupt:
        print()
    finally:
        if reader:
            reader.stop()
        zed.disable_positional_tracking()
        zed.close()


if __name__ == "__main__":
    if "--watch" in sys.argv:
        watch()
    else:
        self_test()
