"""Studio frame for the map-free (paper) flights: a FIXED rigid transform of Motive's frame.

Same conventions as the map frame, so the fence, planner, halves and loiter code are unchanged:
    x forward (pad A arrow), y right, z down, yaw deg + clockwise from above
    origin = drone A's ZED left lens sitting on pad A (yaw 0 = A's nose on pad A)

    studio position = M(theta) @ p_motive + t          (no scale: mocap is metric)
    studio yaw      = theta - yaw_motive + delta_body
    M(theta)        = yaw rotation theta @ diag(1, -1, -1)  (identical to analysis/mocap_align.py)

theta and t (studio_frame.json) are shared by both drones. delta_body (mocap_body_<host>.json) is
per rigid body: the drone's nose (ZED axis) vs the rigid body's nose axis. The Motive pivot is
on the ZED left lens, so there is no position offset.

Mocap is used for two things only:
  - once, by setup/survey_pads.py, to measure the pad poses (stored as constants)
  - in every flight, LOGGED as the referee (mc_s* columns). Never read to fly.
"""
import json
import math
import os

from core import studio_config as cfg


def M_of(theta_deg):
    c, s = math.cos(math.radians(theta_deg)), math.sin(math.radians(theta_deg))
    # Rz(theta) @ diag(1, -1, -1)
    return ((c, s, 0.0), (s, -c, 0.0), (0.0, 0.0, -1.0))


def _mul(M, v):
    return tuple(sum(M[i][j] * v[j] for j in range(3)) for i in range(3))


def _mulT(M, v):
    return tuple(sum(M[j][i] * v[j] for j in range(3)) for i in range(3))


def wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


def _load(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def load_frame(path=None):
    return _load(path or cfg.FRAME_FILE)


def load_body(path=None):
    """This drone's nose offset. Falls back to delta_deg of the map-based mocap_align_<host>.json
    (same rigid body, same Motive pivot), so a drone calibrated on Dec 9-10 works at once."""
    b = _load(path or cfg.MOCAP_BODY_FILE)
    if b is not None:
        return b
    al = _load(os.path.join(cfg.MAP_DIR, f"mocap_align_{cfg.DRONE_NAME}.json"))
    if al is not None and "delta_deg" in al:
        return {"delta_deg": float(al["delta_deg"]), "source": "mocap_align (fallback)"}
    return None


def motive_to_studio(frame, body, x, y, z, yaw_deg):
    """Motive pose of the rigid body (m, Z up, yaw + anticlockwise) -> studio (x, y, z, yaw)."""
    p = _mul(M_of(frame["theta_deg"]), (x, y, z))
    t = frame["t_m"]
    yaw = wrap_deg(frame["theta_deg"] - yaw_deg + body["delta_deg"])
    return (p[0] + t[0], p[1] + t[1], p[2] + t[2], yaw)


def define_frame(pad_a_motive, delta_deg):
    """Studio frame from drone A sitting on pad A: that lens = origin, that nose = yaw 0."""
    x, y, z, yaw = pad_a_motive
    theta = wrap_deg(yaw - delta_deg)
    p = _mul(M_of(theta), (x, y, z))
    return {"theta_deg": theta, "t_m": [-p[0], -p[1], -p[2]]}


def map_to_motive(align, xm, ym, zm=0.0):
    """Map-frame point -> Motive, with a saved map-based calibration (mocap_align_<host>.json).
    Inverse of map = s * M(theta) @ p + t (camera offset ignored: it is zero with --no-offset).
    Only used once, to carry the taught fence / pole over to the studio frame."""
    s = align.get("scale", 1.0)
    t = align["t_m"]
    q = ((xm - t[0]) / s, (ym - t[1]) / s, (zm - t[2]) / s)
    return _mulT(M_of(align["theta_deg"]), q)


def studio_point(frame, motive_xyz):
    p = _mul(M_of(frame["theta_deg"]), motive_xyz)
    t = frame["t_m"]
    return (p[0] + t[0], p[1] + t[1], p[2] + t[2])


def selftest():
    import random
    ok = True
    for _ in range(200):
        pa = (random.uniform(-5, 5), random.uniform(-5, 5), random.uniform(0, 1), random.uniform(-180, 180))
        delta = random.uniform(-3, 3)
        fr = define_frame(pa, delta)
        s = motive_to_studio(fr, {"delta_deg": delta}, *pa)
        ok &= max(abs(v) for v in s[:3]) < 1e-9 and abs(s[3]) < 1e-9
        # a point 1 m ahead of A's nose (in Motive) must come out at x = +1, y = 0 in studio
        h = math.radians(pa[3] - delta)
        ahead = (pa[0] + math.cos(h), pa[1] + math.sin(h), pa[2])
        q = studio_point(fr, ahead)
        ok &= abs(q[0] - 1) < 1e-9 and abs(q[1]) < 1e-9
        # 1 m to the drone's RIGHT (clockwise from above) -> y = +1; 1 m up -> z = -1
        r = (pa[0] + math.cos(h - math.pi / 2), pa[1] + math.sin(h - math.pi / 2), pa[2] + 1.0)
        q = studio_point(fr, r)
        ok &= abs(q[0]) < 1e-9 and abs(q[1] - 1) < 1e-9 and abs(q[2] + 1) < 1e-9
        # map_to_motive inverts the map calibration model
        al = {"theta_deg": random.uniform(-180, 180), "t_m": [random.uniform(-3, 3) for _ in range(3)],
              "scale": random.uniform(0.95, 1.05)}
        pm = (random.uniform(-5, 5), random.uniform(-5, 5), random.uniform(-1, 1))
        mp = _mul(M_of(al["theta_deg"]), pm)
        m = tuple(al["scale"] * mp[i] + al["t_m"][i] for i in range(3))
        back = map_to_motive(al, *m)
        ok &= max(abs(back[i] - pm[i]) for i in range(3)) < 1e-9
    print("studio_frame selftest:", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if selftest() else 1)
