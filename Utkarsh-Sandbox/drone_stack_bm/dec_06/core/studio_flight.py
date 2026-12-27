#!/usr/bin/env python3
"""Flight core for the studio (nov_20).

What it adds on top of Baseline/vision_drone.py (same PX4 calls, same mocap
stream, same frame conversion):
  - startup HANDOFF: relocalize with the map on the pad, then track without
    the map at full rate, in studio coordinates (pad = 0,0,0)
  - pre-arm checks: on the pad (position + heading), tracking fps, PX4 health
  - smooth setpoints: an acceleration-limited planner sends position AND
    velocity, so PX4 tracks a moving point instead of jumping between targets
  - fence clamp on every setpoint, before it goes to PX4
  - watchdog: pose JUMP (false match), tracking LOST, hard-fence BREACH
    -> hold, then land straight down
  - pilot override: if the flight mode leaves OFFBOARD, the script stops
    commanding and does NOT fight the pilot
  - CSV flight log in flight_logs/

Offline self-test of the motion math (no camera, no PX4):
    ./run studio_flight --selftest
"""
import csv
import math
import os
import sys
import threading
import time

from core import perf
from core import studio_config as cfg
from core.fence import Fence, KeepOut, contains, wrap_deg
from core.halves import Half

# Appended to every flight CSV row. t_unix = wall clock of the row (same clock as the mocap
# arrival stamps). mc_* = OptiTrack pose of THIS drone's rigid body in the MOTIVE frame
# (metres, Z up, yaw + = anticlockwise from above); mocap_align.py maps it to the studio map.
# mc_age_ms = how old that pose was when the row was written (the row is written after the camera
# grab, ~33 ms after t_unix / t, which are read before it). Blank = no mocap.
MOCAP_COLS = ["t_unix", "mc_x", "mc_y", "mc_z", "mc_qx", "mc_qy", "mc_qz", "mc_qw", "mc_yaw",
              "mc_err_mm", "mc_ok", "mc_age_ms", "mc_frame"]
# Dec 20 (paper flights), appended after MOCAP_COLS:
#   cov_* = the ZED's own reported pose covariance, studio axes (m^2; cov_yaw in rad^2) -
#           input to the covariance (k-sigma) baseline. Blank if the SDK gives none.
#   mc_s* = the same mocap pose in the STUDIO frame (studio_frame.json + mocap_body_<host>.json):
#           the referee, directly comparable with x, y, z, yaw in pad-start flights. Blank if not surveyed.
#           In --start map flights x, y, z are in the MAP frame instead (convert before comparing).
RUNTIME_INFO = {}   # PX4 version etc., read by the logbook (meta.json "stack")

EXTRA_COLS = ["cov_xx", "cov_yy", "cov_xy", "cov_zz", "cov_yaw", "mc_sx", "mc_sy", "mc_sz", "mc_syaw",
              "start_mode"]


class FlightAbort(Exception):
    """A watchdog fault: hold + land."""


class PilotOverride(Exception):
    """The pilot switched out of offboard: stop commanding, don't land."""


# ======================================================================
# Planner: smooth, acceleration-limited setpoints (pure python, testable)
# ======================================================================

def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _norm(v):
    return math.sqrt(sum(x * x for x in v))


def _limit(v, m):
    n = _norm(v)
    return v if n <= m or n == 0 else tuple(x * m / n for x in v)


class Planner:
    """Produces (position, velocity, yaw_deg) setpoints at every tick.

    modes:
      hold   - stay at the current setpoint (decelerating smoothly)
      goto   - glide to a goal point, accel-limited, stopping exactly on it
      circle - fly an arc/laps around a center with a smooth speed profile
    """

    def __init__(self, vmax=cfg.V_MAX, vzmax=cfg.VZ_MAX, amax=cfg.A_MAX, yaw_rate=cfg.YAW_RATE_DPS):
        self.vmax, self.vzmax, self.amax, self.yaw_rate = vmax, vzmax, amax, yaw_rate
        self.lock = threading.Lock()
        self.pos = (0.0, 0.0, 0.0)
        self.vel = (0.0, 0.0, 0.0)
        self.yaw = 0.0
        self.mode = "hold"
        self.goal = self.pos
        self.goal_yaw = None
        self.c = None          # circle parameters
        self.traj = None       # Trajectory being played back (loiter legs / scans)
        self.traj_t = 0.0
        self.acc = (0.0, 0.0, 0.0)
        self.done = True
        self.t = 0.0
        self.keepout = None    # fence.KeepOut (pole + soft net line), set by StudioDrone; None = no guard
        self.meas = None       # (pos, vel, t) measured drone state, from observe()
        self.guard_hits = []   # which lines the drone-state guard acted on this tick

    # ---- commands (any thread) ----
    def reset(self, pos, yaw):
        with self.lock:
            self.pos, self.vel, self.yaw = tuple(pos), (0.0, 0.0, 0.0), yaw
            self.mode, self.goal, self.goal_yaw, self.done = "hold", tuple(pos), None, True

    def hold(self):
        with self.lock:
            self.mode, self.goal, self.goal_yaw, self.done = "goto", self.pos, None, True

    def freeze_at(self, pos, yaw):
        """Fault response: command exactly where the drone is, zero velocity."""
        with self.lock:
            self.traj = None
            self.pos, self.vel, self.yaw = tuple(pos), (0.0, 0.0, 0.0), yaw
            self.mode, self.goal, self.goal_yaw, self.done = "goto", tuple(pos), None, True

    def go_to(self, goal, yaw=None, vmax=None):
        with self.lock:
            self.mode, self.goal, self.goal_yaw = "goto", self._outside_keepout(tuple(goal)), yaw
            self._goto_vmax = vmax or self.vmax
            self.done = False

    def circle(self, center, radius, start_angle_deg, total_deg, z, speed, yaw_mode="pole"):
        with self.lock:
            self.mode = "circle"
            self.c = {"cx": center[0], "cy": center[1], "r": radius,
                      "a0": math.radians(start_angle_deg), "dir": 1.0 if total_deg >= 0 else -1.0,
                      "L": radius * math.radians(abs(total_deg)), "z": z, "v": speed,
                      "s": 0.0, "sd": 0.0, "yaw_mode": yaw_mode, "t0": self.t}
            self.done = False

    def play(self, traj):
        """Play back a precomputed Trajectory (pos/vel/acc/yaw as functions of time)."""
        with self.lock:
            self.mode, self.traj, self.traj_t, self.done = "traj", traj, 0.0, False

    def is_done(self):
        with self.lock:
            return self.done

    # ---- one control tick (stream thread) ----
    def step(self, dt):
        with self.lock:
            dt = max(1e-3, min(dt, 0.2))
            self.t += dt
            self.acc = (0.0, 0.0, 0.0)
            if self.mode == "circle":
                self._step_circle(dt)
            elif self.mode == "traj":
                self._step_traj(dt)
            else:
                self._step_goto(dt)
            return self.pos, self.vel, self.yaw

    def _step_traj(self, dt):
        self.traj_t = min(self.traj.duration, self.traj_t + dt)
        pos, vel, acc, yaw = self.traj.sample(self.traj_t)
        self.pos, self.vel, self.acc, self.yaw = tuple(pos), tuple(vel), tuple(acc), yaw
        if self.traj_t >= self.traj.duration:
            self.vel, self.acc = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
            self.mode, self.goal, self.goal_yaw, self.traj = "goto", self.pos, None, None
            self.done = True

    def _rate_limit_yaw(self, target, dt):
        err = wrap_deg(target - self.yaw)
        mx = self.yaw_rate * dt
        self.yaw = wrap_deg(self.yaw + max(-mx, min(mx, err)))


    # ---- keep-out guard: pole + net (goto mode only; loiter trajectories are pre-planned clear of it) ----
    # self.keepout is a fence.KeepOut (the 2.75 m pole circle and the soft net line). Two layers:
    #  1) SETPOINT layer: goals / setpoints stay GUARD_SP_MARGIN_M on the safe side, and the setpoint's
    #     inward speed is limited so it can stop there (allowing POLE_GUARD_LAG_S of drone lag).
    #  2) DRONE layer (Phase 2): from the drone's MEASURED position + velocity (observe()), predict where
    #     it would stop. If that is closer than GUARD_DRONE_MARGIN_M to a line, pull the setpoint out
    #     level with the drone and remove any inward velocity, so the drone brakes now.
    #     (F03: the setpoint parked on the ring while the drone, 0.3 m behind and doing 0.66 m/s
    #      inward, carried on 0.27 m past it to 2.73 m.)

    def observe(self, pos, vel, t=None):
        """Measured drone position + velocity (studio frame), from the tracking loop."""
        with self.lock:
            self.meas = (tuple(pos), tuple(vel), self.t if t is None else t)

    def _keepout_shape(self):
        k = self.keepout
        if k is None:
            return None
        if isinstance(k, tuple):                                # old form (cx, cy, R_guard): pole only
            from core.fence import KeepOut
            m = getattr(cfg, "POLE_GUARD_MARGIN_M", 0.25)
            k = self.keepout = KeepOut(circles=[(k[0], k[1], k[2] - m)])
        return k

    def _sp_margin(self):
        return getattr(cfg, "POLE_GUARD_MARGIN_M", 0.25)

    def _outside_keepout(self, goal):
        """A goal on the wrong side of (or too close to) a line is moved out to the margin."""
        k = self._keepout_shape()
        if k is None:
            return goal
        x, y = k.project(goal[0], goal[1], self._sp_margin())
        return (x, y, goal[2])

    def _detour(self, err):
        """Direction to fly. If the straight line to the goal passes inside the pole circle (+ margin),
        aim at a point a little way round the circle instead (the side the goal is on), so the
        setpoint slides round the pole rather than pushing into it. (The net is convex: no detour.)"""
        k = self._keepout_shape()
        if k is None:
            return err
        for cx, cy, R0 in k.circles:
            R = R0 + self._sp_margin()
            x, y = self.pos[0], self.pos[1]
            sx, sy = err[0], err[1]
            L2 = sx * sx + sy * sy
            if L2 < 1e-9:
                return err
            t = max(0.0, min(1.0, ((cx - x) * sx + (cy - y) * sy) / L2))
            if math.hypot(x + t * sx - cx, y + t * sy - cy) >= R - 1e-6:
                continue                   # straight line is clear of this circle
            rr = max(math.hypot(x - cx, y - cy), R)
            a = math.atan2(y - cy, x - cx)
            b = math.atan2(y + sy - cy, x + sx - cx)
            d = math.remainder(b - a, 2 * math.pi)
            step = min(abs(d), 0.6 / rr)       # aim 0.6 m along the arc
            a2 = a + math.copysign(step, d if abs(d) > 1e-9 else 1.0)
            return (cx + rr * math.cos(a2) - x, cy + rr * math.sin(a2) - y, err[2])
        return err

    def _brake_for_keepout(self):
        """Layer 1: limit the setpoint's speed TOWARD each line so it can stop at the margin, allowing
        for how far the drone trails it. Sideways speed is untouched."""
        k = self._keepout_shape()
        if k is None:
            return
        a_b = 0.8 * self.amax
        lag = getattr(cfg, "POLE_GUARD_LAG_S", 0.8)
        for d, nx, ny, _kind in k.constraints(self.pos[0], self.pos[1]):
            room = max(0.0, d - self._sp_margin())
            if room > 3.0:
                continue
            v_out = self.vel[0] * nx + self.vel[1] * ny        # + = toward the safe side
            # v * lag + v^2 / (2 a) <= room   ->   v = -a lag + sqrt((a lag)^2 + 2 a room)
            v_min = -(-a_b * lag + math.sqrt((a_b * lag) ** 2 + 2.0 * a_b * room))
            if v_out < v_min:
                kk = v_min - v_out
                self.vel = (self.vel[0] + kk * nx, self.vel[1] + kk * ny, self.vel[2])

    def _guard_drone(self):
        """Layer 2: brake from the drone's measured state. Returns the names of the lines that triggered
        ('pole', 'south net', ...)."""
        k = self._keepout_shape()
        meas = getattr(self, "meas", None)
        if k is None or meas is None or self.t - meas[2] > 0.3:
            return []
        (px, py, _pz), (vx, vy, _vz), _t = meas
        margin = getattr(cfg, "GUARD_DRONE_MARGIN_M", 0.25)
        lag = getattr(cfg, "GUARD_DRONE_LAG_S", 0.3)
        a_d = 0.8 * self.amax
        hit = []
        names = k.names() if hasattr(k, "names") else None
        for i, (d_dr, nx, ny, kind) in enumerate(k.constraints(px, py)):
            if d_dr > 3.0:
                continue
            v_in = -(vx * nx + vy * ny)                        # + = drone heading toward the line
            stop = d_dr - (v_in * lag + v_in * v_in / (2.0 * a_d)) if v_in > 0 else d_dr
            if stop >= margin:
                continue
            # setpoint no further in than the drone, and no inward velocity feed-forward
            d_sp = (self.pos[0] - px) * nx + (self.pos[1] - py) * ny   # setpoint relative to drone, along n
            if d_sp < 0.0:                                     # (at most PULL_M per tick: no big steps)
                pull = min(-d_sp, getattr(cfg, "GUARD_PULL_M", 0.05))
                self.pos = (self.pos[0] + pull * nx, self.pos[1] + pull * ny, self.pos[2])
            v_out = self.vel[0] * nx + self.vel[1] * ny
            if v_out < 0.0:
                self.vel = (self.vel[0] - v_out * nx, self.vel[1] - v_out * ny, self.vel[2])
            hit.append(names[i] if names else kind)    # 'pole' / 'south net' ...
        return hit

    def _step_goto(self, dt):
        vmax = getattr(self, "_goto_vmax", self.vmax)
        err = _sub(self.goal, self.pos)
        dist = _norm(err)
        if dist < 1e-4 and _norm(self.vel) < 1e-3:
            self.pos, self.vel = self.goal, (0.0, 0.0, 0.0)
            if self.goal_yaw is None or abs(wrap_deg(self.goal_yaw - self.yaw)) < 0.5:
                self.done = True
        else:
            # speed that still lets us stop exactly on the goal (braking planned at 80%
            # of the accel limit so the accel-limited velocity can follow the curve)
            vmag = min(vmax, math.sqrt(2.0 * 0.8 * self.amax * dist))
            aim = self._detour(err)            # straight line crosses the pole keep-out -> go round it
            an = _norm(aim)
            v_des = tuple(e / an * vmag for e in aim) if an > 1e-9 else (0.0, 0.0, 0.0)
            # separate vertical cap
            if abs(v_des[2]) > self.vzmax:
                k = self.vzmax / abs(v_des[2])
                v_des = tuple(x * k for x in v_des)
            dv = _limit(_sub(v_des, self.vel), self.amax * dt)
            self.vel = tuple(v + d for v, d in zip(self.vel, dv))
            self._brake_for_keepout()          # never head inward faster than we can stop
            step = tuple(v * dt for v in self.vel)
            if _norm(step) >= dist:              # don't overshoot
                self.pos, self.vel = self.goal, (0.0, 0.0, 0.0)
            else:
                self.pos = tuple(p + s for p, s in zip(self.pos, step))
        self.guard_hits = self._guard_drone()  # every tick, even parked: brake from where the DRONE is
        if self.guard_hits:
            self.done = False                  # setpoint was pulled off the goal; it will glide back
        if self.goal_yaw is not None:
            self._rate_limit_yaw(self.goal_yaw, dt)

    def _step_circle(self, dt):
        c = self.c
        remaining = c["L"] - c["s"]
        sd_des = min(c["v"], math.sqrt(max(0.0, 2.0 * 0.8 * self.amax * remaining)))
        c["sd"] += max(-self.amax * dt, min(self.amax * dt, sd_des - c["sd"]))
        c["s"] = min(c["L"], c["s"] + c["sd"] * dt)
        th = c["a0"] + c["dir"] * c["s"] / c["r"]
        x = c["cx"] + c["r"] * math.cos(th)
        y = c["cy"] + c["r"] * math.sin(th)
        tx, ty = -math.sin(th) * c["dir"], math.cos(th) * c["dir"]   # unit tangent
        self.pos = (x, y, c["z"])
        self.vel = (tx * c["sd"], ty * c["sd"], 0.0)
        to_pole = math.degrees(math.atan2(c["cy"] - y, c["cx"] - x))
        travel = math.degrees(math.atan2(ty, tx))
        if c["yaw_mode"] == "travel":
            target = travel
        elif c["yaw_mode"] == "sweep":   # scan: look along travel, sweeping +-50 deg
            target = travel + 50.0 * math.sin(2 * math.pi * (self.t - c["t0"]) / 10.0)
        else:                             # "pole": keep the best-mapped landmark in view
            target = to_pole
        self._rate_limit_yaw(target, dt)
        if c["s"] >= c["L"] - 1e-6 and c["sd"] < 1e-3:
            c["sd"] = 0.0
            self.vel = (0.0, 0.0, 0.0)
            self.mode, self.goal, self.goal_yaw = "goto", self.pos, None
            self.done = True


def check_circle_inside(fence, center, radius, z, step_deg=2.0):
    """Every point of the circle must already be inside the soft fence and
    outside the pole keep-out (we refuse rather than let the clamp bend it)."""
    bad = []
    for i in range(int(360 / step_deg)):
        th = math.radians(i * step_deg)
        p = (center[0] + radius * math.cos(th), center[1] + radius * math.sin(th), z)
        _, _, _, clamped = fence.clamp(*p)
        if clamped:
            bad.append(i * step_deg)
    return bad


def max_safe_radius(fence, center, z, r_min, r_hi=12.0):
    r_lo, r_hi_ok = r_min, None
    if check_circle_inside(fence, center, r_lo, z):
        return None
    r = r_lo
    while r <= r_hi:
        if check_circle_inside(fence, center, r, z):
            break
        r_hi_ok = round(r, 2)
        r += 0.05
    return r_hi_ok


def pole_expectation(pose, pole, intr, half_width=cfg.POLE_HALF_WIDTH_M, max_rel_deg=40.0):
    """Where the pole's near face should appear for a camera at `pose` (studio
    frame: x fwd, y right, yaw deg clockwise). Returns pixel column u, expected
    depth (ZED depth = distance along the optical axis), bearing relative to the
    camera, and whether it is comfortably inside the image."""
    x, y, _, yaw = pose
    dx, dy = pole[0] - x, pole[1] - y
    dist = math.hypot(dx, dy)
    rel = wrap_deg(math.degrees(math.atan2(dy, dx)) - yaw)     # + = to the right in the image
    in_view = abs(rel) <= max_rel_deg
    u = intr["cx"] + intr["fx"] * math.tan(math.radians(rel)) if abs(rel) < 89 else float("nan")
    depth = max(0.0, dist - half_width) * math.cos(math.radians(rel))
    return {"u": u, "depth": depth, "rel_deg": rel, "dist": dist, "in_view": in_view}


# ======================================================================
# StudioDrone: camera + PX4 + watchdog
# ======================================================================

class StudioDrone:
    def __init__(self, connection_url=cfg.CONNECTION_URL, use_px4=True, armable=True, tag="flight"):
        self.connection_url = connection_url
        self.use_px4 = use_px4
        self.armable = armable and use_px4
        self.fence = Fence.load()
        self.planner = Planner()
        # follow/patrol/goto setpoints stay clear of the pole keep-out AND the soft net line, braking
        # from the setpoint and from the drone's measured state (Planner keep-out guard, Phase 2)
        self.planner.keepout = KeepOut.from_fence(self.fence)
        self.half = Half.from_config(self.fence)   # None = whole room; else stay on this drone's side
        self.home = None              # (x, y, z, yaw) where it armed: altitudes are measured from home z
        self.pose = None              # (x, y, z, yaw_deg) in studio frame
        self.fps = 0.0
        self.lost = 0
        self.fault = None
        self.flying = False
        self.commanding = True        # False = stop sending offboard setpoints (pilot / PX4 land has control)
        self.clamped_count = 0
        self.guard_ticks = 0
        self.breach_since = None
        self.prox_min = None          # closest mocap centre distance to the other drone while flying
        self._prox_seen = {}          # rigid body -> (t_rx of last valid frame, (x, y, z))
        self.running = False
        self._thread = None
        self._last_mode_check = 0.0
        self._mode_api_ok = True
        self._pole_req = threading.Event()
        self._pole_result = None
        self._pole_done = threading.Event()
        self._recent = []             # (t, x, y, z) for the steadiness gate
        os.makedirs(cfg.LOG_DIR, exist_ok=True)
        self.log_path = os.path.join(cfg.LOG_DIR, time.strftime(f"{tag}_%Y%m%d_%H%M%S.csv"))
        self._log_fh = open(self.log_path, "w", newline="")
        self._log = csv.writer(self._log_fh)
        self._log.writerow(["t", "fps", "x", "y", "z", "yaw", "sp_x", "sp_y", "sp_z", "sp_yaw",
                            "vx", "vy", "vz", "clamped", "breach", "fault", "flying"] + MOCAP_COLS + EXTRA_COLS)
        self._t0 = time.time()
        self.mc = None                # OptiTrack reader (ground truth only, started in connect())
        self._cov = None              # latest ZED pose covariance (studio axes), see EXTRA_COLS
        self._planner_seeded = False  # planner starts at (0,0,0) until the first pose: seed it there
        self._cov_api = True
        from core import studio_frame as _sf
        self._sf = _sf
        self._sframe, self._sbody = _sf.load_frame(), _sf.load_body()   # referee logging only
        self._mc_tag = tag
        perf.start(os.path.join(cfg.LOG_DIR, "perf", time.strftime(f"perf_{tag}_%Y%m%d_%H%M%S.csv")))

    # ---------------- setup ----------------
    def _measured_velocity(self, now, window=0.2):
        """Drone velocity from the last ~0.2 s of tracked poses (studio frame), or None."""
        r = self._recent
        if len(r) < 3 or now - r[-1][0] > 0.15:
            return None
        j = len(r) - 1
        while j > 0 and r[-1][0] - r[j - 1][0] <= window:
            j -= 1
        dt = r[-1][0] - r[j][0]
        if dt < 0.05:
            return None
        return ((r[-1][1] - r[j][1]) / dt, (r[-1][2] - r[j][2]) / dt, (r[-1][3] - r[j][3]) / dt)

    def connect(self):
        import pyzed.sl as sl
        from core.zed_utils import start_tracking, open_camera
        self.sl = sl
        print(self.fence.describe())
        if self.half:
            print(self.half.describe())
        self.zed = open_camera()
        try:
            cam = self.zed.get_camera_information().camera_configuration.calibration_parameters.left_cam
            self.intr = {"fx": float(cam.fx), "cx": float(cam.cx), "cy": float(cam.cy)}
        except Exception as e:
            self.intr = None
            print(f"  (camera intrinsics unavailable: {e} - pole check disabled)")
        reader, _ = start_tracking(self.zed, self.fence.pad)
        reader.stop()   # our own loop takes over the camera from here
        self._start_mocap()

        if self.use_px4:
            from mavsdk import ComponentType, Configuration, Mavsdk
            from mavsdk.plugins.action import Action
            from mavsdk.plugins.mocap import Mocap
            from mavsdk.plugins.offboard import Offboard
            from mavsdk.plugins.telemetry import Telemetry
            self.mavsdk = Mavsdk(Configuration.create_with_component_type(ComponentType.GROUND_STATION))
            self.mavsdk.add_any_connection(self.connection_url)
            self.drone = self.mavsdk.first_autopilot(5.0)
            self.mocap = Mocap(self.drone)
            self.offboard = Offboard(self.drone)
            self.telemetry = Telemetry(self.drone)
            self.action = Action(self.drone)
            try:
                from mavsdk.plugins.info import Info
                fv = Info(self.drone).get_version()
                RUNTIME_INFO["px4"] = f"{fv.flight_sw_major}.{fv.flight_sw_minor}.{fv.flight_sw_patch}"
                RUNTIME_INFO["px4_git"] = getattr(fv, "flight_sw_git_hash", None)
            except Exception as e:
                RUNTIME_INFO["px4"] = f"unknown ({type(e).__name__})"

        self.running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        time.sleep(3.0)
        if self.pose is None:
            raise RuntimeError("No tracked pose after the handoff.")
        self.planner.reset(self.pose[:3], self.pose[3])
        if self.use_px4:   # EKF2 may need a few s to pick vision back up after a long idle
            t_end = time.time() + 20.0
            while not self.telemetry.health().is_local_position_ok:
                if time.time() > t_end:
                    raise RuntimeError("PX4 local position not OK after 20 s (is vision reaching EKF2?).")
                print("\r  waiting for PX4 local position...", end="", flush=True)
                time.sleep(0.5)
            print("\r  PX4 local position OK.              ")
        print(f"Start mode: {cfg.START_MODE} ({'map-free, from the surveyed pad constant' if cfg.START_MODE == 'pad' else 'map relocalization (frozen baseline)'})"
              f"; fence {os.path.basename(cfg.FENCE_FILE)}; referee frame "
              f"{'OK' if self._sframe and self._sbody else 'NOT SURVEYED (mc_s* blank)'}")
        try:
            from core.zed_utils import CAMERA_INFO, software_versions
            sv = software_versions()
            print(f"Stack: ZED SDK {sv.get('zed_sdk')} (camera SN {CAMERA_INFO.get('serial')}, FW {CAMERA_INFO.get('camera_fw')}, "
                  f"calib {CAMERA_INFO.get('calib')} CV_HD {CAMERA_INFO.get('calib_cv_hd')}), "
                  f"numpy {sv.get('numpy')}, PX4 {RUNTIME_INFO.get('px4', '-')}")
        except Exception:
            pass
        print(f"Connected. Tracking {self.fps:.0f} fps, pose x={self.pose[0]:+.2f} y={self.pose[1]:+.2f} "
              f"yaw={self.pose[3]:+.1f}. Log: {self.log_path}")

    # ---------------- OptiTrack ground truth (measures only, never flies) ----------------
    def _start_mocap(self):
        """Start logging OptiTrack. Any failure just leaves the mocap columns empty."""
        if not getattr(cfg, "MOCAP_ENABLE", False) or getattr(cfg, "MOCAP_RB_ID", None) is None:
            return
        try:
            from core.mocap import MocapReader
            path = os.path.join(cfg.LOG_DIR, "mocap", time.strftime(f"mocap_{self._mc_tag}_%Y%m%d_%H%M%S.csv"))
            r = MocapReader(log_path=path)
            if r.start(timeout=2.0):
                self.mc = r
                print(f"  mocap: logging rigid body {cfg.MOCAP_RB_ID} from {r.server} (ground truth only)")
            else:
                r.stop()
                print("  mocap: Motive not answering - flying without ground truth (columns left empty)")
        except BaseException as e:            # incl. SystemExit from inside the SDK: never stop a flight
            if isinstance(e, KeyboardInterrupt):
                raise
            self.mc = None
            print(f"  mocap: disabled ({type(e).__name__}: {e})")

    def _mocap_cols(self, now):
        """This drone's latest mocap pose for the CSV row (Motive frame, m / deg), blanks if none,
        followed by EXTRA_COLS (ZED covariance, the mocap pose in the studio frame, start mode)."""
        c = self._cov
        cov = ([f"{c[0]:.6g}", f"{c[1]:.6g}", f"{c[2]:.6g}", f"{c[3]:.6g}", f"{c[4]:.6g}"] if c else [""] * 5)
        tail_blank = cov + [""] * 4 + [cfg.START_MODE]
        blank = [f"{now:.4f}"] + [""] * (len(MOCAP_COLS) - 1) + tail_blank
        if self.mc is None:
            return blank
        try:
            v = self.mc.latest(cfg.MOCAP_RB_ID)
            if v is None:
                return blank
            ss = [""] * 4
            if self._sframe and self._sbody and v["valid"]:
                q = self._sf.motive_to_studio(self._sframe, self._sbody, v["x"], v["y"], v["z"], v["yaw_deg"])
                ss = [f"{q[0]:.4f}", f"{q[1]:.4f}", f"{q[2]:.4f}", f"{q[3]:.2f}"]
            return [f"{now:.4f}", f"{v['x']:.4f}", f"{v['y']:.4f}", f"{v['z']:.4f}",
                    f"{v['qx']:.5f}", f"{v['qy']:.5f}", f"{v['qz']:.5f}", f"{v['qw']:.5f}",
                    f"{v['yaw_deg']:.2f}", f"{v['err_mm']:.2f}", int(v["valid"]),
                    f"{(time.time() - v['t_rx']) * 1000.0:.1f}", v["frame"]] + cov + ss + [cfg.START_MODE]
        except Exception:
            return blank

    # ---------------- stream loop (camera rate) ----------------
    def _loop(self):
        sl = self.sl
        runtime = sl.RuntimeParameters()
        zpose = sl.Pose()
        cov = None
        if self.use_px4:
            from mavsdk.plugins.mocap import AngleBody, Covariance, PositionBody, VisionPositionEstimate
            from mavsdk.plugins.offboard import PositionNedYaw
            try:
                from mavsdk.plugins.offboard import VelocityNedYaw
            except ImportError:
                VelocityNedYaw = None
            cov = Covariance([float("nan")] * 21)
        acc_api = None   # None = untested, True/False after the first try
        try:
            from mavsdk.plugins.offboard import AccelerationNed
        except Exception:
            AccelerationNed = None
        depth_mat = sl.Mat() if hasattr(sl, "Mat") else None
        stamps, prev, prev_t, last = [], None, None, time.time()
        first = True
        while self.running:
            now = time.time()
            dt, last = now - last, now
            if not first:
                perf.add("loop_period", dt * 1000.0)      # time between camera-loop iterations
            first = False
            pw = perf.now()
            pg = perf.now()
            grabbed = self.zed.grab(runtime) == sl.ERROR_CODE.SUCCESS
            perf.mark("loop_grab", pg)                    # includes the detector frame tap when active
            if grabbed:
                pp = perf.now()
                st = self.zed.get_position(zpose, sl.REFERENCE_FRAME.WORLD)
                if st == sl.POSITIONAL_TRACKING_STATE.OK:
                    tx, ty, tz = zpose.get_translation().get()
                    from core.zed_utils import zed_rpy
                    roll, pitch, yaw = zed_rpy(zpose)
                    x, y, z = float(tx), float(-ty), float(-tz)
                    yaw_deg = wrap_deg(math.degrees(-float(yaw)))
                    if prev is not None:
                        d = math.dist((x, y, z), prev)
                        if d > cfg.FLIGHT_JUMP_M and d / max(now - prev_t, 1e-3) > cfg.JUMP_SPEED_MPS:
                            self._set_fault(f"JUMP {d:.2f} m in one frame (false match?)", (x, y, z), yaw_deg)
                    prev, prev_t = (x, y, z), now
                    self.pose = (x, y, z, yaw_deg)
                    if not self._planner_seeded:   # else the first ~3 s aim at (0,0) = pad A (clamped on B)
                        self.planner.reset((x, y, z), yaw_deg)
                        self._planner_seeded = True
                    if self._cov_api:
                        try:   # ZED frame (z up, y left) -> studio axes: y and z flip, so xy flips sign
                            cz = zpose.pose_covariance
                            self._cov = (float(cz[0]), float(cz[7]), -float(cz[1]), float(cz[14]), float(cz[35]))
                        except Exception:
                            self._cov_api = False
                            self._cov = None
                    self.lost = 0
                    stamps.append(now)
                    self._recent.append((now, x, y, z))
                    while self._recent and self._recent[0][0] < now - 2.0:
                        self._recent.pop(0)
                    if self._pole_req.is_set():
                        self._pole_result = self._measure_pole(depth_mat)
                        self._pole_req.clear()
                        self._pole_done.set()
                    perf.mark("loop_pose", pp)
                    if self.use_px4:
                        pm = perf.now()
                        self.mocap.set_vision_position_estimate(VisionPositionEstimate(
                            0, PositionBody(x, y, z), AngleBody(float(roll), float(-pitch), float(-yaw)), cov, 0))
                        perf.mark("mocap_send", pm)
                else:
                    self.lost += 1
            else:
                self.lost += 1
            while stamps and stamps[0] < now - 1.0:
                stamps.pop(0)
            self.fps = float(len(stamps))

            # ---- watchdog ----
            if self.flying and self.lost > cfg.LOST_FRAMES:
                self._set_fault(f"TRACKING LOST for {self.lost} frames")
            reasons = list(self.fence.breach(*self.pose[:3])) if self.pose else []
            if self.half and self.pose:
                hb = self.half.breach(self.pose[0], self.pose[1])
                if hb:
                    reasons.append(hb)
            if self.flying and reasons:
                if self.breach_since is None:
                    self.breach_since = now
                    self.planner.hold()
                    print(f"\n  ! BREACH: {'; '.join(reasons)} - holding")
                elif now - self.breach_since > cfg.BREACH_HOLD_S:
                    self._set_fault(f"BREACH for {cfg.BREACH_HOLD_S:.0f} s: {'; '.join(reasons)}")
            else:
                self.breach_since = None
            if self.flying and getattr(cfg, "PROX_TRIP_M", 0) > 0:
                pr = self._proximity(now)
                if pr:
                    self._set_fault(pr)

            # ---- setpoint ----
            ps = perf.now()
            mv = self._measured_velocity(now)
            if mv is not None and self.pose is not None and self.lost == 0:
                self.planner.observe(self.pose[:3], mv)
            sp, vel, sp_yaw = self.planner.step(dt)
            if self.planner.guard_hits:
                self.guard_ticks += 1                 # drone-state keep-out guard braked this tick
            perf.mark("planner_step", ps)
            cx, cy, cz, clamped = self.fence.clamp(*sp)
            if self.half:                             # stay on this drone's side of the pole line
                hx, hy, hc = self.half.clamp(cx, cy)
                if hc:
                    cx, cy, cz, _c2 = self.fence.clamp(hx, hy, cz)
                    clamped = True
            if clamped:
                self.clamped_count += 1
                vel = (0.0, 0.0, 0.0)     # never feed-forward toward a clamped edge
            acc = (0.0, 0.0, 0.0) if clamped else self.planner.acc
            # Camera-frame setpoint -> body-origin setpoint. The map, fence, planner and log
            # are all in ZED (left lens) coordinates, but PX4 holds its BODY origin on the
            # setpoint (EKF2_EV_POS_* tells it where the lens is). Without this the lens
            # sits CAM_LEVER_ARM_M (rotated by heading) past every target (F11: ~0.15 m).
            lx, ly, lz = getattr(cfg, "CAM_LEVER_ARM_M", (0.0, 0.0, 0.0))
            _yr = math.radians(sp_yaw)
            bx = cx - (lx * math.cos(_yr) - ly * math.sin(_yr))
            by = cy - (lx * math.sin(_yr) + ly * math.cos(_yr))
            bz = cz - lz
            po = perf.now()
            if self.use_px4 and self.commanding:
                sent = False
                if acc_api is not False and AccelerationNed is not None and VelocityNedYaw is not None:
                    try:
                        self.offboard.set_position_velocity_acceleration_ned(
                            PositionNedYaw(bx, by, bz, sp_yaw), VelocityNedYaw(vel[0], vel[1], vel[2], sp_yaw),
                            AccelerationNed(acc[0], acc[1], acc[2]))
                        acc_api, sent = True, True
                    except Exception as e:
                        if acc_api is None:
                            print(f"\n  (acceleration feed-forward unavailable: {e}; using position+velocity)")
                        acc_api = False
                if not sent:
                    if VelocityNedYaw is not None:
                        self.offboard.set_position_velocity_ned(
                            PositionNedYaw(bx, by, bz, sp_yaw), VelocityNedYaw(vel[0], vel[1], vel[2], sp_yaw))
                    else:
                        self.offboard.set_position_ned(PositionNedYaw(bx, by, bz, sp_yaw))
            if self.use_px4 and self.commanding:
                perf.mark("offboard_send", po)
            pc = perf.now()
            p = self.pose or (float("nan"),) * 4
            self._log.writerow([f"{now - self._t0:.3f}", f"{self.fps:.0f}",
                                *(f"{v:.3f}" for v in p[:3]), f"{p[3]:.1f}",
                                f"{cx:.3f}", f"{cy:.3f}", f"{cz:.3f}", f"{sp_yaw:.1f}",
                                *(f"{v:.3f}" for v in vel), int(clamped), "|".join(reasons),
                                self.fault or "", int(self.flying)] + self._mocap_cols(now))
            perf.mark("csv_write", pc)
            perf.mark("loop_work", pw)                    # whole iteration, excluding nothing

    def _measure_pole(self, depth_mat):
        """Runs in the camera thread. Compares the depth at the pixel where the pole
        SHOULD be (from the pose + the taught pole position) with the predicted distance."""
        if self.intr is None or depth_mat is None or self.pose is None:
            return {"ok": False, "why": "pole check unavailable"}
        exp = pole_expectation(self.pose, self.fence.pole, self.intr)
        if not exp["in_view"]:
            return {"ok": False, "why": f"pole not in view (bearing {exp['rel_deg']:+.0f} deg)", **exp}
        try:   # window search: the pole's flat faces often give depth only at its edges
            from core.pole_detect import column_depths, find_pole
            self.zed.retrieve_measure(depth_mat, self.sl.MEASURE.DEPTH)
            col = column_depths(depth_mat.get_data(), self.intr["cy"])
            win = getattr(cfg, "POLE_WINDOW_DEG", 4.0)
            det = find_pole(col, self.intr, exp["u"], exp["depth"], window_deg=win,
                            tol_m=max(cfg.POLE_CHECK_TOL_M,
                                      getattr(cfg, "POLE_CHECK_TOL_FRAC", 0.0) * exp["depth"]))
        except Exception as e:
            return {"ok": False, "why": f"depth read failed: {e}", **exp}
        if not det["found"]:
            return {"ok": False, "why": f"pole not confirmed: {det['why']}", **exp}
        err = det["depth"] - exp["depth"]
        off = det["rel_deg"] - exp["rel_deg"]
        return {"ok": True, "measured": det["depth"], "err": err, "bearing_err_deg": off,
                "why": f"pole at {det['depth']:.2f} m vs predicted {exp['depth']:.2f} m ({err:+.2f}), "
                       f"{off:+.1f} deg off, {det['width_m']:.2f} m wide", **exp}

    def check_pole(self, timeout=2.0):
        """Ask the camera thread for one pole measurement; returns its result dict."""
        self._pole_done.clear()
        self._pole_req.set()
        if not self._pole_done.wait(timeout):
            self._pole_req.clear()
            return {"ok": False, "why": "pole check timed out"}
        return self._pole_result

    def steady(self, window_s=cfg.GATE_STEADY_S):
        now = time.time()
        pts = [p for p in list(self._recent) if p[0] >= now - window_s]
        if len(pts) < window_s * cfg.MIN_FPS * 0.8:
            return False, f"only {len(pts)} poses in {window_s:.1f} s"
        cx = sum(p[1] for p in pts) / len(pts)
        cy = sum(p[2] for p in pts) / len(pts)
        cz = sum(p[3] for p in pts) / len(pts)
        spread = max(math.dist((cx, cy, cz), p[1:]) for p in pts)
        return spread <= cfg.GATE_STEADY_M, f"spread {spread * 100:.1f} cm over {len(pts)} poses"

    def _proximity(self, now):
        """Tight-margin safety referee (mocap only, never used to fly). Reason string to land, else None."""
        if self.mc is None:
            return "PROXIMITY MONITOR: no mocap"
        ids = (cfg.MOCAP_RB_ID, cfg.OTHER_RB_ID)
        if None in ids:
            return "PROXIMITY MONITOR: MOCAP_RB_ID / OTHER_RB_ID not set"
        for rb in ids:
            v = self.mc.latest(rb)
            if v is not None and v["valid"]:
                self._prox_seen[rb] = (v["t_rx"], (v["x"], v["y"], v["z"]))
        # no pose or no half -> treat as near (fail safe)
        near = (self.half is None or self.pose is None
                or self.half.depth(self.pose[0], self.pose[1]) < cfg.PROX_NEAR_M)
        for rb in ids:
            seen = self._prox_seen.get(rb)
            if seen is None or now - seen[0] > cfg.PROX_BLIND_S:
                if not near:
                    return None
                who = "this drone" if rb == cfg.MOCAP_RB_ID else "the other drone"
                return f"PROXIMITY MONITOR BLIND: no valid mocap of {who} for {cfg.PROX_BLIND_S:.1f} s"
        d = math.dist(self._prox_seen[ids[0]][1], self._prox_seen[ids[1]][1])
        self.prox_min = d if self.prox_min is None else min(self.prox_min, d)
        if d < cfg.PROX_TRIP_M:
            return f"PROXIMITY {d:.2f} m to the other drone (mocap, trip {cfg.PROX_TRIP_M:.2f} m)"
        return None

    def _set_fault(self, reason, pos=None, yaw=None):
        if self.fault is None:
            self.fault = reason
            p = pos or (self.pose[:3] if self.pose else self.planner.pos)
            self.planner.freeze_at(p, yaw if yaw is not None else (self.pose[3] if self.pose else 0.0))
            print(f"\n  !!! FAULT: {reason}")

    # ---------------- helpers (main thread) ----------------
    def ground_z(self):
        """Height reference: the drone's own reading on the ground when it armed (home z).
        Before arming, the taught pad z. (B F01: the reading on pad B jumped 11 cm at the
        handoff, so altitudes from the taught pad z were 11 cm off.)"""
        return self.home[2] if self.home else self.fence.pad["z"]

    def alt_of(self, z):
        return self.ground_z() - z

    def status_line(self):
        p = self.pose
        if not p:
            return "pose: --"
        alt = self.alt_of(p[2])
        return (f"{self.fps:4.0f}fps x={p[0]:+6.2f} y={p[1]:+6.2f} alt={alt:4.2f} yaw={p[3]:+6.1f}  "
                f"net {self.fence.net_side(p[0], p[1])[:1].upper() or '?'} {self.fence.net_distance(p[0], p[1]):5.2f} m  pole {self.fence.pole_distance(p[0], p[1]):5.2f} m"
                f"{'  CLAMPED x' + str(self.clamped_count) if self.clamped_count else ''}")

    def _check_pilot(self):
        if not (self.use_px4 and self.flying and self._mode_api_ok):
            return
        now = time.time()
        if now - self._last_mode_check < 0.5:
            return
        self._last_mode_check = now
        known = ("OFFBOARD", "POSCTL", "POSITION", "ALTCTL", "ALTITUDE", "MANUAL", "STABILIZED",
                 "LAND", "HOLD", "RETURN", "MISSION", "TAKEOFF", "ACRO", "READY", "RATTITUDE")
        try:
            raw = self.telemetry.flight_mode()
            if hasattr(raw, "__aiter__") or hasattr(raw, "__await__"):
                raise TypeError("async API")
            mode = str(raw).upper()
            if not any(k in mode for k in known):
                raise TypeError(f"unrecognised value {mode!r}")
        except Exception as e:
            self._mode_api_ok = False
            print(f"\n  (flight-mode check unavailable: {e}; the RC mode switch still overrides PX4)")
            return
        if "OFFBOARD" in mode:
            self._seen_offboard = True
        elif getattr(self, "_seen_offboard", False):
            raise PilotOverride(f"flight mode is {mode}")

    def wait(self, seconds, label=""):
        end = time.time() + seconds
        while time.time() < end:
            self._tick(label)

    def wait_done(self, timeout, label=""):
        end = time.time() + timeout
        while not self.planner.is_done():
            if time.time() > end:
                raise FlightAbort(f"{label}: did not finish within {timeout:.0f} s")
            self._tick(label)
        self._tick(label)

    def _tick(self, label, wake=None):
        """One main-loop step. wake: optional threading.Event (e.g. 'new detection') that ends the
        0.1 s wait early, so new detections reach the tracker without waiting out the tick."""
        if self.fault:
            raise FlightAbort(self.fault)
        self._check_pilot()
        now = time.time()
        if now - getattr(self, "_last_status", 0.0) >= 0.1:      # status line at most 10x/s
            self._last_status = now
            print(f"\r[{label:<10}] {self.status_line()}".ljust(150), end="", flush=True)
        if wake is None:
            time.sleep(0.1)
        else:
            wake.wait(0.1)
            wake.clear()

    # ---------------- checks + maneuvers ----------------
    def preflight(self):
        problems = []
        if self.fault:
            problems.append(f"watchdog fault before takeoff: {self.fault}")
        if self.fps < cfg.MIN_FPS:
            problems.append(f"tracking at {self.fps:.0f} fps (< {cfg.MIN_FPS:.0f})")
        if self.pose is None:
            problems.append("no pose")
        else:
            ok, msg = self.fence.pad_check(*self.pose)
            if not ok:
                problems.append(f"not on the pad: {msg}")
            if self.fence.breach(*self.pose[:3]):
                problems.append("pad position is inside a breach zone")
            if self.half and self.half.depth(self.pose[0], self.pose[1]) < self.half.soft:
                problems.append(f"not in this drone's half ({self.half.side}) - check HALF in drones/<hostname>.py")
        if self.use_px4 and not self.telemetry.health().is_local_position_ok:
            problems.append("PX4 local position not OK")
        if problems:
            raise RuntimeError("PRE-FLIGHT FAILED: " + "; ".join(problems))
        print(f"Pre-flight OK: on the pad, {self.fps:.0f} fps.")

    def takeoff(self, alt=cfg.TAKEOFF_ALT_M):
        if not self.armable:
            raise RuntimeError("This session is not allowed to arm (ground mode).")
        self.preflight()
        x, y, z, yaw = self.pose
        self.planner.reset((x, y, z), yaw)
        self.home = (x, y, z, yaw)
        print("Offboard + arm...")
        self.offboard.start()
        time.sleep(1.0)
        self.action.arm()
        time.sleep(1.0)
        self.flying = True
        print(f"Climbing to {alt:.2f} m (smooth, {cfg.VZ_MAX} m/s max)")
        self.planner.go_to((x, y, self.ground_z() - alt), yaw=yaw)
        self.wait_done(30, "climb")
        self.wait(2.0, "settle")

    def go_to(self, x, y, alt, yaw=None, timeout=60, label="move"):
        z = self.ground_z() - alt
        cx, cy, cz, clamped = self.fence.clamp(x, y, z)
        if self.half:
            hx, hy, hc = self.half.clamp(cx, cy)
            if hc:
                cx, cy, cz, _c = self.fence.clamp(hx, hy, cz)
                clamped = True
        if clamped:
            print(f"\n  note: target ({x:+.2f},{y:+.2f}) is outside the safe zone -> "
                  f"clamped to ({cx:+.2f},{cy:+.2f})")
        self.planner.go_to((cx, cy, cz), yaw=yaw)
        self.wait_done(timeout, label)

    def patrol(self, laps=1.0, speed=None, yaw_mode="pole", radius=None, direction=1):
        """Fly `laps` around the pole on the circle through the drone's current
        position (= the pad circle when started above the pad)."""
        speed = speed or cfg.V_MAX
        x, y, _ = self.planner.pos
        cxp, cyp = self.fence.pole
        r_here = math.hypot(x - cxp, y - cyp)
        r = radius or r_here
        bad = check_circle_inside(self.fence, (cxp, cyp), r, self.planner.pos[2])
        if bad:
            raise RuntimeError(f"Circle r={r:.2f} m leaves the safe zone at {len(bad)} points; "
                               f"max safe radius ~{max_safe_radius(self.fence, (cxp, cyp), self.planner.pos[2], cfg.POLE_KEEPOUT_M + 0.05)} m")
        a0 = math.degrees(math.atan2(y - cyp, x - cxp))
        if abs(r - r_here) > 0.05:   # get onto the circle first
            sx, sy = cxp + r * math.cos(math.radians(a0)), cyp + r * math.sin(math.radians(a0))
            self.planner.go_to((sx, sy, self.planner.pos[2]))
            self.wait_done(60, "to circle")
        total = 360.0 * laps * (1 if direction >= 0 else -1)
        print(f"\nPatrol: {laps:g} lap(s), r={r:.2f} m around the pole, {speed:.2f} m/s, yaw={yaw_mode}")
        self.planner.circle((cxp, cyp), r, a0, total, self.planner.pos[2], speed, yaw_mode)
        lap_time = 2 * math.pi * r * abs(laps) / speed
        self.wait_done(lap_time * 1.5 + 30, "patrol")

    def return_home(self, alt=None):
        alt = alt if alt is not None else self.alt_of(self.planner.pos[2])
        hx, hy, _, hyaw = self.home
        self.go_to(hx, hy, alt, yaw=hyaw, label="home")

    def wait_disarmed(self, timeout=20.0, label="landing"):
        """Keep the vision stream alive until PX4 reports disarmed (PX4 auto-disarms
        after touchdown). Falls back to a fixed wait if the armed() API isn't usable."""
        end = time.time() + timeout
        while time.time() < end:
            try:
                armed = self.telemetry.armed()
                if not isinstance(armed, bool):
                    raise TypeError("armed() not a bool")
            except Exception:
                print("\n  (can't read armed state - waiting 10 s with vision streaming)")
                time.sleep(10.0)
                return False
            if not armed:
                print("\n  disarmed.")
                return True
            print(f"\r[{label:<10}] {self.status_line()}".ljust(150), end="", flush=True)
            time.sleep(0.2)
        print("\n  still armed after the wait - check the drone / RC")
        return False

    def land(self):
        print("\nLanding: smooth descent, then PX4 land.")
        x, y, _ = self.planner.pos
        try:
            self.planner.go_to((x, y, self.ground_z() - cfg.LAND_ALT_M))
            self.wait_done(30, "descend")
        except FlightAbort:
            pass
        self.action.land()
        self.commanding = False
        self.flying = False
        self.wait_disarmed(20.0)
        print("\nLanded.")

    def abort_land(self, reason):
        print(f"\nABORT ({reason}): holding position, then landing straight down.")
        try:
            self.planner.freeze_at(self.pose[:3], self.pose[3]) if self.pose else self.planner.hold()
            time.sleep(1.0)
            self.action.land()
            self.commanding = False
            self.flying = False
            self.wait_disarmed(30.0)
        except Exception as e:
            print(f"  land command failed ({e}) - KILL")
            self.kill()
        self.flying = False

    def kill(self):
        print("\nEMERGENCY: killing motors")
        try:
            self.action.kill()
        except Exception:
            pass
        self.flying = False

    def close(self):
        if self.prox_min is not None:
            print(f"  proximity monitor: closest approach to the other drone {self.prox_min:.2f} m "
                  f"(mocap centres, trip {cfg.PROX_TRIP_M:.2f} m)")
        if self.use_px4:
            try:
                self.offboard.stop()
            except Exception:
                pass
        self.running = False
        if self._thread:
            self._thread.join(timeout=3.0)
        try:
            self.zed.disable_positional_tracking()
            self.zed.close()
        except Exception:
            pass
        self._log_fh.close()
        if self.mc is not None:
            self.mc.stop()
            self.mc = None
        print(f"\nFlight log: {self.log_path}  (setpoints clamped {self.clamped_count} times, "
              f"keep-out guard braked the drone on {self.guard_ticks} ticks = {self.guard_ticks / 30.0:.1f} s)")
        perf.close()                      # timing table + perf_*.summary.json


# ======================================================================
# Offline self-test of the planner against the real (or synthetic) fence
# ======================================================================

def _simulate(planner, fence, dt=1 / 30, t_max=600):
    """Returns points, max horizontal speed, max accel (excluding the final
    snap-to-goal tick, which is reported separately as a velocity step), max yaw rate, time."""
    pts, prev_v, prev_yaw = [], (0.0, 0.0, 0.0), planner.yaw
    max_v = max_a = max_yaw_rate = 0.0
    t = 0.0
    planner.final_step = 0.0
    while t < t_max:
        p, v, yaw = planner.step(dt)
        a = _norm(_sub(v, prev_v)) / dt
        if _norm(v) == 0.0 and _norm(prev_v) > 0.0:   # snap-to-goal stop
            planner.final_step = max(planner.final_step, _norm(prev_v))
        else:
            max_a = max(max_a, a)
        max_v = max(max_v, _norm(v[:2]))
        max_yaw_rate = max(max_yaw_rate, abs(wrap_deg(yaw - prev_yaw)) / dt)
        prev_v, prev_yaw = v, yaw
        pts.append(p)
        t += dt
        if planner.is_done():
            break
    return pts, max_v, max_a, max_yaw_rate, t


def selftest():
    try:
        fence = Fence.load()
        print("Using your taught fence:")
    except FileNotFoundError:
        fence = Fence([(-5.5, -10.6), (15.4, -10.6), (15.5, 10.4), (-5.4, 10.5)], (4.9, 0.0),
                      {"x": 0, "y": 0, "z": 0, "yaw": 0})
        print("No taught fence - using a synthetic one:")
    print(fence.describe())
    z = fence.pad["z"] - cfg.TAKEOFF_ALT_M
    ok = True

    # 1) climb
    pl = Planner()
    pl.reset((fence.pad["x"], fence.pad["y"], fence.pad["z"]), fence.pad["yaw"])
    pl.go_to((fence.pad["x"], fence.pad["y"], z), yaw=fence.pad["yaw"])
    pts, mv, ma, myr, t = _simulate(pl, fence)
    end = pts[-1]
    good = abs(end[2] - z) < 1e-6 and ma <= cfg.A_MAX * 1.05 + 1e-6 and pl.final_step < 0.05
    ok &= good
    print(f"\nclimb to {cfg.TAKEOFF_ALT_M} m: {t:.1f} s, max accel {ma:.2f} m/s^2, final stop from "
          f"{pl.final_step * 100:.1f} cm/s -> {'OK' if good else 'FAIL'}")

    # 2) patrol: 2 laps on the pad circle, every yaw mode
    cx, cy = fence.pole
    r = math.hypot(fence.pad["x"] - cx, fence.pad["y"] - cy)
    if Half.from_config(fence):
        print(f"(patrol test skipped: this drone is restricted to half {cfg.HALF}; patrol circles the pole)")
        return _selftest_goto(fence, z, ok)
    bad = check_circle_inside(fence, (cx, cy), r, z)
    print(f"pad circle r={r:.2f} m: {'inside the safe zone' if not bad else f'LEAVES the safe zone at {len(bad)} pts'}")
    rmax = max_safe_radius(fence, (cx, cy), z, cfg.POLE_KEEPOUT_M + 0.05)
    print(f"safe patrol radius around the pole: {cfg.POLE_KEEPOUT_M + 0.05:.2f} .. {rmax} m")
    ok &= not bad
    for mode in ("pole", "travel", "sweep"):
        pl = Planner()
        pl.reset((fence.pad["x"], fence.pad["y"], z), fence.pad["yaw"])
        a0 = math.degrees(math.atan2(fence.pad["y"] - cy, fence.pad["x"] - cx))
        pl.circle((cx, cy), r, a0, 720.0, z, cfg.V_MAX, mode)
        pts, mv, ma, myr, t = _simulate(pl, fence)
        inside = all(not fence.clamp(*p)[3] for p in pts)
        back = math.hypot(pts[-1][0] - fence.pad["x"], pts[-1][1] - fence.pad["y"])
        good = (inside and back < 0.01 and mv <= cfg.V_MAX + 1e-6 and pl.final_step < 0.05
                and ma <= cfg.A_MAX * 1.05 + (cfg.V_MAX ** 2 / r) + 1e-6
                and myr <= cfg.YAW_RATE_DPS * 1.01)
        ok &= good
        print(f"2 laps yaw={mode:<6}: {t:5.1f} s, max {mv:.2f} m/s, max accel {ma:.2f} m/s^2, "
              f"max yaw rate {myr:.0f} deg/s, ends {back:.3f} m from pad, "
              f"{'all inside fence' if inside else 'LEFT FENCE'} -> {'OK' if good else 'FAIL'}")

    return _selftest_goto(fence, z, ok)


def _selftest_goto(fence, z, ok):
    # 3) goto toward a point far outside: the clamp must hold it
    far = (fence.pad["x"] - 30, fence.pad["y"], z)
    cxf, cyf, czf, clamped = fence.clamp(*far)
    pl = Planner()
    pl.reset((fence.pad["x"], fence.pad["y"], z), fence.pad["yaw"])
    pl.go_to((cxf, cyf, czf))
    pts, mv, ma, myr, t = _simulate(pl, fence)
    good = clamped and not fence.breach(*pts[-1]) and contains(fence.soft, pts[-1][:2], eps=1e-6)
    ok &= good
    print(f"goto 30 m outside -> clamped to ({cxf:+.2f},{cyf:+.2f}), "
          f"stops {fence.net_distance(*pts[-1][:2]):.2f} m inside the net line -> {'OK' if good else 'FAIL'}")
    print("\nPLANNER SELF-TEST", "PASSED" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(0 if selftest() else 1)
    print(__doc__)
