"""ZED helpers shared by the nov_19 scripts.

- camera setup identical to Baseline/vision_drone.py
- positional tracking with area memory (optionally loading studio.area)
- pose conversion to the map frame (same convention as Baseline)
- tracking / spatial-memory status as plain strings
- ZedPoseReader: background grab thread keeping the latest pose
- StatusPrinter: one live status line in the terminal
"""
import csv
import math
import os
import threading
import time

import pyzed.sl as sl

from core import studio_config as cfg
def enum_name(value):
    """'SPATIAL_MEMORY_STATUS.LOOP_CLOSED' or 'LOOP_CLOSED' -> 'LOOP_CLOSED'."""
    return str(value).split(".")[-1]


def wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


MCAP_MAGIC = b"\x89MCAP0\r\n"


def check_area_file(path):
    """.area files are MCAP: they must start AND end with the MCAP magic.
    A missing end magic means the save never finished (truncated file).
    Returns (ok, message)."""
    import os
    if not os.path.exists(path):
        return False, f"{path} does not exist"
    size = os.path.getsize(path)
    if size < 2 * len(MCAP_MAGIC):
        return False, f"{path} is too small ({size} bytes)"
    with open(path, "rb") as fh:
        head = fh.read(len(MCAP_MAGIC))
        fh.seek(-len(MCAP_MAGIC), os.SEEK_END)
        tail = fh.read(len(MCAP_MAGIC))
    if head != MCAP_MAGIC:
        return True, f"{path}: not MCAP (unknown format, can't verify) - {size / 1e6:.1f} MB"
    if tail != MCAP_MAGIC:
        return False, f"{path} is INCOMPLETE: MCAP end marker missing (save didn't finish)"
    return True, f"{path} looks complete (MCAP, {size / 1e6:.1f} MB)"


CAMERA_INFO = {}   # filled by open_camera(): logged in every flight's meta.json (software/hardware stack)


def read_zed_conf(path):
    """{section: {key: value-string}} of a ZED SN<serial>.conf (INI layout)."""
    out, sec = {}, None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("[") and line.endswith("]"):
                sec = out.setdefault(line[1:-1], {})
            elif "=" in line and sec is not None:
                k, v = line.split("=", 1)
                sec[k.strip()] = v.strip()
    return out


def calib_file_info(serial, mode=None):
    """Which calibration file this camera will open with, and its stereo convergence.
    Returns dict(mode, dir, path, exists, cv_hd, sha8, fix) - fix = the zed_calib_fix record, if any."""
    import hashlib
    import json
    mode = mode or cfg.ZED_CALIB
    d = cfg.ZED_CALIB_DIR if mode == "corrected" else cfg.ZED_FACTORY_DIR
    path = os.path.join(d, f"SN{int(serial)}.conf")
    info = {"mode": mode, "dir": d, "path": path, "exists": os.path.exists(path)}
    if info["exists"]:
        info["sha8"] = hashlib.sha256(open(path, "rb").read()).hexdigest()[:8]
        try:
            info["cv_hd"] = float(read_zed_conf(path).get("STEREO", {}).get("CV_HD"))
        except Exception:
            info["cv_hd"] = None
        fx = path[:-5] + ".fix.json"
        if mode == "corrected" and os.path.exists(fx):
            try:
                info["fix"] = json.load(open(fx))
            except Exception:
                info["fix"] = None
    return info


def first_camera_serial():
    try:
        devs = sl.Camera.get_device_list()
        return int(devs[0].serial_number) if devs else None
    except Exception:
        return None


def software_versions():
    """Versions of everything in the pose path, for the logbook and stack_check."""
    import platform
    v = {"python": platform.python_version()}
    try:
        v["zed_sdk"] = str(sl.Camera.get_sdk_version())
    except Exception:
        v["zed_sdk"] = None
    for mod in ("numpy", "scipy", "cv2", "mavsdk", "pyzed"):
        try:
            m = __import__(mod)
            v[mod] = getattr(m, "__version__", None)
        except Exception:
            v[mod] = None
    if v.get("pyzed") is None:
        try:
            from importlib.metadata import version
            v["pyzed"] = version("pyzed")
        except Exception:
            pass
    try:
        v["l4t"] = open("/etc/nv_tegra_release").readline().strip()[:60]
    except Exception:
        v["l4t"] = None
    return v


def open_camera():
    zed = sl.Camera()
    init = sl.InitParameters()
    init.camera_resolution = sl.RESOLUTION.HD720
    init.camera_fps = 30
    init.coordinate_units = sl.UNIT.METER
    init.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Z_UP_X_FWD
    init.depth_mode = sl.DEPTH_MODE.NEURAL_LIGHT
    init.camera_disable_self_calib = not cfg.ZED_SELF_CALIB
    serial = first_camera_serial()
    cal_info = calib_file_info(serial) if serial else {"mode": cfg.ZED_CALIB, "exists": None}
    if cfg.ZED_CALIB == "corrected":
        if not cal_info.get("exists"):
            raise RuntimeError(f"ZED_CALIB=corrected but {cal_info.get('path')} is missing "
                               "(./run zed_calib_fix), refusing to fall back to the factory file")
        init.optional_settings_path = cal_info["dir"].rstrip("/") + "/"
    elif cfg.ZED_CALIB != "factory":
        raise RuntimeError(f"ZED_CALIB must be 'factory' or 'corrected', not {cfg.ZED_CALIB!r}")
    err = zed.open(init)
    if err != sl.ERROR_CODE.SUCCESS:
        raise RuntimeError(f"Failed to open ZED 2i: {err}")
    try:
        info = zed.get_camera_information()
        CAMERA_INFO.update({"serial": int(info.serial_number),
                            "camera_fw": int(info.camera_configuration.firmware_version),
                            "sensors_fw": int(info.sensors_configuration.firmware_version),
                            "model": str(info.camera_model), "self_calib": bool(cfg.ZED_SELF_CALIB),
                            "calib": cal_info.get("mode"), "calib_sha8": cal_info.get("sha8"),
                            "calib_cv_hd": cal_info.get("cv_hd")})
    except Exception as e:
        CAMERA_INFO["error"] = str(e)[:80]
    try:
        cal = zed.get_camera_information().camera_configuration.calibration_parameters
        CAMERA_INFO.update({"baseline_mm": round(cal.get_camera_baseline() * 1000, 3),
                            "fx_px": round(float(cal.left_cam.fx), 2)})
        print(f"ZED self-calibration {'ON' if cfg.ZED_SELF_CALIB else 'OFF'}: "
              f"baseline {cal.get_camera_baseline() * 1000:.2f} mm, fx {cal.left_cam.fx:.1f} px")
    except Exception:
        print(f"ZED self-calibration {'ON' if cfg.ZED_SELF_CALIB else 'OFF (factory calibration)'}")
    cv = cal_info.get("cv_hd")
    print(f"ZED calibration file: {cal_info.get('mode', '?').upper()} "
          f"({cal_info.get('path', '?')}, CV_HD {cv:.6f}, sha {cal_info.get('sha8')})" if cv is not None else
          f"ZED calibration file: {cal_info.get('mode', '?').upper()} ({cal_info.get('path', '?')})")
    return zed


def enable_tracking(zed, area_file=None, initial_transform=None, area_memory=True, gravity=None):
    """With area_file, poses come out in that map's frame once the camera
    relocalizes; without it, a fresh session starts here. With
    initial_transform (an sl.Transform), the session starts AT that pose -
    used for the map->no-map handoff so coordinates stay in the studio frame.
    gravity: None = only for a fresh session (handoff keeps the full pose);
    True with initial_transform = take x, y, z, yaw from it and roll/pitch from the IMU (pad start)."""
    tp = sl.PositionalTrackingParameters()
    tp.set_gravity_as_origin = (initial_transform is None) if gravity is None else bool(gravity)
    tp.enable_area_memory = area_memory
    try:
        tp.enable_imu_fusion = bool(cfg.ZED_IMU_FUSION)
    except Exception:
        print("  (this SDK has no enable_imu_fusion switch)")
    CAMERA_INFO["imu_fusion"] = bool(cfg.ZED_IMU_FUSION)
    if initial_transform is not None:
        tp.set_initial_world_transform(initial_transform)
    if cfg.TRACKING_MODE:
        tp.mode = getattr(sl.POSITIONAL_TRACKING_MODE, cfg.TRACKING_MODE)
    if area_file:
        ok, msg = check_area_file(area_file)
        print(msg)
        if not ok:
            raise RuntimeError(f"Refusing to load a bad map: {msg}. Re-run map_studio.py.")
        tp.area_file_path = area_file
    err = zed.enable_positional_tracking(tp)
    if err != sl.ERROR_CODE.SUCCESS:
        raise RuntimeError(f"Failed to enable positional tracking: {err}")
    try:
        mode = enum_name(tp.mode)
    except Exception:
        mode = "?"
    what = ("loading " + area_file if area_file else
            "starting from a given pose (pad start)" if initial_transform is not None and gravity else
            "starting from a given pose (handoff)" if initial_transform is not None else "new map")
    print(f"Tracking: mode={mode}, area memory {'on' if area_memory else 'off'}, "
          f"IMU fusion {'ON' if cfg.ZED_IMU_FUSION else 'OFF (images only)'}, {what}")


def zed_rpy(pose):
    """(roll, pitch, yaw) in radians from the pose quaternion, ZYX order, in the
    RIGHT_HANDED_Z_UP_X_FWD frame. Yaw covers the full -pi..pi (unlike
    the SDK Euler call, whose heading folds back at +-90 deg)."""
    ox, oy, oz, ow = (float(v) for v in pose.get_orientation().get())
    roll = math.atan2(2.0 * (ow * ox + oy * oz), 1.0 - 2.0 * (ox * ox + oy * oy))
    s = max(-1.0, min(1.0, 2.0 * (ow * oy - oz * ox)))
    pitch = math.asin(s)
    yaw = math.atan2(2.0 * (ow * oz + ox * oy), 1.0 - 2.0 * (oy * oy + oz * oz))
    return roll, pitch, yaw


def pose_to_map(pose):
    """ZED pose -> (x fwd, y right, z down, yaw_deg), same as Baseline."""
    tx, ty, tz = pose.get_translation().get()
    _roll, _pitch, yaw = zed_rpy(pose)  # radians
    return (float(tx), float(-ty), float(-tz), wrap_deg(math.degrees(-float(yaw))))


def current_transform(zed, frames=10):
    """Grab a few frames and return (sl.Transform, map-frame tuple) of the
    current WORLD pose. Call only when no other thread is using `zed`."""
    pose = sl.Pose()
    runtime = sl.RuntimeParameters()
    last = None
    for _ in range(frames * 3):
        if zed.grab(runtime) == sl.ERROR_CODE.SUCCESS:
            if zed.get_position(pose, sl.REFERENCE_FRAME.WORLD) == sl.POSITIONAL_TRACKING_STATE.OK:
                last = (pose.pose_data(sl.Transform()), pose_to_map(pose))
                frames -= 1
                if frames <= 0:
                    break
    return last


def tracking_status(zed):
    """(odometry_status, spatial_memory_status) as names, '?' if unavailable."""
    try:
        st = zed.get_positional_tracking_status()
        return enum_name(st.odometry_status), enum_name(st.spatial_memory_status)
    except Exception:
        return "?", "?"


def is_relocalized(spatial_status):
    return spatial_status in cfg.RELOC_OK_STATES


class ZedPoseReader:
    """Grabs frames in a background thread and keeps the latest map-frame pose."""

    def __init__(self, zed, track_csv=None):
        self.zed = zed
        self._pose = sl.Pose()
        self._lock = threading.Lock()
        self._thread = None
        self._running = False
        self._track_csv = track_csv
        self.t0 = time.time()
        self.latest = {"t": 0.0, "state": "?", "odometry": "?", "spatial": "?", "pose": None,
                       "fps": 0.0}
        self.reloc_time = None   # seconds after start when first relocalized
        self.jumps = []          # [(t, meters)] single-frame pose jumps

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=5.0)

    def is_alive(self):
        return bool(self._thread and self._thread.is_alive())

    def snapshot(self):
        with self._lock:
            return dict(self.latest)

    def _loop(self):
        runtime = sl.RuntimeParameters()
        fh = writer = None
        if self._track_csv:
            fh = open(self._track_csv, "w", newline="")
            writer = csv.writer(fh)
            writer.writerow(["t", "state", "odometry", "spatial", "x", "y", "z", "yaw_deg"])
        prev = None
        prev_t = None
        frames = 0
        stamps = []
        try:
            while self._running:
                if self.zed.grab(runtime) != sl.ERROR_CODE.SUCCESS:
                    time.sleep(0.002)
                    continue
                state = self.zed.get_position(self._pose, sl.REFERENCE_FRAME.WORLD)
                t = time.time() - self.t0
                odo, spatial = tracking_status(self.zed)
                ok = state == sl.POSITIONAL_TRACKING_STATE.OK
                pose = pose_to_map(self._pose) if ok else None

                stamps.append(t)
                while stamps and stamps[0] < t - 1.0:
                    stamps.pop(0)
                if pose and prev:
                    jump = math.dist(pose[:3], prev[:3])
                    dt = max(t - prev_t, 1e-3)
                    # a jump = a big step that is also faster than anything carried/flown
                    if jump > cfg.POSE_JUMP_M and jump / dt > cfg.JUMP_SPEED_MPS:
                        self.jumps.append((t, jump))
                if pose:
                    prev, prev_t = pose, t
                if self.reloc_time is None and is_relocalized(spatial):
                    self.reloc_time = t

                with self._lock:
                    self.latest = {"t": t, "state": enum_name(state), "odometry": odo,
                                   "spatial": spatial, "pose": pose, "fps": float(len(stamps))}

                frames += 1
                if writer and frames % 3 == 0:  # ~10 Hz
                    p = pose or (float("nan"),) * 4
                    writer.writerow([f"{t:.3f}", enum_name(state), odo, spatial,
                                     f"{p[0]:.4f}", f"{p[1]:.4f}", f"{p[2]:.4f}", f"{p[3]:.2f}"])
                    if frames % 30 == 0:
                        fh.flush()  # don't lose the track if the process dies
        finally:
            if fh:
                fh.close()

    def average(self, seconds=None):
        """Average the pose over `seconds` (hold still). None if tracking isn't OK."""
        seconds = cfg.SAMPLE_AVG_S if seconds is None else seconds
        end = time.time() + seconds
        samples, spatials, last_t = [], set(), None
        while time.time() < end:
            s = self.snapshot()
            if s["pose"] and s["t"] != last_t:
                samples.append(s["pose"])
                spatials.add(s["spatial"])
                last_t = s["t"]
            time.sleep(0.01)
        if len(samples) < 5:
            return None
        n = len(samples)
        x = sum(p[0] for p in samples) / n
        y = sum(p[1] for p in samples) / n
        z = sum(p[2] for p in samples) / n
        yaw = math.degrees(math.atan2(sum(math.sin(math.radians(p[3])) for p in samples),
                                      sum(math.cos(math.radians(p[3])) for p in samples)))
        spread = max(math.dist((x, y, z), p[:3]) for p in samples)
        return {"x": x, "y": y, "z": z, "yaw": yaw, "n": n, "spread": spread,
                "spatial": ",".join(sorted(spatials))}


def status_line(reader, show_reloc=True, extra=None):
    s = reader.snapshot()
    p = s["pose"]
    pos = (f"x={p[0]:+7.2f} y={p[1]:+7.2f} z={p[2]:+6.2f} yaw={p[3]:+7.1f}" if p else "pose: --")
    line = (f"[{s['t']:6.1f}s] {s.get('fps', 0):4.1f}fps {s['state']:<8} odo={s['odometry']:<6} "
            f"mem={s['spatial']:<12} ")
    if show_reloc:
        line += (f"RELOC OK ({reader.reloc_time:.1f}s) " if reader.reloc_time is not None
                 else "not relocalized   ")
    line += pos
    if extra:
        line += "  " + extra(s)
    return line


class StatusPrinter:
    """Rewrites one terminal line with live status; prints pose jumps on their own line."""

    def __init__(self, reader, period=0.5, **line_kwargs):
        self.reader = reader
        self.period = period
        self.kw = line_kwargs
        self._stop = threading.Event()
        self._thread = None
        self._jumps_seen = 0

    def start(self):
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        print()

    def _loop(self):
        while not self._stop.is_set():
            while self._jumps_seen < len(self.reader.jumps):
                t, d = self.reader.jumps[self._jumps_seen]
                print(f"\n  ! pose jump {d:.2f} m at {t:.1f}s (relocalization / loop closure?)")
                self._jumps_seen += 1
            print("\r" + status_line(self.reader, **self.kw).ljust(140), end="", flush=True)
            self._stop.wait(self.period)


def studio_to_transform(x, y, z, yaw_deg):
    """Studio pose (x fwd, y right, z down, yaw + clockwise) -> sl.Transform in the ZED's
    RIGHT_HANDED_Z_UP_X_FWD world (inverse of pose_to_map). Yaw only: roll/pitch come from gravity."""
    psi = math.radians(-float(yaw_deg))
    t = sl.Translation()
    t.init_vector(float(x), float(-y), float(-z))
    o = sl.Orientation()
    o.init_vector(0.0, 0.0, math.sin(psi / 2.0), math.cos(psi / 2.0))
    T = sl.Transform()
    T.set_translation(t)
    T.set_orientation(o)
    return T


def pad_start(zed, pad):
    """Map-free start: begin pure VIO AT the surveyed pad pose (a constant, measured once with
    mocap - mocap is not read here). pad = {"x", "y", "z", "yaw"} in the studio frame.
    Returns (reader, pose). Raises if tracking does not come up at that pose."""
    T = studio_to_transform(pad["x"], pad["y"], pad["z"], pad["yaw"])
    enable_tracking(zed, None, initial_transform=T, area_memory=False, gravity=True)
    got = None
    for _ in range(5):
        got = current_transform(zed)
        if got:
            break
    if got is None:
        raise RuntimeError("Tracking did not start at the pad pose.")
    p = got[1]
    d = math.dist((p[0], p[1]), (pad["x"], pad["y"]))
    dyaw = abs(wrap_deg(p[3] - pad["yaw"]))
    print(f"Pad start: VIO began at x={p[0]:+.3f} y={p[1]:+.3f} z={p[2]:+.3f} yaw={p[3]:+.1f} "
          f"(pad constant x={pad['x']:+.3f} y={pad['y']:+.3f} yaw={pad['yaw']:+.1f}: "
          f"{d * 100:.1f} cm / {dyaw:.2f} deg)")
    if d > cfg.PAD_START_CHECK_M or dyaw > cfg.PAD_START_CHECK_DEG:
        raise RuntimeError("Tracking did not start at the pad pose - not safe to continue.")
    reader = ZedPoseReader(zed)
    reader.start()
    return reader, p


def start_tracking(zed, pad=None):
    """Start tracking the way cfg.START_MODE says: 'pad' (map-free, from the pad constant)
    or 'map' (relocalize in studio.area, then hand off to pure VIO). Returns (reader, pose)."""
    if cfg.START_MODE == "pad":
        if pad is None:
            from core.fence import Fence
            pad = Fence.load().pad
        return pad_start(zed, pad)
    return handoff_start(zed, cfg.AREA_FILE)


def handoff_start(zed, area_file, timeout=60.0, show_status=True):
    """Startup handoff: load the map, relocalize (drone on the pad, still),
    then restart tracking WITHOUT the map from that exact pose.
    Returns (reader, relocalized_pose). Raises if any step fails."""
    enable_tracking(zed, area_file)
    reader = ZedPoseReader(zed)
    reader.start()
    printer = StatusPrinter(reader) if show_status else None
    if printer:
        printer.start()
    t_end = time.time() + timeout
    while reader.reloc_time is None and time.time() < t_end:
        time.sleep(0.2)
    time.sleep(2.0)
    if printer:
        printer.stop()
    reader.stop()
    if reader.reloc_time is None:
        raise RuntimeError(f"Did not relocalize within {timeout:.0f} s. Is the drone on the pad?")
    got = current_transform(zed)
    if got is None:
        raise RuntimeError("Could not read the relocalized pose.")
    T, before = got
    zed.disable_positional_tracking()
    enable_tracking(zed, None, initial_transform=T, area_memory=getattr(cfg, "HANDOFF_AREA_MEMORY", False))
    after = None
    for _ in range(3):
        got = current_transform(zed)
        if got:
            after = got[1]
            break
    if after is None:
        raise RuntimeError("Tracking did not restart after the handoff.")
    d = math.dist(before[:3], after[:3])
    dyaw = abs(wrap_deg(after[3] - before[3]))
    print(f"Handoff: relocalized at x={before[0]:+.3f} y={before[1]:+.3f} yaw={before[3]:+.1f}, "
          f"kept within {d:.3f} m / {dyaw:.1f} deg")
    if d > 0.05 or dyaw > 1.0:
        raise RuntimeError("Handoff did not keep the pose - not safe to continue.")
    reader = ZedPoseReader(zed)
    reader.start()
    return reader, before
