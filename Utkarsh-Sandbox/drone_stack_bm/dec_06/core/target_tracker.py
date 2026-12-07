#!/usr/bin/env python3
"""Target tracking: YOLO detections -> 3D positions in the studio frame -> smoothed tracks.

Pieces (all used by fly_test.py `point`, and runnable on their own as a bench):
  DetectorThread  runs the model on the newest frame only (never blocks the camera loop)
  measure()       box + depth + camera pose -> 3D point in the studio frame
                  range = nearest surfaces in the box (10th pct), cross-checked against
                  the box size (drone ~DRONE_WIDTH_M wide); if depth is far beyond what
                  the size allows, it hit the wall behind the drone -> use the size range
  Tracker         constant-velocity Kalman filter per target + Hungarian matching,
                  confirm after 3 hits, coast (predict) through gaps, drop after LOST_S

Bench (props off, nothing sent to PX4):
  ./run target_tracker --model PATH.engine            (drone on the pad: studio frame)
  ./run target_tracker --model PATH.engine --no-map   (anywhere: frame = start pose)

Frames: map/studio frame x forward, y right, z down (altitude = pad_z - z), yaw clockwise.
"""
import argparse
import gc
import json
import math
import os
import sys
import threading
import time

import numpy as np

from core import perf
from core import studio_config as cfg
try:                                   # import once at load time (a first-call import stalled 265-310 ms)
    from scipy.optimize import linear_sum_assignment as _lsa
except Exception:
    _lsa = None

DRONE_WIDTH_M = getattr(cfg, "TARGET_WIDTH_M", 0.38)     # measured from the 5 m bench shots
CONF_MIN = getattr(cfg, "TARGET_CONF_MIN", 0.40)
CONFIRM_HITS = 3
LOST_S = getattr(cfg, "TARGET_LOST_S", 1.0)
GATE_M = 1.5             # a detection further than this from a track's prediction starts a new track
ACC_SIGMA = getattr(cfg, "TARGET_ACC_SIGMA", 1.5)   # m/s^2: how hard the target can manoeuvre (higher = follows turns faster, noisier velocity)


# ---------------------------------------------------------------- detector

class DetectorThread(threading.Thread):
    def __init__(self, model_path, imgsz=640, conf=CONF_MIN, rate=8.0):
        super().__init__(daemon=True)
        from ultralytics import YOLO
        self.is_engine = model_path.endswith(".engine")
        task = None
        if self.is_engine:
            task = "detect"
            try:
                with open(model_path, "rb") as f:
                    n = int.from_bytes(f.read(4), "little")
                    task = json.loads(f.read(n).decode()).get("task", "detect")
            except Exception:
                pass
        self.model = YOLO(model_path, task=task) if task else YOLO(model_path)
        self.imgsz, self.conf = imgsz, conf
        self.min_dt = 1.0 / rate if rate > 0 else 0.0
        self.lock = threading.Lock()
        self.want = threading.Event()
        self.want.set()
        self.slot = None
        self.results = []            # list of (frame dict, dets)
        self.running = True
        self.n = 0
        self.infer_ms = 0.0
        self.new_result = threading.Event()   # set whenever a detection result is ready (wakes the main loop)

    def warmup(self):
        dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
        for _ in range(3):
            self._predict(dummy)

    def _predict(self, img):
        kw = dict(imgsz=self.imgsz, conf=self.conf, verbose=False)
        if not self.is_engine:
            kw.update(half=True, device=0)
        return self.model.predict(img, **kw)[0]

    def offer(self, frame):
        with self.lock:
            self.slot = frame
        self.want.clear()

    def take_results(self):
        with self.lock:
            out, self.results = self.results, []
        return out

    def run(self):
        last = 0.0
        while self.running:
            with self.lock:
                frame, self.slot = self.slot, None
            if frame is None:
                time.sleep(0.002)
                continue
            t0 = time.time()
            p0 = perf.now()
            if "t_tap" in frame:
                perf.add("det_queue_wait", (p0 - frame["t_tap"]) * 1000.0)
            try:
                r = self._predict(frame["img"])
                perf.mark("det_predict_total", p0)
                sp = getattr(r, "speed", None) or {}          # ultralytics: ms per phase
                for k in ("preprocess", "inference", "postprocess"):
                    if sp.get(k) is not None:
                        perf.add("det_" + k, sp[k])
                p1 = perf.now()
                dets = boxes_from(r)
                perf.mark("det_boxes", p1)
            except Exception as e:
                print(f"\n  detector error: {e}")
                dets = []
            self.infer_ms = (time.time() - t0) * 1000
            self.n += 1
            frame["t_det_done"] = perf.now()
            frame["img"] = None          # don't keep images around
            with self.lock:
                self.results.append((frame, dets))
                del self.results[:-5]
            self.new_result.set()
            wait = self.min_dt - (time.time() - last)
            if wait > 0:
                time.sleep(wait)
            last = time.time()
            self.want.set()


def boxes_from(r):
    src = r.obb if getattr(r, "obb", None) is not None and r.obb is not None and len(r.obb) else \
        (r.boxes if getattr(r, "boxes", None) is not None and r.boxes is not None and len(r.boxes) else None)
    if src is None:
        return []
    xyxy = src.xyxy.cpu().numpy()
    conf = src.conf.cpu().numpy()
    return sorted(({"xyxy": [float(v) for v in b], "conf": float(c)} for b, c in zip(xyxy, conf)),
                  key=lambda d: -d["conf"])


# ---------------------------------------------------------------- geometry

def box_range(depth, xyxy, fx):
    """(forward range m, method). Nearest surfaces in the box, cross-checked by box size."""
    x0, y0, x1, y1 = xyxy
    w = max(1.0, x1 - x0)
    size_r = DRONE_WIDTH_M * fx / w
    d = float("nan")
    if depth is not None:
        H, W = depth.shape[:2]
        cx, cy, hw, hh = (x0 + x1) / 2, (y0 + y1) / 2, 0.35 * (x1 - x0), 0.35 * (y1 - y0)
        patch = depth[max(0, int(cy - hh)):min(H, int(cy + hh) + 1), max(0, int(cx - hw)):min(W, int(cx + hw) + 1)]
        vals = patch[np.isfinite(patch) & (patch > 0.2) & (patch < 20)]
        if vals.size >= 5:
            d = float(np.percentile(vals, 10))           # the drone is the nearest thing in its box
    if d == d and 0.6 * size_r <= d <= 1.6 * size_r:
        return d, "depth"
    return size_r, ("size" if d == d else "size(no depth)")


def rot_ned(roll, pitch, yaw):
    """Body (forward, right, down) -> studio (x fwd, y right, z down). Radians."""
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def measure(frame, det, intr):
    """One detection -> dict with studio-frame point. frame has cam pose (x,y,z,roll,pitch,yaw rad)."""
    fx, fy, cx, cy = intr
    x0, y0, x1, y1 = det["xyxy"]
    u, v = (x0 + x1) / 2, (y0 + y1) / 2
    rng, how = box_range(frame.get("depth"), det["xyxy"], fx)
    p_cam = np.array([rng, rng * (u - cx) / fx, rng * (v - cy) / fy])
    px, py, pz, roll, pitch, yaw = frame["cam"]
    p = np.array([px, py, pz]) + rot_ned(roll, pitch, yaw) @ p_cam
    sigma = 0.05 + (0.03 if how == "depth" else 0.10) * rng
    return {"t": frame["t"], "p": p, "sigma": sigma, "range": rng, "how": how, "conf": det["conf"],
            "bearing_deg": math.degrees(math.atan2(u - cx, fx))}


# ---------------------------------------------------------------- tracking

def zone_info(fence, x, y):
    """Where a point is relative to what we guard: distance to the pole, signed distance
    to the taught net line (+ inside), and a zone name."""
    if fence is None:
        return None, None, "?"
    pd = fence.pole_distance(x, y)
    nd = fence.net_distance(x, y)
    if nd < 0:
        zone = "OUTSIDE"
    elif nd < cfg.NET_MARGIN_M:
        zone = "edge"
    elif pd < cfg.POLE_KEEPOUT_M:
        zone = "NEAR POLE"   # inside the pole keep-out radius
    else:
        zone = "inside"
    return pd, nd, zone


class Track:
    _next = 1
    fence = None              # set by TargetSystem: lets summaries say where the target is

    def __init__(self, m):
        self.id = Track._next
        Track._next += 1
        self.x = np.r_[m["p"], 0.0, 0.0, 0.0]
        self.P = np.diag([m["sigma"] ** 2] * 3 + [1.0] * 3)
        self.t = m["t"]
        self.hits, self.last_seen, self.last_m = 1, m["t"], m

    def predict_to(self, t):
        dt = max(0.0, t - self.t)
        if dt == 0:
            return
        F = np.eye(6)
        F[0:3, 3:6] = np.eye(3) * dt
        q = ACC_SIGMA ** 2
        G = np.r_[np.eye(3) * 0.5 * dt * dt, np.eye(3) * dt]
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + G @ G.T * q
        self.t = t

    def update(self, m):
        self.predict_to(m["t"])
        H = np.c_[np.eye(3), np.zeros((3, 3))]
        R = np.eye(3) * m["sigma"] ** 2
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (m["p"] - H @ self.x)
        self.P = (np.eye(6) - K @ H) @ self.P
        self.hits += 1
        self.last_seen, self.last_m = m["t"], m

    def pos_at(self, t):
        dt = max(0.0, t - self.t)
        return self.x[0:3] + self.x[3:6] * dt

    @property
    def confirmed(self):
        return self.hits >= CONFIRM_HITS

    def summary(self, now):
        p = self.pos_at(now)
        pd, nd, zone = zone_info(Track.fence, float(p[0]), float(p[1]))
        return {"id": self.id, "pos": [round(float(v), 3) for v in p],
                "pole_dist": (round(pd, 2) if pd is not None else None),
                "net_dist": (round(nd, 2) if nd is not None else None), "zone": zone,
                "vel": [round(float(v), 3) for v in self.x[3:6]],
                "speed": round(float(np.linalg.norm(self.x[3:5])), 2),
                "age_s": round(now - self.last_seen, 2), "hits": self.hits, "confirmed": self.confirmed,
                "range": round(self.last_m["range"], 2), "how": self.last_m["how"]}


def _assign(cost):
    try:
        r, c = _lsa(cost)
        return list(zip(r, c))
    except Exception:                       # greedy fallback (also if scipy is missing)
        pairs, used_r, used_c = [], set(), set()
        for (i, j) in sorted(np.ndindex(cost.shape), key=lambda ij: cost[ij]):
            if i not in used_r and j not in used_c:
                pairs.append((i, j))
                used_r.add(i)
                used_c.add(j)
        return pairs


class Tracker:
    def __init__(self):
        self.tracks = []

    def step(self, meas, now):
        """meas: list of measurements from ONE frame."""
        if meas:
            t = meas[0]["t"]
            for tr in self.tracks:
                tr.predict_to(t)
            if self.tracks:
                cost = np.array([[np.linalg.norm(tr.x[0:3] - m["p"]) for m in meas] for tr in self.tracks])
                used_m = set()
                for i, j in _assign(cost):
                    if cost[i, j] <= GATE_M:
                        self.tracks[i].update(meas[j])
                        used_m.add(j)
                new = [m for j, m in enumerate(meas) if j not in used_m]
            else:
                new = meas
            self.tracks += [Track(m) for m in new]
        self.tracks = [tr for tr in self.tracks if now - tr.last_seen <= LOST_S]

    def best(self, now, from_pos=None):
        """Nearest confirmed track (to from_pos), or None."""
        live = [tr for tr in self.tracks if tr.confirmed]
        if not live:
            return None
        if from_pos is None:
            return max(live, key=lambda tr: tr.hits)
        return min(live, key=lambda tr: np.linalg.norm(tr.pos_at(now)[:2] - np.asarray(from_pos[:2])))


# ---------------------------------------------------------------- camera hook

class FrameTap:
    """Wraps the ZED camera so that, right after a successful grab in the camera
    loop, the newest frame (image + depth + camera pose) is handed to the detector
    when it is idle. The camera loop never waits for the detector."""

    def __init__(self, zed, detector):
        import pyzed.sl as sl
        self._zed, self._det, self._sl = zed, detector, sl
        self._img, self._depth, self._pose = sl.Mat(), sl.Mat(), sl.Pose()
        self.intr = None
        cam = zed.get_camera_information().camera_configuration.calibration_parameters.left_cam
        self.intr = (float(cam.fx), float(cam.fy), float(cam.cx), float(cam.cy))

    def __getattr__(self, name):
        return getattr(self._zed, name)

    def grab(self, *a, **kw):
        p0 = perf.now()
        err = self._zed.grab(*a, **kw)
        t_grab = perf.now()
        perf.add("cam_grab", (t_grab - p0) * 1000.0)
        sl = self._sl
        if err == sl.ERROR_CODE.SUCCESS and self._det.want.is_set():
            try:
                p1 = perf.now()
                if self._zed.get_position(self._pose, sl.REFERENCE_FRAME.WORLD) == sl.POSITIONAL_TRACKING_STATE.OK:
                    from core.zed_utils import pose_to_map, zed_rpy
                    x, y, z, _yaw_deg = pose_to_map(self._pose)
                    r, p, yw = zed_rpy(self._pose)
                    perf.mark("tap_pose", p1)
                    p2 = perf.now()
                    self._zed.retrieve_image(self._img, sl.VIEW.LEFT)
                    perf.mark("tap_retrieve_img", p2)
                    p3 = perf.now()
                    self._zed.retrieve_measure(self._depth, sl.MEASURE.DEPTH)
                    perf.mark("tap_retrieve_depth", p3)
                    p4 = perf.now()
                    img = np.ascontiguousarray(self._img.get_data()[:, :, :3])
                    depth = np.array(self._depth.get_data(), copy=True)
                    perf.mark("tap_copy_to_numpy", p4)
                    frame = {"t": time.time(), "img": img, "depth": depth,
                             "cam": (x, y, z, r, -p, -yw),     # ZED FLU -> studio NED angles
                             "t_grab": t_grab, "t_tap": perf.now()}
                    self._det.offer(frame)
            except Exception as e:
                print(f"\n  (frame tap: {e})")
        return err


DET_MAX_AGE_S = getattr(cfg, "DET_MAX_AGE_S", 0.15)   # drop detections older than this (camera frame -> now)


class TargetSystem:
    """Detector + tracker, fed by a FrameTap. Call update() often from the main thread."""

    def __init__(self, model_path, imgsz=640, rate=8.0, log_path=None):
        self.det = DetectorThread(model_path, imgsz=imgsz, rate=rate)
        self.tracker = Tracker()
        self.tap = None
        self._preloaded = False
        # True only while a follow / point loop runs: tracking-latency stats are recorded under their
        # normal names then, and as *_idle before (warm-up, READY prompt, climb), when nobody waits on them
        self.measuring = False
        self.n_stale = 0
        try:
            from core.fence import Fence
            Track.fence = Fence.load()
        except Exception as e:
            print(f"  (no fence for target zones: {e})")
        self.log = open(log_path, "w") if log_path else None
        self._perf_owner = False
        if log_path:
            base = os.path.basename(log_path).replace("targets_", "perf_", 1).rsplit(".", 1)[0] + ".csv"
            self._perf_owner = perf.start(os.path.join(os.path.dirname(log_path), "perf", base))
        if self.log:
            self.log.write("t,frame_t,n_dets,track_id,x,y,z,vx,vy,vz,speed,range,how,conf,hits,confirmed,"
                           "pole_dist,net_dist,zone\n")

    def preload(self):
        """Load + warm up the detector and tidy the heap BEFORE the camera / PX4 stream starts, so the
        one-time import, engine-load and garbage-collection pauses can't delay pose messages to PX4."""
        if self._preloaded:
            return
        t0 = time.time()
        self.det.warmup()
        gc.collect()
        gc.freeze()
        self._preloaded = True
        print(f"Detector loaded and warmed up in {time.time() - t0:.1f} s (before the PX4 link).")

    def attach(self, zed):
        self.tap = FrameTap(zed, self.det)
        if not self._preloaded:
            self.det.warmup()
        self.det.start()
        # Everything loaded so far lives for the whole run: move it out of the garbage collector's view so
        # later full collections stay short (they were 91-147 ms right after loading).
        if not self._preloaded:
            gc.collect()                 # full collection: only when it could not be done before the stream
        gc.freeze()                      # cheap (no collection): also covers objects created by connect()
        return self.tap

    def update(self):
        pu = perf.now()
        now = time.time()
        sfx = "" if self.measuring else "_idle"
        for frame, dets in self.det.take_results():
            pm = perf.now()
            if "t_det_done" in frame:
                perf.add("det_to_update_wait" + sfx, (pm - frame["t_det_done"]) * 1000.0)
            if "t_grab" in frame and pm - frame["t_grab"] > DET_MAX_AGE_S:
                # backlog (e.g. results queued during the climb): stale positions would fake a jump/velocity
                self.n_stale += 1
                perf.add("det_dropped_stale" + sfx, (pm - frame["t_grab"]) * 1000.0)
                continue
            meas = [measure(frame, d, self.tap.intr) for d in dets if d["conf"] >= CONF_MIN]
            perf.mark("measure_3d", pm)
            pt = perf.now()
            self.tracker.step(meas, now)
            perf.mark("tracker_step", pt)
            if "t_grab" in frame:
                perf.add("cam_to_track" + sfx, (perf.now() - frame["t_grab"]) * 1000.0)
            pl = perf.now()
            if self.log:
                for tr in self.tracker.tracks:
                    s = tr.summary(now)
                    self.log.write(",".join(str(v) for v in [
                        f"{now:.3f}", f"{frame['t']:.3f}", len(dets), s["id"], *s["pos"], *s["vel"], s["speed"],
                        s["range"], s["how"], f"{tr.last_m['conf']:.2f}", s["hits"], int(s["confirmed"]),
                        s["pole_dist"], s["net_dist"], s["zone"]]) + "\n")
                self.log.flush()
            perf.mark("target_log_write", pl)
        self.tracker.step([], now)
        perf.mark("ts_update_total", pu)
        return now

    def close(self):
        self.det.running = False
        if self.log:
            self.log.close()
        if self._perf_owner:             # bench run: print the timing table, write perf_*.summary.json
            perf.close()


# ---------------------------------------------------------------- bench

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--rate", type=float, default=8.0)
    ap.add_argument("--no-map", action="store_true")
    args = ap.parse_args()
    import pyzed.sl as sl
    from core.zed_utils import enable_tracking, handoff_start, open_camera, pose_to_map
    zed = open_camera()
    if args.no_map:
        enable_tracking(zed, None, area_memory=False)
    else:
        reader, _ = handoff_start(zed, cfg.AREA_FILE)
        reader.stop()
    os.makedirs(cfg.LOG_DIR, exist_ok=True)
    log = os.path.join(cfg.LOG_DIR, time.strftime("targets_bench_%Y%m%d_%H%M%S.log"))
    ts = TargetSystem(os.path.expanduser(args.model), args.imgsz, args.rate, log_path=log)
    tap = ts.attach(zed)
    ts.measuring = True                  # bench: the whole run counts
    rt, pose = sl.RuntimeParameters(), sl.Pose()
    stamps, last_print = [], 0
    print(f"\nTracking targets. Log: {log}. Ctrl-C to stop.\n")
    try:
        while True:
            if tap.grab(rt) != sl.ERROR_CODE.SUCCESS:
                continue
            now = time.time()
            stamps.append(now)
            while stamps and stamps[0] < now - 1:
                stamps.pop(0)
            ts.update()
            if now - last_print > 0.5:
                last_print = now
                zed.get_position(pose, sl.REFERENCE_FRAME.WORLD)
                me = pose_to_map(pose)
                b = ts.tracker.best(now, me)
                if b:
                    s = b.summary(now)
                    p = s["pos"]
                    brg = math.degrees(math.atan2(p[1] - me[1], p[0] - me[0]))
                    rel = (brg - me[3] + 180) % 360 - 180
                    side = "AHEAD" if abs(rel) < 3 else f"{abs(rel):.0f} deg " + ("RIGHT" if rel > 0 else "LEFT")
                    coast = "" if s["age_s"] < 0.2 else f"  (coasting {s['age_s']:.1f} s)"
                    print(f"cam {len(stamps):2d} fps | target #{s['id']} at ({p[0]:+.2f},{p[1]:+.2f}) "
                          f"alt {cfg_alt(p[2]):+.2f} m, {s['range']:.1f} m [{s['how']}], "
                          f"speed {s['speed']:.2f} m/s, {side} | pole {s['pole_dist'] if s['pole_dist'] is not None else '?'} m, "
                          f"{s['zone']}{coast}", flush=True)
                else:
                    print(f"cam {len(stamps):2d} fps | no confirmed target  (det {ts.det.infer_ms:.0f} ms)", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        ts.close()
        zed.close()
        print(f"\nTarget log: {log}")


def cfg_alt(z):
    try:
        with open(cfg.FENCE_FILE) as fh:
            return json.load(fh)["pad"].get("z", 0.0) - z
    except Exception:
        return -z


if __name__ == "__main__":
    main()
