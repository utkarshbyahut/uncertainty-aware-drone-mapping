#!/usr/bin/env python3
"""Detector bench: run a YOLO model on live ZED frames WHILE tracking runs,
the same way it will in flight. Read-only (nothing goes to PX4). Props off.

  ./run det_bench --model PATH.engine            (or a .pt)
  ./run det_bench --model PATH --imgsz 512 --rate 10
  ./run det_bench --model PATH --no-map          (no pad needed; plain tracking)

Twice a second it prints:
  track 30.0 fps | det 11.8 Hz, 62 ms | 1 drone: conf 0.81, 3.42 m, 12 deg RIGHT

  track  = tracking rate (MUST stay >= 25 fps; arming refuses below 20)
  det    = detections per second, and how long one detection takes (incl. waiting)
  drone  = best detection: confidence, distance from ZED depth inside the box, bearing

Pictures are saved automatically (snapshots/det_<time>/ + detections.csv):\n  every 0.5 s while something is detected, every 3 s when nothing is (to check misses).\nCtrl-C = stop + summary.
Watch GPU/RAM in another terminal:  sudo tegrastats   (or: jtop)

Design (same as the flight plan): the camera loop owns the ZED and never waits
for the detector. The detector runs in its own thread on the LATEST frame only;
if it's busy, frames are skipped, never queued.
"""
import argparse
import math
import os
import select
import statistics
import sys
import threading
import time

import numpy as np
import pyzed.sl as sl

from core import studio_config as cfg
from core.zed_utils import enable_tracking, handoff_start, open_camera

try:
    import cv2
except Exception:
    cv2 = None


def words(deg):
    return "AHEAD" if abs(deg) < 3 else f"{abs(deg):.0f} deg {'RIGHT' if deg > 0 else 'LEFT'}"


class Detector(threading.Thread):
    """Runs the model on the newest frame handed to it; never blocks the camera loop."""

    def __init__(self, model_path, imgsz, conf, rate):
        super().__init__(daemon=True)
        from ultralytics import YOLO
        self.is_engine = model_path.endswith(".engine")
        task = None
        if self.is_engine:
            task = "detect"
            try:   # ultralytics engines carry their own task in the metadata
                import json
                with open(model_path, "rb") as f:
                    n = int.from_bytes(f.read(4), "little")
                    task = json.loads(f.read(n).decode()).get("task", "detect")
            except Exception:
                pass
        self.model = YOLO(model_path, task=task) if task else YOLO(model_path)
        self.task = getattr(self.model, "task", task) or "detect"
        self.imgsz, self.conf = imgsz, conf
        self.min_dt = 1.0 / rate if rate > 0 else 0.0
        self.lock = threading.Lock()
        self.want = threading.Event()
        self.want.set()                       # ready for a frame
        self.slot = None                      # (img, depth, t_grab)
        self.result = None                    # (t_grab, t_done, infer_s, dets)
        self.running = True
        self.n = 0
        self.infer_times = []

    def offer(self, img, depth, t_grab):
        """Camera loop calls this only when want is set (detector idle)."""
        with self.lock:
            self.slot = (img, depth, t_grab)
        self.want.clear()

    def run(self):
        last = 0.0
        while self.running:
            with self.lock:
                job, self.slot = self.slot, None
            if job is None:
                time.sleep(0.002)
                continue
            img, depth, t_grab = job
            t0 = time.time()
            try:
                kw = dict(imgsz=self.imgsz, conf=self.conf, verbose=False)
                if not self.is_engine:
                    kw.update(half=True, device=0)
                r = self.model.predict(img, **kw)[0]
                dets = self._boxes(r)
            except Exception as e:
                print(f"\n  detector error: {e}")
                dets = []
            t1 = time.time()
            for d in dets:
                d["depth"] = box_depth(depth, d["xyxy"])
            self.infer_times.append(t1 - t0)
            self.n += 1
            with self.lock:
                self.result = (t_grab, t1, t1 - t0, dets)
            wait = self.min_dt - (time.time() - last)
            if wait > 0:
                time.sleep(wait)
            last = time.time()
            self.want.set()

    def _boxes(self, r):
        out = []
        if getattr(r, "obb", None) is not None and r.obb is not None and len(r.obb):
            xyxy = r.obb.xyxy.cpu().numpy()          # upright box around each rotated box
            conf = r.obb.conf.cpu().numpy()
            cls = r.obb.cls.cpu().numpy()
        elif getattr(r, "boxes", None) is not None and r.boxes is not None and len(r.boxes):
            xyxy = r.boxes.xyxy.cpu().numpy()
            conf = r.boxes.conf.cpu().numpy()
            cls = r.boxes.cls.cpu().numpy()
        else:
            return out
        names = getattr(r, "names", {}) or {}
        for b, c, k in zip(xyxy, conf, cls):
            out.append({"xyxy": [float(v) for v in b], "conf": float(c), "cls": names.get(int(k), str(int(k)))})
        return sorted(out, key=lambda d: -d["conf"])


def box_depth(depth, xyxy):
    """Median depth of the middle half of the box (skips background at the edges)."""
    if depth is None:
        return float("nan")
    x0, y0, x1, y1 = xyxy
    cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 4, (y1 - y0) / 4
    H, W = depth.shape[:2]
    a, b = max(0, int(cy - h)), min(H, int(cy + h) + 1)
    c, d = max(0, int(cx - w)), min(W, int(cx + w) + 1)
    patch = depth[a:b, c:d]
    vals = patch[np.isfinite(patch) & (patch > 0.2) & (patch < 20)]
    return float(np.median(vals)) if vals.size >= 5 else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--rate", type=float, default=15.0, help="max detections per second (0 = as fast as possible)")
    ap.add_argument("--no-map", action="store_true", help="plain tracking, no pad/map needed")
    ap.add_argument("--seconds", type=float, default=0, help="stop after this long (0 = until Ctrl-C)")
    ap.add_argument("--save-every", type=float, default=0.5,
                    help="auto-save a picture at most this often while something is detected (s); 0 = off")
    ap.add_argument("--miss-every", type=float, default=3.0,
                    help="also save a picture this often when NOTHING is detected (to check misses); 0 = off")
    args = ap.parse_args()
    model_path = os.path.expanduser(args.model)
    if not os.path.exists(model_path):
        sys.exit(f"No model at {model_path}")

    print(f"Loading {model_path} ...")
    det = Detector(model_path, args.imgsz, args.conf, args.rate)
    print(f"  task: {det.task}, imgsz {args.imgsz}, conf >= {args.conf}, max {args.rate:g} Hz")

    zed = open_camera()
    cam = zed.get_camera_information().camera_configuration.calibration_parameters.left_cam
    fx, cx = float(cam.fx), float(cam.cx)
    if args.no_map:
        enable_tracking(zed, None, area_memory=False)
    else:
        print("Drone ON THE PAD for the map start (or use --no-map).")
        reader, _ = handoff_start(zed, cfg.AREA_FILE)
        reader.stop()

    # warm-up: the first inference on TensorRT/CUDA is slow
    print("Warming up the detector ...")
    dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
    for _ in range(3):
        try:
            kw = dict(imgsz=args.imgsz, conf=args.conf, verbose=False)
            if not det.is_engine:
                kw.update(half=True, device=0)
            det.model.predict(dummy, **kw)
        except Exception as e:
            sys.exit(f"Model failed to run: {e}")
    det.start()
    os.makedirs("snapshots", exist_ok=True)
    import csv as _csv
    run_dir = os.path.join("snapshots", "det_" + time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    meta_fh = open(os.path.join(run_dir, "detections.csv"), "w", newline="")
    meta = _csv.writer(meta_fh)
    meta.writerow(["t", "image", "kind", "n_dets", "conf", "cls", "x0", "y0", "x1", "y1", "box_w_px",
                   "box_h_px", "depth_m", "bearing_deg", "track_fps", "infer_ms", "model", "imgsz"])
    from checks.det_record import Recorder
    rec = Recorder(run_dir, os.path.basename(model_path), args.imgsz)
    sheets = []
    last_save = {"det": 0.0, "miss": 0.0}
    saved = {"det": 0, "miss": 0}

    runtime = sl.RuntimeParameters()
    pose, image, depth = sl.Pose(), sl.Mat(), sl.Mat()
    stamps, track_fps_hist, det_hz_hist, lat_hist = [], [], [], []
    seen_result = None
    last_print = time.time()
    t_start = time.time()
    det_count_at_print = 0
    last_frame = None
    pending = {}
    res_img = None
    print("\nRunning. Hold the target drone in view at 2-6 m. p + Enter = picture, Ctrl-C = stop.\n")
    try:
        while True:
            if zed.grab(runtime) != sl.ERROR_CODE.SUCCESS:
                continue
            now = time.time()
            zed.get_position(pose, sl.REFERENCE_FRAME.WORLD)
            stamps.append(now)
            while stamps and stamps[0] < now - 1.0:
                stamps.pop(0)
            if det.want.is_set():            # detector idle -> hand it this frame
                zed.retrieve_image(image, sl.VIEW.LEFT)
                zed.retrieve_measure(depth, sl.MEASURE.DEPTH)
                img = np.ascontiguousarray(image.get_data()[:, :, :3])
                dep = np.array(depth.get_data(), copy=True)
                last_frame = img
                pending[now] = img
                det.offer(img, dep, now)
            with det.lock:
                res = det.result
            res_img = pending.get(res[0]) if res is not None else None
            if len(pending) > 4:          # keep only the newest few frames
                for k in sorted(pending)[:-4]:
                    pending.pop(k, None)
            if res is not None and res is not seen_result:
                seen_result = res
                lat_hist.append(res[1] - res[0])
                kind = "det" if res[3] else "miss"
                every = args.save_every if kind == "det" else args.miss_every
                if cv2 is not None and every > 0 and now - last_save[kind] >= every and res_img is not None:
                    last_save[kind] = now
                    saved[kind] += 1
                    pic = res_img.copy()
                    for b in res[3]:
                        x0, y0, x1, y1 = map(int, b["xyxy"])
                        cv2.rectangle(pic, (x0, y0), (x1, y1), (0, 0, 255), 2)
                        cv2.putText(pic, f"{b['cls']} {b['conf']:.2f} {b['depth']:.2f}m", (x0, max(20, y0 - 8)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    cv2.putText(pic, f"{kind}  track {len(stamps)} fps  infer {res[2] * 1000:.0f} ms",
                                (15, pic.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    name = f"{kind}_{saved[kind]:04d}.jpg"
                    cv2.imwrite(os.path.join(run_dir, name), pic)
                    try:
                        rec.record(name, kind, now - t_start, res_img, res[3], len(stamps), res[2] * 1000)
                    except Exception as e:
                        print(f"  (recorder: {e})")
                    rows = res[3] or [None]
                    for b in rows:
                        if b is None:
                            meta.writerow([f"{now - t_start:.2f}", name, kind, 0, "", "", "", "", "", "", "", "",
                                           "", "", len(stamps), f"{res[2] * 1000:.0f}", os.path.basename(model_path),
                                           args.imgsz])
                        else:
                            x0, y0, x1, y1 = b["xyxy"]
                            brg = math.degrees(math.atan2((x0 + x1) / 2 - cx, fx))
                            meta.writerow([f"{now - t_start:.2f}", name, kind, len(res[3]), f"{b['conf']:.3f}", b["cls"],
                                           f"{x0:.0f}", f"{y0:.0f}", f"{x1:.0f}", f"{y1:.0f}", f"{x1 - x0:.0f}",
                                           f"{y1 - y0:.0f}", f"{b['depth']:.2f}", f"{brg:.1f}", len(stamps),
                                           f"{res[2] * 1000:.0f}", os.path.basename(model_path), args.imgsz])
                    meta_fh.flush()
            if now - last_print >= 0.5:
                dt = now - last_print
                hz = (det.n - det_count_at_print) / dt
                det_count_at_print, last_print = det.n, now
                tf = float(len(stamps))
                track_fps_hist.append(tf)
                det_hz_hist.append(hz)
                lat = (lat_hist[-1] * 1000) if lat_hist else float("nan")
                txt = "no detections"
                if res and res[3]:
                    b = res[3][0]
                    u = (b["xyxy"][0] + b["xyxy"][2]) / 2
                    bearing = math.degrees(math.atan2(u - cx, fx))
                    dist = f"{b['depth']:.2f} m" if math.isfinite(b["depth"]) else "depth ?"
                    txt = f"{len(res[3])} {b['cls']}: conf {b['conf']:.2f}, {dist}, {words(bearing)}"
                warn = "  <-- TRACKING TOO SLOW" if tf < 25 else ""
                print(f"track {tf:4.1f} fps | det {hz:4.1f} Hz, {lat:4.0f} ms | {txt}{warn}", flush=True)

                key = None
                while select.select([sys.stdin], [], [], 0)[0]:
                    line = sys.stdin.readline()
                    if not line:
                        break
                    key = line.strip().lower()
                if key == "p" and cv2 is not None and last_frame is not None:
                    pic = last_frame.copy()
                    for b in (res[3] if res else []):
                        x0, y0, x1, y1 = map(int, b["xyxy"])
                        cv2.rectangle(pic, (x0, y0), (x1, y1), (0, 0, 255), 2)
                        cv2.putText(pic, f"{b['cls']} {b['conf']:.2f} {b['depth']:.2f}m", (x0, max(20, y0 - 8)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    path = f"snapshots/det_{time.strftime('%H%M%S')}.jpg"
                    cv2.imwrite(path, pic)
                    print(f"  saved {path}")
            if args.seconds and now - t_start > args.seconds:
                break
    except KeyboardInterrupt:
        pass
    finally:
        det.running = False
        zed.close()
        try:
            meta_fh.close()
        except Exception:
            pass
        try:
            print("\nBuilding masks.json and contact sheets ...")
            rec.close()
            from checks.det_record import build_sheets
            sheets = build_sheets(run_dir)
        except Exception as e:
            print(f"  (could not finish the recorder: {e})")
    tf = track_fps_hist[2:] or track_fps_hist
    if tf:
        it = det.infer_times[3:] or det.infer_times
        print("\n--- Summary ---")
        print(f"  tracking : median {statistics.median(tf):.1f} fps, min {min(tf):.1f} fps")
        print(f"  detector : median {statistics.median(det_hz_hist[2:] or det_hz_hist):.1f} Hz, "
              f"inference median {statistics.median(it) * 1000:.0f} ms, max {max(it) * 1000:.0f} ms")
        if lat_hist:
            print(f"  frame->result latency: median {statistics.median(lat_hist) * 1000:.0f} ms")
        ok = min(tf) >= 25
        print(f"  pictures : {saved['det']} with detections, {saved['miss']} without -> {run_dir}/")
        print(f"  files    : detections.csv, masks.json" + "".join(f", {os.path.basename(x)}" for x in sheets))
        if sheets:
            print("  SEND ME  : the summary, detections.csv, masks.json and " + " + ".join(os.path.basename(x) for x in sheets))
        print("  verdict  :", "OK - tracking held >= 25 fps" if ok else
              "TOO HEAVY - tracking dropped below 25 fps: try --imgsz 512/480, lower --rate, or a smaller model")


if __name__ == "__main__":
    main()
