#!/usr/bin/env python3
"""Stereo geometry probe.  PROPS OFF, drone sitting still (in the jig is fine).  Changes nothing on the drone.

Why: drone A's VIO measured distances ~5 % short (Dec 21). Cause: the stereo convergence (CV) in its
calibration no longer matched the lenses -> a constant disparity offset -> depth short by ~1 % per metre.

 1) Rectification: on the rectified left/right images a point must sit on the SAME row in both.
    Matched features are fitted as  dy = a + b*(x-cx) + c*(y-cy)  (pixels). Healthy: well under 0.5 px.
    (Self-calibration fixes rows - a convergence error does NOT show here.)
 2) Depth to a flat textured board straight ahead:
    --target D      board D metres from the lens by tape (quick, tape-limited)
    --board ID      board is a Motive rigid body (>= 3 markers on its face, Streaming ID = ID).
                    The drone's own rigid body (pivot on the ZED lens) gives the lens pose; both are
                    averaged by mocap while the frames are taken. The probe reads depth where the board
                    centre projects in the image and appends one row to <data>/maps/stereo_board_<host>.csv.
 3) --fit           fits all board rows of this drone:  disparity = fB / (Z + e) + delta
                    e     = constant offset (lens pivot vs optical centre, marker stand-off), metres
                    delta = disparity offset (px) = convergence error.  delta -> 0 is "calibrated".
                    Rows are grouped by the calibration in use (CV_HD); with two or more CV values the
                    CV that gives delta = 0 is interpolated from the data, else from theory (fx px/rad).
                    Prints the zed_calib_fix command for the best CV.

    ./run stereo_probe                       rectification only
    ./run stereo_probe --target 2.00         + depth to a board 2.00 m from the lens (tape)
    ./run stereo_probe --board 9             + depth to board rigid body 9 (mocap), row saved
    ./run stereo_probe --fit                 fit this drone's saved board rows
Board: 4-6 positions from ~1.5 m to ~4.5 m, centre at camera height, roughly square to the camera,
nobody touching drone or board while it measures. ZED_CALIB=factory/corrected chooses the calibration.
"""
import argparse
import csv
import datetime
import math
import os
import sys

import numpy as np

from core import studio_config as cfg

try:
    import cv2
except Exception:          # pragma: no cover
    cv2 = None

BOARD_CSV = os.path.join(cfg.MAP_DIR, f"stereo_board_{cfg.DRONE_NAME}.csv")
BOARD_COLS = ["time", "host", "serial", "calib", "calib_sha8", "cv_hd", "fx", "baseline_m", "u", "v",
              "z_true_m", "right_m", "down_m", "z_zed_m", "z_tri_m", "n_tri", "mocap_std_mm", "note"]


def _gray(mat):
    a = mat.get_data()
    return cv2.cvtColor(a, cv2.COLOR_BGRA2GRAY) if a.ndim == 3 else a


def match_rows(gl, gr, det, max_dy=8.0):
    """Feature matches between rectified left/right: arrays xL, yL, dy (=yR-yL), disparity (=xL-xR)."""
    kl, dl = det.detectAndCompute(gl, None)
    kr, dr = det.detectAndCompute(gr, None)
    if dl is None or dr is None or len(kl) < 10 or len(kr) < 10:
        return np.empty((0, 4))
    norm = cv2.NORM_L2 if dl.dtype == np.float32 else cv2.NORM_HAMMING
    knn = cv2.BFMatcher(norm).knnMatch(dl, dr, k=2)
    out = []
    for m in knn:
        if len(m) < 2 or m[0].distance > 0.7 * m[1].distance:
            continue
        pl, pr = kl[m[0].queryIdx].pt, kr[m[0].trainIdx].pt
        dy, disp = pr[1] - pl[1], pl[0] - pr[0]
        if disp > 0.5 and abs(dy) < max_dy:
            out.append((pl[0], pl[1], dy, disp))
    return np.array(out) if out else np.empty((0, 4))


def fit_rows(m, cx, cy):
    """Robust fit dy = a + b*(x-cx) + c*(y-cy): two passes, dropping > 3*MAD outliers."""
    x, y, dy = m[:, 0] - cx, m[:, 1] - cy, m[:, 2]
    keep = np.ones(len(dy), bool)
    for _ in range(2):
        A = np.c_[np.ones(keep.sum()), x[keep], y[keep]]
        coef, *_ = np.linalg.lstsq(A, dy[keep], rcond=None)
        res = dy - (coef[0] + coef[1] * x + coef[2] * y)
        mad = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep])))
        keep = np.abs(res) < max(3 * mad, 0.3)
    return coef, res[keep], keep


# ------------------------------------------------------------------ mocap: lens + board
def board_geometry(lens_s, yaw_deg, board_s):
    """Studio points (x fwd, y right, z down) -> board centre in the camera: forward, right, down (m).
    Camera assumed level (pitch/roll ~0: changes Z by < 0.1 % for a board at camera height)."""
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    dx, dy, dz = (board_s[i] - lens_s[i] for i in range(3))
    return dx * c + dy * s, -dx * s + dy * c, dz


def _avg(rows):
    n = len(rows)
    x, y, z = (sum(r[k] for r in rows) / n for k in ("x", "y", "z"))
    yaw = math.degrees(math.atan2(sum(math.sin(math.radians(r["yaw_deg"])) for r in rows),
                                  sum(math.cos(math.radians(r["yaw_deg"])) for r in rows)))
    std = math.sqrt(sum(math.dist((x, y, z), (r["x"], r["y"], r["z"])) ** 2 for r in rows) / n)
    return (x, y, z, yaw), std


class MocapPair:
    """Collects the drone's and the board's rigid bodies while the camera frames are taken."""

    def __init__(self, board_id):
        from core.mocap import MocapReader
        if cfg.MOCAP_RB_ID is None:
            raise SystemExit("MOCAP_RB_ID is not set for this drone (drones/<hostname>.py)")
        self.ids = (cfg.MOCAP_RB_ID, board_id)
        self.r = MocapReader()
        if not self.r.start(timeout=3.0):
            self.r.stop()
            raise SystemExit(f"Motive is not answering at {cfg.MOCAP_SERVER}")
        self.rows = {i: [] for i in self.ids}
        self.last = {i: None for i in self.ids}

    def poll(self):
        for i in self.ids:
            v = self.r.latest(i)
            if v and v["frame"] != self.last[i]:
                self.last[i] = v["frame"]
                if v["valid"]:
                    self.rows[i].append(v)

    def result(self):
        self.r.stop()
        for i in self.ids:
            if len(self.rows[i]) < 30:
                raise SystemExit(f"only {len(self.rows[i])} valid mocap frames of rigid body {i} "
                                 "(streaming? visible? the pole column is a blind spot)")
        return {i: _avg(self.rows[i]) for i in self.ids}


# ------------------------------------------------------------------ fit
def fit_board(rows, fx_theory):
    """rows: dicts with z_true_m, z_tri_m, fx, baseline_m, cv_hd. Shared e, one delta per CV group."""
    groups = sorted({round(float(r["cv_hd"]), 7) for r in rows})
    Z = np.array([float(r["z_true_m"]) for r in rows])
    d = np.array([float(r["fx"]) * float(r["baseline_m"]) / float(r["z_tri_m"]) for r in rows])
    fB = np.array([float(r["fx"]) * float(r["baseline_m"]) for r in rows])
    g = np.array([groups.index(round(float(r["cv_hd"]), 7)) for r in rows])
    best = None
    for e in np.arange(-0.10, 0.10001, 0.0002):
        model0 = fB / (Z + e)
        deltas = np.array([np.mean((d - model0)[g == k]) for k in range(len(groups))])
        res = d - model0 - deltas[g]
        sse = float(np.sum(res ** 2))
        if best is None or sse < best[0]:
            best = (sse, e, deltas, res)
    sse, e, deltas, res = best
    dof = max(1, len(rows) - 1 - len(groups))
    out = {"e_m": float(e), "groups": groups, "deltas_px": [float(x) for x in deltas],
           "rms_px": math.sqrt(sse / dof), "res_px": res, "Z": Z, "d": d, "g": g, "fB": fB}
    if len(groups) >= 2:                 # delta(CV) from the data -> CV at delta = 0
        k, c0 = np.polyfit(np.array(groups), deltas, 1)
        out["gain_px_per_rad"] = float(k)
        out["cv_best"] = float(-c0 / k)
    else:
        # theory: lowering CV lowers disparity by ~fx per radian (A Dec 21: 1.6-1.8 px per 1.35 mrad)
        out["gain_px_per_rad"] = float(fx_theory)
        out["cv_best"] = float(groups[0] - deltas[0] / fx_theory)
    return out


def cmd_fit():
    if not os.path.exists(BOARD_CSV):
        raise SystemExit(f"no board rows yet ({BOARD_CSV}) - run ./run stereo_probe --board <ID> first")
    rows = [r for r in csv.DictReader(open(BOARD_CSV)) if r.get("z_tri_m") not in ("", None)]
    if len(rows) < 3:
        raise SystemExit(f"{len(rows)} usable rows - need at least 3 board positions")
    fx = float(np.median([float(r["fx"]) for r in rows]))
    f = fit_board(rows, fx)
    print(f"{BOARD_CSV}: {len(rows)} rows, serial {rows[-1]['serial']}")
    print(f"  model: disparity = fB / (Z + e) + delta      e = {f['e_m'] * 1000:+.1f} mm (shared)")
    for k, cv in enumerate(f["groups"]):
        n = int(np.sum(f["g"] == k))
        print(f"  CV_HD {cv:.6f}: {n} rows, delta = {f['deltas_px'][k]:+.2f} px"
              f"  -> depth error ~{-f['deltas_px'][k] / np.median(f['fB']) * 100:+.2f} % per metre")
    print("\n  per row (Z true incl. e, depth measured, residual):")
    for i, r in enumerate(rows):
        zt = f["Z"][i] + f["e_m"]
        print(f"    CV {float(r['cv_hd']):.6f}  Z {zt:6.3f} m  tri {float(r['z_tri_m']):6.3f} m  "
              f"({(float(r['z_tri_m']) / zt - 1) * 100:+5.2f} %)  residual {f['res_px'][i]:+.2f} px  {r.get('note', '')}")
    print(f"\n  fit rms {f['rms_px']:.2f} px   (good: < 0.2 px; large = board moved / mocap off / bad texture)")
    src = "interpolated from the data" if len(f["groups"]) >= 2 else f"from theory ({f['gain_px_per_rad']:.0f} px/rad)"
    print(f"  best CV_HD = {f['cv_best']:.6f}  ({src})")
    try:
        from core.zed_utils import calib_file_info
        fac = calib_file_info(int(rows[-1]["serial"]), "factory")
        if fac.get("cv_hd") is not None:
            delta = f["cv_best"] - fac["cv_hd"]
            print(f"  factory CV_HD {fac['cv_hd']:.6f} -> ./run zed_calib_fix --cv-delta {delta:+.6f} "
                  f"--reason \"board fit, {len(rows)} positions, rms {f['rms_px']:.2f} px\"")
    except Exception:
        pass


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", type=float, default=None, help="tape distance lens -> board (m)")
    ap.add_argument("--board", type=int, default=None, help="board Motive rigid body Streaming ID")
    ap.add_argument("--note", default="", help="free text stored with the board row")
    ap.add_argument("--fit", action="store_true", help="fit the saved board rows of this drone")
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--roi", type=int, default=40, help="half size (px) of the depth window")
    ap.add_argument("--loop", action="store_true",
                    help="with --board: measure, save, 'move the board + Enter', repeat; q = stop and fit")
    ap.add_argument("--both", action="store_true",
                    help="with --board: measure each position with this drone's calibration AND the factory one")
    args = ap.parse_args()
    if args.fit:
        return cmd_fit()
    if cv2 is None:
        raise SystemExit("needs OpenCV (cv2)")
    if not args.loop:
        probe(args)
        if args.both and args.board is not None and cfg.ZED_CALIB != "factory":
            probe(args, calib="factory")
        return
    if args.board is None:
        raise SystemExit("--loop needs --board <ID>")
    n = 0
    print("\nLOOP: put the board somewhere 1.3-4.5 m straight ahead (centre at camera height, facing the camera),"
          "\nstep away, then Enter. Spread the positions over the whole range. q + Enter = stop and fit.")
    while True:
        k = input(f"\n[position {n + 1}] board placed and nobody touching? Enter = measure, q = finish: ").strip().lower()
        if k == "q":
            break
        note = f"{args.note} pos{n + 1}".strip()
        try:
            probe(argparse.Namespace(**{**vars(args), "note": note}))
            if args.both and cfg.ZED_CALIB != "factory":
                probe(argparse.Namespace(**{**vars(args), "note": note + " factory"}), calib="factory")
            n += 1
        except SystemExit as e:
            print(f"   !! not saved: {e}  - fix it and press Enter again for the same position")
    if n:
        print()
        cmd_fit()


def probe(args, calib=None):
    """One measurement (rectification + depth). calib = 'factory'/'corrected' overrides ZED_CALIB for this run."""
    import pyzed.sl as sl
    saved_calib = cfg.ZED_CALIB
    if calib:
        cfg.ZED_CALIB = calib
        print(f"\n--- with the {calib.upper()} calibration ---")
    try:
        _probe(args, sl)
    finally:
        cfg.ZED_CALIB = saved_calib


def _probe(args, sl):
    from core.zed_utils import CAMERA_INFO, open_camera

    zed = open_camera()
    info = zed.get_camera_information()
    cal = info.camera_configuration.calibration_parameters
    fx, cx, cy = float(cal.left_cam.fx), float(cal.left_cam.cx), float(cal.left_cam.cy)
    base = float(cal.get_camera_baseline())             # metres (UNIT.METER)
    W, H = info.camera_configuration.resolution.width, info.camera_configuration.resolution.height
    print(f"S/N {info.serial_number}: baseline {base * 1000:.2f} mm, fx {fx:.1f} px, centre ({cx:.1f}, {cy:.1f})")

    mp = MocapPair(args.board) if args.board is not None else None
    det = cv2.SIFT_create(nfeatures=3000) if hasattr(cv2, "SIFT_create") else cv2.ORB_create(4000)
    rt = sl.RuntimeParameters()
    L, R, D = sl.Mat(), sl.Mat(), sl.Mat()
    all_m, frames = [], []
    got = 0
    try:
        for _ in range(15):                               # let auto-exposure settle
            zed.grab(rt)
            if mp:
                mp.poll()
        while got < args.frames:
            if mp:
                mp.poll()
            if zed.grab(rt) != sl.ERROR_CODE.SUCCESS:
                continue
            got += 1
            zed.retrieve_image(L, sl.VIEW.LEFT)
            zed.retrieve_image(R, sl.VIEW.RIGHT)
            m = match_rows(_gray(L), _gray(R), det)
            if len(m):
                all_m.append(m)
            if args.target or mp:
                zed.retrieve_measure(D, sl.MEASURE.DEPTH)
                frames.append((m, np.array(D.get_data(), copy=True)))
            if got == args.frames and mp:
                last_img = np.array(L.get_data(), copy=True)
            print(f"\r  frame {got}/{args.frames}: {len(m)} matches", end="", flush=True)
    finally:
        zed.close()
    print()
    poses = mp.result() if mp else None

    if not all_m:
        raise SystemExit("no left/right matches - point the camera at something textured")
    m = np.vstack(all_m)
    coef, res, keep = fit_rows(m, cx, cy)
    a, b, c = coef
    sd = float(np.std(res))
    p90 = float(np.percentile(np.abs(m[keep, 2]), 90))
    print(f"\n1) Rectification ({keep.sum()} of {len(m)} matches over {got} frames)")
    print(f"   vertical offset a = {a:+.2f} px      (healthy: |a| < 0.5)")
    print(f"   relative roll   b = {b * 1000:+.2f} px per 1000 px   ({math.degrees(math.atan(b)):+.3f} deg)")
    print(f"   vertical scale  c = {c * 1000:+.2f} px per 1000 px")
    print(f"   spread after fit = {sd:.2f} px, |dy| p90 = {p90:.2f} px")
    worst = max(abs(a), abs(b) * W / 2, abs(c) * H / 2)
    print("   -> " + ("rows line up: rectification matches this camera" if worst < 0.5 and sd < 0.6 else
                      f"rows do NOT line up (up to {worst:.1f} px at the edges): the calibration "
                      "no longer matches this camera's lenses"))

    if not (args.target or mp):
        return
    # where to read depth, and the true distance
    u, v, z_true, right, down, mstd = cx, cy, args.target, 0.0, 0.0, None
    if mp:
        from core import studio_frame as sf
        frame, body = sf.load_frame(), sf.load_body()
        if not frame or not body:
            raise SystemExit("studio frame / body file missing (survey_pads)")
        (dx_, dy_, dz_, dyaw), s_d = poses[cfg.MOCAP_RB_ID]
        (bx, by, bz, _), s_b = poses[args.board]
        lens = sf.motive_to_studio(frame, body, dx_, dy_, dz_, dyaw)
        board = sf.studio_point(frame, (bx, by, bz))
        z_true, right, down = board_geometry(lens[:3], lens[3], board)
        u, v = cx + fx * right / z_true, cy + fx * down / z_true
        mstd = max(s_d, s_b) * 1000
        print(f"\n   mocap: lens ({lens[0]:+.3f}, {lens[1]:+.3f}) yaw {lens[3]:+.2f}; board {z_true:.3f} m ahead, "
              f"{right:+.3f} m right, {down:+.3f} m down -> pixel ({u:.0f}, {v:.0f}); scatter {mstd:.1f} mm")
        if mstd > 2.0:
            raise SystemExit("mocap scatter > 2 mm - something moved; retry with nobody touching drone or board")
        if not (args.roi < u < W - args.roi and args.roi < v < H - args.roi):
            raise SystemExit(f"board centre projects outside the image ({u:.0f}, {v:.0f}) - aim the board at the camera")
    r = args.roi
    zed_d, tri_d, n_tri = [], [], 0
    for mm, depth in frames:
        win = depth[int(v) - r:int(v) + r, int(u) - r:int(u) + r]
        win = win[np.isfinite(win) & (win > 0.2)]
        if win.size:
            zed_d.append(float(np.median(win)))
        if len(mm):
            sel = (np.abs(mm[:, 0] - u) < r) & (np.abs(mm[:, 1] - v) < r)
            if sel.sum() >= 3:
                tri_d.append(float(np.median(fx * base / mm[sel, 3])))
                n_tri += int(sel.sum())
    zz = float(np.median(zed_d)) if zed_d else None
    zt = float(np.median(tri_d)) if tri_d else None
    print(f"\n2) Depth to the board, {'mocap' if mp else 'tape'} {z_true:.3f} m ({2 * r} px window at ({u:.0f}, {v:.0f}))")
    for name, val, vals in (("ZED depth map", zz, zed_d), ("triangulated (fx*B/disp)", zt, tri_d)):
        if val is not None:
            print(f"   {name:26s} {val:.3f} m  ratio {val / z_true:.4f} ({(val / z_true - 1) * 100:+.1f} %), "
                  f"frame spread {np.std(vals) * 100:.1f} cm")
        else:
            print(f"   {name:26s} no valid depth in the window (board textured? big enough? try --roi 80)")

    if mp:
        if zt is None:
            raise SystemExit("no triangulated depth -> row NOT saved")
        os.makedirs(os.path.dirname(BOARD_CSV), exist_ok=True)
        new = not os.path.exists(BOARD_CSV)
        with open(BOARD_CSV, "a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(BOARD_COLS)
            w.writerow([datetime.datetime.now().isoformat(timespec="seconds"), cfg.DRONE_NAME, int(info.serial_number),
                        CAMERA_INFO.get("calib"), CAMERA_INFO.get("calib_sha8"), CAMERA_INFO.get("calib_cv_hd"),
                        f"{fx:.3f}", f"{base:.6f}", f"{u:.1f}", f"{v:.1f}", f"{z_true:.4f}", f"{right:.4f}",
                        f"{down:.4f}", f"{zz:.4f}" if zz else "", f"{zt:.4f}", n_tri, f"{mstd:.2f}", args.note])
        n = sum(1 for _ in open(BOARD_CSV)) - 1
        print(f"\n   saved row {n} -> {BOARD_CSV}   (fit with ./run stereo_probe --fit)")
        try:
            img = cv2.cvtColor(last_img, cv2.COLOR_BGRA2BGR)
            cv2.rectangle(img, (int(u) - r, int(v) - r), (int(u) + r, int(v) + r), (0, 0, 255), 2)
            cv2.imwrite(BOARD_CSV[:-4] + f"_{n:02d}.png", img)
        except Exception:
            pass


if __name__ == "__main__":
    main()
