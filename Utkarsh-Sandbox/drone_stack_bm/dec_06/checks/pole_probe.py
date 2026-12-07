#!/usr/bin/env python3
"""Pole probe (test variant - changes nothing else).  PROPS OFF, drone on the pad facing the pole.

Finds where the pole ACTUALLY is in the depth image and compares it with where
the flight code PREDICTS it (both with the current left/right sign and flipped).
Also saves maps/pole_probe.png (left image with the lines drawn) if OpenCV is installed.

    ./run pole_probe
"""
import math
import os

import numpy as np
import pyzed.sl as sl

from core import studio_config as cfg
from core.fence import Fence
from core.studio_flight import pole_expectation
from core.zed_utils import current_transform, handoff_start, open_camera


def main():
    fence = Fence.load()
    zed = open_camera()
    cam = zed.get_camera_information().camera_configuration.calibration_parameters.left_cam
    intr = {"fx": float(cam.fx), "cx": float(cam.cx), "cy": float(cam.cy)}
    try:
        reader, _ = handoff_start(zed, cfg.AREA_FILE)
        reader.stop()
        got = current_transform(zed, frames=15)
        if got is None:
            raise RuntimeError("no pose")
        pose = got[1]
        exp = pole_expectation(pose, fence.pole, intr)
        u_plus = exp["u"]
        u_minus = intr["cx"] - (u_plus - intr["cx"])
        print(f"\nintrinsics fx={intr['fx']:.1f} cx={intr['cx']:.1f} cy={intr['cy']:.1f}")
        print(f"pose x={pose[0]:+.3f} y={pose[1]:+.3f} yaw={pose[3]:+.2f}; pole taught at "
              f"({fence.pole[0]:+.2f},{fence.pole[1]:+.2f}) -> {exp['dist']:.2f} m away, "
              f"bearing {exp['rel_deg']:+.1f} deg relative to the camera")
        print(f"predicted: pole face depth {exp['depth']:.2f} m at u={u_plus:.0f} "
              f"(flipped sign would be u={u_minus:.0f})")

        depth = sl.Mat()
        zed.grab(sl.RuntimeParameters())
        zed.retrieve_measure(depth, sl.MEASURE.DEPTH)
        d = np.asarray(depth.get_data(), dtype=float)
        h, w = d.shape[:2]
        v0 = int(intr["cy"])
        band = d[max(0, v0 - 60):min(h, v0 + 61), :]
        with np.errstate(all="ignore"):
            band = np.where(np.isfinite(band) & (band > 0.2), band, np.nan)
            col = np.nanmedian(band, axis=0)
        print(f"depth image {w}x{h}; median depth per column over rows {v0 - 60}..{v0 + 60}")

        # coarse profile
        print("\ncolumn: " + " ".join(f"{u:>5d}" for u in range(0, w, 80)))
        print("depth : " + " ".join(f"{col[u]:5.1f}" if np.isfinite(col[u]) else "  nan" for u in range(0, w, 80)))

        # find runs of columns at roughly the pole's distance
        near = np.isfinite(col) & (np.abs(col - exp["depth"]) < 1.0)
        runs, start = [], None
        for u in range(w + 1):
            on = u < w and near[u]
            if on and start is None:
                start = u
            elif not on and start is not None:
                if u - start >= 8:
                    runs.append((start, u - 1))
                start = None
        if not runs:
            print(f"\nNO object found at {exp['depth']:.1f} +/- 1.0 m anywhere in the band.")
        else:
            print(f"\nobjects at {exp['depth']:.1f} +/- 1.0 m:")
            for a, b in runs:
                c = (a + b) / 2
                ang = math.degrees(math.atan((c - intr["cx"]) / intr["fx"]))
                width_m = (b - a) / intr["fx"] * float(np.nanmedian(col[a:b + 1]))
                print(f"  u={a}..{b} (center {c:.0f}, {b - a + 1} px, ~{width_m:.2f} m wide at "
                      f"{np.nanmedian(col[a:b + 1]):.2f} m)  angle {ang:+.1f} deg | "
                      f"offset from predicted: {c - u_plus:+.0f} px, from flipped: {c - u_minus:+.0f} px")
            best = min(runs, key=lambda r: abs((r[0] + r[1]) / 2 - u_plus))
            c = (best[0] + best[1]) / 2
            if abs(c - u_minus) + 5 < abs(c - u_plus):
                print("\nVERDICT: the pole matches the FLIPPED prediction -> left/right sign error in the code.")
            elif abs(c - u_plus) <= (best[1] - best[0]) / 2 + 3:
                print("\nVERDICT: the prediction lands ON the pole - the sampling strip itself was the problem.")
            else:
                miss_deg = math.degrees(math.atan((c - u_plus) / intr["fx"]))
                print(f"\nVERDICT: the pole is {c - u_plus:+.0f} px ({miss_deg:+.1f} deg) from the prediction "
                      f"- likely the taught pole center or a heading offset.")

        try:
            import cv2
            img = sl.Mat()
            zed.retrieve_image(img, sl.VIEW.LEFT)
            im = img.get_data()[:, :, :3].copy()
            for u, color, name in ((u_plus, (0, 0, 255), "predicted"), (u_minus, (255, 0, 0), "flipped")):
                if 0 <= u < w:
                    cv2.line(im, (int(u), 0), (int(u), h - 1), color, 2)
                    cv2.putText(im, name, (int(u) + 4, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            for a, b in runs:
                cv2.rectangle(im, (a, v0 - 60), (b, v0 + 60), (0, 255, 0), 2)
            out = os.path.join(cfg.MAP_DIR, "pole_probe.png")
            cv2.imwrite(out, im)
            print(f"\nsaved {out}  (red = predicted, blue = flipped, green = objects at pole distance)")
        except Exception as e:
            print(f"\n(no image saved: {e})")
    finally:
        zed.disable_positional_tracking()
        zed.close()


if __name__ == "__main__":
    main()
