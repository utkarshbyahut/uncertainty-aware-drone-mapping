"""Find the pole in a ZED depth image (shared by the flight-code pole check and
pole_calibrate.py).

The "pole" is a see-through lattice truss: stereo returns depth only on its
tubes (the wall shows through the gaps), and beyond ~5.5 m the tubes are too
thin to measure at all - so the flight code only uses the pole check within
POLE_CHECK_MAX_DIST_M. We therefore look for columns at roughly the expected distance
inside a search window, join runs separated by small gaps (one pole, two edges),
and pick the run whose width and position best match a 0.3 m pole.
"""
import math
import warnings

import numpy as np

from core import studio_config as cfg
def column_depths(depth, cy, half_rows=60):
    """Median valid depth per image column over a horizontal band around cy."""
    d = np.asarray(depth, dtype=float)
    h = d.shape[0]
    band = d[max(0, int(cy) - half_rows):min(h, int(cy) + half_rows + 1), :]
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        band = np.where(np.isfinite(band) & (band > 0.2), band, np.nan)
        return np.nanmedian(band, axis=0)


def find_pole(col, intr, u_pred, d_pred, window_deg, tol_m, pole_w=2 * cfg.POLE_HALF_WIDTH_M):
    """Returns dict(found, u, depth, width_m, rel_deg) for the best pole candidate
    within +-window_deg of u_pred whose depth is within tol_m of d_pred."""
    w = len(col)
    fx, cx = intr["fx"], intr["cx"]
    half = int(fx * math.tan(math.radians(window_deg)))
    lo, hi = max(0, int(u_pred) - half), min(w - 1, int(u_pred) + half)
    if hi <= lo:
        return {"found": False, "why": "search window outside the image"}
    near = np.isfinite(col) & (np.abs(col - d_pred) < tol_m)
    runs, start = [], None
    for u in range(lo, hi + 2):
        on = u <= hi and near[u]
        if on and start is None:
            start = u
        elif not on and start is not None:
            runs.append([start, u - 1])
            start = None
    if not runs:
        return {"found": False, "why": f"nothing at {d_pred:.2f} +/- {tol_m:.2f} m near the predicted spot"}
    # join runs separated by a gap smaller than the pole itself (textureless middle)
    gap_px = max(6, int(fx * pole_w / max(d_pred, 0.5)))
    merged = [runs[0]]
    for a, b in runs[1:]:
        if a - merged[-1][1] <= gap_px:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    exp_px = fx * pole_w / max(d_pred, 0.5)

    def score(r):
        c = (r[0] + r[1]) / 2
        width = r[1] - r[0] + 1
        return abs(width - exp_px) / exp_px + abs(c - u_pred) / max(half, 1)

    a, b = min(merged, key=score)
    c = (a + b) / 2
    # a lattice truss shows its front tubes, back tubes and the wall through the gaps:
    # the NEAREST structure (15th percentile) is the front face; the median is biased far
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        dep = float(np.nanpercentile(col[a:b + 1], 15))
    width_m = (b - a + 1) / fx * dep
    if width_m < 0.4 * pole_w or width_m > 3.0 * pole_w:
        return {"found": False, "why": f"object at the right distance but {width_m:.2f} m wide (pole {pole_w:.2f} m)"}
    return {"found": True, "u": c, "depth": dep, "width_m": width_m,
            "rel_deg": math.degrees(math.atan((c - cx) / fx))}


def pole_center_from(pose, det, half_width=cfg.POLE_HALF_WIDTH_M):
    """Pole center (x, y) in the studio frame from a camera pose and a detection."""
    x, y, _, yaw = pose
    rel = math.radians(det["rel_deg"])
    rng = det["depth"] / max(math.cos(rel), 0.2) + half_width
    b = math.radians(yaw) + rel
    return (x + rng * math.cos(b), y + rng * math.sin(b))
