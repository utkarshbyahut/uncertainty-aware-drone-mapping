#!/usr/bin/env python3
"""Plot a mapping walk (maps/mapping_track_*.csv) as a PNG.

    python3 plot_track.py                 # newest mapping_track_*.csv
    python3 plot_track.py path/to/file.csv

Left:  top-down path (x = toward the pole at mapping start, drawn UP; y = right),
       colored by spatial-memory status; red x = tracking not OK.
Right: height above start and yaw over time.
Saves <csv name>.png next to the CSV (works over SSH, no display needed).
"""
import csv
import glob
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import studio_config as cfg  # noqa: E402


def load(path):
    rows = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                x, y, z, yaw = (float(r[k]) for k in ("x", "y", "z", "yaw_deg"))
            except ValueError:
                x = y = z = yaw = float("nan")
            rows.append({"t": float(r["t"]), "state": r["state"], "spatial": r["spatial"],
                         "x": x, "y": y, "z": z, "yaw": yaw})
    return rows


def main():
    if len(sys.argv) > 1:
        path = sys.argv[1]
    else:
        files = sorted(glob.glob(os.path.join(cfg.MAP_DIR, "mapping_track_*.csv")))
        if not files:
            sys.exit(f"No mapping_track_*.csv in {cfg.MAP_DIR}")
        path = files[-1]
    rows = load(path)
    ok = [r for r in rows if r["state"] == "OK" and not math.isnan(r["x"])]
    bad = [r for r in rows if r not in ok]
    if not ok:
        sys.exit("No tracked poses in this file.")

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(15, 7), gridspec_kw={"width_ratios": [1.1, 1]})

    # Top-down: plot y horizontally (right = +y) and x vertically (forward = up).
    statuses = sorted({r["spatial"] for r in ok})
    for st in statuses:
        pts = [r for r in ok if r["spatial"] == st]
        ax.scatter([r["y"] for r in pts], [r["x"] for r in pts], s=3, label=f"mem={st}")
    ax.plot([r["y"] for r in ok], [r["x"] for r in ok], lw=0.4, color="gray", alpha=0.5)
    ax.plot(ok[0]["y"], ok[0]["x"], "g^", ms=12, label="start (pad)")
    ax.plot(ok[-1]["y"], ok[-1]["x"], "ks", ms=9, mfc="none", label="end")
    if bad:
        last = {}
        for r in rows:  # mark tracking losses at the last good position
            if r in ok:
                last = r
            elif last:
                ax.plot(last["y"], last["x"], "rx", ms=8)
        ax.plot([], [], "rx", label=f"tracking not OK ({len(bad)} samples)")
    d_end = math.hypot(ok[-1]["x"] - ok[0]["x"], ok[-1]["y"] - ok[0]["y"])
    ax.set_title(f"Top-down path  |  end vs start: {d_end:.2f} m")
    ax.set_xlabel("y  (m, right)")
    ax.set_ylabel("x  (m, forward = toward pole at start)")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8, markerscale=2)

    t = [r["t"] for r in ok]
    ax2.plot(t, [ok[0]["z"] - r["z"] for r in ok], label="height above start (m)")
    ax2.set_xlabel("time (s)")
    ax2.set_ylabel("height above start (m)")
    ax2.grid(True, alpha=0.3)
    ax3 = ax2.twinx()
    ax3.plot(t, [r["yaw"] for r in ok], color="tab:orange", lw=0.7, label="yaw (deg)")
    ax3.set_ylabel("yaw (deg)")
    ax2.set_title(f"{len(ok)} samples over {t[-1] - t[0]:.0f} s")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax3.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)

    out = os.path.splitext(path)[0] + ".png"
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
