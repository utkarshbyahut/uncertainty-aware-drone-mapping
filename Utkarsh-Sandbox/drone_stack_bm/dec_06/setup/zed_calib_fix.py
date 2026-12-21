#!/usr/bin/env python3
"""Write a corrected copy of this camera's ZED calibration file.  The factory file is never touched.

Dec 21: drone A's stereo convergence had drifted. stereo_probe against a board at a taped distance
(same board on A and B) showed A's disparity ~1.5 px too large -> depth ~1.1 % short per metre,
VIO ~5 % short. Testing both signs on A at 3.0 m:  CV_HD 0.003720 (factory) -> 2.864 m,
0.005070 -> 2.789 m, 0.002370 -> 2.976 m (B at the same mark: 2.965 m).

    ./run zed_calib_fix --cv-delta -0.00135     write <data>/zed_settings/SN<serial>.conf (+ .fix.json record)
    ./run zed_calib_fix --show                  compare factory and corrected files

Then set ZED_CALIB = "corrected" in drones/<host>.py (or ZED_CALIB=corrected per run) and verify with
    ./run stereo_probe --target <tape m>        at 1.5 m and 3 m - must read like the other drone
"""
import argparse
import datetime
import json
import os
import re
import socket

from core import studio_config as cfg
from core.zed_utils import calib_file_info, first_camera_serial, read_zed_conf

CV_KEY = re.compile(r"^(CV_(?:2K|FHD|HD|VGA))=(.*)$")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cv-delta", type=float, help="radians added to every CV_* (stereo convergence)")
    ap.add_argument("--serial", type=int, default=None, help="default: the connected camera")
    ap.add_argument("--reason", default="convergence drift found with stereo_probe (Dec 21)")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    sn = args.serial or first_camera_serial()
    if not sn:
        raise SystemExit("no ZED found (or pass --serial)")
    fac = calib_file_info(sn, "factory")
    cor = calib_file_info(sn, "corrected")
    if not fac["exists"]:
        raise SystemExit(f"factory file missing: {fac['path']}")
    if args.show or args.cv_delta is None:
        print(f"factory   {fac['path']}  CV_HD {fac.get('cv_hd')}  sha {fac.get('sha8')}")
        print(f"corrected {cor['path']}  " + (f"CV_HD {cor.get('cv_hd')}  sha {cor.get('sha8')}  record {cor.get('fix')}"
                                              if cor["exists"] else "(none)"))
        print(f"in use on this drone: ZED_CALIB={cfg.ZED_CALIB}")
        return

    lines, changed = [], []
    for line in open(fac["path"]).read().splitlines(keepends=True):
        m = CV_KEY.match(line.strip())
        if m:
            old = float(m.group(2))
            new = old + args.cv_delta
            changed.append((m.group(1), old, new))
            eol = line[len(line.rstrip("\r\n")):] or "\n"      # keep the file's own line endings
            line = f"{m.group(1)}={new!r}{eol}"
        lines.append(line)
    if not changed:
        raise SystemExit("no CV_* lines in the factory file")
    os.makedirs(cfg.ZED_CALIB_DIR, exist_ok=True)
    with open(cor["path"], "w") as f:
        f.writelines(lines)
    rec = {"serial": sn, "made": datetime.datetime.now().isoformat(timespec="seconds"),
           "host": socket.gethostname(), "factory_path": fac["path"], "factory_sha8": fac.get("sha8"),
           "cv_delta_rad": args.cv_delta, "changed": {k: [o, n] for k, o, n in changed}, "reason": args.reason}
    with open(cor["path"][:-5] + ".fix.json", "w") as f:
        json.dump(rec, f, indent=1)
    # sanity: the copy differs from the factory file ONLY in the CV lines
    a, b = read_zed_conf(fac["path"]), read_zed_conf(cor["path"])
    diff = [(s, k) for s in a for k in a[s] if b.get(s, {}).get(k) != a[s][k]]
    assert sorted(k for _, k in diff) == sorted(k for k, _, _ in changed), diff
    for k, o, n in changed:
        print(f"  {k}: {o:.6f} -> {n:.6f}")
    print(f"wrote {cor['path']} (+ .fix.json). Factory file untouched ({fac['path']}).")
    print(f"Use it: ZED_CALIB = \"corrected\" in drones/{socket.gethostname()}.py (or ZED_CALIB=corrected per run).")


if __name__ == "__main__":
    main()
