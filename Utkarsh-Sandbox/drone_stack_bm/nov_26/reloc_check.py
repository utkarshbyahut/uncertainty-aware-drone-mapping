#!/usr/bin/env python3
"""Step 2 - Relocalization + repeatability check.  NO FLIGHT, PROPS OFF.

Today's protocol (one run = one start of this script, always from the pad):
  1. Drone on the pad facing the pole. Start the script, wait for RELOC OK.
  2. Carry it to the LEFT reference spot (taped X), same height + heading
     every time, hold still:   l + Enter
  3. Carry it to the RIGHT reference spot (taped X):   r + Enter
  4. Back on the pad facing the pole:   p + Enter
  5. q + Enter. A per-map summary across all runs is printed.
Watch the status line while you walk: '! pose jump' lines over 1 m are
false matches and count against the map.

Test a different map without copying files:
    python3 -u reloc_check.py --map maps/map_D_5b.area
Test the startup HANDOFF (relocalize with the map on the pad, then track
WITHOUT the map at full speed, starting from that exact pose):
    python3 -u reloc_check.py --handoff
Other:
    python3 reloc_check.py --summary     # summary only, no camera
    python3 reloc_check.py --reset       # start a fresh samples file (old one backed up)
Samples go to maps/reloc_samples.csv (one row per sample, plus one 'end' row per run).
"""
import argparse
import csv
import itertools
import math
import os
import shutil
import sys
import time

import studio_config as cfg

FIELDS = ["session", "map", "start_note", "wall_time", "label", "relocalized", "reloc_s",
          "x", "y", "z", "yaw", "spatial", "n", "spread", "jumps", "big_jumps"]
LABELS = {"p": "pad", "l": "left", "r": "right", "c": "corner"}
BIG_JUMP_M = 1.0


def wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


def backup_samples(reason):
    if os.path.exists(cfg.RELOC_SAMPLES_FILE):
        bak = cfg.RELOC_SAMPLES_FILE.replace(".csv", time.strftime("_%Y%m%d_%H%M%S.csv"))
        shutil.move(cfg.RELOC_SAMPLES_FILE, bak)
        print(f"Old samples moved to {bak} ({reason})")


def summarize(path=cfg.RELOC_SAMPLES_FILE):
    if not os.path.exists(path):
        print("No samples yet.")
        return
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    print("\n================ Repeatability summary ================")
    maps = sorted({r.get("map", "?") for r in rows})
    for m in maps:
        mrows = [r for r in rows if r.get("map", "?") == m]
        runs = {}
        for r in mrows:
            runs.setdefault(r["session"], []).append(r)
        print(f"\nMAP {m}: {len(runs)} run(s)")
        for sid, rs in runs.items():
            end = [r for r in rs if r["label"] == "end"]
            last = end[-1] if end else rs[-1]
            print(f"  {sid}  start='{rs[0]['start_note']}'  reloc: {rs[0]['reloc_s'] or 'never'} s  "
                  f"jumps: {last.get('jumps', '?')}  big (>{BIG_JUMP_M:.0f} m): {last.get('big_jumps', '?')}")
        map_ok = all((r.get("big_jumps") or "0") == "0" for r in mrows if r["label"] == "end")
        if not map_ok:
            print("  ! big jumps (false matches) seen in at least one run")
        for label in ("pad", "left", "right", "corner"):
            good = [r for r in mrows if r["label"] == label and r["relocalized"] == "1"]
            if not good:
                continue
            if len(good) < 2:
                print(f"  {label:>6}: 1 sample - need >= 2 runs")
                map_ok = False
                continue
            pts = [(float(r["x"]), float(r["y"]), float(r["z"]), float(r["yaw"])) for r in good]
            pairs = list(itertools.combinations(pts, 2))
            max_xy = max(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in pairs)
            max_z = max(abs(a[2] - b[2]) for a, b in pairs)
            max_yaw = max(abs(wrap_deg(a[3] - b[3])) for a, b in pairs)
            mx = sum(p[0] for p in pts) / len(pts)
            my = sum(p[1] for p in pts) / len(pts)
            ok = max_xy <= cfg.REPEAT_POS_TOL_M and max_yaw <= cfg.REPEAT_YAW_TOL_DEG
            map_ok &= ok
            print(f"  {label:>6}: n={len(pts)}  mean ({mx:+6.2f}, {my:+6.2f})  worst: {max_xy:.2f} m, "
                  f"{max_z:.2f} m vert, {max_yaw:.1f} deg  -> {'PASS' if ok else 'FAIL'}")
        print(f"  VERDICT: {'PASS' if map_ok else 'NOT YET'} "
              f"(tol {cfg.REPEAT_POS_TOL_M} m / {cfg.REPEAT_YAW_TOL_DEG} deg, no jumps > {BIG_JUMP_M:.0f} m)")
    print("=======================================================")


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--map", default=cfg.AREA_FILE)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--handoff", action="store_true")
    args, _ = ap.parse_known_args()

    if args.summary:
        summarize()
        return
    if args.reset:
        backup_samples("--reset")
    elif os.path.exists(cfg.RELOC_SAMPLES_FILE):
        with open(cfg.RELOC_SAMPLES_FILE) as fh:
            header = fh.readline().strip().split(",")
        if header != FIELDS:
            backup_samples("old format")

    area = os.path.abspath(args.map)
    if not os.path.exists(area):
        sys.exit(f"No map at {area}")
    map_name = os.path.basename(area)
    if args.handoff:
        map_name = "handoff:" + map_name

    from zed_utils import (StatusPrinter, ZedPoseReader, current_transform, enable_tracking,
                           open_camera)

    print(__doc__)
    print(f"Testing map: {map_name}")
    note = input("Short note for this run (e.g. run1): ").strip() or "-"
    session = time.strftime("%Y%m%d_%H%M%S")

    zed = open_camera()
    reader = None
    new_file = not os.path.exists(cfg.RELOC_SAMPLES_FILE)
    fh = open(cfg.RELOC_SAMPLES_FILE, "a", newline="")
    writer = csv.DictWriter(fh, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()

    def big_jumps():
        # Ignore the initial snap into the map frame (first second after relocalizing).
        t0 = (reader.reloc_time or 0.0) + 1.0
        return sum(1 for t, d in reader.jumps if d > BIG_JUMP_M and t > t0)

    try:
        enable_tracking(zed, area)
        reader = ZedPoseReader(zed)
        reader.start()
        printer = StatusPrinter(reader)
        printer.start()
        handed_off = False
        if args.handoff:
            print("\nHANDOFF: waiting to relocalize with the map (drone on the pad, hands off)...")
            t_end = time.time() + 60
            while reader.reloc_time is None and time.time() < t_end:
                time.sleep(0.2)
            time.sleep(2.0)  # let it settle after relocalizing
            printer.stop()
            reader.stop()
            if reader.reloc_time is None:
                raise RuntimeError("Did not relocalize within 60 s - no handoff.")
            got = current_transform(zed)
            if got is None:
                raise RuntimeError("Could not read the relocalized pose - no handoff.")
            T, before = got
            print(f"Relocalized pose: x={before[0]:+.3f} y={before[1]:+.3f} z={before[2]:+.3f} "
                  f"yaw={before[3]:+.1f}")
            zed.disable_positional_tracking()
            enable_tracking(zed, None, initial_transform=T)
            after = None
            for _ in range(3):
                got = current_transform(zed)
                if got:
                    after = got[1]
                    break
            if after is None:
                raise RuntimeError("Tracking did not restart after handoff.")
            d = math.dist(before[:3], after[:3])
            dyaw = abs(wrap_deg(after[3] - before[3]))
            print(f"After handoff:    x={after[0]:+.3f} y={after[1]:+.3f} z={after[2]:+.3f} "
                  f"yaw={after[3]:+.1f}   -> difference {d:.3f} m, {dyaw:.1f} deg "
                  f"{'(OK)' if d < 0.05 and dyaw < 1.0 else '(!! HANDOFF DID NOT KEEP THE POSE)'}")
            handed_off = True
            reader = ZedPoseReader(zed)
            reader.start()
            printer = StatusPrinter(reader, show_reloc=False)
            printer.start()
            print("Now tracking WITHOUT the map. Watch the fps on the status line.")
        print("\nCommands: l = left spot, r = right spot, p = pad, c = other spot, q = quit  (then Enter)\n")

        while True:
            try:
                cmd = input().strip().lower()
            except (KeyboardInterrupt, EOFError):
                cmd = "q"
            if cmd == "q":
                break
            if cmd not in LABELS:
                continue
            label = LABELS[cmd]
            reloc = handed_off or reader.reloc_time is not None
            if not reloc:
                print(f"\n  ! not relocalized yet - '{label}' sample will be EXCLUDED from the summary")
            avg = reader.average()
            if avg is None:
                print("\n  ! tracking not OK - no sample taken")
                continue
            writer.writerow({
                "session": session, "map": map_name, "start_note": note,
                "wall_time": time.strftime("%H:%M:%S"), "label": label, "relocalized": int(reloc),
                "reloc_s": (f"{reader.reloc_time:.1f}" if reader.reloc_time is not None
                            else "handoff" if handed_off else ""),
                "x": f"{avg['x']:.4f}", "y": f"{avg['y']:.4f}", "z": f"{avg['z']:.4f}",
                "yaw": f"{avg['yaw']:.2f}", "spatial": avg["spatial"], "n": avg["n"],
                "spread": f"{avg['spread']:.3f}", "jumps": len(reader.jumps), "big_jumps": big_jumps()})
            fh.flush()
            print(f"\n  saved {label}: x={avg['x']:+.2f} y={avg['y']:+.2f} z={avg['z']:+.2f} "
                  f"yaw={avg['yaw']:+.1f} (mem={avg['spatial']}, {avg['n']} frames)")
            if avg["spread"] > 0.05:
                print(f"  ! moved {avg['spread']:.2f} m while sampling - hold still and redo")
        printer.stop()
        reloc = handed_off or reader.reloc_time is not None
        writer.writerow({"session": session, "map": map_name, "start_note": note,
                         "wall_time": time.strftime("%H:%M:%S"), "label": "end",
                         "relocalized": int(reloc),
                         "reloc_s": (f"{reader.reloc_time:.1f}" if reader.reloc_time is not None
                                     else "handoff" if handed_off else ""),
                         "jumps": len(reader.jumps), "big_jumps": big_jumps()})
        print(f"This run: {'handoff, ' if handed_off else ''}relocalized "
              f"{'after %.1f s' % reader.reloc_time if reader.reloc_time is not None else ('before handoff' if handed_off else 'NEVER')}, "
              f"{len(reader.jumps)} pose jump(s), {big_jumps()} over {BIG_JUMP_M:.0f} m.")
    finally:
        fh.close()
        if reader:
            reader.stop()
        zed.disable_positional_tracking()
        zed.close()
    summarize()


if __name__ == "__main__":
    main()
