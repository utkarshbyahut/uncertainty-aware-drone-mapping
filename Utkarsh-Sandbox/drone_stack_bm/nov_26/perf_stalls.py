#!/usr/bin/env python3
"""Find the worst stalls in a perf_*.csv and what happened around them.

    python3 perf_stalls.py flight_logs/perf_followdry_XXXX.csv [--stage loop_period] [--over 100]
    python3 perf_stalls.py flight_logs/perf_followdry_XXXX.csv --tegra ~/tegrastats_bench.log

For every sample of --stage above --over ms: seconds since the start of the log, the value,
and any other stage > 20 ms (or any gc pause) within 0.7 s before it.
With --tegra: per-core CPU % and GPU % averaged over the time span of the perf log.
"""
import argparse
import csv
import re
import time
from datetime import datetime

ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("--stage", default="loop_period")
ap.add_argument("--over", type=float, default=100.0)
ap.add_argument("--tegra", default=None)
a = ap.parse_args()

rows = []
with open(a.csv) as f:
    for r in csv.DictReader(f):
        try:
            rows.append((float(r["t"]), r["stage"], float(r["ms"])))
        except Exception:
            pass
if not rows:
    raise SystemExit("no rows")
t0 = rows[0][0]
t1 = rows[-1][0]
print(f"{a.csv}: {len(rows)} samples over {t1 - t0:.1f} s "
      f"({time.strftime('%H:%M:%S', time.localtime(t0))} - {time.strftime('%H:%M:%S', time.localtime(t1))})\n")

hits = [r for r in rows if r[1] == a.stage and r[2] > a.over]
print(f"{a.stage} > {a.over:.0f} ms: {len(hits)} times")
for t, s, ms in sorted(hits, key=lambda r: -r[2])[:15]:
    near = [(tt, ss, mm) for tt, ss, mm in rows
            if t - 0.7 <= tt <= t and ss != a.stage and (mm > 20 or ss.startswith("gc_pause"))
            and ss not in ("cam_grab", "loop_grab", "loop_work", "det_inference", "det_predict_total",
                           "cam_to_track", "det_to_update_wait")]
    notes = ", ".join(f"{ss} {mm:.0f}ms@{tt - t0:.2f}s" for tt, ss, mm in near[-6:])
    print(f"  at {t - t0:7.2f} s: {ms:7.1f} ms   {notes or '(nothing else slow logged just before)'}")

if a.tegra:
    cores, gpu, n = None, [], 0
    for line in open(a.tegra):
        m = re.match(r"(\d\d-\d\d-\d{4} \d\d:\d\d:\d\d)", line)
        if not m:
            continue
        ts = datetime.strptime(m.group(1), "%m-%d-%Y %H:%M:%S").timestamp()
        if not (t0 <= ts <= t1):
            continue
        c = re.search(r"CPU \[([^\]]+)\]", line)
        g = re.search(r"GR3D_FREQ (\d+)%", line)
        if c:
            vals = [int(x.split("%")[0]) if "%" in x else 0 for x in c.group(1).split(",")]
            cores = vals if cores is None else [p + v for p, v in zip(cores, vals)]
            n += 1
        if g:
            gpu.append(int(g.group(1)))
    if n:
        print(f"\ntegrastats over the same {t1 - t0:.0f} s ({n} samples):")
        print("  CPU per core avg %: " + ", ".join(f"{v / n:.0f}" for v in cores))
        print(f"  GPU (GR3D) avg {sum(gpu) / len(gpu):.0f} %, max {max(gpu)} %")
    else:
        print("\n(no tegrastats lines inside the perf log's time span - was tegrastats running then?)")
