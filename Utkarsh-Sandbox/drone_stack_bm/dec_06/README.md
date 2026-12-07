# dec_06 — studio flight stack

Same code runs on both drones; per-drone values live in `drones/<hostname>.py`.

## Commands

```bash
./fly.sh hover            # one drone (any fly_test test: hover, scan, loiter ...)
./joint.sh hover          # both drones, from drone A (tmux, one Enter arms both)
./run <script> [args]     # anything else, by name, from any directory
./run --help              # lists every script by folder
```

## Layout

| folder | what | run directly? |
|---|---|---|
| `core/` | library: config, flight core, fence, halves, loiter, ZED, mocap reader, logbook | `loiter --selftest`, `halves`, `mocap` |
| `fly/` | `fly_test` (via `./fly.sh`) | yes |
| `setup/` | one-time teaching: map, fence, pads, pole, H-Flow | yes, props off |
| `checks/` | bench and ground tests, readiness checks | yes |
| `analysis/` | after a flight: reports, PX4 log fetch, plots | yes |
| `drones/` | per-drone overrides (lever arm, pad, half, mocap id) | no |

Imports are package-style: `from core import studio_config as cfg`.

## Data lives outside the code

```
drone_stack_bm/
  dec_06/            this folder (code only, in git)
  data/maps/         studio.area, studio_fence.json (fence is in git), reloc_samples.csv
  data/flight_logs/  one folder per flight + index.csv
  vendor/natnet/     OptiTrack NatNet SDK Python files (their licence, not in git)
```

Paths come from `core/studio_config.py`; set `DRONE_DATA_DIR` to use another data folder.
A new code folder only needs the code copied; it finds the same maps and logs.

## Motion capture

OptiTrack is ground truth only: it is logged, never sent to PX4. Settings: `MOCAP_*` in
`core/studio_config.py`, rigid-body id per drone in `drones/<hostname>.py`.
`./run mocap` prints live poses.
