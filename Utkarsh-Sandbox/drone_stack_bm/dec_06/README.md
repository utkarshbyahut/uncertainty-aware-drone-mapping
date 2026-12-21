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

## Map-free start (default from Dec 20)

Flights start from the surveyed pose of the drone's pad, which is a constant, and run pure VIO. The studio map is not loaded. The studio frame is a fixed rigid transform of Motive's frame. Its origin is drone A's ZED lens on pad A, and x points along A's nose. Mocap is read once, to survey the pads. In flight it is only logged as the referee (`mc_s*` columns), never used to fly.

One-time survey (props off, drone in its pad jig, Motive tracking it):

    A:  ./run survey_pads --body      # nose offset of A's rigid body
    B:  ./run survey_pads --body
    A:  ./run survey_pads pad_a       # defines the studio frame + studio_fence_mocap.json
        scp the two files it names to B
    B:  ./run survey_pads pad_b       # adds pad_b; scp studio_fence_mocap.json back to A
    A,B: ./run stack_check            # "Map-free start" section all PASS
    A,B: ./run survey_pads --repeat   # re-place the drone a few times: jig repeatability (data only)

Flights:

    ./fly.sh hover --campaign shakedown        # map-free (default)
    ./joint.sh loiter --tour half --campaign cert
    ./joint.sh loiter --tour half --start map --campaign mapstart   # frozen-map baseline (ablation)

Every attempt goes into `flight_logs/registry.csv`, including aborted ones. Each row is marked valid, excluded with a written reason, or ground. Nothing is renumbered, and paper IDs are assigned later from this file.
