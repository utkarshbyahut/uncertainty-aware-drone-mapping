#!/usr/bin/env python3
"""Ground test of the tight-margin proximity monitor (props OFF, no PX4, no camera).

Runs the SAME check the flight uses (StudioDrone._proximity) on live mocap and prints,
twice a second, the centre distance between this drone and the other one, and what the
monitor would do. Carry one drone (battery out) toward the other and watch it say LAND
below the trip distance. Hide a drone's markers (or walk out of the volume) for > 1 s and
it must say BLIND.

    DRONE_PROX_TRIP_M=1.5 ./run prox_live

Read-only: nothing is sent to PX4. Ctrl-C to stop.
"""
import time
import types

from core import studio_config as cfg
from core.mocap import MocapReader
from core.studio_flight import StudioDrone


def main():
    trip = cfg.PROX_TRIP_M or 1.5
    cfg.PROX_TRIP_M = trip
    print(f"this drone = rigid body {cfg.MOCAP_RB_ID}, other = {cfg.OTHER_RB_ID}, trip {trip:.2f} m, "
          f"blind after {cfg.PROX_BLIND_S:.1f} s")
    r = MocapReader()
    if not r.start():
        raise SystemExit("Motive not answering")
    d = types.SimpleNamespace(mc=r, prox_min=None, _prox_seen={}, half=None, pose=None)
    try:
        while True:
            why = StudioDrone._proximity(d, time.time())
            seen = d._prox_seen
            dist = ""
            if cfg.MOCAP_RB_ID in seen and cfg.OTHER_RB_ID in seen:
                import math
                dist = f"{math.dist(seen[cfg.MOCAP_RB_ID][1], seen[cfg.OTHER_RB_ID][1]):5.2f} m"
            print(f"  distance {dist:>8}   closest {d.prox_min or 0:5.2f} m   -> {'LAND: ' + why if why else 'ok'}")
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        r.stop()


if __name__ == "__main__":
    main()
