#!/usr/bin/env python3
"""Read the PX4 failsafe parameters that matter for offboard flights.
Run it on its own (not while fly_test.py is running).

  python3 -u px4_params.py                          read and check (changes nothing)
  python3 -u px4_params.py --set MPC_LAND_SPEED 0.3 change one parameter, then read it back
"""
import sys

from mavsdk import ComponentType, Configuration, Mavsdk

import studio_config as cfg

# name: (kind, {value: meaning}, set of OK values or (lo, hi) range)
PARAMS = {
    "COM_OF_LOSS_T":   ("float", {}, (0.2, 1.5)),
    "COM_OBL_RC_ACT":  ("int", {0: "Position mode", 1: "Altitude mode", 2: "Manual", 3: "Return",
                                4: "Land", 5: "Hold", 6: "Terminate", 7: "Disarm"}, {4}),
    "NAV_RCL_ACT":     ("int", {0: "Disabled", 1: "Hold", 2: "Return", 3: "Land",
                                5: "Terminate", 6: "Disarm"}, {3}),
    "COM_LOW_BAT_ACT": ("int", {0: "Warning only", 2: "Land", 3: "Return, then land"}, {2, 3}),
    "COM_RC_LOSS_T":   ("float", {}, (0.1, 1.5)),
    "MPC_LAND_SPEED":  ("float", {}, (0.1, 0.4)),
    "MPC_LAND_CRWL":   ("float", {}, None),
}


def _unwrap(r):
    """The sync API may return a value or a (result, value) pair."""
    if isinstance(r, (tuple, list)) and len(r) == 2:
        return r[1]
    return r


def main():
    mav = Mavsdk(Configuration.create_with_component_type(ComponentType.GROUND_STATION))
    mav.add_any_connection(cfg.CONNECTION_URL)
    drone = mav.first_autopilot(5.0)
    if drone is None:
        raise SystemExit("No autopilot found - is PX4 powered and mavlink-router running?")
    from mavsdk.plugins.param import Param
    param = Param(drone)
    if "--set" in sys.argv:
        i = sys.argv.index("--set")
        name, raw = sys.argv[i + 1], sys.argv[i + 2]
        kind = PARAMS.get(name, ("float" if "." in raw else "int",))[0]
        try:
            if kind == "int":
                param.set_param_int(name, int(raw))
                back = int(_unwrap(param.get_param_int(name)))
            else:
                param.set_param_float(name, float(raw))
                back = float(_unwrap(param.get_param_float(name)))
        except Exception as e:
            raise SystemExit(f"Could not set {name}: {e}")
        print(f"{name} set to {raw}; PX4 now reports {back}\n")
    print(f"{'parameter':18s} {'value':>8s}  meaning               verdict")
    bad = 0
    for name, (kind, meanings, ok) in PARAMS.items():
        try:
            if kind == "int":
                v = int(_unwrap(param.get_param_int(name)))
            else:
                v = float(_unwrap(param.get_param_float(name)))
        except Exception as e:
            print(f"{name:18s} {'?':>8s}  could not read ({e})")
            continue
        meaning = meanings.get(v, "") if kind == "int" else ("seconds" if name.endswith("_T") else "m/s" if "LAND" in name else "")
        if ok is None:
            verdict = "info"
        elif isinstance(ok, tuple):
            verdict = "OK" if ok[0] <= v <= ok[1] else f"CHECK (want {ok[0]}-{ok[1]})"
        else:
            verdict = "OK" if v in ok else "CHECK (want " + " / ".join(meanings.get(o, str(o)) for o in sorted(ok)) + ")"
        if verdict.startswith("CHECK"):
            bad += 1
        print(f"{name:18s} {v:>8}  {meaning:20s}  {verdict}")
    print("\nAll failsafes look right." if bad == 0 else f"\n{bad} to look at - change them in QGroundControl.")


if __name__ == "__main__":
    main()
