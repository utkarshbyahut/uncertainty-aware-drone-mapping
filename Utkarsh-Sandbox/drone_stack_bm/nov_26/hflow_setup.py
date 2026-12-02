#!/usr/bin/env python3
"""H-Flow, step 1: make PX4 RECEIVE and LOG the flow + range data, but NOT use it (no change to how it flies).

  python3 hflow_setup.py            read the current values, set the step-1 values, read back, reboot PX4,
                                    then check that range + flow data arrive
  python3 hflow_setup.py --check    only read the values and check the data (sets nothing, no reboot)
  python3 hflow_setup.py --log-from-boot   make PX4 log from power-up (SDLOG_MODE 1) so a props-off carry
                                    test without arming is recorded; reboots PX4 if it had to change it
  python3 hflow_setup.py --log-full-rate   add the "estimator replay" logging profile (SDLOG_PROFILE bit 1), which
                                    logs flow + range at full rate instead of ~1 Hz; reboots PX4 if changed
  python3 hflow_setup.py --log-armed-only  back to the normal PX4 logging (SDLOG_MODE 0: only while armed);
                                    keeps the full-rate profile; reboots PX4 if changed
  python3 hflow_setup.py --reboot   reboot PX4 (closes the current log so logloader can pull it)

Drone must be on the ground and DISARMED (the script refuses otherwise). Props can stay on - nothing spins.
Close QGC's parameter editor and do not run the flight script at the same time.
"""
import sys
import time

URL = "udpout://127.0.0.1:14550"          # same link as the flight stack (studio_config.CONNECTION_URL)

# name: (type, value)   - step 1: receive + log only
WANT = {
    "UAVCAN_SUB_FLOW": ("int", 1),         # receive optical flow from DroneCAN
    "UAVCAN_SUB_RNG": ("int", 1),          # receive range finder from DroneCAN
    "UAVCAN_RNG_MIN": ("float", 0.08),     # H-Flow range limits (Holybro setup guide)
    "UAVCAN_RNG_MAX": ("float", 30.0),
    "EKF2_OF_CTRL": ("int", 0),            # do NOT fuse flow yet
    "EKF2_RNG_CTRL": ("int", 0),           # do NOT let the range finder steer height yet
}
SHOW_ONLY = {"UAVCAN_ENABLE": "int", "SENS_FLOW_ROT": "int", "EKF2_HGT_REF": "int", "EKF2_EV_CTRL": "int"}


def unwrap(ret):
    """The bindings return either a value, a Result, or (Result, value). Return (ok, value)."""
    if isinstance(ret, tuple) and len(ret) == 2:
        res, val = ret
        return ("SUCCESS" in str(res).upper()), val
    if ret is None:
        return True, None
    s = str(ret).upper()
    if "RESULT" in s or "SUCCESS" in s or "ERROR" in s or "TIMEOUT" in s:
        return ("SUCCESS" in s), None
    return True, ret


def get(param, name, kind):
    try:
        fn = param.get_param_int if kind == "int" else param.get_param_float
        ok, val = unwrap(fn(name))
        return val if ok else None
    except Exception as e:
        return f"? ({e})"


def put(param, name, kind, value):
    try:
        fn = param.set_param_int if kind == "int" else param.set_param_float
        ok, _ = unwrap(fn(name, value))
        return ok
    except Exception as e:
        print(f"    set {name} failed: {e}")
        return False


def same(a, b):
    try:
        return abs(float(a) - float(b)) < 1e-4
    except (TypeError, ValueError):
        return False


def check_data(telemetry, seconds=10.0):
    """Look for range-finder data in PX4 telemetry (DISTANCE_SENSOR)."""
    print(f"\nChecking for range-finder data for {seconds:.0f} s (expect ~0.15 m on the pad) ...")
    t_end = time.time() + seconds
    seen = None
    while time.time() < t_end:
        try:
            ds = telemetry.distance_sensor()
            d = getattr(ds, "current_distance_m", None)
            if d is not None and d == d and d > 0:          # not NaN
                seen = d
                print(f"\r  range finder: {d:.3f} m   (min {getattr(ds, 'minimum_distance_m', float('nan')):.2f}, "
                      f"max {getattr(ds, 'maximum_distance_m', float('nan')):.1f})", end="", flush=True)
        except Exception as e:
            print(f"  (could not read distance_sensor from telemetry: {e}) - check MAVLink Inspector in QGC instead")
            return None
        time.sleep(0.5)
    print()
    if seen is None:
        print("  NO range data. Either the H-Flow is not seen on CAN (check UAVCAN_ENABLE above and the CAN2 cable)\n"
              "  or the parameters need another reboot. Paste this output.")
    else:
        print("  range data OK. (Flow is checked from the log after the props-off carry test.)")
    return seen


def main():
    only_check = "--check" in sys.argv
    log_boot = "--log-from-boot" in sys.argv
    just_reboot = "--reboot" in sys.argv
    full_rate = "--log-full-rate" in sys.argv
    armed_only = "--log-armed-only" in sys.argv
    from mavsdk import ComponentType, Configuration, Mavsdk
    from mavsdk.plugins.action import Action
    from mavsdk.plugins.param import Param
    from mavsdk.plugins.telemetry import Telemetry

    print(f"Connecting to PX4 on {URL} ...")
    m = Mavsdk(Configuration.create_with_component_type(ComponentType.GROUND_STATION))
    m.add_any_connection(URL)
    drone = m.first_autopilot(10.0)
    if drone is None:
        sys.exit("No autopilot found (is mavlink-router running? is the flight script running? close it).")
    tel, act, par = Telemetry(drone), Action(drone), Param(drone)
    time.sleep(1.0)
    try:
        if tel.armed() is True:
            sys.exit("Drone is ARMED. Disarm first. Nothing was changed.")
    except Exception as e:
        sys.exit(f"Could not read the armed state ({e}). Nothing was changed.")

    if armed_only:
        mode = get(par, "SDLOG_MODE", "int")
        print(f"SDLOG_MODE is {mode}")
        if same(mode, 0):
            print("Already logging only while armed. Nothing to change, no reboot.")
            return
        put(par, "SDLOG_MODE", "int", 0)
        back = get(par, "SDLOG_MODE", "int")
        print(f"SDLOG_MODE -> {back}   {'OK' if same(back, 0) else 'FAILED - not rebooting'}")
        if not same(back, 0):
            return
        just_reboot = True

    if full_rate:
        prof = get(par, "SDLOG_PROFILE", "int")
        print(f"SDLOG_PROFILE is {prof}  (bit 0 = default set, bit 1 = estimator replay: all EKF inputs at full rate)")
        try:
            prof = int(prof)
        except (TypeError, ValueError):
            print("Could not read it. Nothing changed.")
            return
        if prof & 2:
            print("Estimator-replay profile already on. Nothing to change, no reboot.")
            return
        new = prof | 2
        put(par, "SDLOG_PROFILE", "int", new)
        back = get(par, "SDLOG_PROFILE", "int")
        print(f"SDLOG_PROFILE -> {back}   {'OK' if same(back, new) else 'FAILED - not rebooting'}")
        if not same(back, new):
            return
        just_reboot = True

    if just_reboot or log_boot:
        if log_boot:
            mode = get(par, "SDLOG_MODE", "int")
            print(f"SDLOG_MODE is {mode}  (0 = log only while armed, 1 = from power-up until disarm)")
            if same(mode, 1):
                print("Already logging from power-up. Nothing to change, no reboot.")
                return
            put(par, "SDLOG_MODE", "int", 1)
            back = get(par, "SDLOG_MODE", "int")
            print(f"SDLOG_MODE -> {back}   {'OK' if same(back, 1) else 'FAILED - not rebooting'}")
            if not same(back, 1):
                return
        print("Rebooting PX4 (drone is disarmed) ...")
        try:
            act.reboot()
        except Exception as e:
            print(f"  reboot command failed ({e}). Power-cycle the drone instead.")
            return
        print("  sent. PX4 is back in ~20 s.")
        return

    print("\nCurrent values:")
    cur = {}
    for n, k in SHOW_ONLY.items():
        print(f"  {n:16s} {get(par, n, k)}   (shown only, not changed)")
    for n, (k, v) in WANT.items():
        cur[n] = get(par, n, k)
        print(f"  {n:16s} {cur[n]}   (step 1 wants {v})")

    uc = get(par, "UAVCAN_ENABLE", "int")
    if same(uc, 0):
        print("\nUAVCAN_ENABLE is 0: PX4 is not running DroneCAN at all, so it can't see the H-Flow.\n"
              "Nothing was changed. Tell Claude - enabling CAN is a separate decision.")
        return

    if only_check:
        check_data(tel)
        return

    todo = {n: kv for n, kv in WANT.items() if not same(cur[n], kv[1])}
    if not todo:
        print("\nAll step-1 values already set. No reboot needed.")
        check_data(tel)
        return

    print(f"\nSetting {len(todo)} parameter(s) ...")
    bad = []
    for n, (k, v) in todo.items():
        put(par, n, k, v)
        back = get(par, n, k)
        ok = same(back, v)
        print(f"  {n:16s} -> {back}   {'OK' if ok else 'FAILED'}")
        if not ok:
            bad.append(n)
    if bad:
        print(f"\nNot all set ({', '.join(bad)}). NOT rebooting. Paste this output.")
        return

    print("\nRebooting PX4 so the DroneCAN subscriptions take effect (drone is disarmed) ...")
    try:
        act.reboot()
    except Exception as e:
        print(f"  reboot command failed ({e}). Power-cycle the drone, then run:  python3 hflow_setup.py --check")
        return
    print("  waiting 25 s for PX4 to come back ...")
    time.sleep(25.0)
    check_data(tel)
    print("\nStep 1 done if the range finder reads ~0.15 m. Next: props-off carry test with the logger running.")


if __name__ == "__main__":
    main()
