#!/usr/bin/env python3
"""One command after a flight: find that flight's PX4 log, convert it, bundle it with our own logs.

  ./run getlog            the newest flight in flight_logs/ (e.g. F14_follow)
  ./run getlog F14        a specific flight
  ./run getlog --tape 0.10 -0.35   also give the tape-measured landing offset from the pad mark
                                        (metres NORTH, EAST; negative = south / west) for the drift report

What it does:
  1. finds the flight folder (flight.csv + targets.csv) - its flight.csv time = when the flight ended
  2. waits for logloader to bring a PX4 log that arrived AFTER that flight ended (checks every 10 s, up to 8 min);
     if nothing new arrives for 3 min it restarts logloader once (it gets stuck after PX4 reboots)
  3. takes the highest LOG number among those that contain an armed period (idle bench logs are skipped;
     latest copy if logloader saved it several times)
  4. converts the topics we use to CSV and packs everything into ~/<flight>_px4.tgz
  5. prints the scp command for the laptop
Reads and writes only: the logloader folder (read), the flight folder (read), ~/<flight>_px4 and ~/<flight>_px4.tgz.
"""
import glob
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time

from core import studio_config as cfg
HERE = os.path.dirname(os.path.abspath(__file__))
FLIGHTS = cfg.LOG_DIR
LOGDIR = os.path.expanduser("~/.local/share/logloader/logs")
TOPICS = ",".join([
    "distance_sensor", "vehicle_optical_flow", "sensor_optical_flow",          # H-Flow
    "vehicle_local_position", "vehicle_local_position_setpoint", "vehicle_attitude",
    "estimator_aid_src_ev_pos", "estimator_aid_src_ev_hgt", "estimator_aid_src_ev_yaw",
    "estimator_status_flags", "estimator_states", "vehicle_status",
    "vehicle_air_data", "vehicle_magnetometer", "actuator_motors",
    "sensor_combined", "vehicle_angular_velocity",                              # gyro (heading check)
])
WAIT_S, RESTART_AFTER_S, POLL_S = 480, 180, 10


def find_flight(arg):
    dirs = [d for d in glob.glob(os.path.join(FLIGHTS, "*", "F*_*")) if os.path.isfile(os.path.join(d, "flight.csv"))]
    if arg:
        want = arg.upper().split("_")[0]
        dirs = [d for d in dirs if os.path.basename(d).upper().split("_")[0] == want]
    if not dirs:
        sys.exit(f"No flight folder found{' for ' + arg if arg else ''} under {FLIGHTS}")
    return max(dirs, key=lambda d: os.path.getmtime(os.path.join(d, "flight.csv")))


def lognum(path):
    m = re.search(r"LOG(\d+)_", os.path.basename(path))
    return int(m.group(1)) if m else -1


def candidates(after):
    files = [f for f in glob.glob(os.path.join(LOGDIR, "*.ulg")) if os.path.getmtime(f) > after]
    return [f for f in files if os.path.getsize(f) > 200_000]          # skip tiny stubs


_ARMED = {}


def was_armed(path):
    """True if the PX4 log contains an armed period (a flight log, not an idle bench log)."""
    key = (path, os.path.getsize(path))
    if key not in _ARMED:
        try:
            from pyulog import ULog
            u = ULog(path, ["vehicle_status"])
            st = [d for d in u.data_list if d.name == "vehicle_status"]
            _ARMED[key] = bool(st) and any(int(a) == 2 for a in st[0].data["arming_state"])
        except Exception:
            _ARMED[key] = False
    return _ARMED[key]


def flight_logs(after):
    """Armed PX4 logs that arrived after `after`, highest LOG number first."""
    return sorted((f for f in candidates(after) if was_armed(f)), key=lambda f: (lognum(f), os.path.getmtime(f)),
                  reverse=True)


def restart_logloader():
    print("  logloader brought nothing new for 3 min - restarting it once ...")
    r = subprocess.run(["systemctl", "--user", "restart", "logloader"], capture_output=True, text=True)
    print("  restarted." if r.returncode == 0 else f"  restart failed: {r.stderr.strip()}")


def main():
    args = sys.argv[1:]
    tape = None
    if "--tape" in args:
        i = args.index("--tape")
        tape = args[i + 1:i + 3]
        args = args[:i] + args[i + 3:]
    arg = args[0] if args else None
    folder = find_flight(arg)
    name = os.path.basename(folder).split("_")[0]                       # e.g. F14
    ended = os.path.getmtime(os.path.join(folder, "flight.csv"))
    print(f"Flight {os.path.basename(folder)}  (ended {time.strftime('%H:%M:%S', time.localtime(ended))})")

    t0, restarted, last_count = time.time(), False, -1
    last_change = t0
    while True:
        c = flight_logs(ended)
        if len(c) != last_count:
            last_count, last_change = len(c), time.time()
        if c:
            # wait one more poll so a download in progress can finish, unless the newest file stopped growing
            s1 = os.path.getsize(c[0])
            time.sleep(POLL_S)
            if os.path.getsize(c[0]) == s1:
                break
            continue
        waited = time.time() - t0
        if waited > WAIT_S:
            sys.exit("No PX4 log arrived after this flight within 8 min. Check: systemctl --user status logloader")
        if not restarted and time.time() - last_change > RESTART_AFTER_S:
            restart_logloader()
            restarted = True
        print(f"\r  waiting for logloader ... {waited:4.0f} s", end="", flush=True)
        time.sleep(POLL_S)
    print()

    ulg = flight_logs(ended)[0]
    print(f"PX4 log: {os.path.basename(ulg)}  ({os.path.getsize(ulg) / 1e6:.1f} MB)")

    out = os.path.expanduser(f"~/{name}_px4")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    r = subprocess.run(["ulog2csv", ulg, "-m", TOPICS, "-o", out], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"ulog2csv failed:\n{r.stderr}")
    for f in ("flight.csv", "targets.csv", "notes.txt", "logbook.txt"):
        p = os.path.join(folder, f)
        if os.path.isfile(p):
            shutil.copy2(p, out)
    with open(os.path.join(out, "SOURCE.txt"), "w") as fh:
        fh.write(f"flight folder: {folder}\npx4 log: {ulg}\n")
    tgz = out + ".tgz"
    with tarfile.open(tgz, "w:gz") as tf:
        tf.add(out, arcname=os.path.basename(out))
    n = len(os.listdir(out))
    print(f"Packed {n} files -> {tgz}  ({os.path.getsize(tgz) / 1e6:.1f} MB)")
    rep = os.path.join(HERE, "drift_report.py")  # same folder (analysis/)
    if os.path.isfile(rep):
        print("\n================ DRIFT REPORT ================")
        r = subprocess.run([sys.executable, rep, out] + (["--tape"] + tape if tape else []), capture_output=True, text=True)
        print(r.stdout + r.stderr)
        with open(os.path.join(out, "drift_report.txt"), "w") as fh:
            fh.write(r.stdout + r.stderr)
        with tarfile.open(tgz, "w:gz") as tf:
            tf.add(out, arcname=os.path.basename(out))
    print("\nOn the laptop:")
    print(f"  scp jetson@192.168.0.121:{tgz.replace(os.path.expanduser('~'), '~')} ~/Downloads/")


if __name__ == "__main__":
    main()
