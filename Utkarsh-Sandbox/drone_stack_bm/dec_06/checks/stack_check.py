#!/usr/bin/env python3
"""One-screen readiness check for the nov_24 stack. Run from the nov_24 folder:

    ./run stack_check

Every line is PASS / FAIL / SKIP. Nothing is changed, nothing is sent to PX4.
Checks for later phases (C++ monitor, C++ tracker) show SKIP until those pieces exist.
"""
import os
import py_compile
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # code folder (dec_06)


def code_path(name):
    """'fence.py' -> path in core/ fly/ setup/ checks/ analysis/ (dec_06 layout)."""
    for sub in ("core", "fly", "setup", "checks", "analysis", ""):
        p = os.path.join(HERE, sub, name)
        if os.path.exists(p):
            return p
    return os.path.join(HERE, name)
ROUTER_CONF = os.path.expanduser("~/.local/share/mavlink-router/main.conf")
results = []


def check(name, ok, detail="", skip=False):
    tag = "SKIP" if skip else ("PASS" if ok else "FAIL")
    results.append(tag)
    mark = {"PASS": "✔", "FAIL": "✘", "SKIP": "-"}[tag]
    print(f"  {mark} {tag:4s}  {name}{'  (' + detail + ')' if detail else ''}")


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return ""


def read(path):
    try:
        with open(path) as f:
            return f.read()
    except Exception:
        return None


print(f"\nStack check: {HERE}\n")

# ---------------------------------------------------------------- folder
print("Folder")
check("working in a copy, not the frozen nov_22 baseline", os.path.basename(HERE) != "nov_22",
      os.path.basename(HERE))
for f in ("fly_test.py", "studio_flight.py", "target_tracker.py", "studio_config.py", "fence.py"):
    check(f"{f} present", os.path.exists(code_path(f)))

# ---------------------------------------------------------------- phase 0: profiling
print("\nPhase 0: profiling")
sys.path.insert(0, HERE)
try:
    from core import perf  # noqa: F401
    check("perf.py imports", True)
except Exception as e:
    check("perf.py imports", False, str(e))
for f, need in (("target_tracker.py", 25), ("studio_flight.py", 12)):
    src = read(code_path(f)) or ""
    n = src.count("perf.")
    check(f"{f} instrumented", "import perf" in src and n >= need, f"{n} perf calls")
    try:
        py_compile.compile(code_path(f), doraise=True)
        check(f"{f} compiles", True)
    except Exception as e:
        check(f"{f} compiles", False, str(e).splitlines()[-1])
leftovers = [f for f in os.listdir(HERE) if f.endswith((".rej",))]
check("no rejected patch hunks (.rej files)", not leftovers, ", ".join(leftovers))
check("tegrastats available", shutil.which("tegrastats") is not None)
free_gb = shutil.disk_usage(HERE).free / 1e9
check("disk space for logs", free_gb > 2.0, f"{free_gb:.1f} GB free")

# ---------------------------------------------------------------- latency fixes
print("\nLatency fixes (Python)")
tt = read(code_path("target_tracker.py")) or ""
ft = read(code_path("fly_test.py")) or ""
sf = read(code_path("studio_flight.py")) or ""
check("scipy imported once at load time", "_lsa = None" in tt)
check("detector wakes the main loop (new_result event)", "self.new_result.set()" in tt and "wake=ts.det.new_result" in ft
      and "def _tick(self, label, wake=None)" in sf)
check("GC frozen after the detector loads", "gc.freeze()" in tt)
check("detector loads before the PX4 link starts", "def preload(self)" in tt and ft.count("ts.preload()") >= 2)
# The flight path ticks through whatever is installed as StudioDrone._tick (fly_test.py wraps it in _guarded_tick).
# follow/point call it with wake=...; a wrapper without that argument aborts the flight in the air (11-24 F05).
# Import the real modules (nothing connects) and check the installed tick accepts 'wake'.
sig = sh(f'cd "{HERE}" && timeout 90 python3 -c "import inspect; from fly import fly_test; from core import studio_flight; '
         f'print(\'TICK_WAKE\', \'wake\' in inspect.signature(studio_flight.StudioDrone._tick).parameters)" 2>&1')
m = re.search(r"TICK_WAKE (True|False)", sig)
if m:
    check("flight tick (incl. fly_test wrappers) accepts wake=", m.group(1) == "True",
          "" if m.group(1) == "True" else "follow/point would abort in the air - apply guarded_tick_fix.patch")
else:
    check("flight tick (incl. fly_test wrappers) accepts wake=", False,
          "could not import fly_test to check: " + (sig.strip().splitlines() or ["?"])[-1][:120])
check("perf logs kept out of the logbook (flight_logs/perf/)", '"perf", base' in tt and '"perf", time.strftime' in sf)
try:
    import scipy.optimize  # noqa: F401
    check("scipy available (Hungarian matching)", True)
except Exception as e:
    check("scipy available (Hungarian matching)", False, f"{e} - tracker falls back to greedy matching")

# ---------------------------------------------------------------- close-out fixes (after F06)
print("\nClose-out fixes (pole guard, perf, stale detections)")
check("planner keeps setpoints out of the pole guard (slides round, brakes for lag)",
      "def _brake_for_keepout" in sf and "def _detour" in sf
      and ("self.planner.keepout = (" in sf or "self.planner.keepout = KeepOut.from_fence" in sf))
check("follow: backing off can't aim into the pole; height dodge with a floor",
      "def dodge_alt" in ft and "FOLLOW_FLOOR_M" in ft and 'notes.append("pole")' in ft)
check("stale detections dropped before the tracker", "DET_MAX_AGE_S" in tt and "det_dropped_stale" in tt)
check("tracking latency recorded only while follow/point runs (else *_idle)",
      "self.measuring = False" in tt and ft.count("ts.measuring = True") >= 2 and ft.count("ts.measuring = False") >= 2)
try:
    r = subprocess.run([sys.executable, "-m", "checks.pole_guard_test"], cwd=HERE, capture_output=True, text=True, timeout=180)
    lines = [ln for ln in r.stdout.splitlines() if ln.strip()]
    fails = [ln.strip()[6:] for ln in lines if ln.strip().startswith("FAIL")]
    check("pole guard ground tests (pole_guard_test.py)", r.returncode == 0,
          f"{sum(1 for ln in lines if ln.strip().startswith('PASS'))} pass" if r.returncode == 0
          else ("; ".join(fails)[:150] or (r.stderr.strip().splitlines() or ["?"])[-1][:150]))
except Exception as e:
    check("pole guard ground tests (pole_guard_test.py)", False, str(e)[:120])

# ---------------------------------------------------------------- phase 2: keep-out guard + sidestep (after F03)
print("\nPhase 2: keep-out guard from the drone's real state (pole + net), sidestep when boxed in")
fe = read(code_path("fence.py")) or ""
check("one KeepOut for pole + soft net line (fence.py)", "class KeepOut" in fe and "def from_fence" in fe)
check("planner guards the pole AND the net (KeepOut)", "self.planner.keepout = KeepOut.from_fence" in sf)
check("planner brakes from the drone's measured position + velocity",
      "def _guard_drone" in sf and "def observe" in sf and "self.planner.observe(" in sf
      and "def _measured_velocity" in sf)
check("follow: sidestep along the pole / net when backing off is blocked",
      "def sidestep" in ft and "def follow_decide" in ft and "follow_decide(d.fence" in ft)
cf = read(code_path("studio_config.py")) or ""
vals = {k: re.search(rf"^{k}\s*=\s*([0-9.]+)", cf, re.M) for k in
        ("POLE_GUARD_MARGIN_M", "GUARD_DRONE_MARGIN_M", "GUARD_DRONE_LAG_S", "GUARD_PULL_M", "FOLLOW_SIDESTEP_M")}
check("guard / sidestep settings in studio_config.py", all(vals.values()),
      ", ".join(f"{k}={v.group(1)}" if v else f"{k} MISSING" for k, v in vals.items()))
if os.path.exists(code_path("keepout_test.py")):
    try:
        r = subprocess.run([sys.executable, "-m", "checks.keepout_test"], cwd=HERE, capture_output=True, text=True, timeout=600)
        lines = [ln for ln in r.stdout.splitlines() if ln.strip()]
        fails = [ln.strip()[6:] for ln in lines if ln.strip().startswith("FAIL")]
        check("keep-out + sidestep ground tests (keepout_test.py)", r.returncode == 0,
              f"{sum(1 for ln in lines if ln.strip().startswith('PASS'))} pass" if r.returncode == 0
              else ("; ".join(fails)[:150] or (r.stderr.strip().splitlines() or ["?"])[-1][:150]))
    except Exception as e:
        check("keep-out + sidestep ground tests (keepout_test.py)", False, str(e)[:120])
else:
    check("keep-out + sidestep ground tests (keepout_test.py)", False, "keepout_test.py missing")

# ---------------------------------------------------------------- MAVLink routing
print("\nMAVLink routing")
check("mavlink-routerd running", "mavlink-routerd" in sh("pgrep -a mavlink-routerd"))
ll_active = sh("systemctl --user is-active logloader.service").strip()
ll_enabled = sh("systemctl --user is-enabled logloader.service").strip()
ll_retries = sh('journalctl --user -u logloader --since "-60s" --no-pager 2>/dev/null | grep -c "TEMPORARILY FAILED"').strip()
ll_retries = int(ll_retries) if ll_retries.isdigit() else 0
check("logloader not stuck in a retry loop", ll_active != "active" or ll_retries < 20,
      f"{ll_active or '?'}, {ll_enabled or '?'} at boot, {ll_retries} failed uploads in the last 60 s"
      + ("" if ll_retries < 20 else " - stop: systemctl --user stop logloader.service"))
conf = read(ROUTER_CONF)
check("router config readable", conf is not None, ROUTER_CONF)
endpoints = dict(re.findall(r"\[UdpEndpoint\s+(\S+)\][^\[]*?Port\s*=\s*(\d+)", conf or "", re.S))
check("PX4 serial endpoint configured", conf is not None and "[UartEndpoint" in conf)
cfg_src = read(code_path("studio_config.py")) or ""
m = re.search(r'^CONNECTION_URL\s*=\s*"([^"]+)"', cfg_src, re.M)
url = m.group(1) if m else "?"
own = "flight_script" in endpoints
if own:
    check("flight script has its own router endpoint", f":{endpoints['flight_script']}" in url,
          f"endpoint {endpoints['flight_script']}, CONNECTION_URL {url}")
else:
    check("flight script has its own router endpoint", False,
          f"still sharing GCS 14550 ({url}) - optional, QGC and the script will fight", skip=True)
check("companion_aux endpoint free for the C++ monitor", endpoints.get("companion_aux") == "14569",
      f"companion_aux = {endpoints.get('companion_aux', 'missing')}")
listening = sh("ss -ulpn")
user_14569 = re.search(r":14569\s.*users:\(\(\"([^\"]+)\"", listening)
mon_running = bool(user_14569 and "safety_mon" in user_14569.group(1))
check("port 14569 not taken by anything except the monitor", not user_14569 or mon_running,
      user_14569.group(1) if user_14569 else "free")

# ---------------------------------------------------------------- Dec 20: map-free paper flights
print("\nMap-free start (paper flights)")
import json as _json
sys.path.insert(0, HERE)
from core import studio_config as _cfg
_cfg.set_start_mode("pad")
r = subprocess.run([sys.executable, "-m", "core.studio_frame"], cwd=HERE, capture_output=True, text=True, timeout=60)
check("studio frame math (Motive <-> studio round trips)", r.returncode == 0, (r.stdout.strip() or r.stderr.strip())[-80:])
zu, sfl, lb = read(code_path("zed_utils.py")) or "", read(code_path("studio_flight.py")) or "", read(code_path("flight_logbook.py")) or ""
check("pad start: VIO starts at the pad constant, gravity sets roll/pitch",
      "def pad_start" in zu and "gravity=True" in zu and "start_tracking(self.zed, self.fence.pad)" in sfl)
check("flight log has ZED covariance + referee (studio frame) columns", "EXTRA_COLS" in sfl and "pose_covariance" in sfl)
check("run registry (every attempt, exclusion reasons)", "REGISTRY_COLS" in lb and "def registry_status" in lb)
_fr = None
try:
    _fr = _json.load(open(_cfg.FRAME_FILE))
except Exception:
    pass
check("studio frame surveyed (studio_frame.json)", _fr is not None,
      f"theta {_fr['theta_deg']:+.2f} deg, {_fr.get('surveyed')}" if _fr else "run ./run survey_pads pad_a on A")
from core import studio_frame as _sfm
_b = _sfm.load_body()
check("nose offset for this rigid body", _b is not None and os.path.exists(_cfg.MOCAP_BODY_FILE),
      (f"{_b['delta_deg']:+.2f} deg" + ("" if os.path.exists(_cfg.MOCAP_BODY_FILE) else " - only the fallback: run ./run survey_pads --body"))
      if _b else "run ./run survey_pads --body")
_pad = getattr(_cfg, "PAD", "pad") or "pad"
try:
    _fz = _json.load(open(_cfg.FENCE_FILE_PAD))
    _p = _fz["pad"] if _pad in ("pad", "pad_a") else (_fz.get("pads") or {}).get(_pad)
    check(f"this drone's pad ({_pad}) surveyed in studio_fence_mocap.json", _p is not None,
          f"x={_p['x']:+.3f} y={_p['y']:+.3f} yaw={_p['yaw']:+.2f}" if _p else f"run ./run survey_pads {_pad} on this drone")
    _ok_b = (_fz.get("pads") or {}).get("pad_b") is not None
    check("pad_b in the same file (halves need both pads)", _ok_b, "" if _ok_b else "survey pad_b with B, copy the file to A")
except Exception:
    check(f"this drone's pad ({_pad}) surveyed in studio_fence_mocap.json", False, "no studio_fence_mocap.json yet")
if _fr is not None and os.path.exists(_cfg.FENCE_FILE_PAD):
    try:
        from core.fence import Fence as _F
        _F.load()
        check("studio fence loads (pad-start mode)", True)
    except Exception as e:
        check("studio fence loads (pad-start mode)", False, str(e)[:120])

# ---------------------------------------------------------------- software stack (both drones identical)
print("\nSoftware stack")
try:
    from core.zed_utils import software_versions as _sv
    _v = _sv()
    _exp = getattr(_cfg, "EXPECTED_ZED_SDK", None)
    check(f"ZED SDK is {_exp} (same on both drones)", _exp is None or str(_v.get("zed_sdk")) == _exp,
          f"this drone: {_v.get('zed_sdk')}")
    print(f"          numpy {_v.get('numpy')}, scipy {_v.get('scipy')}, cv2 {_v.get('cv2')}, pyzed {_v.get('pyzed')}, "
          f"mavsdk {_v.get('mavsdk')}, python {_v.get('python')}")
    print(f"          {_v.get('l4t')}")
    print("          (compare these lines between A and B: they should be identical)")
except Exception as e:
    check("software versions readable (pyzed, numpy, scipy, cv2)", False, f"{type(e).__name__}: {e}"[:120])

# ---------------------------------------------------------------- ZED calibration file
print("\nZED calibration")
try:
    from core.zed_utils import calib_file_info as _cfi
    _sn = None
    for _f in sorted(os.listdir(_cfg.ZED_FACTORY_DIR)):
        m = re.match(r"SN(\d+)\.conf$", _f)
        if m:
            _sn = int(m.group(1))
    if _sn is None:
        check("factory calibration file present", False, f"none in {_cfg.ZED_FACTORY_DIR}")
    else:
        _fac = _cfi(_sn, "factory")
        check(f"factory calibration file SN{_sn}.conf", _fac["exists"],
              f"CV_HD {_fac.get('cv_hd')}, sha {_fac.get('sha8')}")
        _ci = _cfi(_sn)
        if _ci["mode"] == "corrected":
            _fix = _ci.get("fix") or {}
            check("corrected calibration file present (ZED_CALIB=corrected)", _ci["exists"],
                  f"{_ci['path']}" if not _ci["exists"] else
                  f"CV_HD {_ci.get('cv_hd')} (factory {_fac.get('cv_hd')}), sha {_ci.get('sha8')}")
            if _ci["exists"]:
                check("corrected file was made from THIS factory file",
                      _fix.get("factory_sha8") == _fac.get("sha8"),
                      f"record says {_fix.get('factory_sha8')}, factory now {_fac.get('sha8')}")
        else:
            check(f"calibration in use: {_ci['mode']}", _ci["exists"], _ci["path"])
except Exception as e:
    check("ZED calibration files readable", False, f"{type(e).__name__}: {e}"[:120])

# ---------------------------------------------------------------- phase 1: C++ safety monitor
print("\nPhase 1: C++ safety monitor")
mon = os.path.join(HERE, "cpp", "build", "safety_monitor")
if os.path.exists(mon):
    check("safety_monitor built", True, mon)
    check("safety_monitor running", mon_running, "start it before fly_test.py")
else:
    check("safety_monitor built", False, "not built yet", skip=True)

# ---------------------------------------------------------------- phase 2: C++ tracker
print("\nPhase 2: C++ tracker")
try:
    import tracker_cpp  # noqa: F401
    check("tracker_cpp imports", True)
except Exception:
    check("tracker_cpp imports", False, "not built yet", skip=True)

# ---------------------------------------------------------------- summary
n_fail = results.count("FAIL")
print("\n" + ("ALL CHECKS PASSED" if n_fail == 0 else f"{n_fail} CHECK(S) FAILED - fix before running")
      + f"  ({results.count('PASS')} pass, {n_fail} fail, {results.count('SKIP')} skip)\n")
sys.exit(1 if n_fail else 0)
