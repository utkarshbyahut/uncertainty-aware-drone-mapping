"""Global settings for the studio flight stack. Every script reads this file.

Layout (dec_06 on): code and data live apart, so a new code folder is just a copy
of the .py files and finds the same maps and logs.
    drone_stack_bm/
        dec_06/          code: core/ fly/ setup/ checks/ analysis/ + drones/<hostname>.py
                         run anything with ./run <name> (flights: ./fly.sh, ./joint.sh)
        data/maps/       studio.area, studio_fence.json, reloc_samples.csv
        data/flight_logs/
        vendor/natnet/   OptiTrack NatNet SDK Python files (not ours, not in git)
Override the data location with the env var DRONE_DATA_DIR.

Map frame = the ZED world frame of maps/studio.area, converted exactly like
Baseline/vision_drone.py:
    x = forward (along the pad arrow at mapping time)
    y = right
    z = down  (altitude above pad = pad_z - z)
    yaw in degrees, positive = clockwise seen from above, 0 = pad arrow
Origin = where the drone sat when the map was recorded -> record the map
starting ON THE PAD, facing the arrow.
"""
import os

CORE_DIR = os.path.dirname(os.path.abspath(__file__))       # dec_06/core
HERE = CODE_DIR = os.path.dirname(CORE_DIR)                # dec_06 (the code folder)
STACK_ROOT = os.path.dirname(HERE)                          # drone_stack_bm/
DATA_DIR = os.environ.get("DRONE_DATA_DIR", os.path.join(STACK_ROOT, "data"))
MAP_DIR = os.path.join(DATA_DIR, "maps")
AREA_FILE = os.path.join(MAP_DIR, "studio.area")
FENCE_FILE_MAP = os.path.join(MAP_DIR, "studio_fence.json")         # map frame (frozen baseline)
FENCE_FILE_PAD = os.path.join(MAP_DIR, "studio_fence_mocap.json")   # studio frame surveyed with mocap
FRAME_FILE = os.path.join(MAP_DIR, "studio_frame.json")             # Motive -> studio frame (survey_pads.py)
FENCE_FILE = FENCE_FILE_MAP                                         # set by set_start_mode() below
RELOC_SAMPLES_FILE = os.path.join(MAP_DIR, "reloc_samples.csv")
LOG_DIR = os.path.join(DATA_DIR, "flight_logs")
VENDOR_DIR = os.path.join(STACK_ROOT, "vendor")

# ---------------- ZED tracking ----------------
# None = SDK default mode. If you change it, RE-MAP: the map must be recorded
# and loaded with the same tracking mode.
TRACKING_MODE = None  # e.g. "GEN_1", "GEN_3"
# ZED self-calibration at camera open (SDK default ON) re-estimates the stereo extrinsics each session.
# Dec 21: A's VIO scale came out -7.4 % vs mocap (Dec 10 map: -2 %) and its depth reads short -> testing OFF.
# Per run: ZED_SELF_CALIB=0 ./fly.sh ...   Fix ONE value for both drones before the campaign.
ZED_SELF_CALIB = os.environ.get("ZED_SELF_CALIB", "1") != "0"
# ZED positional tracking fuses its own IMU by default. ZED_IMU_FUSION=0 ./fly.sh ... = images only
# (Dec 21 probe: is A's -4.7 % VIO scale from the ZED IMU or from the images?). Default ON.
ZED_IMU_FUSION = os.environ.get("ZED_IMU_FUSION", "1") != "0"
# Both drones must run the same stack (Dec 21: A was on SDK 5.4.0, B on 5.4.1). stack_check fails on a mismatch.
EXPECTED_ZED_SDK = "5.4.1"
# Which ZED calibration file the camera opens with (set per drone in drones/<host>.py; env ZED_CALIB overrides):
#   "factory"   = /usr/local/zed/settings/SN<serial>.conf as downloaded from Stereolabs
#   "corrected" = <data>/zed_settings/SN<serial>.conf, written by ./run zed_calib_fix (factory file untouched)
# Dec 21: A's stereo convergence (CV) had drifted ~1.35 mrad -> depth and VIO ~5 % short (stereo_probe).
ZED_CALIB = "factory"
ZED_FACTORY_DIR = "/usr/local/zed/settings"

# Spatial-memory status names that count as "relocalized into the saved map".
# reloc_check.py prints the raw names your SDK reports - confirm in Step 2 and
# edit this set if 5.4 uses a different name.
RELOC_OK_STATES = {"LOOP_CLOSED", "KNOWN_MAP"}

# A single-frame pose jump larger than this is reported (usually the moment
# relocalization / loop closure snaps the pose into the map frame).
POSE_JUMP_M = 0.25
# ...and only if that step also implies a speed above this (walking/flying is slower).
JUMP_SPEED_MPS = 3.0

# Seconds of poses averaged for each taught / logged point (hold still).
SAMPLE_AVG_S = 1.0

# ---------------- Fence (meters) ----------------
NET_MARGIN_M = 2.0        # setpoints kept this far inside the taught net line
NET_HARD_MARGIN_M = 1.0   # BREACH if the drone itself gets this close to the net line
POLE_KEEPOUT_M = 2.75     # setpoints kept at least this far from the pole CENTER (add pole radius if thick)
POLE_HARD_M = 1.75        # BREACH if the drone gets this close to the pole center
ALT_MAX_M = 2.0           # setpoint ceiling above pad height
ALT_HARD_M = 2.5          # BREACH ceiling above pad height

# ---------------- Checks ----------------
PAD_POS_TOL_M = 0.20      # pre-arm pad check
PAD_YAW_TOL_DEG = 5.0
REPEAT_POS_TOL_M = 0.30   # Step 2 pass criteria
REPEAT_YAW_TOL_DEG = 3.0

# ---------------- Flight ----------------
CONNECTION_URL = "udpout://127.0.0.1:14550"   # same as Baseline
MIN_FPS = 20.0            # refuse to arm below this tracking rate
TAKEOFF_ALT_M = 1.0       # default hover height above the pad
V_MAX = float(os.environ.get("DRONE_V_MAX", "0.25"))  # m/s  horizontal setpoint speed limit (planner); env DRONE_V_MAX per run
VZ_MAX = 0.25             # m/s  vertical
A_MAX = 0.2              # m/s^2 planner acceleration limit (smoothness)
YAW_RATE_DPS = 30.0       # deg/s planner yaw rate limit
FLIGHT_JUMP_M = 0.5       # in-flight pose step that counts as a JUMP fault...
                          # ...if it also implies > JUMP_SPEED_MPS (see above)
LOST_FRAMES = 15          # ~0.5 s of lost tracking at 30 fps -> fault
BREACH_HOLD_S = 2.0       # hard-fence breach lasting this long -> land
LAND_ALT_M = 0.25         # descend to this height before handing over to PX4 land

# ---------------- Loiter (station patrol) ----------------
PATH_BUFFER_M = 1.5       # planned paths stay this far from every BREACH line (option A)
INNER_STATION_R_M = 4.25  # inner stations: this far from the pole center, on the diagonals
OUTER_STATION_INSET_M = 0.5  # outer stations: pulled this far in from the envelope corners
LOITER_V = float(os.environ.get("DRONE_LOITER_V", "0.25"))  # m/s  cruise between stations; env DRONE_LOITER_V per run
LOITER_A = 0.2            # m/s^2 peak acceleration

# ---------------- Tight-margin demo (block 5: tour 'half-meet', Dec 25) ----------------
# After the normal half tour, each drone flies to a "meet" point on its own side of the half
# line, MEET_GAP_M/2 from the line, and holds there: the two planned positions are MEET_GAP_M
# apart (centre to centre). The drones never talk to each other and never fly on mocap.
# Mocap is a safety referee only: PROX_TRIP_M > 0 lands this drone if mocap says the other
# drone's centre is closer than that. While this drone is within PROX_NEAR_M of the line it also
# lands if mocap loses either drone for PROX_BLIND_S (mocap often drops out on the pads at take-off,
# where the drones are ~10 m apart, so blindness far from the line is ignored).
# Per run (both drones, via joint.sh): DRONE_MEET_GAP_M=3.1 DRONE_PROX_TRIP_M=1.5
MEET_GAP_M = float(os.environ.get("DRONE_MEET_GAP_M", "0"))     # 0 = tour 'half-meet' refuses to plan
MEET_SIDE = int(os.environ.get("DRONE_MEET_SIDE", "1"))          # +1 / -1: which end of the half line (same on both)
MEET_HOLD_S = float(os.environ.get("DRONE_MEET_HOLD_S", "15"))   # hold at the meet point, facing the pole, no turn
PROX_TRIP_M = float(os.environ.get("DRONE_PROX_TRIP_M", "0"))    # 0 = proximity monitor off
PROX_BLIND_S = 1.0                                               # no valid mocap of either drone this long -> land
PROX_NEAR_M = 2.5                                                # blindness counts within this of the half line
OTHER_RB_ID = None                                               # the other drone's rigid body (drones/<host>.py)
BRAKE_STRETCH = 1.6       # braking phase is this many times longer than speeding up (early, gentle)
ALAT_MAX = 0.15           # m/s^2 max sideways accel in curves (slows down in tight arcs)
# Look-around at each station. The lens is kept on the setpoint, so a turn swings the whole body around
# the camera (x, y and tilt move as well as yaw) and tracking error rises. DRONE_TURNS=0 skips the turns.
# Default on: the Dec 22-25 flights were flown with them.
STATION_TURNS = os.environ.get("DRONE_TURNS", "1") != "0"
SCAN_DEG = 90.0           # quarter-turn look-around at each station, ending facing the pole
SCAN_TURN_DPS = 30.0      # turn to the scan start
SCAN_SWEEP_DPS = 15.0     # the slow sweep itself
SETTLE_S = 1.5            # pause on arrival before scanning
GATE_STEADY_S = 1.0       # pose must be steady this long before moving on...
GATE_STEADY_M = 0.05      # ...within this spread
GATE_TRACK_ERR_M = 0.35 # drone must be within this of the commanded point
POLE_CHECK_TOL_M = 0.40   # depth at the predicted pole pixel must match within this...
POLE_CHECK_TOL_FRAC = 0.10  # ...or this fraction of the predicted depth, if larger: the ZED reads the
                            # truss 4-8 % short at ~5 m (tape vs ZED, Dec 20), so a flat 0.40 m is too tight
POLE_HALF_WIDTH_M = 0.15  # 1 ft square pole: face is ~0.15 m from its center
GATE_RETRY_S = 6.0        # keep re-checking this long before giving up and landing
# After the handoff, run pure visual odometry: no place memory, so no false
# "I have been here before" snaps on the look-alike truss.
# WARNING: the map is warped at flying height on the pad B side - do not enable in-flight map matching without remapping (see 2026-12-03 notes)
HANDOFF_AREA_MEMORY = False
POLE_CHECK_MAX_DIST_M = 0.0 
TARGET_MODEL = "/home/jetson/Utkarsh-Sandbox/drone_stack_unified/models/16_k_and_drone_studio_realsense_images_model.engine"
FOLLOW_STANDOFF_M = 2.0
FOLLOW_V = 0.80
FOLLOW_A = 0.65
FOLLOW_LEASH_M = 50

#Patrol
PATROL_R_M = 3.75        # ring radius around the pole (same as the inner loiter stations)
PATROL_V = 0.40          # m/s along the ring
FOLLOW_MIN_ALT_M = 0.35 
FOLLOW_DODGE_M = 0.0

# Phase 2 keep-out guard (pole + net, in the Planner) and sidestep (fly_test.py); see keepout_test.py
POLE_GUARD_MARGIN_M = 0.35     # goals / setpoints stay this far on the safe side of the pole circle AND the soft net line
GUARD_DRONE_MARGIN_M = 0.25    # the DRONE (measured) is braked so its predicted stop stays this far out (= measured model scatter)
GUARD_DRONE_LAG_S = 0.45       # drone reaction lag budgeted in that prediction
GUARD_PULL_M = 0.05            # the guard moves the setpoint at most this much per tick (no steps)
FOLLOW_SIDESTEP_M = 3.0        # blocked by pole / net with the attacker close: slide up to this far along it (0 = off)

# ---------------- Motion capture (OptiTrack, ground truth ONLY) ----------------
# Mocap MEASURES, the ZED FLIES: nothing here is ever sent to PX4.
MOCAP_ENABLE = True                # log mocap in every flight CSV (+ full rate to flight folder/mocap.csv)
MOCAP_SERVER = "192.168.0.229"     # Motive PC (Streaming > Local Interface)
MOCAP_MULTICAST = True             # Motive Transmission Type; False = unicast
MOCAP_SCALE = 2.0                  # Motive Streaming "Scale" is 2 on the studio PC; positions are divided by this
MOCAP_RB_ID = None                 # this drone's Motive rigid-body Streaming ID (set in drones/<host>.py)
# Which rigid-body axis is the drone's NOSE, in the STREAMED (Z-up) frame: "+x", "-x", "+y" or "-y".
# mc_yaw (flight CSV), ./run mocap and mocap_align all report the heading of this axis.
# Lab convention (Dec 9): rigid bodies set in Motive's view as X left, Y up, Z forward (nose).
# Motive's Y-up -> Z-up streaming maps view +Z to streamed -Y, so the nose is "-y".
# Check: after a --fit, the reported nose angle should be ~0 deg (~180 -> use "+y"; ~+-90 -> "+x"/"-x").
MOCAP_NOSE_AXIS = "-y"
NATNET_SDK_DIR = os.path.join(VENDOR_DIR, "natnet")

# ---------------- Per-drone settings ----------------
# Same code on every drone; what differs lives in drones/<hostname>.py (both files in git).
# Any UPPER_CASE name there overrides the value above. Missing file = shared defaults only.
CAM_LEVER_ARM_M = (0.0, 0.0, 0.0)   # ZED left lens rel. to the FC, body FRD m (fwd, right, down) = EKF2_EV_POS_*
PAD = "pad"                         # which taught pad this drone takes off from ("pad" = pad_a, the map origin)

import socket as _socket
import importlib.util as _ilu
DRONE_NAME = _socket.gethostname()
DRONE_FILE = os.path.join(HERE, "drones", DRONE_NAME + ".py")
if os.path.exists(DRONE_FILE):
    _spec = _ilu.spec_from_file_location("drone_local", DRONE_FILE)
    _mod = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    globals().update({_k: _v for _k, _v in vars(_mod).items() if _k.isupper()})
else:
    DRONE_FILE = None
ZED_CALIB = os.environ.get("ZED_CALIB", ZED_CALIB)
ZED_CALIB_DIR = os.path.join(DATA_DIR, "zed_settings")     # corrected calibration copies (not in git)

# ---------------- Start mode (Dec 20: map-free paper flights) ----------------
# "pad": NO map. Tracking starts from the surveyed pose of this drone's pad (a constant in
#        studio_fence_mocap.json, measured once with mocap by survey_pads.py) and runs pure VIO.
#        Mocap is never read to fly - it is only logged as the referee.
# "map": the frozen Dec 10 baseline - relocalize in studio.area on the pad, then pure VIO.
# Per flight: ./fly.sh hover --start map   (default below; env DRONE_START also works)
START_MODE = os.environ.get("DRONE_START", "pad")
MOCAP_BODY_FILE = os.path.join(MAP_DIR, f"mocap_body_{DRONE_NAME}.json")   # nose offset of this rigid body
PAD_START_CHECK_M = 0.02      # tracking must restart within this of the pad constant...
PAD_START_CHECK_DEG = 1.0     # ...and this in heading, or the flight stops


def set_start_mode(mode):
    """Switch every file path that depends on the start mode. Call before loading the fence."""
    global START_MODE, FENCE_FILE
    if mode not in ("pad", "map"):
        raise ValueError(f"start mode must be 'pad' or 'map', not {mode!r}")
    START_MODE = mode
    FENCE_FILE = FENCE_FILE_PAD if mode == "pad" else FENCE_FILE_MAP


set_start_mode(START_MODE)
