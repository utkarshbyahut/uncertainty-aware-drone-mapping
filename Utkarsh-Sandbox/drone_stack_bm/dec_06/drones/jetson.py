"""Drone A (hostname jetson): built-in Wi-Fi, H-Flow, ZED 2i SN39914897."""
# ZED left lens relative to the FC, body FRD metres - must equal EKF2_EV_POS_X/Y/Z on this drone.
# = A's EKF2_EV_POS (0.12 / -0.055 / 0.035). Re-measure to the LEFT lens if A ever lands offset.
CAM_LEVER_ARM_M = (0.12, -0.055, 0.035)
PAD = "pad"          # pad_a, the map origin
HALF = "A"
MOCAP_RB_ID = 7      # Motive rigid body "Drone A", Streaming ID 7
# ZED calibration: corrected copy (data/zed_settings/SN39914897.conf, made by ./run zed_calib_fix --cv-delta -0.00135).
# Dec 21: A's stereo convergence had drifted ~1.35 mrad (stereo_probe vs a taped board; same board on B).
# F19 factory: VIO scale -5.0 %, rms after fit 17.3 cm  ->  F20 corrected: -1.2 %, 4.9 cm.
ZED_CALIB = "corrected"
OTHER_RB_ID = 8  # the other drone, for the tight-margin proximity monitor only
