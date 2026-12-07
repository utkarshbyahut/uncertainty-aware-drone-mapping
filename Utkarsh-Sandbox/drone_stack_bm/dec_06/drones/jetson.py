"""Drone A (hostname jetson): built-in Wi-Fi, H-Flow, ZED 2i SN39914897."""
# ZED left lens relative to the FC, body FRD metres - must equal EKF2_EV_POS_X/Y/Z on this drone.
# = A's EKF2_EV_POS (0.12 / -0.055 / 0.035). Re-measure to the LEFT lens if A ever lands offset.
CAM_LEVER_ARM_M = (0.12, -0.055, 0.035)
PAD = "pad"          # pad_a, the map origin
HALF = "A"
MOCAP_RB_ID = 7      # Motive rigid body "Drone A", Streaming ID 7
