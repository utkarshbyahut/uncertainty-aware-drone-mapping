"""Drone B (hostname droneb): USB Wi-Fi adapter, no H-Flow, ZED 2i SN38736187."""
# ZED left lens relative to the FC, body FRD metres - must equal EKF2_EV_POS_X/Y/Z on this drone.
# Measured 2026-12-02: 0.12 m forward, 0.06 m left, 0.05 m below the FC.
CAM_LEVER_ARM_M = (0.12, -0.06, 0.05)
PAD = "pad"          # -> "pad_b" once pad B is taught (teach_pad.py pad_b)
