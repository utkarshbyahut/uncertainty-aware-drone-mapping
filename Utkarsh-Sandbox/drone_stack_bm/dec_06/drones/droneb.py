"""Drone B (hostname droneb): USB Wi-Fi adapter, no H-Flow, ZED 2i SN38736187."""
# ZED left lens relative to the FC, body FRD metres - must equal EKF2_EV_POS_X/Y/Z on this drone.
# Measured 2026-12-02: 0.12 m forward, 0.06 m left, 0.05 m below the FC.
CAM_LEVER_ARM_M = (0.12, -0.06, 0.05)
PAD = "pad_b"
NET_MARGIN_M = 1.3   # pad B sits ~1.8 m from the north net; guard adds 0.35 -> 1.75 m
HALF = "B"
MOCAP_RB_ID = 8      # Motive rigid body "droneB", Streaming ID 8
OTHER_RB_ID = 7  # the other drone, for the tight-margin proximity monitor only
