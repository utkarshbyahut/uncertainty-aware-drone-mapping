#!/usr/bin/env python3
"""Fix: yaw folds back at +-90 deg.

The ZED's get_euler_angles() puts heading in an angle that only spans
-90..+90 deg. Past 90 deg it reflects (true 120 deg reads 60 deg), which is
why everything was right near the pad and wrong when facing back toward it,
and why the scan went wrong exactly at +90 deg (the same bad heading also went
to PX4).

This patch makes every script take roll/pitch/yaw from the pose QUATERNION
instead (full -180..+180 range). Backups: <file>.bak_yaw

  python3 fix_yaw.py          apply (safe to run twice)
"""
import os
import re
import shutil

HELPER = '''def zed_rpy(pose):
    """(roll, pitch, yaw) in radians from the pose quaternion, ZYX order, in the
    RIGHT_HANDED_Z_UP_X_FWD frame. Yaw covers the full -pi..pi (unlike
    the SDK Euler call, whose heading folds back at +-90 deg)."""
    ox, oy, oz, ow = (float(v) for v in pose.get_orientation().get())
    roll = math.atan2(2.0 * (ow * ox + oy * oz), 1.0 - 2.0 * (ox * ox + oy * oy))
    s = max(-1.0, min(1.0, 2.0 * (ow * oy - oz * ox)))
    pitch = math.asin(s)
    yaw = math.atan2(2.0 * (ow * oz + ox * oy), 1.0 - 2.0 * (oy * oy + oz * oz))
    return roll, pitch, yaw


'''

CALL = re.compile(r"(\w+)\.get_euler_angles\(\)")


def patch(path, add_helper=False):
    if not os.path.exists(path):
        print(f"  {path}: not found, skipped")
        return
    src = open(path).read()
    new = src
    if add_helper and "def zed_rpy(" not in new:
        i = new.index("def pose_to_map(")
        new = new[:i] + HELPER + new[i:]
    if path == "zed_utils.py":
        new = CALL.sub(r"zed_rpy(\1)", new)
    else:
        lines = new.split("\n")
        for k, ln in enumerate(lines):
            m = CALL.search(ln)
            if m and "zed_rpy" not in ln:
                indent = ln[:len(ln) - len(ln.lstrip())]
                lines[k] = indent + "from zed_utils import zed_rpy\n" + CALL.sub(r"zed_rpy(\1)", ln)
        new = "\n".join(lines)
    if new == src:
        print(f"  {path}: already fixed")
        return
    shutil.copy(path, path + ".bak_yaw")
    open(path, "w").write(new)
    print(f"  {path}: patched (backup {path}.bak_yaw)")


def main():
    patch("zed_utils.py", add_helper=True)
    patch("studio_flight.py")
    patch("px4_link_check.py")
    left = [f for f in os.listdir(".") if f.endswith(".py") and f != "fix_yaw.py"
            and "get_euler_angles()" in open(f).read()]
    print("Remaining get_euler_angles() uses:", left or "none")

    # self-test of the math (no camera needed)
    import math
    import zed_utils

    class _Q:
        def __init__(self, q):
            self.q = q

        def get_orientation(self):
            return self

        def get(self):
            return self.q

    ok = True
    for deg in (0, 45, 89, 91, 120, 150, 179, -120, -170):
        h = math.radians(deg) / 2
        _, _, yaw = zed_utils.zed_rpy(_Q((0.0, 0.0, math.sin(h), math.cos(h))))
        got = math.degrees(yaw)
        ok &= abs(((got - deg) + 180) % 360 - 180) < 0.01
        print(f"    heading {deg:+5d} deg -> zed_rpy yaw {got:+7.2f}")
    print("SELF-TEST", "PASSED" if ok else "FAILED")


if __name__ == "__main__":
    main()
