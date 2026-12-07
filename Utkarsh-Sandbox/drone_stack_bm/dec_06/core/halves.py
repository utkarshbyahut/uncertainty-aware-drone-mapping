#!/usr/bin/env python3
"""Room halves: each drone stays on its own side of a line through the pole.

The line passes through the pole, perpendicular to the pad A -> pad B axis
(both pads from studio_fence.json). Per drone, in drones/<hostname>.py:
    HALF = "A"      # pad A's side (drone A)
    HALF = "B"      # pad B's side (drone B)
    (unset / None = whole room, the old behaviour)

Two margins, same idea as the net:
    HALF_SOFT_M (0.5)  setpoints are clamped this far inside the own half
    HALF_HARD_M (0.0)  BREACH if the drone itself crosses the line

Offline check (no camera, no PX4):
    ./run halves
"""
import json
import math

from core import studio_config as cfg
def _pads():
    with open(cfg.FENCE_FILE) as fh:
        d = json.load(fh)
    a = d["pad"]
    b = (d.get("pads") or {}).get("pad_b")
    return (float(a["x"]), float(a["y"])), ((float(b["x"]), float(b["y"])) if b else None)


class Half:
    def __init__(self, side, pole, n, soft=0.5, hard=0.0):
        self.side = side.upper()
        self.sgn = -1.0 if self.side == "A" else 1.0
        self.pole = (float(pole[0]), float(pole[1]))
        self.n = n                      # unit vector pad A -> pad B
        self.soft = soft
        self.hard = hard

    @classmethod
    def from_config(cls, fence):
        side = getattr(cfg, "HALF", None)
        if not side:
            return None
        if str(side).upper() not in ("A", "B"):
            raise ValueError(f"HALF must be 'A' or 'B', not {side!r}")
        a, b = _pads()
        if b is None:
            raise ValueError("HALF is set but pad_b is not taught in studio_fence.json")
        nx, ny = b[0] - a[0], b[1] - a[1]
        L = math.hypot(nx, ny)
        return cls(str(side), fence.pole, (nx / L, ny / L),
                   soft=getattr(cfg, "HALF_SOFT_M", 0.5), hard=getattr(cfg, "HALF_HARD_M", 0.0))

    def depth(self, x, y):
        """Metres from the line into this drone's own half (negative = other half)."""
        return self.sgn * ((x - self.pole[0]) * self.n[0] + (y - self.pole[1]) * self.n[1])

    def clamp(self, x, y):
        """Setpoint -> at least HALF_SOFT_M inside the own half. Returns (x, y, clamped)."""
        d = self.depth(x, y)
        if d >= self.soft:
            return x, y, False
        k = (self.soft - d) * self.sgn
        return x + k * self.n[0], y + k * self.n[1], True

    def breach(self, x, y):
        """Reason string if the drone itself is past the hard line, else None."""
        d = self.depth(x, y)
        if d < self.hard:
            return f"other half ({-d:.2f} m past the line)"
        return None

    def describe(self):
        a = math.degrees(math.atan2(self.n[1], self.n[0]))
        return (f"  half {self.side}: line through the pole ({self.pole[0]:+.2f},{self.pole[1]:+.2f}), "
                f"perpendicular to pad A->B ({a:+.1f} deg); setpoints >= {self.soft:.2f} m inside, "
                f"breach past {self.hard:.2f} m")


if __name__ == "__main__":
    from core.fence import Fence
    f = Fence.load()
    h = Half.from_config(f)
    if h is None:
        print("HALF is not set for this drone: whole room.")
    else:
        print(h.describe())
        print(f"  pad ({f.pad['x']:+.2f},{f.pad['y']:+.2f}) is {h.depth(f.pad['x'], f.pad['y']):.2f} m inside half {h.side}")
