#!/usr/bin/env python3
"""Phase 2 ground checks: keep-out guard (pole + net) from the drone's real state, and the sidestep.
No hardware, nothing connects, nothing flies.

  ./run keepout_test            all checks (planner guard, follow goals + sidestep, closed-loop chases)
  ./run keepout_test -v         also print the numbers for the OLD behaviour each check is compared to

Pass rule (from the 11-25 model check, F01-F03 + F06): the drone model is unbiased at close approaches
but the real drone scatters +-0.2 m around it (worst 0.21 m optimistic). So a scenario passes only if
the MODEL drone keeps GUARD_BUDGET_M = 0.25 m on the safe side of each line:
    pole: model >= 2.75 + 0.25 = 3.00 m        net: model >= 0.25 m inside the soft line (2.25 m from the net)
Each guard check is also run with the OLD (nov_25) behaviour where that makes sense, to show it can fail.
"""
import math
import os
import random
import sys

from core import studio_config as cfg
from core.fence import Fence, KeepOut
from core.studio_flight import Planner

FOLLOW_V = getattr(cfg, "FOLLOW_V", 0.8)
FOLLOW_A = getattr(cfg, "FOLLOW_A", 0.65)
WN, ZETA = 1.0, 0.6               # drone model (F06 fit; re-checked on F01-F03: unbiased, +-0.2 m scatter)
BUDGET = 0.25                     # what the model must keep beyond each line (worst measured scatter 0.21 m)
DT = 1.0 / 30.0
VERBOSE = "-v" in sys.argv

failures = []
NEW_RUNS = []
CHASES = []


def result(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        failures.append(name)


def info(msg):
    if VERBOSE:
        print(f"        {msg}")


class DroneModel:
    """Stand-in for PX4 + airframe: x'' = wn^2 (sp - x) + 2 zeta wn (v_sp - x')."""

    def __init__(self, pos, vel=(0.0, 0.0, 0.0)):
        self.p, self.v = list(pos), list(vel)

    def step(self, sp, vsp, dt):
        for _ in range(4):
            h = dt / 4
            for k in range(3):
                a = WN * WN * (sp[k] - self.p[k]) + 2 * ZETA * WN * (vsp[k] - self.v[k])
                self.v[k] += a * h
                self.p[k] += self.v[k] * h
        return tuple(self.p)


if not os.path.exists(cfg.FENCE_FILE):     # studio not surveyed yet: test on the map fence geometry
    cfg.set_start_mode("map")
FENCE = Fence.load()
KO = KeepOut.from_fence(FENCE)
POLE = FENCE.pole
HZ = FENCE.pad["z"] - 1.0
SP_MARGIN = getattr(cfg, "POLE_GUARD_MARGIN_M", 0.25)


def clear(x, y, kind):
    c = [d for d, _nx, _ny, k in KO.constraints(x, y) if k == kind]
    return min(c) if c else 99.0


class Run:
    """planner -> fence clamp (backstop) -> drone model, at 30 Hz. new=False: nov_25 behaviour
    (pole-only setpoint guard, no drone-state layer, no net guard)."""

    def __init__(self, sp0, drone0=None, vel0=(0.0, 0.0, 0.0), new=True, noise=0.0, seed=1):
        self.pl = Planner(vmax=FOLLOW_V, amax=FOLLOW_A)
        self.pl.reset(sp0, 0.0)
        self.pl.vmax, self.pl.amax = FOLLOW_V, FOLLOW_A
        self.new = new
        self.pl.keepout = KO if new else KeepOut(circles=[(POLE[0], POLE[1], FENCE.pole_keepout)])
        self.m = DroneModel(drone0 or sp0, vel0)
        self.noise = noise
        self.rng = random.Random(seed)
        self.t = 0.0
        self.min = {"pole_sp": 99.0, "pole": 99.0, "net_sp": 99.0, "net": 99.0}
        self.sp_jump = 0.0
        self.hits = 0
        self.clamps = 0
        self._last_sp = None
        if new:
            NEW_RUNS.append(self)

    def go(self, goal):
        self.pl.go_to(goal, vmax=FOLLOW_V)

    def tick(self):
        if self.new:
            n = self.noise
            p = [v + self.rng.gauss(0, n * 0.2) for v in self.m.p] if n else self.m.p
            v = [x + self.rng.gauss(0, n) for x in self.m.v] if n else self.m.v
            self.pl.observe(p, v)
        sp, vel, _yaw = self.pl.step(DT)
        self.hits += bool(self.pl.guard_hits)
        cx, cy, cz, clamped = FENCE.clamp(*sp)
        if clamped:
            vel = (0.0, 0.0, 0.0)
            self.clamps += 1
        if self._last_sp is not None:
            self.sp_jump = max(self.sp_jump, math.dist((cx, cy), self._last_sp))
        self._last_sp = (cx, cy)
        p = self.m.step((cx, cy, cz), vel, DT)
        mn = self.min
        mn["pole_sp"] = min(mn["pole_sp"], math.dist((cx, cy), POLE))
        mn["pole"] = min(mn["pole"], math.dist(p[:2], POLE))
        mn["net_sp"] = min(mn["net_sp"], clear(cx, cy, "net"))
        mn["net"] = min(mn["net"], clear(p[0], p[1], "net"))
        self.t += DT
        return p

    def run(self, seconds, on_tick=None):
        for _ in range(int(seconds / DT)):
            if on_tick:
                on_tick(self)
            self.tick()
        return self


POLE_OK = FENCE.pole_keepout + BUDGET


def pole_line(r):
    return f"setpoint min {r.min['pole_sp']:.2f} m, model min {r.min['pole']:.2f} m"


def net_line(r):
    return (f"setpoint {r.min['net_sp']:+.2f} m, model {r.min['net']:+.2f} m from the soft line "
            f"(= {r.min['net'] + FENCE.soft_margin if hasattr(FENCE, 'soft_margin') else r.min['net'] + cfg.NET_MARGIN_M:.2f} m from the net)")


def at(angle_deg, r):
    a = math.radians(angle_deg)
    return (POLE[0] + r * math.cos(a), POLE[1] + r * math.sin(a), HZ)


# ====================================================================== planner guard

def planner_tests():
    print(f"\nPlanner keep-out guard (pole {FENCE.pole_keepout} m + net soft line; setpoint margin "
          f"{SP_MARGIN} m; model must keep {BUDGET} m)")

    # 1) F03 at 116.4 s: setpoint already parked on the ring, drone 0.3-0.5 m behind it doing ~0.66 m/s inward
    def f03(new):
        a = math.radians(-100)
        ux, uy = math.cos(a), math.sin(a)
        tx, ty = -uy, ux
        sp0 = at(-100, FENCE.pole_keepout + SP_MARGIN + 0.03)
        d0 = at(-100, 3.43)
        r = Run(sp0, d0, (-0.66 * ux + 0.3 * tx, -0.66 * uy + 0.3 * ty, 0.0), new=new)
        r.go(at(-96, FENCE.pole_keepout + SP_MARGIN))
        return r.run(6.0)
    o, n = f03(False), f03(True)
    info(f"OLD (nov_25): {pole_line(o)}")
    result("F03 replica: drone coming in fast behind a parked setpoint stays >= 3.00 m",
           n.min["pole"] >= POLE_OK, pole_line(n))
    result("F03 replica: the OLD guard fails this check (test can fail)", o.min["pole"] < POLE_OK,
           f"old model min {o.min['pole']:.2f} m")

    # 2) full-speed run from the pad straight at the pole (goal 1 m from the pole)
    for new in (False, True):
        r = Run((0.0, 0.0, HZ), new=new)
        r.go((POLE[0] - 1.0, POLE[1] + 0.2, HZ))
        r.run(15.0)
        if new:
            result("full-speed run at the pole: model >= 3.00 m", r.min["pole"] >= POLE_OK, pole_line(r))
        else:
            info(f"OLD: {pole_line(r)}")

    # 3) goal straight behind the pole: slides round and still arrives
    r = Run((0.0, 0.0, HZ))
    goal = (POLE[0] + 4.5, POLE[1] + 0.3, HZ)
    r.go(goal)
    r.run(40.0)
    arrived = math.dist(r.pl.pos[:2], goal[:2]) < 0.05
    result("goal behind the pole: goes round, arrives, model >= 3.00 m",
           arrived and r.min["pole"] >= POLE_OK, pole_line(r) + f", arrived {arrived}")

    # 4) attacker circling the pole: goals sweep through the keep-out twice a second
    for new in (False, True):
        r = Run(at(80, 3.6))

        def push(rr):
            if int(round(rr.t / DT)) % 15 == 0:
                g = at(80 + math.degrees(0.7 * rr.t), 2.0)
                rr.go(g)
        r = Run(at(80, 3.6), new=new).run(8.0, push)
        if new:
            result("goals sweeping through the keep-out: setpoint >= margin, model >= 3.00 m",
                   r.min["pole_sp"] >= FENCE.pole_keepout + SP_MARGIN - 0.03 and r.min["pole"] >= POLE_OK,
                   pole_line(r))
        else:
            info(f"OLD: {pole_line(r)}")

    # 5) full-speed run straight at a net side (goal 1 m outside the soft line)
    d, nx, ny, _k = KO.clearance(0.0, 0.0)
    for new in (False, True):
        start = (0.0, 0.0, HZ)
        r = Run(start, new=new)
        r.go((start[0] - (d + 1.0) * nx, start[1] - (d + 1.0) * ny, HZ))
        r.run(12.0)
        if new:
            result("full-speed run at the net: model stays >= 0.25 m inside the soft line",
                   r.min["net"] >= BUDGET, net_line(r) + f", fence clamps {r.clamps}")
        else:
            info(f"OLD: {net_line(r)}, fence clamps {r.clamps}")

    # 6) F01 at 131 s: chasing along the net edge into a corner, goals on the soft line ahead of us
    corner = FENCE.soft[1]                      # (+9.2, -6.0): pad-side right corner
    prev = FENCE.soft[0]
    ex, ey = corner[0] - prev[0], corner[1] - prev[1]
    L = math.hypot(ex, ey)
    ex, ey = ex / L, ey / L
    for new in (False, True):
        s0 = (corner[0] - 6.0 * ex - 1.0 * ey * -1, corner[1] - 6.0 * ey - 1.0 * ex, HZ)
        s0 = KO.project(s0[0], s0[1], 0.6) + (HZ,)
        r = Run(s0, new=new)

        def chase(rr, s0=s0):
            if int(round(rr.t / DT)) % 10 == 0:
                k = min(8.0, 0.9 * rr.t + 1.5)                 # goal runs along the edge at 0.9 m/s, then
                gx, gy = s0[0] + k * ex, s0[1] + k * ey        # past the corner (fence pulls it back in)
                cx, cy, _cz, _c = FENCE.clamp(gx, gy, HZ)
                rr.go((cx, cy, HZ))
        r.run(14.0, chase)
        if new:
            result("chase along the net into a corner: model stays >= 0.25 m inside the soft line",
                   r.min["net"] >= BUDGET, net_line(r) + f", fence clamps {r.clamps}")
        else:
            info(f"OLD: {net_line(r)}, fence clamps {r.clamps}")

    # 7) away from the pole and net nothing changes
    a = Run((0.0, 0.0, HZ))
    b = Run((0.0, 0.0, HZ))
    b.pl.keepout = None
    a.go((1.0, 2.5, HZ - 0.3))
    b.go((1.0, 2.5, HZ - 0.3))
    same = True
    for _ in range(300):
        same = same and math.dist(a.pl.step(DT)[0], b.pl.step(DT)[0]) < 1e-9
        a.pl.observe(a.pl.pos, a.pl.vel)
    result("away from the pole and net the planner is unchanged", same)

    # 8) noisy velocity while parked on the ring: the guard must not make the setpoint twitch
    r = Run(at(-90, FENCE.pole_keepout + SP_MARGIN), noise=0.1, seed=3)
    r.go(at(-90, FENCE.pole_keepout + SP_MARGIN))
    r.run(20.0)
    result("parked on the ring with noisy tracking (0.1 m/s): no setpoint twitching",
           r.sp_jump < 0.05 and r.min["pole"] >= POLE_OK,
           f"largest setpoint step {r.sp_jump * 100:.1f} cm/tick, guard active {r.hits} of {int(20 / DT)} ticks")

    # 9) the F03 replica again with noisy tracking
    def f03n(seed):
        a = math.radians(-100)
        ux, uy = math.cos(a), math.sin(a)
        r = Run(at(-100, 3.13), at(-100, 3.43), (-0.66 * ux, -0.66 * uy, 0.0), noise=0.1, seed=seed)
        r.go(at(-96, FENCE.pole_keepout + SP_MARGIN))
        return r.run(6.0)
    worst = min(f03n(s).min["pole"] for s in range(10))
    result("F03 replica with noisy tracking (10 runs): model >= 3.00 m", worst >= POLE_OK, f"worst {worst:.2f} m")
    big = max(r.sp_jump for r in NEW_RUNS)
    result("no setpoint steps: largest setpoint move <= 5 cm per tick in every run above", big <= 0.05,
           f"{big * 100:.1f} cm (0.8 m/s = 2.7 cm/tick)")


# ====================================================================== follow + sidestep, closed loop

def chase(attacker, seconds, new=True, drone0=None, t_ignore=1.5):
    """Closed loop: attacker (a function t, drone_xy -> (x, y, vx, vy)) -> follow decision at the detector
    rate (6 Hz, deadband like the flight loop) -> planner + guard -> drone model at 30 Hz.
    new=False: nov_25 behaviour (no sidestep, no drone-state guard, no net guard)."""
    from fly import fly_test as ft
    keep = ft.SIDESTEP_M
    if not new:
        ft.SIDESTEP_M = 0.0
    try:
        r = Run(drone0, new=new)
        ko = r.pl.keepout
        home = (FENCE.pad["x"], FENCE.pad["y"], HZ)
        goal, side = drone0[:2], 0
        att_min, blocked_ticks, sides = 99.0, 0, set()
        att_v = (0.0, 0.0)
        first = None
        starts = 0
        for i in range(int(seconds / DT)):
            me = r.m.p[:2]
            ax, ay, avx, avy = attacker(r.t, me)
            if i % 5 == 0:
                was = side
                gx, gy, notes, side = ft.follow_decide(FENCE, ko, home, (me[0], me[1]), (ax, ay, HZ), (avx, avy), side)
                starts += (was == 0 and side != 0)
                blocked_ticks += "blocked" in notes
                if side:
                    sides.add(side)
                    att_v = (avx, avy)
                    if first is None:
                        first = (gx - me[0], gy - me[1])
                if math.hypot(gx - goal[0], gy - goal[1]) > ft.FOLLOW_DEADBAND:
                    goal = (gx, gy)
                    r.go((gx, gy, HZ))
            r.tick()
            if r.t > t_ignore:
                att_min = min(att_min, math.hypot(ax - r.m.p[0], ay - r.m.p[1]))
        r.att_min, r.blocked, r.sides, r.side_v, r.first_side_move = att_min, blocked_ticks, sides, att_v, first
        r.starts = starts
        CHASES.append(r)
        return r
    finally:
        ft.SIDESTEP_M = keep


def walker(start, end, speed, t0=0.0):
    """Walk start -> end at `speed`, then stand still."""
    L = math.dist(start, end)
    ux, uy = (end[0] - start[0]) / L, (end[1] - start[1]) / L

    def f(t, _me):
        s = min(L, max(0.0, t - t0) * speed)
        moving = 0.0 < (t - t0) * speed < L
        return start[0] + s * ux, start[1] + s * uy, ux * speed * moving, uy * speed * moving
    return f


def chase_tests():
    print("\nFollow + sidestep, closed loop (attacker -> follow logic -> planner + guard -> drone model)")
    try:
        from fly import fly_test as ft
    except Exception as e:
        result("fly_test.py imports", False, str(e))
        return
    if not hasattr(ft, "follow_decide"):
        result("fly_test.py has the sidestep", False, "fly_test.py not patched")
        return

    def line(r):
        return (f"attacker closest {r.att_min:.2f} m, pole {r.min['pole']:.2f} m, "
                f"net {r.min['net'] + cfg.NET_MARGIN_M:.2f} m, blocked {r.blocked}")

    # A) head-on: attacker walks straight at us through the pole centre and stops touching the pole
    d0 = at(-90, 3.15)
    att = walker(at(-90, 5.4)[:2], at(-90, 0.5)[:2], 0.6)
    o, n = chase(att, 14.0, False, d0), chase(att, 14.0, True, d0)
    info(f"OLD (no sidestep): {line(o)}")
    result("head-on push into the pole (0.6 m/s): attacker kept >= 1.2 m, pole >= 3.00 m",
           n.att_min >= 1.2 and n.min["pole"] >= POLE_OK, line(n))
    result("head-on push into the pole: OLD logic lets the attacker close in (test can fail)",
           o.att_min < 1.2, f"old attacker closest {o.att_min:.2f} m")

    # B) same, but the attacker drifts sideways while coming in -> we must sidestep the OTHER way
    a = math.radians(-90)
    tx, ty = -math.sin(a), math.cos(a)
    s0, e0 = at(-90, 5.4)[:2], at(-90, 0.5)[:2]
    att = walker(s0, (e0[0] + 1.5 * tx, e0[1] + 1.5 * ty), 0.6)
    n = chase(att, 14.0, True, d0)
    first = n.first_side_move
    along = (first[0] * tx + first[1] * ty) if first else 0.0
    result("attacker drifting sideways: we sidestep the other way", along < 0 and n.att_min >= 1.2,
           f"first sidestep {'none' if not first else ('against' if along < 0 else 'WITH')} the attacker's drift, {line(n)}")

    # C) a net corner: attacker herds us into the corner at walking pace
    c = FENCE.soft[1]
    cx, cy = KO.project(c[0], c[1], 0.6)
    ux, uy = (0.0 - cx), (0.0 - cy)
    L = math.hypot(ux, uy)
    ux, uy = ux / L, uy / L
    d0c = (cx, cy, HZ)
    att = walker((cx + 3.2 * ux, cy + 3.2 * uy), (c[0] - 0.5 * ux, c[1] - 0.5 * uy), 0.6)
    o, n = chase(att, 14.0, False, d0c), chase(att, 14.0, True, d0c)
    info(f"OLD (no sidestep): {line(o)}")
    # In a corner every way out runs past the attacker. With this drone (0.65 m/s^2, ~1 s lag) even an
    # instant perfect escape only keeps ~1.2 m, so the bar here is 1.0 m (old logic: 0.5 m).
    result("herded into a net corner (0.6 m/s): attacker kept >= 1.0 m, net >= 2.25 m",
           n.att_min >= 1.0 and n.min["net"] >= BUDGET, line(n))

    # D) F03-style rush: 2.0 m/s for 1.2 s straight at us against the pole, then stop
    att = walker(at(-90, 5.6)[:2], at(-90, 0.5)[:2], 2.0, t0=0.5)

    def rush(t, me, att=att):
        x, y, vx, vy = att(t, me)
        if t > 1.7:                                        # stops after 1.2 s of running (2.4 m)
            x, y, _vx, _vy = att(1.7, me)
            vx = vy = 0.0
        return x, y, vx, vy
    n = chase(rush, 10.0, True, d0)
    result("2 m/s rush against the pole: pole >= 3.00 m (attacker distance reported)",
           n.min["pole"] >= POLE_OK, line(n))

    # E) a slower attacker following us round the pole (pursuit at 0.5 m/s)
    def pursue(t, me, st={"p": list(at(-90, 5.4)[:2])}):
        if t == 0.0:
            st["p"] = list(at(-90, 5.4)[:2])
        dx, dy = me[0] - st["p"][0], me[1] - st["p"][1]
        L = math.hypot(dx, dy)
        v = 0.5 if L > 1.0 else 0.0
        st["p"][0] += dx / L * v * DT
        st["p"][1] += dy / L * v * DT
        return st["p"][0], st["p"][1], dx / L * v, dy / L * v
    n = chase(pursue, 20.0, True, d0)
    result("pursued round the pole at 0.5 m/s for 20 s: attacker kept >= 1.2 m, pole >= 3.00 m",
           n.att_min >= 1.2 and n.min["pole"] >= POLE_OK, line(n))

    # F) F05 at 50 s: we sit on the pole ring, the attacker STANDS by the pole 3.4 m away (tracker
    #    velocity noise ~0.3 m/s). F05 flipped "sidestep RIGHT" / "sidestep over" every tick here.
    import random as _r
    rng = _r.Random(5)
    stand = (6.18, 0.72)

    def standing(t, me):
        return stand[0], stand[1], rng.gauss(0, 0.3), rng.gauss(0, 0.3)
    n = chase(standing, 12.0, True, (3.60, 2.90, HZ), t_ignore=0.0)
    result("attacker standing 3.4 m away by the pole (noisy velocity): no sidestep, no on/off flicker",
           n.starts == 0, f"sidestep started {n.starts} times")
    worst = max(CHASES[:-1], key=lambda r: r.starts)
    result("every chase above: the sidestep starts at most twice (no on/off flicker)",
           all(r.starts <= 2 for r in CHASES[:-1]), f"most starts in one chase: {worst.starts}")


def main():
    planner_tests()
    chase_tests()
    print()
    if failures:
        print(f"{len(failures)} FAILED: " + "; ".join(failures))
        sys.exit(1)
    print("ALL PASSED")


if __name__ == "__main__":
    main()
