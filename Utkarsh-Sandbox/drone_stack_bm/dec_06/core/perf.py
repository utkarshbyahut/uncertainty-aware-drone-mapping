"""Lightweight per-stage timing for the drone stack (Phase 0 of the C++ plan).

Usage in code:
    from core import perf
    t = perf.now()
    ... work ...
    perf.mark("stage_name", t)          # records elapsed ms since t
    perf.add("stage_name", ms)          # or record a value you already have (ms)

    perf.start(path)                    # once: where to write the CSV (optional; nothing is written without it)
    perf.report()                       # at the end: prints p50/p95/p99/max per stage, writes <path>.summary.json

Design: never raises, never blocks for long. Samples go into a list and are flushed to CSV
from the caller's thread every FLUSH_EVERY samples. Python garbage-collector pauses are
recorded as stage "gc_pause" (gen 0/1/2) via gc.callbacks.
"""
import gc
import json
import os
import threading
import time

FLUSH_EVERY = 500

_lock = threading.Lock()
_buf = []                 # (wall_time, stage, ms)
_all = {}                 # stage -> list of ms (kept for the summary)
_path = None
_fh = None
_t_start = None
_gc_t0 = {}


def now():
    return time.perf_counter()


def _record(stage, ms):
    try:
        with _lock:
            _all.setdefault(stage, []).append(ms)
            if _fh is not None:
                _buf.append((time.time(), stage, ms))
                if len(_buf) >= FLUSH_EVERY:
                    _flush_locked()
    except Exception:
        pass


def add(stage, ms):
    _record(stage, float(ms))


def mark(stage, t0):
    _record(stage, (time.perf_counter() - t0) * 1000.0)


def _flush_locked():
    global _buf
    try:
        _fh.write("".join(f"{t:.4f},{s},{m:.3f}\n" for t, s, m in _buf))
        _fh.flush()
    except Exception:
        pass
    _buf = []


def _gc_cb(phase, info):
    try:
        g = info.get("generation", -1)
        if phase == "start":
            _gc_t0[g] = time.perf_counter()
        elif phase == "stop" and g in _gc_t0:
            _record(f"gc_pause_gen{g}", (time.perf_counter() - _gc_t0.pop(g)) * 1000.0)
    except Exception:
        pass


def start(path):
    """Open the CSV (t,stage,ms) and hook the garbage collector.
    Returns True if this call opened the log (the caller then owns close()),
    False if a log was already open (e.g. StudioDrone started it before TargetSystem)."""
    global _path, _fh, _t_start
    try:
        with _lock:
            if _fh is not None:
                return False
            if os.path.dirname(path):
                os.makedirs(os.path.dirname(path), exist_ok=True)
            _path = path
            _fh = open(path, "w")
            _fh.write("t,stage,ms\n")
            _t_start = time.time()
        if _gc_cb not in gc.callbacks:
            gc.callbacks.append(_gc_cb)
        return True
    except Exception as e:
        print(f"  (perf: could not open {path}: {e})")
        return False


def _pct(vals, p):
    if not vals:
        return float("nan")
    s = sorted(vals)
    k = min(len(s) - 1, max(0, int(round(p / 100.0 * (len(s) - 1)))))
    return s[k]


def summary():
    with _lock:
        data = {k: list(v) for k, v in _all.items()}
        dur = (time.time() - _t_start) if _t_start else None
    out = {}
    for k, v in sorted(data.items()):
        out[k] = {"n": len(v), "rate_hz": (round(len(v) / dur, 2) if dur else None),
                  "mean": round(sum(v) / len(v), 3), "p50": round(_pct(v, 50), 3),
                  "p95": round(_pct(v, 95), 3), "p99": round(_pct(v, 99), 3), "max": round(max(v), 3)}
    return {"duration_s": round(dur, 1) if dur else None, "stages": out}


def report():
    """Print the table and write <csv>.summary.json. Safe to call more than once."""
    try:
        with _lock:
            if _fh is not None and _buf:
                _flush_locked()
        s = summary()
        print(f"\n  Timing ({s['duration_s']} s)    n     Hz     p50     p95     p99     max  (ms)")
        for k, v in s["stages"].items():
            print(f"  {k:24s} {v['n']:6d} {v['rate_hz'] if v['rate_hz'] is not None else 0:6.1f} "
                  f"{v['p50']:7.2f} {v['p95']:7.2f} {v['p99']:7.2f} {v['max']:7.2f}")
        if _path:
            with open(_path.rsplit(".", 1)[0] + ".summary.json", "w") as f:
                json.dump(s, f, indent=1)
            print(f"  perf log: {_path}")
    except Exception as e:
        print(f"  (perf report failed: {e})")


def close():
    global _fh
    report()
    try:
        with _lock:
            if _fh is not None:
                _fh.close()
                _fh = None
        if _gc_cb in gc.callbacks:
            gc.callbacks.remove(_gc_cb)
    except Exception:
        pass
