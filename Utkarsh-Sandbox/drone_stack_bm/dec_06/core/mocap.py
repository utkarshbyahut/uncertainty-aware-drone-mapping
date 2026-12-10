#!/usr/bin/env python3
"""mocap.py - OptiTrack (NatNet) reader for ground truth.

Mocap MEASURES, the ZED FLIES. Nothing here talks to PX4.

Wraps OptiTrack's NatNetClient.py (NatNet SDK 4.x Python sample, kept in
cfg.NATNET_SDK_DIR = drone_stack_bm/vendor/natnet/, NOT in git - it is
OptiTrack's code under their EULA) and fixes two things:
  * the SDK prints a line for every frame -> silenced
  * frames that arrive before the server says its NatNet version are parsed
    as version 0 and crash the receive thread -> dropped until the version
    is known; any parse error is counted instead of killing the thread

Usage as a probe (on a drone):
    ./run mocap              settings from studio_config.py (MOCAP_*)
    ./run mocap --unicast    if multicast does not reach the drone

Positions are divided by MOCAP_SCALE (Motive streaming "Scale"; 2 on the
studio PC). Verify with a tape. This drone's body = MOCAP_RB_ID (drones/<host>.py).
"""
import argparse
import csv
import functools
import math
import os
import socket
import sys
import threading
import time

from core import studio_config as cfg
SDK_DIR = cfg.NATNET_SDK_DIR


def _load_sdk(verbose=False):
    if SDK_DIR not in sys.path:
        sys.path.insert(0, SDK_DIR)
    try:
        import NatNetClient as nnc_mod
    except ImportError as e:
        raise RuntimeError(
            f"NatNet SDK not found in {SDK_DIR} ({e}). Copy NatNetClient.py, "
            "MoCapData.py, DataDescriptions.py from the SDK's "
            "Samples/PythonClient there (see studio_config.NATNET_SDK_DIR).")
    if not verbose:
        # the SDK prints every frame; shadow print inside its module only
        nnc_mod.print = lambda *a, **k: None
    # its receive threads block in recvfrom() forever; make them daemon threads
    # so Ctrl-C / program exit never hangs waiting for them
    nnc_mod.Thread = functools.partial(threading.Thread, daemon=True)
    return nnc_mod


def local_ip_toward(server):
    """IP of the interface that routes to the server (no packets sent)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect((server, 1510))
        return s.getsockname()[0]
    finally:
        s.close()


def quat_to_yaw_deg(qx, qy, qz, qw, nose=None):
    """Heading of the rigid body's nose axis about +Z (Motive streaming Up Axis = Z),
    degrees, + anticlockwise seen from above. nose: "+x", "-x", "+y", "-y" in the body
    frame as streamed (default cfg.MOCAP_NOSE_AXIS, else "+x")."""
    nose = nose or getattr(cfg, "MOCAP_NOSE_AXIS", "+x")
    if nose[-1] == "x":            # body x axis in the world (first column of R)
        vx, vy = 1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy + qz * qw)
    elif nose[-1] == "y":          # body y axis in the world (second column of R)
        vx, vy = 2.0 * (qx * qy - qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz)
    else:
        raise ValueError(f"MOCAP_NOSE_AXIS must be +x, -x, +y or -y, not {nose!r}")
    if nose[0] == "-":
        vx, vy = -vx, -vy
    return math.degrees(math.atan2(vy, vx))


class MocapReader:
    LOG_COLS = ["t_rx", "frame", "t_mocap", "id", "x", "y", "z", "qx", "qy", "qz", "qw",
                "err_mm", "valid"]

    def __init__(self, server=None, local=None, multicast=None, scale=None,
                 verbose=False, log_path=None):
        """log_path: also write EVERY frame of EVERY rigid body (full rate, Motive frame,
        metres after scale) to this CSV. t_rx = time.time() on arrival (same clock as the
        flight loop), t_mocap = Motive's own frame timestamp (s since Motive started)."""
        server = server or cfg.MOCAP_SERVER
        multicast = cfg.MOCAP_MULTICAST if multicast is None else multicast
        scale = cfg.MOCAP_SCALE if scale is None else scale
        self.server = server
        self.local = local or local_ip_toward(server)
        self.multicast = multicast
        self.scale = float(scale)
        self._mod = _load_sdk(verbose)
        self._lock = threading.Lock()
        self._latest = {}      # rb_id -> dict
        self._count = {}       # rb_id -> frames seen (for rate)
        self.frames = 0
        self.dropped_early = 0
        self.errors = 0
        self.last_error = ""
        self.client = None
        self.log_path = log_path
        self._log_fh = self._log = None
        self._log_flush_t = 0.0
        if log_path:
            os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
            self._log_fh = open(log_path, "w", newline="")
            self._log = csv.writer(self._log_fh)
            self._log.writerow(self.LOG_COLS)

    # ---- setup -----------------------------------------------------------
    def start(self, timeout=3.0):
        c = self._mod.NatNetClient()
        c.set_client_address(self.local)
        c.set_server_address(self.server)
        c.set_use_multicast(self.multicast)
        c.new_frame_with_data_listener = self._on_frame

        orig = c._NatNetClient__process_message
        frame_id = c.NAT_FRAMEOFDATA

        def safe(data, print_level=0):
            if c.get_major() == 0 and self._mod.get_message_id(data) == frame_id:
                self.dropped_early += 1          # version not known yet
                return frame_id
            try:
                return orig(data, 0)
            except Exception as e:               # keep the thread alive
                self.errors += 1
                self.last_error = repr(e)
                return -1

        c._NatNetClient__process_message = safe   # data thread uses this
        self.client = c
        try:
            if not c.run():
                return False
        except SystemExit:                        # SDK exits on socket errors
            return False
        t0 = time.time()
        while time.time() - t0 < timeout:
            if c.connected():
                return True
            time.sleep(0.05)
        return False

    def stop(self):
        """Stop without hanging (the SDK's shutdown() joins blocked threads)."""
        c = self.client
        if self._log_fh is not None:
            with self._lock:
                try:
                    self._log_fh.close()
                except Exception:
                    pass
                self._log_fh = self._log = None
        if c is None:
            return
        c.stop_threads = True
        for s in (c.command_socket, c.data_socket):
            if s is None:
                continue
            try:
                s.shutdown(socket.SHUT_RDWR)      # wakes a blocked recvfrom on Linux
            except OSError:
                pass
            try:
                s.close()
            except OSError:
                pass
        for t in (c.command_thread, c.data_thread):
            if t is not None and t.is_alive():
                t.join(timeout=0.5)
        self.client = None

    # ---- data ------------------------------------------------------------
    def _on_frame(self, d):
        t_rx = time.time()
        md = d.get("mocap_data")
        if md is None or md.rigid_body_data is None:
            return
        s = self.scale
        with self._lock:
            self.frames += 1
            for rb in md.rigid_body_data.rigid_body_list:
                x, y, z = rb.pos
                qx, qy, qz, qw = rb.rot
                self._latest[rb.id_num] = {
                    "x": x / s, "y": y / s, "z": z / s,
                    "qx": qx, "qy": qy, "qz": qz, "qw": qw,
                    "yaw_deg": quat_to_yaw_deg(qx, qy, qz, qw),
                    "err_mm": rb.error * 1000.0 / s,
                    "valid": bool(rb.tracking_valid),
                    "frame": d.get("frame_number"),
                    "t_mocap": d.get("timestamp"),
                    "t_rx": t_rx,
                }
                self._count[rb.id_num] = self._count.get(rb.id_num, 0) + 1
                if self._log is not None:
                    v = self._latest[rb.id_num]
                    self._log.writerow([f"{t_rx:.4f}", v["frame"], f"{(v['t_mocap'] or 0.0):.4f}", rb.id_num,
                                        f"{v['x']:.4f}", f"{v['y']:.4f}", f"{v['z']:.4f}",
                                        f"{qx:.5f}", f"{qy:.5f}", f"{qz:.5f}", f"{qw:.5f}",
                                        f"{v['err_mm']:.2f}", int(v["valid"])])
            if self._log_fh is not None and t_rx - self._log_flush_t > 1.0:
                self._log_fh.flush()
                self._log_flush_t = t_rx

    def latest(self, rb_id):
        with self._lock:
            r = self._latest.get(rb_id)
            return dict(r) if r else None

    def snapshot(self):
        with self._lock:
            return ({k: dict(v) for k, v in self._latest.items()},
                    dict(self._count))

    def versions(self):
        c = self.client
        return (c.get_application_name(), c.get_server_version(),
                c.get_nat_net_version_server())


def _probe(args):
    try:
        r = MocapReader(args.server, args.local,
                        False if args.unicast else None, args.scale, args.verbose)
    except RuntimeError as e:
        print(e)
        return 2
    me = cfg.MOCAP_RB_ID
    print(f"{cfg.DRONE_NAME}: local {r.local} -> server {r.server}  "
          f"({'multicast' if r.multicast else 'unicast'}, scale /{r.scale:g}, "
          f"my rigid body id {me})")
    if not r.start():
        print("NO CONNECTION: Motive did not answer.\n"
              "  check: Motive streaming ON, Local Interface = 192.168.0.229,\n"
              "  same IP passed to --server, Windows firewall allows Motive.")
        r.stop()
        return 2
    app, sv, nv = r.versions()
    print(f"connected: {app}  Motive {'.'.join(map(str, sv))}  "
          f"NatNet {'.'.join(map(str, nv))}")
    print("Ctrl-C to stop.  [id] x y z (m)  yaw  err  valid  rate  age\n")
    last_counts, last_t = {}, time.time()
    try:
        while True:
            time.sleep(args.period)
            now = time.time()
            latest, counts = r.snapshot()
            dt = now - last_t
            if not latest:
                print(f"no rigid bodies yet  (frames {r.frames}, "
                      f"early-dropped {r.dropped_early}, errors {r.errors}"
                      f"{' ' + r.last_error if r.last_error else ''})")
            for rb_id in sorted(latest):
                v = latest[rb_id]
                rate = (counts[rb_id] - last_counts.get(rb_id, 0)) / dt
                age = (now - v["t_rx"]) * 1000
                tag = "*" if rb_id == me else " "
                print(f"{tag}[{rb_id:>3}] {v['x']:+7.3f} {v['y']:+7.3f} "
                      f"{v['z']:+7.3f}  yaw {v['yaw_deg']:+7.1f}  "
                      f"err {v['err_mm']:4.1f}mm  "
                      f"{'ok ' if v['valid'] else 'LOST'}  "
                      f"{rate:5.0f}Hz  {age:5.0f}ms")
            if r.errors:
                print(f"  parse errors: {r.errors}  last: {r.last_error}")
            last_counts, last_t = counts, now
    except KeyboardInterrupt:
        print()
    finally:
        r.stop()
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--server", default=None, help="default: cfg.MOCAP_SERVER")
    p.add_argument("--local", default=None, help="default: auto-detect")
    p.add_argument("--scale", type=float, default=None, help="default: cfg.MOCAP_SCALE")
    p.add_argument("--unicast", action="store_true")
    p.add_argument("--period", type=float, default=0.5)
    p.add_argument("--verbose", action="store_true", help="show SDK prints")
    try:
        sys.exit(_probe(p.parse_args()))
    except KeyboardInterrupt:          # Ctrl-C while still connecting
        print()
        sys.exit(130)
