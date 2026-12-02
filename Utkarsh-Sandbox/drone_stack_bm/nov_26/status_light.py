"""Flight status light on a ThingM blink(1) USB LED (27b8:01ed).

    yellow, solid               patrolling / searching (nothing being followed)
    green, solid                target detected, following it
    amber, beep-beep-beep-beep  last 10% of the timed part ("landing soon")
    purple, fast blink          going home + landing
    off                         landed / script ended

Talks to the LED straight through /dev/hidrawN (no extra packages).
Runs in its own thread and NEVER raises: if the LED is missing or fails,
the flight carries on and you get one line saying so.

Test (props off, nothing else needed):  python3 status_light.py
"""
import fcntl
import glob
import os
import threading
import time

VID_PID = "000027B8:000001ED"

COLOURS = {
    "yellow": (255, 190, 0),
    "green": (0, 255, 0),
    "amber": (255, 60, 0),
    "purple": (150, 0, 255),
    "off": (0, 0, 0),
}

# pattern = list of (colour, seconds); repeats
PATTERNS = {
    "off": [("off", 0.5)],
    "go": [("green", 0.5)],
    "patrol": [("yellow", 0.5)],
    "follow": [("green", 0.5)],
    "warn": [("amber", 0.12), ("off", 0.12)] * 4 + [("off", 0.45)],   # beep-beep-beep-beep, pause
    "home": [("purple", 0.15), ("off", 0.15)],
}


def _hidiocsfeature(length):
    # _IOC(_IOC_READ|_IOC_WRITE, 'H', 0x06, length)
    return (3 << 30) | (length << 16) | (ord("H") << 8) | 0x06


def find_blink1():
    for ev in glob.glob("/sys/class/hidraw/hidraw*/device/uevent"):
        try:
            if VID_PID in open(ev).read().upper():
                return "/dev/" + ev.split("/")[4]
        except OSError:
            pass
    return None


class StatusLight:
    def __init__(self, verbose=True):
        self.path = find_blink1()
        self.fd = None
        self.override = "off"       # "home" / "off" beat everything; None = show activity
        self.act = "go"             # go / patrol / follow
        self.t_warn = None          # countdown: after this time show "warn" instead of the activity
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._last_rgb = None
        if self.path is None:
            if verbose:
                print("Status light: no blink(1) found - carrying on without it.")
            return
        try:
            self.fd = os.open(self.path, os.O_RDWR)
        except OSError as e:
            if verbose:
                print(f"Status light: cannot open {self.path} ({e}) - carrying on without it.")
            self.fd = None
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    # ---- public ------------------------------------------------------
    def set(self, mode):
        """"home" / "off": override everything. "go" / "patrol" / "follow": activity colour."""
        with self._lock:
            if mode in ("home", "off"):
                self.override, self.t_warn = mode, None
            else:
                self.override, self.act = None, mode

    def activity(self, act):
        """patrol (yellow) / follow (green). Does not cancel the countdown."""
        with self._lock:
            self.act = act

    def countdown(self, seconds, warn_frac=0.10):
        """Activity colour now, amber beeping for the last warn_frac of `seconds`."""
        with self._lock:
            self.override = None
            self.t_warn = time.time() + seconds * (1.0 - warn_frac)

    def _mode(self):
        if self.override:
            return self.override
        if self.t_warn is not None and time.time() >= self.t_warn:
            return "warn"
        return self.act

    def close(self):
        self._stop.set()
        if self.fd is not None:
            try:
                time.sleep(0.05)
                self._rgb((0, 0, 0), force=True)
                os.close(self.fd)
            except OSError:
                pass
            self.fd = None

    # ---- internals ---------------------------------------------------
    def _rgb(self, rgb, force=False):
        if self.fd is None or (rgb == self._last_rgb and not force):
            return
        buf = bytearray([1, ord("n"), rgb[0], rgb[1], rgb[2], 0, 0, 0, 0])
        try:
            fcntl.ioctl(self.fd, _hidiocsfeature(len(buf)), bytes(buf))
            self._last_rgb = rgb
        except OSError as e:
            print(f"\nStatus light: write failed ({e}) - turning it off for this flight.")
            try:
                os.close(self.fd)
            except OSError:
                pass
            self.fd = None

    def _run(self):
        step, mode_seen = 0, None
        while not self._stop.is_set() and self.fd is not None:
            with self._lock:
                mode = self._mode()
            if mode != mode_seen:
                step, mode_seen = 0, mode
            pat = PATTERNS.get(mode, PATTERNS["off"])
            colour, dur = pat[step % len(pat)]
            self._rgb(COLOURS[colour])
            step += 1
            t_next = time.time() + dur
            while time.time() < t_next and not self._stop.is_set():   # react to changes within 20 ms
                with self._lock:
                    if self._mode() != mode_seen:
                        break
                self._stop.wait(0.02)


if __name__ == "__main__":
    s = StatusLight()
    if s.fd is None:
        raise SystemExit(1)
    print(f"blink(1) at {s.path}. Demo: yellow 4 s (patrol), green 4 s (following), amber beeps 3 s ...")
    s.set("patrol")
    s.countdown(11)
    time.sleep(4)
    s.activity("follow")
    time.sleep(7.5)
    print("... then purple blinking (going home / landing) for 4 s, then off.")
    s.set("home")
    time.sleep(4)
    s.close()
    print("done")
