"""Flight logbook: every run of fly_test.py gets its own numbered folder.

  flight_logs/2026-11-21/F03_loiter-inner/
      flight.csv     the pose/setpoint log
      console.txt    everything printed on screen
      meta.json      who / what / why / which code / outcome / numbers
  flight_logs/index.csv   one row per flight, all days

Used by fly_test.py automatically. Before a flight it asks a few quick questions
(Enter = keep last answer / skip); after it, one line of notes.
"""
import csv
import datetime
import glob
import hashlib
import json
import os
import shutil
import sys
import time

from core import studio_config as cfg
LAST_FILE = os.path.join(cfg.LOG_DIR, ".last_answers.json")
INDEX = os.path.join(cfg.LOG_DIR, "index.csv")
INDEX_COLS = ["date", "flight", "kind", "folder", "start", "operator", "pilot", "battery", "goal",
              "outcome", "faults", "airborne_s", "max_alt_m", "track_err_p95_m", "yaw_err_p95_deg",
              "landing_offset_m", "note"]
# Run registry (Dec 20): EVERY attempt, one row, never renumbered. Paper dataset IDs are assigned
# later from this file (analysis), so logbook numbers can have gaps without hiding anything:
# a run is either in the dataset or excluded WITH a written reason.
REGISTRY = os.path.join(cfg.LOG_DIR, "registry.csv")
REGISTRY_COLS = ["date", "flight", "drone", "kind", "start_mode", "campaign", "folder", "start", "end",
                 "outcome", "faults", "airborne_s", "battery", "status", "reason", "paper_id"]
CODE_FILES = ["fly/fly_test.py", "core/studio_flight.py", "core/zed_utils.py", "core/loiter.py",
              "core/fence.py", "core/pole_detect.py", "core/studio_config.py", "core/halves.py",
              "core/target_tracker.py", "analysis/flight_report.py", "core/mocap.py",
              "core/studio_frame.py"]


class _Tee:
    """Write console output to the screen and a file. Never raises."""

    def __init__(self, screen, path):
        self.screen = screen
        try:
            self.fh = open(path, "a", buffering=1)
        except Exception:
            self.fh = None

    def write(self, text):
        for out in (self.screen, self.fh):
            if out is None:
                continue
            try:
                out.write(text)
            except Exception:
                pass
        return len(text)

    def flush(self):
        for out in (self.screen, self.fh):
            try:
                out and out.flush()
            except Exception:
                pass

    def __getattr__(self, name):
        return getattr(self.screen, name)


def _sha(path, limit=None):
    h = hashlib.sha1()
    try:
        with open(path, "rb") as fh:
            h.update(fh.read() if limit is None else fh.read(limit))
        return h.hexdigest()[:12]
    except Exception:
        return None


def _ask(prompt, last):
    shown = f" [{last}]" if last else ""
    try:
        ans = input(f"  {prompt}{shown}: ").strip()
    except EOFError:
        ans = ""
    return ans or last or ""


class Logbook:
    def __init__(self, kind, args):
        self.kind = kind
        self.args = vars(args).copy() if args is not None else {}
        self.t_start = time.time()
        day = time.strftime("%Y-%m-%d")
        day_dir = os.path.join(cfg.LOG_DIR, day)
        os.makedirs(day_dir, exist_ok=True)
        n = 1 + len([d for d in os.listdir(day_dir) if d.startswith("F") and os.path.isdir(os.path.join(day_dir, d))])
        self.flight = f"F{n:02d}"
        self.date = day
        self.folder = os.path.join(day_dir, f"{self.flight}_{kind}")
        os.makedirs(self.folder, exist_ok=True)
        self._screen = sys.stdout
        sys.stdout = _Tee(sys.stdout, os.path.join(self.folder, "console.txt"))
        self.meta = {"date": day, "flight": self.flight, "kind": kind, "folder": self.folder,
                     "start": time.strftime("%H:%M:%S"), "args": self.args}

    def ask_before(self, quick=False):
        try:
            last = json.load(open(LAST_FILE))
        except Exception:
            last = {}
        print(f"\n=== Logbook: {self.date} {self.flight} ({self.kind}) -> {self.folder}")
        if quick:
            ans = {k: last.get(k, "") for k in ("operator", "pilot", "battery")}
            ans["goal"] = ""
        else:
            print("  (Enter = keep the [last answer])")
            ans = {
                "operator": _ask("operator (at the laptop)", last.get("operator")),
                "pilot": _ask("pilot (on the RC)", last.get("pilot")),
                "battery": _ask("battery (label / voltage)", ""),
                "goal": _ask("goal of this flight", ""),
            }
        try:
            json.dump({k: ans[k] for k in ("operator", "pilot")}, open(LAST_FILE, "w"))
        except Exception:
            pass
        self.meta.update(ans)
        self.meta["code"] = {f: _sha(os.path.join(cfg.HERE, f)) for f in CODE_FILES
                             if os.path.exists(os.path.join(cfg.HERE, f))}
        df = getattr(cfg, "DRONE_FILE", None)     # drones/<hostname>.py (lever arm, pad, half, margins)
        if df:
            self.meta["code"]["drones/" + os.path.basename(df)] = _sha(df)
        self.meta["drone"] = getattr(cfg, "DRONE_NAME", None)
        self.meta["fence_sha"] = _sha(cfg.FENCE_FILE)
        self.meta["fence_file"] = os.path.basename(cfg.FENCE_FILE)
        self.meta["start_mode"] = cfg.START_MODE
        self.meta["campaign"] = self.args.get("campaign", "")
        self.meta["studio_frame_sha"] = _sha(cfg.FRAME_FILE)
        self.meta["mocap_body_sha"] = _sha(cfg.MOCAP_BODY_FILE)
        try:
            st = os.stat(cfg.AREA_FILE)
            self.meta["map"] = {"size": st.st_size, "mtime": int(st.st_mtime), "head_sha": _sha(cfg.AREA_FILE, 1 << 20)}
        except Exception:
            self.meta["map"] = None
        def _plain(v):        # numbers, strings, bools and tuples/lists of them (e.g. CAM_LEVER_ARM_M)
            if isinstance(v, (int, float, str, bool)) or v is None:
                return True
            return isinstance(v, (tuple, list)) and all(isinstance(x, (int, float, str, bool)) for x in v)
        self.meta["config"] = {k: getattr(cfg, k) for k in dir(cfg)
                               if k.isupper() and _plain(getattr(cfg, k))}
        print()

    def finish(self, outcome, ask_note=True):
        # pick up the CSV this run wrote (newest csv in LOG_DIR created after we started)
        csv_src = None
        cands = [p for p in glob.glob(os.path.join(cfg.LOG_DIR, "*.csv"))
                 if os.path.basename(p) != "index.csv" and os.path.getmtime(p) >= self.t_start - 1]
        if cands:
            csv_src = max(cands, key=os.path.getmtime)
        summary = {}
        if csv_src:
            dst = os.path.join(self.folder, "flight.csv")
            try:
                shutil.move(csv_src, dst)
                self.meta["csv_original_name"] = os.path.basename(csv_src)
                from analysis.flight_report import print_report, summarize
                summary = summarize(dst)
                print("\n--- Flight report ---")
                print_report(summary)
            except Exception as e:
                print(f"  (report failed: {e})")
        # full-rate OptiTrack log (every rigid body, 120 Hz), if this run wrote one
        ml = [p for p in glob.glob(os.path.join(cfg.LOG_DIR, "mocap", "mocap_*.csv"))
              if os.path.getmtime(p) >= self.t_start - 1]
        if ml:
            try:
                shutil.move(max(ml, key=os.path.getmtime), os.path.join(self.folder, "mocap.csv"))
            except Exception as e:
                print(f"  (could not move the mocap log: {e})")
        # target-tracker log (point / chase flights), if this run wrote one
        tl = [p for p in glob.glob(os.path.join(cfg.LOG_DIR, "targets_*.log"))
              if os.path.getmtime(p) >= self.t_start - 1]
        if tl:
            try:
                shutil.move(max(tl, key=os.path.getmtime), os.path.join(self.folder, "targets.csv"))
            except Exception as e:
                print(f"  (could not move the target log: {e})")
        note, exclude = "", ""
        if ask_note:
            try:
                note = input("\n  Note for the logbook (what happened / what to change, Enter to skip): ").strip()
            except (EOFError, KeyboardInterrupt):
                note = ""
            if self.meta.get("campaign"):
                try:
                    exclude = input("  Exclude from the dataset? (Enter = keep it; else type the REASON): ").strip()
                except (EOFError, KeyboardInterrupt):
                    exclude = ""
        status, reason = registry_status(self.kind, outcome, summary, exclude)
        self.meta.update({"status": status, "status_reason": reason})
        self.meta.update({"end": time.strftime("%H:%M:%S"), "outcome": outcome, "note": note,
                          "report": summary})
        try:      # software / hardware stack actually used in this run (versions, camera, PX4)
            from core.zed_utils import CAMERA_INFO, software_versions
            stack = software_versions()
            stack["camera"] = dict(CAMERA_INFO)
            try:
                from core.studio_flight import RUNTIME_INFO
                stack.update(RUNTIME_INFO)
            except Exception:
                pass
            self.meta["stack"] = stack
        except Exception as e:
            self.meta["stack"] = {"error": str(e)[:80]}
        try:
            with open(os.path.join(self.folder, "meta.json"), "w") as fh:
                json.dump(self.meta, fh, indent=2, default=str)
        except Exception as e:
            print(f"  (could not write meta.json: {e})")
        row = {
            "date": self.date, "flight": self.flight, "kind": self.kind, "folder": self.folder,
            "start": self.meta["start"], "operator": self.meta.get("operator", ""),
            "pilot": self.meta.get("pilot", ""), "battery": self.meta.get("battery", ""),
            "goal": self.meta.get("goal", ""), "outcome": outcome,
            "faults": " | ".join(summary.get("faults", [])),
            "airborne_s": summary.get("airborne_s", ""), "max_alt_m": summary.get("max_alt_m", ""),
            "track_err_p95_m": (summary.get("track_err_m") or {}).get("p95", ""),
            "yaw_err_p95_deg": (summary.get("yaw_err_deg") or {}).get("p95", ""),
            "landing_offset_m": summary.get("landing_offset_m", ""), "note": note,
        }
        try:
            new = not os.path.exists(INDEX)
            with open(INDEX, "a", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=INDEX_COLS)
                if new:
                    w.writeheader()
                w.writerow(row)
        except Exception as e:
            print(f"  (could not update index.csv: {e})")
        try:
            new = not os.path.exists(REGISTRY)
            with open(REGISTRY, "a", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=REGISTRY_COLS)
                if new:
                    w.writeheader()
                w.writerow({"date": self.date, "flight": self.flight, "drone": self.meta.get("drone", ""),
                            "kind": self.kind, "start_mode": self.meta.get("start_mode", ""),
                            "campaign": self.meta.get("campaign", ""), "folder": self.folder,
                            "start": self.meta["start"], "end": self.meta["end"], "outcome": outcome,
                            "faults": " | ".join(summary.get("faults", [])),
                            "airborne_s": summary.get("airborne_s", ""), "battery": self.meta.get("battery", ""),
                            "status": status, "reason": reason, "paper_id": ""})
        except Exception as e:
            print(f"  (could not update registry.csv: {e})")
        print(f"\nLogged as {self.date} {self.flight} -> {self.folder}   [{status}{': ' + reason if reason else ''}]")
        sys.stdout = self._screen


def registry_status(kind, outcome, summary, exclude=""):
    """(status, reason) for the run registry. Pure: testable.
    valid    = flew, landed normally, no watchdog fault, nobody excluded it
    excluded = anything else, with the reason written down (never silently dropped)
    ground   = props-off / ground modes (not flight data)"""
    if kind.startswith("ground") or "-dry" in kind:
        return "ground", ""
    if exclude:
        return "excluded", f"operator: {exclude}"
    if outcome != "ok":
        return "excluded", f"outcome: {outcome}"
    faults = summary.get("faults") or []
    if faults:
        return "excluded", "fault: " + " | ".join(faults)
    if not summary.get("airborne_s"):
        return "excluded", "never airborne"
    return "valid", ""
