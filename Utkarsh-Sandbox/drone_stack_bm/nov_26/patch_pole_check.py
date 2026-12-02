p = "studio_flight.py"
s = open(p).read()
start_marker = '''        try:
            import numpy as np
            self.zed.retrieve_measure(depth_mat, self.sl.MEASURE.DEPTH)'''
end_marker = '''                "why": f"pole depth {measured:.2f} m vs predicted {exp['depth']:.2f} m ({err:+.2f})", **exp}
'''
new = '''        try:   # window search: the pole's flat faces often give depth only at its edges
            from pole_detect import column_depths, find_pole
            self.zed.retrieve_measure(depth_mat, self.sl.MEASURE.DEPTH)
            col = column_depths(depth_mat.get_data(), self.intr["cy"])
            win = getattr(cfg, "POLE_WINDOW_DEG", 4.0)
            det = find_pole(col, self.intr, exp["u"], exp["depth"], window_deg=win,
                            tol_m=cfg.POLE_CHECK_TOL_M)
        except Exception as e:
            return {"ok": False, "why": f"depth read failed: {e}", **exp}
        if not det["found"]:
            return {"ok": False, "why": f"pole not confirmed: {det['why']}", **exp}
        err = det["depth"] - exp["depth"]
        off = det["rel_deg"] - exp["rel_deg"]
        return {"ok": True, "measured": det["depth"], "err": err, "bearing_err_deg": off,
                "why": f"pole at {det['depth']:.2f} m vs predicted {exp['depth']:.2f} m ({err:+.2f}), "
                       f"{off:+.1f} deg off, {det['width_m']:.2f} m wide", **exp}
'''
if "from pole_detect import column_depths, find_pole" in s:
    print("already patched")
elif start_marker in s and end_marker in s:
    i = s.index(start_marker)
    j = s.index(end_marker, i) + len(end_marker)
    open(p, "w").write(s[:i] + new + s[j:])
    print("patched OK")
else:
    print("pattern not found - is this the new studio_flight.py?")
