#!/usr/bin/env python3
"""Set the pole center in maps/studio_fence.json by hand (backup kept).
    ./run set_pole 4.66 -0.05
"""
import json, shutil, sys, time
from core import studio_config as cfg
x, y = float(sys.argv[1]), float(sys.argv[2])
bak = cfg.FENCE_FILE.replace(".json", time.strftime("_%Y%m%d_%H%M%S.json"))
shutil.copy2(cfg.FENCE_FILE, bak)
d = json.load(open(cfg.FENCE_FILE))
d.setdefault("pole_touch_taught", d["pole"])
print(f"pole: ({d['pole'][0]:+.3f}, {d['pole'][1]:+.3f}) -> ({x:+.3f}, {y:+.3f})   backup: {bak}")
d["pole"] = [x, y]
json.dump(d, open(cfg.FENCE_FILE, "w"), indent=2)