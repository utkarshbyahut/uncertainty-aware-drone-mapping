#!/usr/bin/env python3
"""Detection recorder, used by det_bench.py on every saved picture.

Per run folder (snapshots/det_<time>/):
  masks.json        every saved image: its boxes + a coarse 0/1 grid mask
                    (1 = cell covered by a detection box). Grid is GRID_W x GRID_H
                    cells over the full image (default 32 x 18 -> 40 px cells at 1280x720).
  crops/            a small crop around every detection (for the contact sheet)
  contact_dets.jpg  ONE image tiling all detection crops, labelled conf / distance
  contact_miss.jpg  ONE image tiling thumbnails of frames where nothing was detected

Rebuild the sheets for an old run:   python3 det_record.py snapshots/det_20261121_200244
"""
import json
import os
import sys

try:
    import cv2
    import numpy as np
except Exception:          # still usable for masks without OpenCV
    cv2 = None
    np = None

GRID_W, GRID_H = 32, 18
CROP_PX = 128
MAX_TILES = 96


def grid_mask(boxes, img_w, img_h, gw=GRID_W, gh=GRID_H):
    """List of gh strings, each gw chars of '0'/'1'. A cell is 1 if any box overlaps it."""
    rows = [["0"] * gw for _ in range(gh)]
    cw, ch = img_w / gw, img_h / gh
    for b in boxes:
        x0, y0, x1, y1 = b["xyxy"]
        c0, c1 = max(0, int(x0 // cw)), min(gw - 1, int((x1 - 1e-6) // cw))
        r0, r1 = max(0, int(y0 // ch)), min(gh - 1, int((y1 - 1e-6) // ch))
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                rows[r][c] = "1"
    return ["".join(r) for r in rows]


class Recorder:
    def __init__(self, run_dir, model_name, imgsz):
        self.run_dir = run_dir
        self.crop_dir = os.path.join(run_dir, "crops")
        os.makedirs(self.crop_dir, exist_ok=True)
        self.jsonl = open(os.path.join(run_dir, "masks.jsonl"), "a")
        self.model_name, self.imgsz = model_name, imgsz
        self.img_w = self.img_h = None
        self.n_crops = 0

    def record(self, name, kind, t, raw_img, dets, track_fps, infer_ms):
        """Call once per saved picture. raw_img = the un-annotated frame (BGR)."""
        h, w = raw_img.shape[:2]
        self.img_w, self.img_h = w, h
        entry = {
            "image": name, "t": round(t, 2), "kind": kind, "track_fps": track_fps, "infer_ms": round(infer_ms),
            "boxes": [{"xyxy": [round(v) for v in d["xyxy"]], "conf": round(d["conf"], 3), "cls": d["cls"],
                       "depth_m": (round(d["depth"], 2) if d["depth"] == d["depth"] else None)} for d in dets],
            "mask": grid_mask(dets, w, h),
        }
        self.jsonl.write(json.dumps(entry) + "\n")
        self.jsonl.flush()
        if cv2 is None:
            return
        if kind == "det":
            for i, d in enumerate(dets):
                x0, y0, x1, y1 = d["xyxy"]
                bw, bh = x1 - x0, y1 - y0
                m = 0.3 * max(bw, bh)                    # some context around the box
                a, b = int(max(0, y0 - m)), int(min(h, y1 + m))
                c, e = int(max(0, x0 - m)), int(min(w, x1 + m))
                crop = raw_img[a:b, c:e]
                if crop.size == 0:
                    continue
                self.n_crops += 1
                fn = f"{os.path.splitext(name)[0]}_{i}.jpg"
                cv2.imwrite(os.path.join(self.crop_dir, fn), crop)
                with open(os.path.join(self.crop_dir, "labels.jsonl"), "a") as fh:
                    fh.write(json.dumps({"crop": fn, "conf": round(d["conf"], 2),
                                         "depth_m": (round(d["depth"], 2) if d["depth"] == d["depth"] else None),
                                         "box_px": [round(bw), round(bh)]}) + "\n")
        else:
            thumb = cv2.resize(raw_img, (320, 180))
            cv2.imwrite(os.path.join(self.crop_dir, f"miss_{os.path.splitext(name)[0]}.jpg"), thumb)

    def close(self):
        try:
            self.jsonl.close()
        except Exception:
            pass
        finish(self.run_dir, self.model_name, self.imgsz, self.img_w, self.img_h)


def finish(run_dir, model_name=None, imgsz=None, img_w=None, img_h=None):
    """masks.jsonl -> masks.json, and build the contact sheets."""
    entries = []
    path = os.path.join(run_dir, "masks.jsonl")
    if os.path.exists(path):
        with open(path) as fh:
            entries = [json.loads(l) for l in fh if l.strip()]
    out = {"model": model_name, "imgsz": imgsz, "image_w": img_w, "image_h": img_h,
           "grid": [GRID_W, GRID_H],
           "cell_px": ([img_w / GRID_W, img_h / GRID_H] if img_w else None),
           "how_to_read": "mask = list of rows top->bottom; each char is one cell left->right; 1 = inside a detection box",
           "images": entries}
    with open(os.path.join(run_dir, "masks.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    sheets = build_sheets(run_dir)
    return sheets


def _tile(images, labels, tile, cols):
    rows = (len(images) + cols - 1) // cols
    th, tw = tile
    sheet = np.full((rows * (th + 22), cols * tw, 3), 30, dtype=np.uint8)
    for i, (im, lab) in enumerate(zip(images, labels)):
        r, c = divmod(i, cols)
        y, x = r * (th + 22), c * tw
        sheet[y:y + th, x:x + tw] = cv2.resize(im, (tw, th))
        cv2.putText(sheet, lab, (x + 3, y + th + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return sheet


def build_sheets(run_dir):
    if cv2 is None:
        return []
    crop_dir = os.path.join(run_dir, "crops")
    made = []
    labels_path = os.path.join(crop_dir, "labels.jsonl")
    if os.path.exists(labels_path):
        with open(labels_path) as fh:
            labs = [json.loads(l) for l in fh if l.strip()]
        if len(labs) > MAX_TILES:                       # spread evenly over the run
            step = len(labs) / MAX_TILES
            labs = [labs[int(i * step)] for i in range(MAX_TILES)]
        ims, txt = [], []
        for L in labs:
            im = cv2.imread(os.path.join(crop_dir, L["crop"]))
            if im is None:
                continue
            ims.append(im)
            d = f"{L['depth_m']:.1f}m" if L["depth_m"] is not None else "?m"
            txt.append(f"{L['conf']:.2f} {d} {L['box_px'][0]}px")
        if ims:
            p = os.path.join(run_dir, "contact_dets.jpg")
            cv2.imwrite(p, _tile(ims, txt, (CROP_PX, CROP_PX), 12))
            made.append(p)
    misses = sorted(f for f in os.listdir(crop_dir) if f.startswith("miss_")) if os.path.isdir(crop_dir) else []
    if misses:
        if len(misses) > 24:
            step = len(misses) / 24
            misses = [misses[int(i * step)] for i in range(24)]
        ims = [cv2.imread(os.path.join(crop_dir, f)) for f in misses]
        ims = [im for im in ims if im is not None]
        if ims:
            p = os.path.join(run_dir, "contact_miss.jpg")
            cv2.imwrite(p, _tile(ims, [f[5:-4] for f in misses[:len(ims)]], (180, 320), 4))
            made.append(p)
    return made


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for d in sys.argv[1:]:
        print(d, "->", finish(d) or "no sheets (no crops or no OpenCV)")
