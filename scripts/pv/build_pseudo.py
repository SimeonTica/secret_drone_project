"""Pseudo-labels for the unlabelled PV training frames from the current detector (data/pv/pool_all).

    python scripts/pv/build_pseudo.py            -> data/pv/clean/pseudo/train.json  (then export_coco.py --sets pseudo_train)

Per frame (detections from pool_all/pred/pool_all_coco.json, model deim_dfine_s_pv_5e e4):
  - box   : score >= THR[source] (Vietnam 0.5, India 0.3, Brazil / Colombia 0.4); overlapping detections merged
            (IoU > 0.5, highest score wins, class-agnostic)
  - ignore: 0.15 <= score < THR (uncertain: maybe a fault, maybe not)
  - ignore: physics hot spots (>= 2 degC above the panel level) that no box or ignore covers. A real fault the model
            missed is then not taught as "no fault" (the same rule build_clean.py uses for the India labels).
  Ignore regions are inpainted in training (export_coco.py inpaint=True), so they are neither positive nor negative.
Frames without any box are negatives (fault-free panels). Every item carries the flag "pseudo".
"""
import json
import pathlib
import sys
from collections import Counter

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pv_common import PV, hot_spots  # noqa: E402

THR = {"vn": 0.5, "india": 0.6, "brazil": 0.4, "alfaro": 0.4}   # India 0.3 failed the Opus check (11 of 12 rejected, 2026-11-17)
LOW = 0.15
NAMES = ["hotspot", "bypass", "module"]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0


def near(x, y, boxes, pad=6):
    return any(b[0] - pad <= x <= b[2] + pad and b[1] - pad <= y <= b[3] + pad for b in boxes)


def poly(b):
    return [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]


def main():
    pool = PV / "pool_all"
    frames = json.load(open(pool / "frames.json", encoding="utf-8"))
    preds = json.load(open(pool / "pred" / "pool_all_coco.json", encoding="utf-8"))
    by = {}
    for p in preds:
        by.setdefault(p["image_id"], []).append(p)
    items, st = [], Counter()
    for k, fr in enumerate(frames):
        thr = THR[fr["src"]]
        dets = sorted(by.get(k + 1, []), key=lambda d: -d["score"])
        keep = []                                              # (box, cls, score)
        for d in dets:
            if d["score"] < LOW:
                continue
            b = [d["bbox"][0], d["bbox"][1], d["bbox"][0] + d["bbox"][2], d["bbox"][1] + d["bbox"][3]]
            if any(iou(b, kb) > 0.5 for kb, _, _ in keep):
                continue
            keep.append((b, d["category_id"] - 1, d["score"]))
        boxes = [(b, c, s) for b, c, s in keep if s >= thr]
        unsure = [b for b, c, s in keep if s < thr]
        ignore = [{"poly": poly(b), "reason": "pseudo_low_score"} for b in unsure]
        t = np.load(PV / fr["temp"])["temp_c"].astype(np.float32)
        covered = [b for b, _, _ in boxes] + unsure
        for x, y, dd, area in hot_spots(t, min_dt=2.0):
            if not near(x, y, covered):
                r = max(8, int(np.sqrt(area)) + 6)
                ignore.append({"poly": poly([x - r, y - r, x + r, y + r]), "reason": f"pseudo_unconfirmed_hot_spot_dT{dd:.0f}"})
                st["physics_ignores"] += 1
        items.append({"dataset": "pseudo", "id": fr["id"], "src": fr["src"], "temp": fr["temp"],
                      "window": [0, 0, t.shape[1], t.shape[0]],
                      "boxes": [{"cls": c, "cls_orig": f"pseudo_{s:.2f}", "poly": poly(b), "dt": None} for b, c, s in boxes],
                      "ignore": ignore, "negative": not boxes, "flags": ["pseudo"]})
        st["frames"] += 1; st["negatives"] += not boxes; st["low_score_ignores"] += len(unsure)
        for _, c, _ in boxes:
            st[NAMES[c]] += 1
        st[f"{fr['src']}_boxes"] += len(boxes)
        if k % 2000 == 0:
            print(f"  {k}/{len(frames)}", flush=True)
    out = PV / "clean" / "pseudo"; out.mkdir(parents=True, exist_ok=True)
    json.dump(items, open(out / "train.json", "w", encoding="utf-8"))
    print(f"{len(items)} pseudo-labelled frames -> {out / 'train.json'}")
    print(dict(st))


if __name__ == "__main__":
    main()
