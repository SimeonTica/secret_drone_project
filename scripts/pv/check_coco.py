"""Sanity checks of the exported PV COCO sets (data/pv/coco) before training.

    python scripts/pv/check_coco.py

Per set: images exist and match width/height, unique ids, categories 1-3, boxes inside the image, tiny boxes,
duplicate boxes, labels that collide with ignore regions, box sizes. Across sets: no item and no identical image
in two sets (train vs val/test leakage). Exits with code 1 if a hard error is found.
"""
import collections
import hashlib
import json
import pathlib
import sys

import cv2
import numpy as np

COCO = pathlib.Path(__file__).resolve().parents[2] / "data" / "pv" / "coco"
SETS = ["vn_train", "india_train", "vn_val", "vn_test", "india_test", "brazil_unlabelled"]


def iou(a, b):
    ax1, ay1, bx1, by1 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax1, bx1) - max(a[0], b[0])); ih = max(0, min(ay1, by1) - max(a[1], b[1]))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def main():
    errors, items, hashes = [], {}, {}
    for s in SETS:
        p = COCO / f"{s}.json"
        if not p.exists():
            print(f"-- {s}: missing"); continue
        c = json.load(open(p, encoding="utf-8"))
        ims = {im["id"]: im for im in c["images"]}
        if len(ims) != len(c["images"]):
            errors.append(f"{s}: duplicate image ids")
        if len({a["id"] for a in c["annotations"]}) != len(c["annotations"]):
            errors.append(f"{s}: duplicate annotation ids")
        bad_size = 0
        for im in c["images"]:
            f = COCO / im["file_name"]
            a = cv2.imread(str(f))
            if a is None:
                errors.append(f"{s}: unreadable {im['file_name']}"); continue
            if a.shape[:2] != (im["height"], im["width"]):
                bad_size += 1
            h = hashlib.md5(a.tobytes()).hexdigest()
            if h in hashes and hashes[h][0] != s:
                errors.append(f"identical image in {hashes[h][0]} and {s}: {im['item_id']}")
            hashes[h] = (s, im["item_id"])
            if im["item_id"] in items and items[im["item_id"]] != s:
                errors.append(f"item {im['item_id']} in {items[im['item_id']]} and {s}")
            items[im["item_id"]] = s
        if bad_size:
            errors.append(f"{s}: {bad_size} images whose size differs from the json")
        gt = collections.defaultdict(list); ign = collections.defaultdict(list)
        out_of_img = tiny = 0
        for a in c["annotations"]:
            if a["image_id"] not in ims:
                errors.append(f"{s}: annotation {a['id']} for missing image"); continue
            if a["category_id"] not in (1, 2, 3):
                errors.append(f"{s}: bad category {a['category_id']}")
            im = ims[a["image_id"]]; x, y, w, h = a["bbox"]
            if x < 0 or y < 0 or x + w > im["width"] + 0.01 or y + h > im["height"] + 0.01 or w <= 0 or h <= 0:
                out_of_img += 1
            if a["iscrowd"]:
                if a["category_id"] == 1:
                    ign[a["image_id"]].append(a["bbox"])
            else:
                gt[a["image_id"]].append((a["category_id"], a["bbox"]))
                tiny += min(w, h) < 3
        if out_of_img:
            errors.append(f"{s}: {out_of_img} boxes outside the image or empty")
        dup = collide = 0
        for iid, g in gt.items():
            for i in range(len(g)):
                for j in range(i + 1, len(g)):
                    dup += g[i][0] == g[j][0] and iou(g[i][1], g[j][1]) > 0.8
                for b in ign.get(iid, []):
                    collide += iou(g[i][1], b) > 0.5
        n_gt = sum(len(v) for v in gt.values())
        cls = collections.Counter(c_ for v in gt.values() for c_, _ in v)
        sizes = np.array([min(b[2], b[3]) for v in gt.values() for _, b in v]) if n_gt else np.array([0])
        print(f"-- {s}: {len(ims)} images, {n_gt} boxes {dict(sorted(cls.items()))}, "
              f"{len(ims) - len(gt)} without boxes, {sum(len(v) for v in ign.values())} ignore regions")
        print(f"   box short side px: p5 {np.percentile(sizes, 5):.0f} median {np.median(sizes):.0f} p95 {np.percentile(sizes, 95):.0f}"
              f" | tiny(<3px) {tiny} | near-duplicate boxes {dup} | labels covered by an ignore region {collide}")
    print()
    if errors:
        print("ERRORS:"); [print("  ", e) for e in errors[:40]]
        sys.exit(1)
    print("no hard errors")


if __name__ == "__main__":
    main()
