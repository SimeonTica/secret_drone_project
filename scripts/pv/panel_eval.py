"""Per-panel (per-module) scoring of the PV detector: is the faulty MODULE flagged, regardless of exact box placement?

    python scripts/pv/panel_eval.py --pred outputs/deim_dfine_s_pv_r/pred_e1 [--sets vn_val,vn_test,india_test]

Modules are segmented in the real temperature frame (smooth regions near the panel level, split by the cold gaps
between modules; a hot spot inside a module is a hole that is filled by dilating the module labels).
Each labelled fault and each detection is assigned to the module it covers most (tiny boxes: the module at the centre).
  faulty panel  = a module with >= 1 labelled fault          found = >= 1 detection >= threshold on that module
  false-alarm panel = a module with a detection >= threshold but no labelled fault (detections on ignore regions skipped)
Labels that fall on no module (ground, vegetation, gaps) are counted separately: they cannot be panel faults.
"""
import argparse
import json
import pathlib
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eval_pv import _xyxy, hit  # noqa: E402
from pv_common import PV, panel_ref  # noqa: E402

MANIFESTS = {"vn_val": "vn/val.json", "vn_test": "vn/test.json", "india_test": "india/test.json"}


def module_map(t):
    """Label image: 0 = no module, k = module k (hot spots inside a module filled in)."""
    ref = panel_ref(t); d = t - ref
    s5 = cv2.blur(t, (5, 5)); sd = np.sqrt(np.maximum(cv2.blur(t * t, (5, 5)) - s5 * s5, 0))
    m = ((d > -0.8) & (d < 3.0) & (sd < 0.6)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
    areas = st[1:, cv2.CC_STAT_AREA]
    big = areas[areas >= 150]
    if len(big) == 0:
        return np.zeros(t.shape, np.int32)
    med = np.median(big)
    keep = np.zeros(n, bool); keep[1:] = (areas >= 0.3 * med) & (areas <= 3 * med)
    lab = np.where(keep[lab], lab, 0).astype(np.float32)
    filled = cv2.dilate(lab, np.ones((7, 7), np.uint8))           # fill hot-spot holes and the thin frame lines
    return np.where(lab > 0, lab, filled).astype(np.int32)


def which_module(L, bb):
    x, y, w, h = bb
    H, W = L.shape
    x0, y0, x1, y1 = int(max(x, 0)), int(max(y, 0)), int(min(x + w, W)), int(min(y + h, H))
    if x1 <= x0 or y1 <= y0:
        return 0
    if w * h < 400:                                               # tiny box: the module at / around the centre
        cx, cy = int(min(max(x + w / 2, 0), W - 1)), int(min(max(y + h / 2, 0), H - 1))
        if L[cy, cx]:
            return int(L[cy, cx])
        x0, y0, x1, y1 = max(cx - 4, 0), max(cy - 4, 0), min(cx + 5, W), min(cy + 5, H)
    v = L[y0:y1, x0:x1].ravel(); v = v[v > 0]
    return int(np.bincount(v).argmax()) if len(v) else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="outputs/deim_dfine_s_pv_r/pred_e1")
    ap.add_argument("--sets", default="vn_val,vn_test,india_test")
    ap.add_argument("--thr", default="0.3,0.4,0.5")
    a = ap.parse_args()
    thrs = [float(x) for x in a.thr.split(",")]
    result = {}
    for s in a.sets.split(","):
        coco = json.load(open(PV / "coco" / f"{s}.json", encoding="utf-8"))
        man = {it["id"]: it for it in json.load(open(PV / "clean" / MANIFESTS[s], encoding="utf-8"))}
        preds = defaultdict(list)
        for p in json.load(open(pathlib.Path(a.pred) / f"{s}.json")):
            if p["score"] >= min(thrs):
                preds[p["image_id"]].append(p)
        gt, ign = defaultdict(list), defaultdict(list)
        for x in coco["annotations"]:
            if x["iscrowd"]:
                if x["category_id"] == 1:
                    ign[x["image_id"]].append(_xyxy(x["bbox"]))
            else:
                gt[x["image_id"]].append(x)
        st = {t: Counter() for t in thrs}; off_panel = 0; n_faulty = 0
        for im in coco["images"]:
            it = man[im["item_id"]]
            t = np.load(PV / it["temp"])["temp_c"].astype(np.float32)
            L = module_map(t)
            wx0, wy0, wx1, wy1 = it.get("window") or [0, 0, t.shape[1], t.shape[0]]
            faulty = defaultdict(set)                             # module -> set of labelled classes
            for g in gt[im["id"]]:
                k = which_module(L, g["bbox"])
                if k == 0:
                    off_panel += 1
                else:
                    faulty[k].add(g["category_id"])
            n_faulty += len(faulty)
            for thr in thrs:
                flagged = defaultdict(set)
                for p in preds[im["id"]]:
                    if p["score"] < thr:
                        continue
                    cx, cy = p["bbox"][0] + p["bbox"][2] / 2, p["bbox"][1] + p["bbox"][3] / 2
                    if not (wx0 <= cx <= wx1 and wy0 <= cy <= wy1):
                        continue
                    k = which_module(L, p["bbox"])
                    if k == 0:
                        if not any(hit(_xyxy(p["bbox"]), ib) for ib in ign[im["id"]]):
                            st[thr]["fa_off_panel"] += 1
                        continue
                    flagged[k].add(p["category_id"])
                c = st[thr]
                for k, cls in faulty.items():
                    c["faulty"] += 1
                    c["found"] += k in flagged
                    c["found_same_type"] += bool(cls & flagged.get(k, set()))
                for k in flagged:
                    if k not in faulty:
                        c["fa_panels"] += 1
        n_img = len(coco["images"])
        result[s] = {"frames": n_img, "faulty_panels": n_faulty, "labels_off_panel": off_panel,
                     "by_threshold": {str(t): {"found": round(c["found"] / max(c["faulty"], 1), 3),
                                               "found_same_type": round(c["found_same_type"] / max(c["faulty"], 1), 3),
                                               "fa_panels_per_frame": round(c["fa_panels"] / n_img, 3),
                                               "fa_off_panel_per_frame": round(c["fa_off_panel"] / n_img, 3)}
                                      for t, c in st.items()}}
        r = result[s]
        print(f"\n== {s}: {n_img} frames, {n_faulty} faulty panels, {off_panel} labels not on any panel")
        print("   thr  panels found  (same fault type)  error rate  false-alarm panels/frame  detections off-panel/frame")
        for t, v in r["by_threshold"].items():
            print(f"   {t:4s} {v['found']:10.1%} {v['found_same_type']:14.1%} {1 - v['found']:12.1%} "
                  f"{v['fa_panels_per_frame']:16.2f} {v['fa_off_panel_per_frame']:22.2f}")
    json.dump(result, open(pathlib.Path(a.pred) / "panel_metrics.json", "w"), indent=1)


if __name__ == "__main__":
    main()
