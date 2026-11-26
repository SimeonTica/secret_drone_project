"""Run the stage-2 fault classifier on module crops behind our detector's detections (domain check).

    python scripts/pv/fault_cls_ours.py [--sets vn_test,india_test] [--thr 0.4] [--n 96]

For each detection >= thr, the module it sits on (panel_eval.module_map) is cropped from the degC frame,
normalised like the training crops and classified. Writes outputs/fault_cls/ours_<set>_<k>.jpg sheets
(crop as the classifier sees it + a wider context view) and ours_<set>.json.
"""
import argparse
import json
import pathlib
import random
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fault_cls import CLASSES, H, OUT, W, Net, module_crop, norm_crop, predict  # noqa: E402
from panel_eval import MANIFESTS, module_map, which_module  # noqa: E402
from pv_common import PV  # noqa: E402

DET = ["", "hotspot", "bypass", "module"]


def module_box(L, k, box):
    ys, xs = np.nonzero(L == k)
    x, y, w, h = box
    return int(min(xs.min(), x)), int(min(ys.min(), y)), int(max(xs.max() + 1, x + w)), int(max(ys.max() + 1, y + h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="vn_test,india_test")
    ap.add_argument("--pred", default="outputs/deim_dfine_s_pv_r/pred_e1")
    ap.add_argument("--thr", type=float, default=0.4)
    ap.add_argument("--n", type=int, default=96, help="detections drawn per set for the sheets")
    ap.add_argument("--weights", default="best.pt")
    ap.add_argument("--tag", default="ours")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = Net().to(dev); model.load_state_dict(torch.load(OUT / a.weights, weights_only=True)); model.eval()
    random.seed(0)
    for s in a.sets.split(","):
        coco = json.load(open(PV / "coco" / f"{s}.json", encoding="utf-8"))
        man = {it["id"]: it for it in json.load(open(PV / "clean" / MANIFESTS[s], encoding="utf-8"))}
        imgs = {im["id"]: im for im in coco["images"]}
        P = defaultdict(list)
        for p in json.load(open(pathlib.Path(a.pred) / f"{s}.json")):
            if p["score"] >= a.thr:
                P[p["image_id"]].append(p)
        recs, X, ctx = [], [], []
        for iid, ps in P.items():
            it = man[imgs[iid]["item_id"]]
            t = np.load(PV / it["temp"])["temp_c"].astype(np.float32); L = module_map(t)
            done = set()
            for p in sorted(ps, key=lambda q: -q["score"]):
                k = which_module(L, p["bbox"])
                if not k or k in done:
                    continue
                done.add(k)
                crop = module_crop(t, L, k, p["bbox"]); x0, y0, x1, y1 = module_box(L, k, p["bbox"])
                if min(crop.shape) < 6:
                    continue
                X.append(norm_crop(crop))
                cx0, cy0, cx1, cy1 = max(x0 - 40, 0), max(y0 - 40, 0), min(x1 + 40, t.shape[1]), min(y1 + 40, t.shape[0])
                ctx.append((t[cy0:cy1, cx0:cx1].copy(), (x0 - cx0, y0 - cy0, x1 - cx0, y1 - cy0)))
                recs.append({"item": it["id"], "det": DET[p["category_id"]], "score": round(p["score"], 2),
                             "module_box": [int(x0), int(y0), int(x1), int(y1)]})
        prob = predict(model, np.stack(X), dev)
        for r, pr in zip(recs, prob):
            o = np.argsort(-pr)[:2]
            r["cls"], r["p"], r["cls2"], r["p2"] = CLASSES[o[0]], round(float(pr[o[0]]), 2), CLASSES[o[1]], round(float(pr[o[1]]), 2)
        json.dump(recs, open(OUT / f"{a.tag}_{s}.json", "w"), indent=0)
        print(f"\n== {s}: {len(recs)} flagged modules")
        for d in ("hotspot", "bypass", "module"):
            c = Counter(r["cls"] for r in recs if r["det"] == d)
            if c:
                print(f"   detector {d:8s} -> " + ", ".join(f"{k} {v}" for k, v in c.most_common()))
        # sheets: sample, grouped by predicted class
        pick = sorted(random.sample(range(len(recs)), min(a.n, len(recs))), key=lambda i: (recs[i]["cls"], -recs[i]["p"]))
        tiles = []
        for i in pick:
            r = recs[i]
            cl = cv2.applyColorMap((cv2.resize(X[i], (W * 3, H * 3), interpolation=cv2.INTER_NEAREST) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
            c, (bx0, by0, bx1, by1) = ctx[i]
            lo, hi = np.percentile(c, 2), np.percentile(c, 99.8)
            cc = cv2.applyColorMap(np.clip((c - lo) / (hi - lo + 1e-6) * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
            f = 192 / max(cc.shape[:2]); cc = cv2.resize(cc, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
            cv2.rectangle(cc, (int(bx0 * f), int(by0 * f)), (int(bx1 * f), int(by1 * f)), (255, 255, 0), 1)
            tile = np.zeros((230, 330, 3), np.uint8)
            tile[30:30 + cl.shape[0], 4:4 + cl.shape[1]] = cl
            tile[30:30 + cc.shape[0], 132:132 + cc.shape[1]] = cc
            cv2.putText(tile, f"{len(tiles)} {r['cls']} {r['p']:.2f}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            cv2.putText(tile, f"det {r['det']} {r['score']:.2f} | 2nd {r['cls2']} {r['p2']:.2f}", (4, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 255, 255), 1)
            tiles.append(tile)
        for j in range(0, len(tiles), 16):
            ch = tiles[j:j + 16]
            while len(ch) < 16:
                ch.append(np.zeros_like(tiles[0]))
            cv2.imwrite(str(OUT / f"{a.tag}_{s}_{j // 16 + 1}.jpg"), np.vstack([np.hstack(ch[q:q + 4]) for q in range(0, 16, 4)]),
                        [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == "__main__":
    main()
