"""Real thermal crops + numbers for the sample (demo) inspection reports.

    python scripts/pv/sample_report_assets.py candidates [--thr 0.5]      # contact sheet of candidates
    python scripts/pv/sample_report_assets.py export --pick 3,17,25,...    # PNGs + facts.json for the picked ones

Every detection >= thr on vn_test: detector class + score, stage-2 class (ft_best.pt), Tmax inside the box,
reference = local panel temperature (pv_common.panel_ref) at the box, dT = Tmax - Tref.
Images are from the Vietnam UAVPV dataset (CC BY 4.0, Zenodo 10.5281/zenodo.23940940).
"""
import argparse
import json
import pathlib
import sys
from collections import defaultdict

import cv2
import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fault_cls import CLASSES, OUT as CLS_OUT, Net, module_crop, norm_crop, predict  # noqa: E402
from panel_eval import MANIFESTS, module_map, which_module  # noqa: E402
from pv_common import PV, panel_ref  # noqa: E402

OUT = pathlib.Path("outputs/sample_report")
DET = ["", "hotspot", "bypass", "module"]


def collect(thr):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = Net().to(dev); model.load_state_dict(torch.load(CLS_OUT / "ft_best.pt", weights_only=True)); model.eval()
    coco = json.load(open(PV / "coco" / "vn_test.json", encoding="utf-8"))
    man = {it["id"]: it for it in json.load(open(PV / "clean" / MANIFESTS["vn_test"], encoding="utf-8"))}
    imgs = {im["id"]: im for im in coco["images"]}
    P = defaultdict(list)
    for p in json.load(open("outputs/deim_dfine_s_pv_r/pred_e1/vn_test.json")):
        if p["score"] >= thr:
            P[p["image_id"]].append(p)
    recs, X = [], []
    for iid, ps in sorted(P.items()):
        it = man[imgs[iid]["item_id"]]
        t = np.load(PV / it["temp"])["temp_c"].astype(np.float32)
        L = module_map(t); ref = panel_ref(t)
        done = set()
        for p in sorted(ps, key=lambda q: -q["score"]):
            k = which_module(L, p["bbox"])
            if not k or k in done:
                continue
            done.add(k)
            x, y, w, h = [int(round(v)) for v in p["bbox"]]
            box = t[max(y, 0):y + max(h, 1), max(x, 0):x + max(w, 1)]
            crop = module_crop(t, L, k, p["bbox"])
            if box.size == 0 or min(crop.shape) < 6:
                continue
            yy, xx = np.unravel_index(np.argmax(box), box.shape)
            tmax = float(box.max()); tref = float(ref[min(y + yy, t.shape[0] - 1), min(x + xx, t.shape[1] - 1)])
            X.append(norm_crop(crop))
            recs.append({"item": it["id"], "temp": it["temp"], "file": it["file"], "flight": it["flight"],
                         "det": DET[p["category_id"]], "score": round(p["score"], 2), "bbox": [x, y, w, h],
                         "tmax": round(tmax, 1), "tref": round(tref, 1), "dt": round(tmax - tref, 1)})
    prob = predict(model, np.stack(X), dev)
    for r, pr in zip(recs, prob):
        r["cls"], r["p"] = CLASSES[int(pr.argmax())], round(float(pr.max()), 2)
    return recs


def colour(t, lo, hi):
    u = np.clip((t - lo) / (hi - lo + 1e-6) * 255, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(u, cv2.COLORMAP_INFERNO)


def views(r, pad=70, size=420):
    t = np.load(PV / r["temp"])["temp_c"].astype(np.float32)
    x, y, w, h = r["bbox"]
    lo, hi = r["tref"] - 4, max(r["tmax"], r["tref"] + 6)
    full = colour(t, lo, hi)
    cv2.rectangle(full, (x - 3, y - 3), (x + w + 3, y + h + 3), (255, 255, 0), 2)
    cx0, cy0 = max(x - pad, 0), max(y - pad, 0)
    cx1, cy1 = min(x + w + pad, t.shape[1]), min(y + h + pad, t.shape[0])
    c = colour(t[cy0:cy1, cx0:cx1], lo, hi)
    f = size / max(c.shape[:2]); c = cv2.resize(c, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    cv2.rectangle(c, (int((x - cx0) * f) - 4, int((y - cy0) * f) - 4), (int((x - cx0 + w) * f) + 4, int((y - cy0 + h) * f) + 4), (255, 255, 0), 2)
    return full, c, (lo, hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["candidates", "export"])
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--pick", default="")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "candidates.json"
    if a.mode == "candidates":
        recs = collect(a.thr)
        json.dump(recs, open(cache, "w"), indent=0)
        # keep the clear ones: detector and classifier agree on the family
        fam = {"hotspot": {"cell", "multi_cell"}, "bypass": {"diode", "multi_diode"}, "module": {"offline_module"}}
        keep = [i for i, r in enumerate(recs) if r["cls"] in fam[r["det"]]]
        print(len(recs), "detections,", len(keep), "where detector and classifier agree")
        tiles = []
        for i in keep[:200]:
            r = recs[i]
            _, c, _ = views(r, size=200)
            tile = np.zeros((236, 210, 3), np.uint8); tile[34:34 + c.shape[0], 5:5 + c.shape[1]] = c
            cv2.putText(tile, f"#{i} {r['det']} {r['score']:.2f}", (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            cv2.putText(tile, f"{r['cls']} dT {r['dt']} Tmax {r['tmax']}", (4, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 255, 255), 1)
            tiles.append(tile)
        for j in range(0, len(tiles), 30):
            ch = tiles[j:j + 30]
            while len(ch) < 30:
                ch.append(np.zeros_like(tiles[0]))
            cv2.imwrite(str(OUT / f"cand_{j // 30 + 1}.jpg"), np.vstack([np.hstack(ch[q:q + 6]) for q in range(0, 30, 6)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    else:
        recs = json.load(open(cache))
        facts = []
        for n, i in enumerate(int(v) for v in a.pick.split(",")):
            r = dict(recs[i]); full, c, (lo, hi) = views(r)
            cv2.imwrite(str(OUT / f"f{n + 1:02d}_crop.png"), c); cv2.imwrite(str(OUT / f"f{n + 1:02d}_full.png"), full)
            r["scale"] = [round(lo, 1), round(hi, 1)]; r["n"] = n + 1; facts.append(r)
        json.dump(facts, open(OUT / "facts.json", "w"), indent=1)
        print(json.dumps([{k: f[k] for k in ("n", "det", "cls", "score", "tmax", "tref", "dt", "file")} for f in facts], indent=0))


if __name__ == "__main__":
    main()
