"""Domain-adapt the stage-2 fault classifier with module crops from OUR labelled thermal frames.

    python scripts/pv/fault_cls_ourdata.py build            # crops -> outputs/fault_cls/ourcrops_{train,val,test}.npz
    python scripts/pv/fault_cls_ourdata.py finetune [--epochs 20]
    python scripts/pv/fault_cls_ourdata.py test [--weights ft_best.pt]

Labels per module (panel_eval.module_map) from the human labels:
  module label -> offline_module | bypass -> diode (>= 2 separate bypass boxes -> multi_diode)
  hotspot -> cell, or multi_cell when >= 2 separate hot blobs (> 2 degC above the local median) are in the module
  normal  -> no label / ignore on or near the module and nothing > 1 degC above the local median (<= 3 per frame)
Splits: train = vn_train + india_train, val = vn_val, test = vn_test + india_test.
"""
import argparse
import json
import pathlib
import sys
from collections import Counter

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eval_pv import _xyxy, hit  # noqa: E402
from export_coco import local_median  # noqa: E402
from fault_cls import CLASSES, OUT, Net, augment, load, module_crop, norm_crop, predict, report  # noqa: E402
from panel_eval import module_map, which_module  # noqa: E402
from pv_common import PV, panel_temp  # noqa: E402

SPLITS = {"train": [("vn_train", "vn/train.json"), ("india_train", "india/train.json")],
          "val": [("vn_val", "vn/val.json")],
          "test": [("vn_test", "vn/test.json"), ("india_test", "india/test.json")]}


def separate(boxes):
    """number of boxes that do not overlap each other"""
    keep = []
    for b in boxes:
        if not any(hit(_xyxy(b), _xyxy(c)) for c in keep):
            keep.append(b)
    return len(keep)


def build():
    rng = np.random.default_rng(0)
    for split, sets in SPLITS.items():
        X, y, src = [], [], []
        for cname, mname in sets:
            coco = json.load(open(PV / "coco" / f"{cname}.json", encoding="utf-8"))
            man = {it["id"]: it for it in json.load(open(PV / "clean" / mname, encoding="utf-8"))}
            ann, ign = {}, {}
            for a in coco["annotations"]:
                (ign if a["iscrowd"] else ann).setdefault(a["image_id"], []).append(a)
            for n_im, im in enumerate(coco["images"]):
                it = man[im["item_id"]]
                t = np.load(PV / it["temp"])["temp_c"].astype(np.float32)
                L = module_map(t)
                if not L.any():
                    continue
                E = t - local_median(t, panel_temp(t))
                wx0, wy0, wx1, wy1 = it.get("window") or [0, 0, t.shape[1], t.shape[0]]
                mods = {}
                for a in ann.get(im["id"], []):
                    k = which_module(L, a["bbox"])
                    if k:
                        mods.setdefault(k, []).append(a)
                bad = {which_module(L, a["bbox"]) for a in ign.get(im["id"], [])}
                for k, labs in mods.items():
                    if k in bad:
                        continue
                    cats = {a["category_id"] for a in labs}
                    box = labs[0]["bbox"] if len(labs) == 1 else None
                    if 3 in cats:
                        c = "offline_module"
                    elif 2 in cats:
                        c = "multi_diode" if separate([a["bbox"] for a in labs if a["category_id"] == 2]) >= 2 else "diode"
                    else:
                        m = cv2.dilate((L == k).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
                        nb, _, st, _ = cv2.connectedComponentsWithStats(((E > 2.0) & m).astype(np.uint8))
                        blobs = int((st[1:, cv2.CC_STAT_AREA] >= 2).sum())
                        c = "multi_cell" if blobs >= 2 else "cell"
                    crop = module_crop(t, L, k, box)
                    if min(crop.shape) >= 6:
                        X.append(norm_crop(crop)); y.append(CLASSES.index(c)); src.append(cname)
                # normal modules
                labelled = set(mods) | bad
                cand = []
                for k in np.unique(L)[1:]:
                    if k in labelled:
                        continue
                    ys, xs = np.nonzero(L == k)
                    if not (wx0 <= xs.mean() <= wx1 and wy0 <= ys.mean() <= wy1):
                        continue
                    m = cv2.dilate((L == k).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
                    if E[m].max() < 1.0:
                        cand.append(k)
                for k in rng.permutation(cand)[:3]:
                    crop = module_crop(t, L, int(k))
                    if min(crop.shape) >= 6:
                        X.append(norm_crop(crop)); y.append(0); src.append(cname)
                if n_im % 200 == 0:
                    print(f"  {cname} {n_im}/{len(coco['images'])}", flush=True)
        np.savez_compressed(OUT / f"ourcrops_{split}.npz", X=np.stack(X), y=np.array(y), src=np.array(src))
        print(split, Counter(CLASSES[i] for i in y))


def ours(split):
    d = np.load(OUT / f"ourcrops_{split}.npz")
    return d["X"], d["y"], d["src"]


def macro_f1(pred, y):
    f = []
    for k in np.unique(y):
        rec = np.mean(pred[y == k] == k); prec = np.mean(y[pred == k] == k) if (pred == k).any() else 0
        f.append(2 * rec * prec / (rec + prec + 1e-9))
    return float(np.mean(f))


def finetune(epochs, bs=256, our_weight=3.0):
    dev = "cuda"
    torch.manual_seed(0)
    Xr, yr, _ = load("train"); Xo, yo, _ = ours("train")
    Xvr, yvr, _ = load("val"); Xvo, yvo, _ = ours("val")
    X = np.concatenate([Xr, Xo]); y = np.concatenate([yr, yo])
    is_ours = np.r_[np.zeros(len(yr)), np.ones(len(yo))]
    cnt = np.bincount(y, minlength=len(CLASSES)).astype(np.float64)
    w = (1 / np.sqrt(cnt))[y] * np.where(is_ours > 0, our_weight, 1.0)
    print("ours train", Counter(CLASSES[i] for i in yo))
    model = Net().to(dev); model.load_state_dict(torch.load(OUT / "best.pt", weights_only=True))
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=5e-4)
    steps = epochs * (len(y) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.1)
    Xg, yg, ws = torch.from_numpy(X)[:, None].to(dev), torch.from_numpy(y).to(dev), torch.from_numpy(w)
    best = -1
    for ep in range(epochs):
        model.train()
        idx = torch.multinomial(ws, len(y), replacement=True).to(dev)
        for i in range(0, len(idx) - bs + 1, bs):
            b = idx[i:i + bs]
            loss = F.cross_entropy(model(augment(Xg[b])), yg[b], label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        fo = macro_f1(predict(model, Xvo, dev, tta=False).argmax(1), yvo)
        fr = macro_f1(predict(model, Xvr, dev, tta=False).argmax(1), yvr)
        print(f"epoch {ep:2d} loss {loss.item():.3f}  ours val macroF1 {fo:.3f}  raptor+suas val macroF1 {fr:.3f}", flush=True)
        torch.save(model.state_dict(), OUT / f"ft_ep{ep:02d}.pt")
        if fo + fr > best:
            best = fo + fr; torch.save(model.state_dict(), OUT / "ft_best.pt")


def test(weights):
    dev = "cuda"
    model = Net().to(dev); model.load_state_dict(torch.load(OUT / weights, weights_only=True))
    txt = []
    for name, (X, y, s) in {"OUR test (vn_test + india_test labels)": ours("test"),
                            "OUR val (vn_val)": ours("val"),
                            "Raptor+sUAS test": load("test")}.items():
        if "Raptor" in name:
            txt.append(report(predict(model, X, dev), y, s, name))
        else:
            p = predict(model, X, dev)
            txt.append(report(p, y, np.where(np.char.startswith(s.astype(str), "vn"), "raptor", "suas"),
                              name + "  [first split = Vietnam, second = India]"))
    open(OUT / f"test_report_{weights.replace('.pt', '')}.txt", "w").write("\n\n".join(txt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "finetune", "test"])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--weights", default="ft_best.pt")
    a = ap.parse_args()
    if a.mode == "build":
        build()
    elif a.mode == "finetune":
        finetune(a.epochs)
    else:
        test(a.weights)


if __name__ == "__main__":
    main()
