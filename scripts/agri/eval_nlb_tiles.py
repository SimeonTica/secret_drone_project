"""Score symptom-classifier checkpoints on real maize NLB drone tiles (scripts/agri/nlb_drone_tiles.py, test split).
Predictions are restricted to maize classes (crop known). Reports per checkpoint:
  nlb_recall      share of lesion tiles called northern_leaf_blight
  sick_recall     share of lesion tiles called anything but healthy (what the field alert needs)
  healthy_recall  share of lesion-free tiles called healthy
  and what lesion / healthy tiles are mistaken for.

Usage: python scripts/agri/eval_nlb_tiles.py outputs/symptoms/convnext/epoch_*.pth [--tiles data/agri/nlb_tiles]
"""
import argparse
import collections
import csv
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
import train_symptoms as T  # noqa: E402


def score(ck_path, rows, tiles, dev):
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    classes = ck["classes"]
    m = T.timm.create_model(ck["arch"], pretrained=False, num_classes=len(classes), **({"img_size": 224} if "dinov2" in ck["arch"] else {}))
    m.load_state_dict(ck["model"])
    m = m.to(dev).eval()
    maize = torch.tensor([c.startswith("maize__") for c in classes], device=dev)
    ds = T.Photos(tiles, [{"file": r["file"], "class": "maize__healthy"} for r in rows], classes, 224, False)
    dl = torch.utils.data.DataLoader(ds, batch_size=64, num_workers=0)
    preds = []
    with torch.no_grad():
        for x, _ in dl:
            logits = m(x.to(dev)).float().masked_fill(~maize, -1e9)
            preds += [classes[i].split("__")[1] for i in logits.argmax(1).tolist()]
    conf = collections.Counter((r["label"], p) for r, p in zip(rows, preds))
    n = collections.Counter(r["label"] for r in rows)
    out = {"nlb_recall": conf["nlb", "northern_leaf_blight"] / n["nlb"],
           "sick_recall": 1 - conf["nlb", "healthy"] / n["nlb"],
           "healthy_recall": conf["healthy", "healthy"] / n["healthy"]}
    out = {k: round(v, 3) for k, v in out.items()}
    out["confusion"] = {f"{t}->{p}": c for (t, p), c in conf.most_common()}
    return out


def main(a):
    rows = [r for r in csv.DictReader(open(os.path.join(a.tiles, "index.csv"))) if r["split"] == "test"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = {}
    for ck in a.checkpoints:
        res[ck] = score(ck, rows, a.tiles, dev)
        r = res[ck]
        print(f"{ck}: nlb {r['nlb_recall']:.3f}  sick {r['sick_recall']:.3f}  healthy {r['healthy_recall']:.3f}  | "
              + ", ".join(f"{k} {v}" for k, v in list(r["confusion"].items())[:6]), flush=True)
    if a.save:
        json.dump(res, open(a.save, "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--tiles", default="data/agri/nlb_tiles")
    p.add_argument("--save", default="")
    main(p.parse_args())
