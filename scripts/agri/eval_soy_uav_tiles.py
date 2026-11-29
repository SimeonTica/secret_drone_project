"""Score symptom-classifier checkpoints on the soybean UAV near-domain photos as tiles, the way our drone pipeline sees a
field: each 2048 x 1152 frame (hundreds of leaflets) is cut into non-overlapping --tile px squares at native
resolution, every tile goes through the model, predictions restricted to soybean classes (crop known).
128 px holds a few leaflets, the field of view of the training close-ups (user 2026-11-28); 576 px still held dozens.
The frames are video frames (4 videos), so --every N scores every Nth one.

Labels are per photo, so a single tile may show no damage. Per photo:
  mean   class with the highest mean probability over its tiles
  worst  class of the tile least likely healthy (what a field alert looks at)
Reports mean per-class recall (big classes cannot hide weak ones), per-class recall, sick_recall (diseased photo not
called healthy) and per-tile accuracy. Only the near-domain half never used as a background is scored.

Usage: python scripts/agri/eval_soy_uav_tiles.py outputs/symptoms_gen/convnext/epoch_*.pth [--tile 576] [--save f.json]
"""
import argparse
import collections
import csv
import json
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import train_symptoms as T  # noqa: E402

SRC = "data/agri/rgb_symptoms"


def tiles_of(path, tile, size=224):
    im = T.read_rgb(path)
    h, w = im.shape[:2]
    oy, ox = (h % tile) // 2, (w % tile) // 2  # centred grid, the leftover border is split
    out = []
    for y in range(oy, h - tile + 1, tile):
        for x in range(ox, w - tile + 1, tile):
            t = cv2.resize(im[y:y + tile, x:x + tile], (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
            out.append(((t / 255.0 - T.MEAN) / T.STD).transpose(2, 0, 1))
    return np.stack(out)


def recalls(true, pred, classes):
    n = collections.Counter(true)
    per = {c: round(sum(t == p == c for t, p in zip(true, pred)) / n[c], 3) for c in classes if n[c]}
    return round(float(np.mean(list(per.values()))), 3), per


def score(ck_path, rows, tile, dev):
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    classes = ck["classes"]
    m = T.timm.create_model(ck["arch"], pretrained=False, num_classes=len(classes),
                            **({"img_size": 224} if "dinov2" in ck["arch"] else {}))
    m.load_state_dict(ck["model"])
    m = m.to(dev).eval()
    soy = [i for i, c in enumerate(classes) if c.startswith("soybean__")]
    names = [classes[i] for i in soy]
    hi = names.index("soybean__healthy")
    true, p_mean, p_worst, t_true, t_pred = [], [], [], [], []
    with torch.no_grad():
        for r in rows:
            x = torch.from_numpy(tiles_of(os.path.join(SRC, r["source_file"]), tile)).to(dev)
            prob = m(x).float()[:, soy].softmax(1).cpu().numpy()  # softmax over soybean classes only
            true.append(r["class"])
            p_mean.append(names[prob.mean(0).argmax()])
            p_worst.append(names[prob[prob[:, hi].argmin()].argmax()])
            t_true += [r["class"]] * len(prob)
            t_pred += [names[i] for i in prob.argmax(1)]
    cls = sorted(set(true))
    out = {"tiles_per_photo": len(t_true) // len(rows)}
    for k, pred in (("mean", p_mean), ("worst", p_worst)):
        mr, per = recalls(true, pred, cls)
        sick = [p != "soybean__healthy" for t, p in zip(true, pred) if t != "soybean__healthy"]
        out[k] = {"mean_recall": mr, "sick_recall": round(sum(sick) / max(1, len(sick)), 3), "per_class": per,
                  "confusion": {f"{t.split('__')[1]}->{p.split('__')[1]}": c
                                for (t, p), c in collections.Counter(zip(true, pred)).most_common(8)}}
    out["tile_mean_recall"] = recalls(t_true, t_pred, cls)[0]
    return out


def main(a):
    rows = [r for r in csv.DictReader(open(a.manifest)) if r["split"] == "neardomain_soy_uav"]
    rows = sorted(rows, key=lambda r: r["source_file"])[::a.every]  # neighbouring video frames are near-identical
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"{len(rows)} photos {dict(collections.Counter(r['class'] for r in rows))}, tile {a.tile} px, {dev}", flush=True)
    res = {}
    for ck in a.checkpoints:
        r = res[ck] = score(ck, rows, a.tile, dev)
        print(f"{ck}: per tile {r['tile_mean_recall']:.3f} | photo mean {r['mean']['mean_recall']:.3f} "
              f"(sick {r['mean']['sick_recall']:.3f}) | photo worst-tile {r['worst']['mean_recall']:.3f} "
              f"(sick {r['worst']['sick_recall']:.3f})\n   mean per class {r['mean']['per_class']}", flush=True)
    if a.save:
        json.dump(res, open(a.save, "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--manifest", default="data/agri/symptom_dataset/manifest_gen.csv")
    p.add_argument("--tile", type=int, default=128, help="128 px = a few leaflets, like the training close-ups")
    p.add_argument("--every", type=int, default=5, help="score every Nth frame (sorted by file name)")
    p.add_argument("--save", default="")
    main(p.parse_args())
