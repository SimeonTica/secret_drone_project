"""Score symptom checkpoints on the independent test sets (download_eval_sets.py + MSWDD2022): field photos from sources
never used in training. Crop is known, so the softmax runs over that crop's classes only.

Per (set, class): n, recall (our class) or sick rate ("<crop>__diseased": anything but healthy counts), and what the
photos are called. Two views, as in train_symptoms: "photo" (centre square -> 224) and "drone64" (via 64 px).
Photos are scored whole: they already show one to a few leaves, the training field of view.

Usage: python scripts/agri/eval_public.py outputs/symptoms_gen/convnext/epoch_00{2,3}.pth [--save f.json]
"""
import argparse
import collections
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import train_symptoms as T  # noqa: E402

ROOT = "data/agri/eval_public"
MSWDD = {"wheat stripe rust": "wheat__stripe_rust", "wheat powdery mildew": "wheat__powdery_mildew",
         "Wheat yellow drawf": "wheat__diseased"}  # scab sits on the ears, leaves look healthy: not scored
MSWDD_DIR = f"{ROOT}/mswdd/Dataset-of-DAE-Mask-main"


def sets():
    """[(set, class, [files])]"""
    out = []
    for d in sorted(glob.glob(f"{ROOT}/*/*__*")):
        fs = sorted(glob.glob(f"{d}/*.jpg"))
        if fs:  # a class whose download failed stays empty
            out.append((os.path.basename(os.path.dirname(d)), os.path.basename(d), fs))
    for folder, cls in MSWDD.items():
        fs = sorted(glob.glob(f"{MSWDD_DIR}/{folder}/img/*"))
        if fs:
            out.append(("mswdd_cn", cls, fs))
    return out


def score(model, classes, files, crop, low, dev):
    idx = [i for i, c in enumerate(classes) if c.startswith(crop + "__")]
    names = [classes[i].split("__")[1] for i in idx]
    pred = []
    for i in range(0, len(files), 64):
        x = np.stack([((T.plain(T.read_rgb(f), 224, low) / 255 - T.MEAN) / T.STD).transpose(2, 0, 1)
                      for f in files[i:i + 64]])
        with torch.no_grad():
            p = model(torch.from_numpy(x).to(dev)).float()[:, idx].argmax(1).cpu().numpy()
        pred += [names[j] for j in p]
    return collections.Counter(pred)


def main(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    todo = sets()
    res = {}
    for ck in a.checkpoints:
        c = torch.load(ck, map_location="cpu", weights_only=False)
        classes = c["classes"]
        m = T.timm.create_model(c["arch"], pretrained=False, num_classes=len(classes))
        m.load_state_dict(c["model"])
        m = m.to(dev).eval()
        rows = res[ck] = []
        print(ck, flush=True)
        for st, cls, files in todo:
            crop, name = cls.split("__")
            row = {"set": st, "class": cls, "n": len(files)}
            for view, low in (("photo", None), ("drone64", 64)):
                cnt = score(m, classes, files, crop, low, dev)
                hit = (len(files) - cnt["healthy"]) if name == "diseased" else cnt[name]
                row[view] = round(hit / len(files), 3)
                row[view + "_called"] = {k: round(v / len(files), 2) for k, v in cnt.most_common(4)}
            rows.append(row)
            print(f"  {st:14s} {cls:34s} n={len(files):4d}  photo {row['photo']:.2f}  drone64 {row['drone64']:.2f}  "
                  f"called {row['photo_called']}", flush=True)
    if a.save:
        json.dump(res, open(a.save, "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--save", default="outputs/symptoms_gen/eval_public.json")
    main(p.parse_args())
