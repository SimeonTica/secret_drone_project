"""Cut the maize NLB drone photos (data/agri/rgb_symptoms/maize_nlb_drone, ~0.9 mm/px after the 2048 px shrink)
into field-pipeline tiles of --tile px (336 px ~ 30 cm), split by flight date so nothing leaks:

- test/: September flights. "nlb" tile = holds at least half of one marked lesion line; "healthy" tile = from a photo
  with no lesion marked. Tiles from photos with lesions but no lesion inside are skipped (lesions may be unmarked).
- bg/:   August flights, photos with no lesion marked: healthy canopy backgrounds for pasting lesions on.
- train/nlb/: August flights, tiles holding half a marked lesion: real drone NLB for training (never the test dates).
  Processed last, so test/ and bg/ come out the same as before this split existed.
Mostly-soil tiles (< --min-green of green pixels) are skipped, as the field pipeline does.

Usage: python scripts/agri/nlb_drone_tiles.py [--per-class 3000]
Output: data/agri/nlb_tiles/{test/nlb,test/healthy,bg}/*.jpg + index.csv (file, split, label, image, date)
"""
import argparse
import collections
import csv
import os
import random
import shutil

import cv2
import numpy as np

SRC = "data/agri/rgb_symptoms/maize_nlb_drone"
OUT = "data/agri/nlb_tiles"
BG_DATES = ("170823", "170824", "170825", "170828", "170830", "170927")  # 09-27: late-season dry canopy; the rest is the test


def green_share(tile):
    b, g, r = [c.astype(np.float32) for c in cv2.split(tile)]
    return float(((2 * g - r - b) > 20).mean())  # excess green


def lesion_share(line, x0, y0, t):
    """share of a lesion line's length inside the tile [x0, x0 + t) x [y0, y0 + t)"""
    xs, ys = np.linspace(line[0], line[2], 50), np.linspace(line[1], line[3], 50)
    return float(((xs >= x0) & (xs < x0 + t) & (ys >= y0) & (ys < y0 + t)).mean())


def main(a):
    lines = collections.defaultdict(list)
    images = set()
    for r in csv.DictReader(open(f"{SRC}/annotations_drone_2048.csv")):
        images.add(r["image"])
        xy = [int(r[k]) for k in ("x1", "y1", "x2", "y2")]
        if any(xy):
            lines[r["image"]].append(xy)
    rng = random.Random(0)
    cand = collections.defaultdict(list)  # (split, label) -> [(image, x0, y0)]
    for name in sorted(images):
        date = name.split("_")[1]
        split = "bg" if date in BG_DATES else "test"
        if split == "bg" and lines[name]:
            split = "train"
        im_h, im_w = 1365, 2048  # all photos are 2048 x 1365 after the shrink
        for y0 in range(0, im_h - a.tile + 1, a.tile):
            for x0 in range(0, im_w - a.tile + 1, a.tile):
                if not lines[name]:
                    cand[split, "healthy"].append((name, x0, y0))
                elif max(lesion_share(l, x0, y0, a.tile) for l in lines[name]) >= 0.5:
                    cand[split, "nlb"].append((name, x0, y0))
    if os.path.exists(a.out):
        shutil.rmtree(a.out)
    rows = []
    for (split, label), tiles in sorted(cand.items()):
        rng.shuffle(tiles)
        want = a.bg if split == "bg" else a.per_class
        kept = 0
        for name, x0, y0 in tiles:
            if kept >= want:
                break
            im = cv2.imread(f"{SRC}/images_drone/{name}", cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)  # labels use raw pixels
            tile = im[y0:y0 + a.tile, x0:x0 + a.tile]
            if green_share(tile) < a.min_green:
                continue
            d = f"{a.out}/{split}" + (f"/{label}" if split != "bg" else "")
            os.makedirs(d, exist_ok=True)
            f = f"{d}/{name[:-4]}_{x0}_{y0}.jpg"
            cv2.imwrite(f, tile, [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows.append((os.path.relpath(f, a.out).replace(os.sep, "/"), split, label, name, name.split("_")[1]))
            kept += 1
        print(f"{split}/{label}: {kept} tiles (from {len(tiles)} candidates)", flush=True)
    with open(f"{a.out}/index.csv", "w", newline="") as f:
        csv.writer(f).writerows([("file", "split", "label", "image", "date")] + rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tile", type=int, default=336)
    p.add_argument("--per-class", type=int, default=3000)
    p.add_argument("--bg", type=int, default=6000, help="background tiles from August")
    p.add_argument("--min-green", type=float, default=0.3)
    p.add_argument("--out", default=OUT)
    main(p.parse_args())
