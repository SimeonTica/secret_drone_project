"""Transfer real NLB lesions from public close-up photos onto healthy maize drone tiles (lesion transfer, not leaf paste).

1. Lesion bank: in the public maize__northern_leaf_blight train photos, lesions are tan / grey-brown blobs that are
   elongated and surrounded by green leaf. Each is cut out with a soft mask and stored with its leaf colour around it.
2. Paste: on a healthy drone tile (August flights, data/agri/nlb_tiles/bg) pick a leaf pixel, read the leaf direction
   there (structure tensor), scale the lesion to 4-14 cm (NLB size; ~0.9 mm/px), turn it along the leaf, keep it on
   leaf pixels, match its brightness to the target leaf, blend with a feathered mask and soften it to the tile's sharpness.
3. Control: half the tiles get the same cut shapes filled with green leaf tissue from the same public photos, labelled
   healthy, so "something was pasted here" carries no information; only the lesion does.

Usage: python scripts/agri/transfer_lesions.py [--n 3000] [--preview DIR]
Output: data/agri/symptom_dataset/train/<class>/synth_*.jpg and data/agri/symptom_dataset/manifest_synth.csv
        (= manifest.csv with half of the public maize NLB / healthy train photos replaced by synthetic tiles, so every
        class still has 600).
"""
import argparse
import csv
import math
import os
import random

import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

DS = "data/agri/symptom_dataset"
BG = "data/agri/nlb_tiles"
GSD_MM = 0.9


def masks(im):
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    h, s, v = [c.astype(np.int16) for c in cv2.split(hsv)]
    green = (h >= 30) & (h <= 90) & (s > 50) & (v > 40)
    tan = (h >= 5) & (h < 30) & (s >= 30) & (s <= 170) & (v > 80) & (v < 235)  # low-saturation grey caught paper / sky
    return green, tan


def lesion_bank(paths, rng, max_per_photo=4):
    bank = []
    for p in paths:
        im = cv2.imread(p)
        if im is None:
            continue
        green, tan = masks(im)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(cv2.morphologyEx(tan.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
        area_img = im.shape[0] * im.shape[1]
        got = 0
        for i in rng.sample(range(1, n), n - 1):
            x, y, w, h, a = stats[i]
            if not (0.001 * area_img < a < 0.08 * area_img) or x == 0 or y == 0 or x + w >= im.shape[1] or y + h >= im.shape[0]:
                continue
            comp = (lab == i).astype(np.uint8)
            ring = cv2.dilate(comp, np.ones((21, 21), np.uint8)) - comp
            if green[ring > 0].mean() < 0.5:  # a lesion sits inside green leaf, soil does not
                continue
            (cx, cy), (rw, rh), ang = cv2.minAreaRect(cv2.findNonZero(comp))
            if not 2.0 * max(1.0, min(rw, rh)) <= max(rw, rh) <= 10 * max(1.0, min(rw, rh)):  # cigar-shaped, not a thread
                continue
            if rw < rh:
                ang += 90  # angle of the long side
            m = 8
            y0, y1, x0, x1 = max(0, y - m), min(im.shape[0], y + h + m), max(0, x - m), min(im.shape[1], x + w + m)
            patch, mask = im[y0:y1, x0:x1].copy(), comp[y0:y1, x0:x1].astype(np.float32)
            # rotate so the lesion lies horizontal
            M = cv2.getRotationMatrix2D(((x1 - x0) / 2, (y1 - y0) / 2), ang, 1.0)
            side = int(math.hypot(x1 - x0, y1 - y0)) + 2
            M[:, 2] += (side - (x1 - x0)) / 2, (side - (y1 - y0)) / 2
            patch = cv2.warpAffine(patch, M, (side, side), borderMode=cv2.BORDER_REFLECT)
            mask = cv2.warpAffine(mask, M, (side, side))
            ys, xs = np.nonzero(mask > 0.5)
            patch, mask = patch[ys.min():ys.max() + 1, xs.min():xs.max() + 1], mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            if patch.shape[1] < 60:  # small cut-outs turn into pixel blocks when enlarged to drone lesion size
                continue
            # healthy filler for the control: green leaf tissue next to the lesion, same size
            gy, gx = np.nonzero(green & (cv2.dilate(comp, np.ones((61, 61), np.uint8)) > 0) & (comp == 0))
            if len(gy) < 50:
                continue
            leaf_lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)[gy, gx].astype(np.float32).mean(0)
            j = rng.randrange(len(gy))
            gh, gw = patch.shape[:2]
            fy, fx = min(max(0, gy[j] - gh // 2), im.shape[0] - gh), min(max(0, gx[j] - gw // 2), im.shape[1] - gw)
            filler = im[fy:fy + gh, fx:fx + gw]
            if filler.shape[:2] != patch.shape[:2] or not green[fy:fy + gh, fx:fx + gw].mean() > 0.8:
                continue
            bank.append({"lesion": patch, "filler": filler.copy(), "mask": mask, "leaf_lab": leaf_lab})
            got += 1
            if got >= max_per_photo:
                break
    return bank


def leaf_angle(gray, y, x, r=30):
    """-> (direction of the leaf at (y, x), coherence 0-1). Veins run along a maize leaf, so the dominant gradient is
    across it; a broad maize leaf has one clear direction (high coherence), ferny weeds and soil do not."""
    win = gray[max(0, y - r):y + r, max(0, x - r):x + r].astype(np.float32)
    gx, gy = cv2.Sobel(win, cv2.CV_32F, 1, 0), cv2.Sobel(win, cv2.CV_32F, 0, 1)
    jxx, jyy, jxy = (gx * gx).sum(), (gy * gy).sum(), (gx * gy).sum()
    grad = 0.5 * math.degrees(math.atan2(2 * jxy, jxx - jyy))
    coherence = math.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / max(1e-6, jxx + jyy)
    return grad + 90, coherence  # along the leaf


def paste(tile, item, healthy, rng):
    """paste one lesion (or, for the healthy control, a piece of the same tile's own leaf in the lesion's shape)
    on a leaf of the tile; returns the new tile or None. Real drone NLB lesions are long, pale, soft grey-tan streaks,
    so pasted ones are made big, partly transparent, washed out and blurred to drone focus."""
    green, _ = masks(tile)
    ys, xs = np.nonzero(green)
    if len(ys) < 500:
        return None
    gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
    k = rng.randrange(len(ys))
    cy, cx = int(ys[k]), int(xs[k])
    win = green[max(0, cy - 30):cy + 30, max(0, cx - 30):cx + 30]
    ang, coh = leaf_angle(gray, cy, cx)
    if win.mean() < 0.7 or coh < 0.4:  # broad leaf with one direction: maize, not weeds
        return None
    length_px = rng.uniform(100, 230)  # 9-21 cm at 0.9 mm/px: the size of real streaks in the September tiles
    length_px = min(length_px, tile.shape[1] * 0.75, item["lesion"].shape[1] * 2.5)
    src = item["lesion"]
    s = length_px / src.shape[1]
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    src = cv2.resize(src, None, fx=s, fy=s, interpolation=interp)
    mask = cv2.resize(item["mask"], (src.shape[1], src.shape[0]), interpolation=interp)
    if src.shape[0] < 8:  # too thin to show at drone scale
        return None
    side = int(math.hypot(*src.shape[:2])) + 2
    M = cv2.getRotationMatrix2D((src.shape[1] / 2, src.shape[0] / 2), -ang, 1.0)
    M[:, 2] += (side - src.shape[1]) / 2, (side - src.shape[0]) / 2
    src = cv2.warpAffine(src, M, (side, side), borderMode=cv2.BORDER_REFLECT)
    mask = cv2.warpAffine(mask, M, (side, side))
    y0, x0 = cy - side // 2, cx - side // 2
    if y0 < 0 or x0 < 0 or y0 + side > tile.shape[0] or x0 + side > tile.shape[1]:
        return None
    region = tile[y0:y0 + side, x0:x0 + side]
    on = mask > 0.5
    if on.sum() < 20 or green[y0:y0 + side, x0:x0 + side][on].mean() < 0.8:  # keep it on one leaf
        return None
    if healthy:  # filler = the same tile's leaf from another spot: no colour mismatch, same cut and blend
        for _ in range(20):
            j = rng.randrange(len(ys))
            fy, fx = int(ys[j]) - side // 2, int(xs[j]) - side // 2
            if 0 <= fy and 0 <= fx and fy + side <= tile.shape[0] and fx + side <= tile.shape[1]                     and green[fy:fy + side, fx:fx + side][on].mean() > 0.9:
                src = tile[fy:fy + side, fx:fx + side].copy()
                break
        else:
            return None
    else:
        # light and white balance from the source leaf to the target leaf (all LAB channels), then wash the lesion out
        # toward pale grey-tan: lighter and less saturated, as NLB looks from 3-6 m
        lab = cv2.cvtColor(src, cv2.COLOR_BGR2LAB).astype(np.float32)
        target = cv2.cvtColor(region, cv2.COLOR_BGR2LAB)[green[y0:y0 + side, x0:x0 + side]].astype(np.float32).mean(0)
        lab = lab + (target - item["leaf_lab"])
        lab[..., 1:] = 128 + (lab[..., 1:] - 128) * rng.uniform(0.5, 0.8)
        lab[..., 0] += rng.uniform(0, 18)
        src = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    sigma = rng.uniform(1.0, 2.5)  # drone tiles are soft; match roughly
    src = cv2.GaussianBlur(src, (0, 0), sigma)
    alpha = cv2.GaussianBlur(mask, (0, 0), 2.5 + sigma)[..., None] * rng.uniform(0.5, 0.85)
    out = tile.copy()
    out[y0:y0 + side, x0:x0 + side] = (alpha * src + (1 - alpha) * region).astype(np.uint8)
    return out


def main(a):
    rng = random.Random(0)
    rows = list(csv.DictReader(open(f"{DS}/manifest.csv")))
    # all public NLB photos at full 2048 px (more and larger lesions), minus the ones in the public val / test sets
    import build_symptom_dataset as B
    held = {r["source_file"].replace(os.sep, "/") for r in rows if r["split"] in ("val", "test")}
    items, _ = B.collect()
    pub = sorted({p for p, c, _ in items if c == "maize__northern_leaf_blight"
                  and os.path.relpath(p, B.SRC).replace(os.sep, "/") not in held})
    bank = lesion_bank(pub, rng)
    print(f"lesion bank: {len(bank)} lesions from {len(pub)} public NLB photos", flush=True)
    bgs = [f"{BG}/{r['file']}" for r in csv.DictReader(open(f"{BG}/index.csv")) if r["split"] == "bg"]
    rng.shuffle(bgs)
    synth = []
    for i, bg_path in enumerate(bgs[:2 * a.n]):
        healthy = i % 2 == 1
        tile = cv2.imread(bg_path)
        done = 0
        for _ in range(30):
            if done >= rng.randint(1, 3):
                break
            new = paste(tile, rng.choice(bank), healthy, rng)
            if new is not None:
                tile, done = new, done + 1
        if not done:
            continue
        cls = "maize__healthy" if healthy else "maize__northern_leaf_blight"
        name = f"train/{cls}/synth_{i:05d}.jpg"
        cv2.imwrite(f"{DS}/{name}", tile, [cv2.IMWRITE_JPEG_QUALITY, 92])
        synth.append({"file": name, "split": "train", "class": cls, "source_set": "synthetic_nlb_transfer",
                      "source_file": os.path.relpath(bg_path, BG), "copy_no": "0"})
        if a.preview and len(synth) <= 40:
            os.makedirs(a.preview, exist_ok=True)
            cv2.imwrite(f"{a.preview}/{cls.split('__')[1]}_{i:05d}.jpg", tile)
    by = {c: [s for s in synth if s["class"] == c] for c in ("maize__northern_leaf_blight", "maize__healthy")}
    print({c: len(v) for c, v in by.items()}, flush=True)
    # every class keeps 600 train photos: half public, half synthetic for the two transfer classes
    out = []
    for c, v in by.items():
        pub_rows = [r for r in rows if r["split"] == "train" and r["class"] == c]
        rng.shuffle(pub_rows)
        out += pub_rows[:300] + v[:300]
    out += [r for r in rows if not (r["split"] == "train" and r["class"] in by)]
    with open(f"{DS}/manifest_synth.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(out)
    print(f"manifest_synth.csv: {sum(r['split'] == 'train' for r in out)} train rows", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=600, help="synthetic tiles per class (blight and healthy control)")
    p.add_argument("--preview", default="")
    main(p.parse_args())
