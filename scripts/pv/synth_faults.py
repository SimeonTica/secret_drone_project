"""Synthetic PV faults pasted into real thermal frames (in degC, before the training encoding).

    python scripts/pv/synth_faults.py --n 10000 [--workers 3] [--preview 40]
      -> data/pv/coco/images/synth_train/*.png + data/pv/coco/synth_train.json (+ preview/synth_train/)

Sources: real frames with few or no faults: pseudo-labelled frames (clean/pseudo/train.json) and human-labelled
training frames (vn/train.json, india/train.json, full frames only) with <= 1 box. Their own boxes and ignore regions are
kept; synthetic faults only go on modules that do not touch them.

Modules are found per frame: smooth regions near the local panel level, separated by the colder gaps, that fill
> 80 % of their rotated rectangle with a module-like aspect ratio and the typical module area of the frame.

Fault patterns, added inside one module (rotated-rectangle coordinates, so they follow the module's orientation):
  hotspot  one cell (module = 6 x 10 cells), sometimes two neighbouring cells: soft rectangle or Gaussian blob
  bypass   one third of the module across its short side, along its full length (one substring), sometimes two thirds
  module   the whole module, with a slight gradient along its length
Amplitude (degC above the module): lo + (hi - lo) * u**4, u uniform -> mostly subtle, a few blatant:
  hotspot 0.4 .. 25, bypass 0.5 .. 12, module 0.5 .. 10. A little blurred multiplicative noise keeps it natural.
Boxes follow each source's labelling convention: Vietnam hot spot = the box of the module that contains it, India /
others = tight box; bypass = strip box; module = module box. Class mix: hotspot 40 %, bypass 30 %, module 30 %.
Every image is flagged "synthetic" (epoch_list.py gives it its own weight).
"""
import argparse
import json
import pathlib
import random
import sys
from multiprocessing import Pool

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from export_coco import CATS, OUT, bbox, local_median, poly_mask, render  # noqa: E402
from pv_common import PV, panel_ref, panel_temp  # noqa: E402

CLASSES = ["hotspot", "bypass", "module"]
AMP = {"hotspot": (0.4, 25.0), "bypass": (0.5, 12.0), "module": (0.5, 10.0)}
MIX = [0.4, 0.3, 0.3]


def modules(t, ref):
    """Rotated rectangles + pixel masks of the modules found in the frame."""
    d = t - ref
    s5 = cv2.blur(t, (5, 5)); sd = np.sqrt(np.maximum(cv2.blur(t * t, (5, 5)) - s5 * s5, 0))
    m = ((d > -0.6) & (d < 2.5) & (sd < 0.5)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
    cand = []
    H, W = t.shape
    for j in range(1, n):
        x, y, w, h, a = st[j]
        if a < 150 or x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1:
            continue
        cnt, _ = cv2.findContours((lab[y:y + h, x:x + w] == j).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        rect = cv2.minAreaRect(cnt[0] + np.array([x, y]))
        cw, ch = rect[1]
        if cw * ch == 0:
            continue
        if a / (cw * ch) > 0.8 and 1.2 < max(cw, ch) / min(cw, ch) < 3.2:
            cand.append((j, a, rect, (x, y, w, h)))
    if not cand:
        return []
    med = np.median([c[1] for c in cand])
    out = []
    for j, a, rect, (x, y, w, h) in cand:
        if 0.5 * med < a < 2 * med:
            out.append({"rect": rect, "bb": (x, y, w, h), "mask": (lab[y:y + h, x:x + w] == j)})
    return out


def local_uv(rect, bb):
    """u along the long side, v along the short side, both 0..1, for the pixels of the module's bounding box."""
    (cx, cy), (w, h), ang = rect
    x, y, bw, bh = bb
    yy, xx = np.mgrid[y:y + bh, x:x + bw].astype(np.float32)
    a = np.deg2rad(ang)
    ex, ey = np.cos(a), np.sin(a)                           # rect's width axis
    p = (xx - cx) * ex + (yy - cy) * ey                     # along width
    q = -(xx - cx) * ey + (yy - cy) * ex                    # along height
    if w >= h:
        u, v, L, S = p, q, w, h
    else:
        u, v, L, S = q, p, h, w
    return u / L + 0.5, v / S + 0.5, L, S


def make_fault(cls, mod, rng):
    """(profile 0..1 over the module bounding box, the label box in frame px)."""
    x, y, bw, bh = mod["bb"]
    mask = mod["mask"].astype(np.float32)
    u, v, L, S = local_uv(mod["rect"], mod["bb"])
    if cls == "module":
        prof = mask * (1.0 - rng.uniform(0, 0.15) * np.clip(u if rng.random() < 0.5 else 1 - u, 0, 1))
    elif cls == "bypass":
        k = 2 if rng.random() < 0.2 else 1
        i0 = rng.randrange(0, 4 - k)
        prof = mask * ((v >= i0 / 3) & (v < (i0 + k) / 3)).astype(np.float32)
    else:                                                    # hotspot: one or two cells
        ci, cj = rng.randrange(10), rng.randrange(6)
        cu, cv_ = (ci + 0.5) / 10, (cj + 0.5) / 6
        du, dv = (u - cu) * L / max(L / 10, 1), (v - cv_) * S / max(S / 6, 1)   # in cell units
        if rng.random() < 0.15:                              # two neighbouring cells
            du = du / 2 - 0.5 * np.sign(rng.random() - 0.5)
        if rng.random() < 0.5:
            sig = rng.uniform(0.25, 0.6)
            prof = np.exp(-(du ** 2 + dv ** 2) / (2 * sig ** 2))
        else:
            prof = ((np.abs(du) < 0.5) & (np.abs(dv) < 0.5)).astype(np.float32)
            prof = cv2.GaussianBlur(prof, (0, 0), 0.7)
        prof = prof * cv2.dilate(mask, np.ones((3, 3), np.uint8))
    prof = cv2.GaussianBlur(prof, (0, 0), 0.6)
    noise = 1 + 0.12 * cv2.GaussianBlur(np.random.default_rng(rng.randrange(1 << 30)).standard_normal(prof.shape).astype(np.float32), (0, 0), 1.5) * 3
    prof = np.clip(prof * noise, 0, None)
    ys, xs = np.nonzero(prof > 0.3 * max(prof.max(), 1e-6))
    if len(xs) == 0:
        return None, None
    box = [x + xs.min() - 1, y + ys.min() - 1, x + xs.max() + 2, y + ys.max() + 2]
    return prof, box


def sources():
    items = []
    p = PV / "clean" / "pseudo" / "train.json"
    if p.exists():
        items += [it for it in json.load(open(p, encoding="utf-8")) if len(it["boxes"]) <= 1]
    for m in ("vn/train.json", "india/train.json"):
        for it in json.load(open(PV / "clean" / m, encoding="utf-8")):
            if len(it["boxes"]) <= 1 and (not it.get("window") or it["window"] == [0, 0, 640, 512]):
                items.append(it)
    return items


def work(args):
    k, item, seed, preview = args
    rng = random.Random(seed)
    t = np.load(PV / item["temp"])["temp_c"].astype(np.float32)
    H, W = t.shape
    ref = panel_ref(t)
    mods = modules(t, ref)
    taken = [b["poly"] for b in item.get("boxes", [])] + [g["poly"] for g in item.get("ignore", [])]
    busy = poly_mask(taken, t.shape, grow=4) if taken else np.zeros(t.shape, bool)
    free = [m for m in mods if not busy[m["bb"][1]:m["bb"][1] + m["bb"][3], m["bb"][0]:m["bb"][0] + m["bb"][2]][m["mask"]].any()]
    if len(free) < 3:
        return None
    rng.shuffle(free)
    nf = rng.choices([1, 2, 3, 4, 5], [0.3, 0.3, 0.2, 0.12, 0.08])[0]
    vn_style = item.get("src", item.get("dataset")) == "vn"
    boxes = [(b["cls"], b["poly"]) for b in item.get("boxes", [])]
    amps = []
    for mod in free[:nf]:
        cls = rng.choices(CLASSES, MIX)[0]
        lo, hi = AMP[cls]
        A = lo + (hi - lo) * rng.random() ** 4
        prof, box = make_fault(cls, mod, rng)
        if prof is None:
            continue
        x, y, bw, bh = mod["bb"]
        t[y:y + bh, x:x + bw] += A * prof
        if cls == "hotspot" and vn_style:                    # Vietnam convention: the module's box
            pts = cv2.boxPoints(mod["rect"])
            box = [pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()]
        box = [max(box[0], 0), max(box[1], 0), min(box[2], W), min(box[3], H)]
        boxes.append((CLASSES.index(cls), [[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]]))
        amps.append(round(A, 2))
    if not amps:
        return None
    tp = panel_temp(t); ref = panel_ref(t); med = local_median(t, tp)
    ignore = item.get("ignore", [])
    if ignore:                                              # training: inpaint ignore regions (as export_coco.py)
        m = poly_mask([g["poly"] for g in ignore], t.shape) & ~poly_mask([p for _, p in boxes], t.shape, grow=2)
        t = np.where(m, med, t)
    rgb = render(t, tp, med, ref)
    fn = f"synth_{k:05d}.png"
    cv2.imwrite(str(OUT / "images" / "synth_train" / fn), rgb[:, :, ::-1])
    if preview:
        im = cv2.resize(cv2.applyColorMap(np.clip((t - ref + 1) / 6 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO),
                        None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        for c, p in boxes[len(item.get("boxes", [])):]:
            p = np.array(p) * 2
            cv2.rectangle(im, tuple(p.min(0).astype(int)), tuple(p.max(0).astype(int)), [(0, 255, 0), (255, 255, 0), (255, 0, 255)][c], 1)
        cv2.putText(im, f"amps {amps}", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imwrite(str(OUT / "preview" / "synth_train" / fn), im)
    return {"file_name": f"images/synth_train/{fn}", "width": W, "height": H, "item_id": f"synth|{item['id']}",
            "panel_temp_c": round(tp, 2), "flags": ["synthetic"], "amps": amps,
            "boxes": [(c, p) for c, p in boxes], "ignore": [g["poly"] for g in ignore]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--preview", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    (OUT / "images" / "synth_train").mkdir(parents=True, exist_ok=True)
    (OUT / "preview" / "synth_train").mkdir(parents=True, exist_ok=True)
    src = sources()
    print(f"{len(src)} source frames with <= 1 fault", flush=True)
    rng = random.Random(a.seed)
    jobs = [(k, rng.choice(src), rng.randrange(1 << 30), k < a.preview) for k in range(int(a.n * 1.25))]  # some fail
    images, anns, done = [], [], 0
    with Pool(a.workers) as pool:
        for r in pool.imap(work, jobs, chunksize=8):
            if r is None or len(images) >= a.n:
                continue
            img_id = len(images) + 1
            for c, p in r.pop("boxes"):
                bb = bbox(p, r["width"], r["height"])
                if bb[2] >= 1 and bb[3] >= 1:
                    anns.append({"id": len(anns) + 1, "image_id": img_id, "category_id": c + 1, "bbox": bb,
                                 "area": round(bb[2] * bb[3], 2), "iscrowd": 0})
            for p in r.pop("ignore"):
                bb = bbox(p, r["width"], r["height"])
                if bb[2] >= 1 and bb[3] >= 1:
                    for cat in CATS:
                        anns.append({"id": len(anns) + 1, "image_id": img_id, "category_id": cat["id"], "bbox": bb,
                                     "area": round(bb[2] * bb[3], 2), "iscrowd": 1})
            images.append(dict(r, id=img_id))
            if len(images) % 1000 == 0:
                print(f"  {len(images)}/{a.n}", flush=True)
    json.dump({"info": {"description": "PV synthetic faults"}, "images": images, "annotations": anns, "categories": CATS},
              open(OUT / "synth_train.json", "w", encoding="utf-8"))
    from collections import Counter
    c = Counter(x["category_id"] for x in anns if not x["iscrowd"])
    amps = sorted(v for im in images for v in im["amps"])
    print(f"== synth_train: {len(images)} images, boxes {dict((CATS[k - 1]['name'], v) for k, v in c.items())}; "
          f"amplitude median {np.median(amps):.1f} degC, < 1 degC {np.mean(np.array(amps) < 1):.0%}, > 5 degC {np.mean(np.array(amps) > 5):.0%}")


if __name__ == "__main__":
    main()
