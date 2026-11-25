"""Export the cleaned PV manifests (data/pv/clean/) as COCO detection data for DEIM.

    python scripts/pv/export_coco.py                 # all sets
    python scripts/pv/export_coco.py --sets vn_val   # only some
    python scripts/pv/export_coco.py --preview 12    # also write box overlays to data/pv/coco/preview/

Output (data/pv/coco/):
    images/<set>/<name>.png    3-channel 8-bit image, FIXED temperature scales (same for every farm/camera):
                                 R = t - LOCAL panel temperature (pv_common.panel_ref, ~96 px), -3 .. +9 degC
                                     (fine: hot cells, 0.05 degC per level)
                                 G = t - frame panel temperature (mode of smooth pixels), -10 .. +30 degC
                                     (coarse: bypass substrings, whole modules, strings; a local reference
                                     could partly absorb a large hot area)
                                 B = t - local 41 px median, -2 .. +10 degC  (removes slow gradients)
                               dT = temperature minus the frame's panel temperature (histogram mode), so
                               emissivity 0.95 vs 1.00 and the weather do not change the input.
    <set>.json                 COCO; category ids 1 hotspot, 2 bypass, 3 module (DEIM num_classes 4, as the
                               person detector used id 1).

Ignore regions (weak boxes, unreviewed missed-label candidates, unlabelled hot spots):
    - every split: one iscrowd=1 box per category, so COCO scoring neither rewards nor punishes detections there;
      val/test keep only the label-problem ones (weak boxes, missed-label candidates), NOT the automatic
      unlabelled hot spots, so false alarms are not hidden (scripts/pv/make_review_tasks.py false_alarms)
      (DEIM's loader drops iscrowd boxes before training)
    - train only: the pixels are also replaced with the local panel temperature, so the model is not taught
      that such a spot is background
Crop items (frames labelled only inside a window): outside the window is painted flat panel (dT = 0).

Sets: vn_train, vn_val, vn_test (Vietnam UAVPV), india_train (Plot_17), india_test (Plot_16 + 18: unseen plants,
      hotspot-only labels), brazil_unlabelled (no labels; for reviewing false alarms of a trained model).
      train_all.json = vn_train + india_train (written whenever both exist).
"""
import argparse
import hashlib
import json
import pathlib
import sys

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from pv_common import PV, H, W, panel_ref, panel_temp  # noqa: E402

CLEAN = PV / "clean"
OUT = PV / "coco"
CATS = [{"id": 1, "name": "hotspot"}, {"id": 2, "name": "bypass"}, {"id": 3, "name": "module"}]
SETS = {  # set -> (manifest, inpaint ignore regions)
    "vn_train": ("vn/train.json", True),
    "vn_val": ("vn/val.json", False),
    "vn_test": ("vn/test.json", False),
    "india_train": ("india/train.json", True),
    "india_test": ("india/test.json", False),
    "brazil_unlabelled": [("brazil/train.json", False), ("brazil/test.json", False)],
    "pseudo_train": ("pseudo/train.json", True),     # detector pseudo-labels on unlabelled frames (build_pseudo.py)
}


def local_median(t, tp):
    """41 px median of the temperature (quantised to 0.1 degC around the panel temperature)."""
    q = np.clip((t - tp + 10) * 10, 0, 255).astype(np.uint8)
    return cv2.medianBlur(q, 41).astype(np.float32) / 10 - 10 + tp


def poly_mask(polys, shape, grow=0):
    m = np.zeros(shape, np.uint8)
    for p in polys:
        cv2.fillPoly(m, [np.round(np.asarray(p)).astype(np.int32)], 1)
    if grow:
        m = cv2.dilate(m, np.ones((2 * grow + 1, 2 * grow + 1), np.uint8))
    return m.astype(bool)


def render(t, tp, med, ref):
    d = t - tp
    dl = t - ref
    ex = cv2.blur(t, (3, 3)) - med
    ch = [(dl + 3) / 12, (d + 10) / 40, (ex + 2) / 12]
    rgb = np.stack([np.clip(c * 255 + 0.5, 0, 255).astype(np.uint8) for c in ch], -1)
    return rgb


def bbox(poly, w, h):
    p = np.asarray(poly, np.float64)
    x0, y0 = np.clip(p[:, 0].min(), 0, w), np.clip(p[:, 1].min(), 0, h)
    x1, y1 = np.clip(p[:, 0].max(), 0, w), np.clip(p[:, 1].max(), 0, h)
    return [round(float(x0), 2), round(float(y0), 2), round(float(x1 - x0), 2), round(float(y1 - y0), 2)]


def safe_name(item_id):
    base = item_id.split("|", 1)[-1].replace("/", "_").replace("|", "_").replace(" ", "_")
    base = base[-80:]
    return f"{base}_{hashlib.md5(item_id.encode()).hexdigest()[:6]}"


def window_labels(item, w, h, eval_set, stats):
    """Boxes and ignore regions of a windowed frame (only the window is real image; the rest is filled with the panel
    temperature). Boxes less than half inside the window are dropped (nothing to see there), the others are clipped to
    it. Val/test: the filled area becomes an ignore region, so detections on the flat fill are not scored.
    (Fixed 2026-11-17: 87 vn_train boxes, 44 of them whole-module, sat on the fill and taught "flat fill = module";
    141 of 931 vn_test faults were impossible to find.)"""
    boxes, ignore = item.get("boxes", []), list(item.get("ignore", []))
    x0, y0, x1, y1 = item.get("window") or [0, 0, w, h]
    if (x0, y0, x1, y1) == (0, 0, w, h):
        return boxes, ignore
    rect = lambda a, b, c, d: [[a, b], [c, b], [c, d], [a, d]]
    out = []
    for b in boxes:
        xs = [q[0] for q in b["poly"]]; ys = [q[1] for q in b["poly"]]
        bx0, by0, bx1, by1 = min(xs), min(ys), max(xs), max(ys)
        ix = max(0, min(bx1, x1) - max(bx0, x0)); iy = max(0, min(by1, y1) - max(by0, y0))
        if ix * iy < 0.5 * max((bx1 - bx0) * (by1 - by0), 1e-6):
            stats["dropped_outside_window"] = stats.get("dropped_outside_window", 0) + 1
            continue
        if ix * iy < (bx1 - bx0) * (by1 - by0) - 1e-6:
            b = dict(b, poly=rect(max(bx0, x0), max(by0, y0), min(bx1, x1), min(by1, y1)))
        out.append(b)
    if eval_set:
        for band in ([0, 0, w, y0], [0, y1, w, h], [0, y0, x0, y1], [x1, y0, w, y1]):
            if band[2] > band[0] and band[3] > band[1]:
                ignore.append({"poly": rect(*band), "reason": "outside_window"})
    return out, ignore


def export(name, sources, preview=0, resume=False):
    img_dir = OUT / "images" / name
    img_dir.mkdir(parents=True, exist_ok=True)
    images, anns, stats = [], [], {"images": 0, "boxes": 0, "ignore_regions": 0, "inpainted_px": 0, "negatives": 0}
    prev_dir = OUT / "preview" / name
    for manifest, inpaint in sources:
        for item in json.load(open(CLEAN / manifest, encoding="utf-8")):
            t = np.load(PV / item["temp"])["temp_c"].astype(np.float32)
            h, w = t.shape
            fn = f"{safe_name(item['id'])}.png"
            if resume and (img_dir / fn).exists() and len(images) >= preview:   # already rendered: metadata only
                img_id = len(images) + 1
                images.append({"id": img_id, "file_name": f"images/{name}/{fn}", "width": w, "height": h,
                               "item_id": item["id"], "panel_temp_c": round(panel_temp(t), 2), "flags": item.get("flags", [])})
                r_boxes, r_ignore = window_labels(item, w, h, not inpaint, stats)
                if not inpaint:
                    r_ignore = [g for g in r_ignore if not g.get("reason", "").startswith("unlabelled_hot_spot")]
                for b in r_boxes:
                    bb = bbox(b["poly"], w, h)
                    if bb[2] >= 1 and bb[3] >= 1:
                        anns.append({"id": len(anns) + 1, "image_id": img_id, "category_id": b["cls"] + 1, "bbox": bb,
                                     "area": round(bb[2] * bb[3], 2), "iscrowd": 0, "dt": b.get("dt")})
                        stats["boxes"] += 1
                for g in r_ignore:
                    bb = bbox(g["poly"], w, h)
                    if bb[2] >= 1 and bb[3] >= 1:
                        for c in CATS:
                            anns.append({"id": len(anns) + 1, "image_id": img_id, "category_id": c["id"], "bbox": bb,
                                         "area": round(bb[2] * bb[3], 2), "iscrowd": 1, "reason": g.get("reason", "")})
                        stats["ignore_regions"] += 1
                stats["images"] += 1; stats["negatives"] += not r_boxes; stats["resumed"] = stats.get("resumed", 0) + 1
                continue
            if (w, h) != (W, H):
                print(f"  note: {item['id']} is {w}x{h}")
            tp = panel_temp(t)
            ref = panel_ref(t)
            med = local_median(t, tp)
            boxes, ignore = window_labels(item, w, h, not inpaint, stats)
            if not inpaint:     # val/test: only label problems are ignored; unlabelled hot spots (often vegetation
                                # edges) would hide false alarms -> they count, the false-alarm review sorts them out
                ignore = [g for g in ignore if not g.get("reason", "").startswith("unlabelled_hot_spot")]
            if inpaint and ignore:
                m = poly_mask([g["poly"] for g in ignore], t.shape) & ~poly_mask([b["poly"] for b in boxes], t.shape, grow=2)
                t = np.where(m, med, t)
                stats["inpainted_px"] += int(m.sum())
            x0, y0, x1, y1 = item.get("window") or [0, 0, w, h]
            if (x0, y0, x1, y1) != (0, 0, w, h):
                outside = np.ones(t.shape, bool); outside[y0:y1, x0:x1] = False
                t = np.where(outside, ref, t); med = np.where(outside, ref, med)
            fn = f"{safe_name(item['id'])}.png"
            rgb = render(t, tp, med, ref)
            cv2.imwrite(str(img_dir / fn), rgb[:, :, ::-1])
            img_id = len(images) + 1
            images.append({"id": img_id, "file_name": f"images/{name}/{fn}", "width": w, "height": h,
                           "item_id": item["id"], "panel_temp_c": round(tp, 2), "flags": item.get("flags", [])})
            for b in boxes:
                bb = bbox(b["poly"], w, h)
                if bb[2] < 1 or bb[3] < 1:
                    continue
                anns.append({"id": len(anns) + 1, "image_id": img_id, "category_id": b["cls"] + 1, "bbox": bb,
                             "area": round(bb[2] * bb[3], 2), "iscrowd": 0, "dt": b.get("dt")})
                stats["boxes"] += 1
            for g in ignore:
                bb = bbox(g["poly"], w, h)
                if bb[2] < 1 or bb[3] < 1:
                    continue
                for c in CATS:
                    anns.append({"id": len(anns) + 1, "image_id": img_id, "category_id": c["id"], "bbox": bb,
                                 "area": round(bb[2] * bb[3], 2), "iscrowd": 1, "reason": g.get("reason", "")})
                stats["ignore_regions"] += 1
            stats["images"] += 1
            stats["negatives"] += not boxes
            if len(images) <= preview:
                prev_dir.mkdir(parents=True, exist_ok=True)
                im = cv2.resize(rgb[:, :, ::-1].copy(), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
                for b in boxes:
                    x, y, bw, bh = bbox(b["poly"], w, h)
                    col = [(0, 255, 0), (255, 255, 0), (255, 0, 255)][b["cls"]]
                    cv2.rectangle(im, (int(2 * x), int(2 * y)), (int(2 * (x + bw)), int(2 * (y + bh))), col, 2)
                for g in ignore:
                    x, y, bw, bh = bbox(g["poly"], w, h)
                    cv2.rectangle(im, (int(2 * x), int(2 * y)), (int(2 * (x + bw)), int(2 * (y + bh))), (128, 128, 128), 1)
                cv2.imwrite(str(prev_dir / fn), im)
    coco = {"info": {"description": f"PV thermal faults, {name}", "encoding": "R dT-3..9, G dT-10..30, B local excess -2..10"},
            "images": images, "annotations": anns, "categories": CATS}
    json.dump(coco, open(OUT / f"{name}.json", "w", encoding="utf-8"))
    print(f"== {name}: {stats}")
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default=",".join(SETS))
    ap.add_argument("--preview", type=int, default=0, help="write box overlays for the first N images per set")
    ap.add_argument("--resume", action="store_true", help="skip rendering PNGs that already exist (training sets only: "
                    "their ignore regions are inpainted, so the metadata does not depend on the render)")
    a = ap.parse_args()
    for s in a.sets.split(","):
        src = SETS[s]
        export(s, src if isinstance(src, list) else [src], a.preview, a.resume)
    merge(["vn_train", "india_train"], "train_all")
    merge(["vn_train", "india_train", "pseudo_train"], "train_all_pseudo")


def merge(names, out_name):
    """One COCO file from several exported sets (image and annotation ids renumbered)."""
    if not all((OUT / f"{n}.json").exists() for n in names):
        return
    images, anns = [], []
    for n in names:
        c = json.load(open(OUT / f"{n}.json", encoding="utf-8"))
        remap = {}
        for im in c["images"]:
            remap[im["id"]] = len(images) + 1
            images.append(dict(im, id=len(images) + 1, set=n))
        for a in c["annotations"]:
            anns.append(dict(a, id=len(anns) + 1, image_id=remap[a["image_id"]]))
    json.dump({"info": {"description": f"PV thermal faults, {' + '.join(names)}"}, "images": images,
               "annotations": anns, "categories": CATS}, open(OUT / f"{out_name}.json", "w", encoding="utf-8"))
    print(f"== {out_name}: {len(images)} images, {sum(1 for a in anns if not a['iscrowd'])} boxes ({' + '.join(names)})")


if __name__ == "__main__":
    main()
