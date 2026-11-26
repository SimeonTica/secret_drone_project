"""Public weed-mask datasets: loaders, data checks, GSD resampling and the row rule.

Every loader yields Sample(id, group, split, bands, label, gsd_m):
  bands: float32 (5, H, W) in BANDS order R, G, B, RE, NIR; NaN = no data or band missing (units differ per set)
  label: uint8 (H, W), 0 = not weed, 1 = weed, 255 = ignore
"""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass

import cv2
import numpy as np

IGNORE = 255
BANDS = ("R", "G", "B", "RE", "NIR")


@dataclass
class Sample:
    id: str
    group: str  # leakage unit: patches of one group never go to different splits
    split: str  # the dataset's own split, or "" if it has none
    bands: np.ndarray
    label: np.ndarray
    gsd_m: float


def load_weedsgalore(root: str):
    """WeedsGalore (maize, P4M, 2.5 mm). Semantics: 0 bg, 1 maize, 2-5 weed species."""
    split_of = {}
    for s in ("train", "val", "test"):
        for line in open(os.path.join(root, "splits", f"{s}.txt")):
            split_of[line.strip()] = s
    for tid, split in sorted(split_of.items()):
        date = tid.rsplit("_", 1)[0]
        base = os.path.join(root, date, "images", tid)
        bands = np.stack([cv2.imread(f"{base}_{b}.png", cv2.IMREAD_UNCHANGED) for b in BANDS])
        sem = cv2.imread(os.path.join(root, date, "semantics", f"{tid}.png"), cv2.IMREAD_UNCHANGED)
        yield Sample(tid, tid, split, bands.astype(np.float32), (sem >= 2).astype(np.uint8), 0.0025)


def load_upm(root: str):
    """UPM barley / rapeseed (Madrid). 8 bands R,G,B,NIR,RE,NDVI,NDRE,VARI; mask 0 bg, 1-3 weed (undocumented)."""
    import rasterio

    for sub in sorted(glob.glob(os.path.join(root, "*_indices"))):
        name = os.path.basename(sub).replace("_rgb_nir_re_indices", "")
        for img in sorted(glob.glob(os.path.join(sub, "images", "*.tif"))):  # cebada_v2 has no images: skipped
            with rasterio.open(img) as r:
                x = r.read([1, 2, 3, 5, 4]).astype(np.float32)  # file order R,G,B,NIR,RE -> R,G,B,RE,NIR
                gsd = r.res[0]
            with rasterio.open(img.replace(os.sep + "images" + os.sep, os.sep + "masks" + os.sep)) as r:
                m = r.read(1)
            nodata = x[0] < -1e30
            x[:, nodata] = np.nan
            label = (m > 0).astype(np.uint8)
            label[nodata] = IGNORE
            pid = os.path.splitext(os.path.basename(img))[0]
            # shortcut: patches of one subset may overlap in the orthomosaic; group = subset (one field-date), so splits are by subset
            yield Sample(f"{name}/{pid}", name, "", x, label, gsd)


def camelina_gsd(flight: str) -> float:
    """GSD from the folder name: Phantom 4 Pro 0.0274 cm per m of height; Mavic 3M 2 m frames are 1920 px video (0.146 cm)."""
    h = float(flight.split(" at ")[1].split(" m")[0])
    return 0.00146 * h / 2 if "Mavic" in flight else 0.000274 * h


def camelina_split(flight: str) -> str:
    if "Chalkidiki" in flight:
        return "test"  # unseen site
    return "val" if "Summer" in flight and "5 m" in flight else "train"


def load_camelina(root: str):
    """CamelinaWeed (Greece, RGB only): expert weed polygons, all species = weed; unknown class 'k' = ignore."""
    import json

    for d in sorted(glob.glob(os.path.join(root, "*", "*", "*Altitude", "Annotated"))):
        flight = os.path.relpath(os.path.dirname(d), root).replace(os.sep, "/")
        f = os.path.join(d, "_annotations.coco_merged.json")
        j = json.load(open(f if os.path.exists(f) else os.path.join(d, "_annotations.coco.json"), encoding="utf-8"))
        cats = {c["id"]: c["name"] for c in j["categories"]}
        anns = {}
        for a in j["annotations"]:
            anns.setdefault(a["image_id"], []).append(a)
        for im in j["images"]:
            bgr = cv2.imread(os.path.join(d, im["file_name"]))
            h, w = bgr.shape[:2]
            label = np.zeros((h, w), np.uint8)
            for a in anns.get(im["id"], []):
                v = IGNORE if cats[a["category_id"]] == "k" else 1
                polys = [np.array(p, float).reshape(-1, 2).round().astype(np.int32) for p in a["segmentation"] or []]
                if not polys:  # box only: its outline is unknown, so ignore the box
                    x, y, bw, bh = (int(float(t)) for t in a["bbox"])
                    label[y:y + bh, x:x + bw] = IGNORE
                cv2.fillPoly(label, polys, v)
            name = im.get("extra", {}).get("name", im["file_name"])
            yield rgb_sample(f"{flight}/{name}", flight, camelina_split(flight), bgr, label, camelina_gsd(flight))


def block_split(i: int, n: int) -> str:
    """Contiguous blocks for sequences of overlapping frames: first 70 % train, next 15 % val, last 15 % test."""
    return "train" if i < 0.7 * n else "val" if i < 0.85 * n else "test"


def green(bgr: np.ndarray) -> np.ndarray:
    """Vegetation in an RGB image: excess green 2G-R-B, Otsu threshold per image. uint8 0/1."""
    b, g, r = (bgr[..., k].astype(np.float32) for k in range(3))
    _, m = cv2.threshold(np.clip(2 * g - r - b, 0, 255).astype(np.uint8), 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return m


def rgb_sample(sid, group, split, bgr, label, gsd):
    bands = np.full((len(BANDS), *bgr.shape[:2]), np.nan, np.float32)
    bands[:3] = bgr[..., ::-1].transpose(2, 0, 1)
    return Sample(sid, group, split, bands, label, gsd)

def load_usu_corn(root: str):
    """USU-Corn-WeedDB (forage maize, Utah, 10 m): YOLO boxes for 3 weed species on 640 px tiles of 64 photos.
    Their split puts tiles of one photo in train and test, so re-split by photo id. Inside a box only green pixels
    (ExG, Otsu per tile) are weed. shortcut: GSD 0.4 cm estimated from frame size (~3700 px) and lens field of view.
    """
    tiles = sorted(glob.glob(os.path.join(root, "Labeled_Dataset", "images", "*", "*.jpg")))
    photo = lambda p: int(os.path.basename(p).split("(")[1].split(")")[0])
    ids = sorted({photo(p) for p in tiles})
    # photos 1273+ are a weed-free area (checked by eye): block-split each area on its own so every split has both
    runs = [[i for i in ids if i < 1200], [i for i in ids if i >= 1200]]
    split_of = {i: block_split(run.index(i), len(run)) for run in runs for i in run}
    for p in tiles:
        bgr = cv2.imread(p)
        h, w = bgr.shape[:2]
        box = np.zeros((h, w), np.uint8)
        lab = p.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep).rsplit(".", 1)[0] + ".txt"
        for line in open(lab) if os.path.exists(lab) else []:
            _, cx, cy, bw, bh = map(float, line.split())
            x0, y0 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
            box[max(0, y0):y0 + int(bh * h) + 1, max(0, x0):x0 + int(bw * w) + 1] = 1
        pid = photo(p)
        yield rgb_sample(f"usu/{os.path.basename(p)[:-4]}", f"usu/{pid}", split_of[pid],
                         bgr, box & green(bgr), 0.004)


def load_ewis1(root: str):
    """EWIS1 (maize + sorghum, Germany, Mavic 2 Pro at 5 m = 0.12 cm): RGB masks, blue crop, orange weed
    (colours matched to the named boxes). Split by field: Loew maize = test, Aholfing sorghum = val, rest = train."""
    for f in sorted(glob.glob(os.path.join(root, "masks", "*.png"))):
        name = os.path.basename(f)[:-4]
        field = name.split("_")[0] if not name.startswith("img_") else "sorghum2021"
        split = {"Loew": "test", "Aholfing": "val"}.get(field, "train")
        m = cv2.imread(f)
        label = ((m[..., 2] == 255) & (m[..., 1] == 127) & (m[..., 0] == 14)).astype(np.uint8)
        yield rgb_sample(f"ewis1/{name}", f"ewis1/{field}", split, cv2.imread(os.path.join(root, "images", name + ".png")), label, 0.00118)


def check(s: Sample, max_nodata=0.5) -> list[str]:
    """Problems that keep a sample out of training ([] = ok)."""
    p = []
    if s.bands.ndim != 3 or s.bands.shape[0] != len(BANDS) or s.bands.shape[1:] != s.label.shape:
        return [f"shape {s.bands.shape} vs label {s.label.shape}"]
    if not set(np.unique(s.label).tolist()) <= {0, 1, IGNORE}:
        p.append(f"label values {np.unique(s.label)}")
    if np.isinf(s.bands).any():
        p.append("inf in bands")
    nod = np.isnan(s.bands[:3]).any(0)  # RGB must be there; RE / NIR may be missing
    if nod.mean() > max_nodata:
        p.append(f"nodata {nod.mean():.0%}")
    valid = s.bands[:, ~nod]
    valid = valid[~np.isnan(valid).all(1)]  # drop missing bands
    if valid.size and (valid.std(axis=1) == 0).any():
        p.append("a band is constant")
    if valid.size and (valid < 0).mean() > 0.01:
        p.append("negative band values")
    return p


def resample(s: Sample, gsd_m: float, weed_frac=0.3) -> Sample:
    """Average bands to a coarser GSD (what a higher flight sees); a pixel is weed if >= weed_frac of it was weed."""
    f = s.gsd_m / gsd_m
    if f >= 1:
        return s
    h, w = s.label.shape
    size = (max(1, round(w * f)), max(1, round(h * f)))
    area = lambda a: cv2.resize(a.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    bands = np.stack([area(b) for b in s.bands])  # NaN spreads into touched pixels = no data, as wanted
    ign = area(s.label == IGNORE)
    weed = area(s.label == 1)
    label = (weed >= weed_frac).astype(np.uint8)
    label[ign > 0.5] = IGNORE
    return Sample(s.id, s.group, s.split, bands, label, gsd_m)


def ndvi(bands: np.ndarray) -> np.ndarray:
    """NDVI after scaling each band by its own 99th percentile (sets mix reflectance, DN and counts)."""
    g = [b / (np.nanpercentile(b, 99) or 1) for b in bands]
    return (g[4] - g[0]) / (g[4] + g[0] + 1e-6)


def row_rule(bands: np.ndarray, gsd_m: float, row_halfwidth_m=0.10, row_frac=0.4) -> np.ndarray:
    """Weeds in row crops: vegetation off the crop rows. Returns uint8 1 = weed.
    shortcut: one straight row direction per image, fine for tiles of a few metres; fields with curved rows need a per-tile fit.
    """
    v = np.nan_to_num(ndvi(bands), nan=-1)
    u8 = np.clip((v + 1) * 127.5, 0, 255).astype(np.uint8)
    _, veg = cv2.threshold(u8, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    veg = veg.astype(np.float32)
    h, w = veg.shape
    d = int(np.ceil(np.hypot(h, w)))  # canvas holds the whole rotated image, no corner is cut off
    ones = np.ones_like(veg)

    def rot(ang):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1)
        M[:, 2] += ((d - w) / 2, (d - h) / 2)
        return M

    def profile(M):  # share of vegetation per column; dividing by support removes the image-outline bias
        sup = cv2.warpAffine(ones, M, (d, d)).sum(0)
        return np.where(sup >= 0.3 * min(h, w), cv2.warpAffine(veg, M, (d, d)).sum(0) / np.maximum(sup, 1), 0)

    best = max((float(profile(rot(a)).var()), a) for a in range(0, 180, 2))  # rows run vertically after this rotation
    M = rot(best[1])
    prof = profile(M)
    k = max(1, int(round(row_halfwidth_m / gsd_m)))
    on_row = (np.convolve(prof, np.ones(2 * k + 1) / (2 * k + 1), "same") >= row_frac * prof.max()).astype(np.float32)
    band = np.repeat(on_row[None], d, 0)
    band = cv2.warpAffine(band, cv2.invertAffineTransform(M), (w, h), flags=cv2.INTER_NEAREST) > 0.5
    return ((veg > 0) & ~band).astype(np.uint8)


def scores(pred: np.ndarray, label: np.ndarray) -> np.ndarray:
    """Pixel counts tp, fp, fn for weed, ignore pixels skipped."""
    ok = label != IGNORE
    p, t = pred[ok] == 1, label[ok] == 1
    return np.array([(p & t).sum(), (p & ~t).sum(), (~p & t).sum()])
