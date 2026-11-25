"""Paired RGB crops for the sample-report fault cards (Vietnam UAVPV, CC BY 4.0).

    python scripts/pv/sample_report_rgb.py

For each fault in outputs/sample_report/facts.json: the paired RGB photo (data/pv/vn_uavpv/rgb_pairs/, fetched from the
Zenodo zips) is aligned to the thermal frame by edge matching (gradient-magnitude NCC over scale, rotation and shift;
start scale = focal/pixel-pitch ratio), then the same area as the thermal crop is cut from the full-resolution RGB.
Writes fNN_rgb.png and a check sheet rgb_check.jpg (thermal crop | RGB crop, box on both).
"""
import json
import pathlib
import sys

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pv_common import PV  # noqa: E402

OUT = pathlib.Path("outputs/sample_report")
RGB = PV / "vn_uavpv" / "rgb_pairs"
PAIRS = PV / "vn_uavpv" / "raw" / "metadata" / "pairing" / "rgb_thermal_pairing.csv"
# RGB px per thermal px from the nominal optics (H20T: dataset value; Mavic 2 EA: nominal, refined by the search)
RATIO = {"TN19": 2.581, "BIM2": 7.5}


def grad(img):
    g = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 2)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    m = np.sqrt(gx * gx + gy * gy)
    return m / (np.percentile(m, 99) + 1e-6)


def pair_of(flight, tfile):
    for line in open(PAIRS, encoding="utf-8"):
        c = line.strip().split(",")
        if len(c) > 4 and c[1] == flight and c[4] == tfile:
            return c[3]
    raise KeyError(tfile)


def align(t, rgb, ratio):
    """Best (scale, angle, dx, dy): thermal px (x, y) -> RGB px. Coarse search on downsized images."""
    tg = grad(t)
    gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    best = (-1, None)
    for s in np.arange(0.86, 1.15, 0.02):
        f = 1 / (ratio * s)                                      # RGB -> thermal scale
        small = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        for ang in (-1.2, -0.7, -0.2, 0.3):
            M = cv2.getRotationMatrix2D((small.shape[1] / 2, small.shape[0] / 2), ang, 1)
            rg = grad(cv2.warpAffine(small, M, (small.shape[1], small.shape[0])))
            if rg.shape[0] < tg.shape[0] or rg.shape[1] < tg.shape[1]:
                continue
            r = cv2.matchTemplate(rg, tg, cv2.TM_CCOEFF_NORMED)
            _, v, _, loc = cv2.minMaxLoc(r)
            if v > best[0]:
                best = (v, (s, ang, loc, small.shape, M))
    return best


def main():
    facts = json.load(open(OUT / "facts.json"))
    rows = []
    for f in facts:
        t = np.load(PV / f["temp"])["temp_c"].astype(np.float32)
        farm = f["flight"][:4]
        rname = pair_of(f["flight"], f["file"])
        rgb = cv2.imread(str(RGB / f"{f['flight']}__{rname}"))
        score, (s, ang, (lx, ly), shp, M) = align(t, rgb, RATIO[farm])
        k = RATIO[farm] * s
        Mi = cv2.invertAffineTransform(M)                       # rotated-small -> small
        def to_rgb(x, y):
            sx, sy = Mi @ np.array([x + lx, y + ly, 1.0])
            return sx * k, sy * k
        x, y, w, h = f["bbox"]; pad = 70
        x0, y0 = max(x - pad, 0), max(y - pad, 0)
        x1, y1 = min(x + w + pad, t.shape[1]), min(y + h + pad, t.shape[0])
        corners = np.array([to_rgb(*p) for p in [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]])
        bx = np.array([to_rgb(*p) for p in [(x, y), (x + w, y), (x, y + h), (x + w, y + h)]])
        X0, Y0 = corners.min(0).astype(int); X1, Y1 = corners.max(0).astype(int)
        X0, Y0 = max(X0, 0), max(Y0, 0)
        crop = rgb[Y0:Y1, X0:X1].copy()
        q = 420 / max(crop.shape[:2]); crop = cv2.resize(crop, None, fx=q, fy=q, interpolation=cv2.INTER_AREA)
        b0 = ((bx.min(0) - [X0, Y0]) * q).astype(int); b1 = ((bx.max(0) - [X0, Y0]) * q).astype(int)
        cv2.rectangle(crop, tuple(b0 - 4), tuple(b1 + 4), (255, 255, 0), 2)
        n = f["n"]
        cv2.imwrite(str(OUT / f"f{n:02d}_rgb.png"), crop)
        f["rgb_file"], f["rgb_align"] = rname, {"ncc": round(float(score), 3), "scale": round(float(s), 3), "angle": ang}
        print(n, rname, f["rgb_align"])
        th = cv2.imread(str(OUT / f"f{n:02d}_crop.png"))
        hh = 300
        rows.append(np.hstack([cv2.resize(th, (int(th.shape[1] * hh / th.shape[0]), hh)), np.full((hh, 8, 3), 255, np.uint8),
                               cv2.resize(crop, (int(crop.shape[1] * hh / crop.shape[0]), hh))]))
    wmax = max(r.shape[1] for r in rows)
    sheet = np.vstack([cv2.copyMakeBorder(r, 4, 4, 0, wmax - r.shape[1], cv2.BORDER_CONSTANT, value=(40, 40, 40)) for r in rows])
    cv2.imwrite(str(OUT / "rgb_check.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    json.dump(facts, open(OUT / "facts.json", "w"), indent=1)


if __name__ == "__main__":
    main()
