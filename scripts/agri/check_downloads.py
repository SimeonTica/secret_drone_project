"""Integrity pass over downloaded datasets: archives open, rasters read, JSON parses, no partial files.
Usage: python scripts/agri/check_downloads.py data/agri/drone_public
"""
import json
import os
import sys
import warnings
import zipfile
from collections import Counter

import cv2
import rasterio
from rasterio.windows import Window

warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)


def check(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".part":
        return "partial download"
    if ext == ".zip":
        with zipfile.ZipFile(path) as z:
            z.infolist()  # reads the central directory; a truncated zip fails here
    elif ext in (".tif", ".tiff"):
        with rasterio.open(path) as r:
            r.read(1, window=Window(0, 0, min(64, r.width), min(64, r.height)))  # header + first block
    elif ext in (".png", ".jpg", ".jpeg"):
        if cv2.imread(path, cv2.IMREAD_UNCHANGED) is None:
            return "image does not decode"
    elif ext in (".json", ".geojson"):
        json.load(open(path, encoding="utf-8"))
    else:
        return None
    return ""


if __name__ == "__main__":
    root = sys.argv[1]
    for ds in sorted(os.listdir(root)):
        n, bad = Counter(), []
        for r, _, fs in os.walk(os.path.join(root, ds)):
            for f in fs:
                p = os.path.join(r, f)
                try:
                    res = check(p)
                except Exception as e:  # any read error counts as a bad file
                    res = f"{type(e).__name__}: {e}"[:120]
                if res is None:
                    continue
                n[os.path.splitext(f)[1].lower()] += 1
                if res:
                    bad.append((os.path.relpath(p, root), res))
        print(f"{ds}: {dict(n)} -> {'OK' if not bad else f'{len(bad)} BAD'}", flush=True)
        for b in bad[:5]:
            print("   ", *b)
