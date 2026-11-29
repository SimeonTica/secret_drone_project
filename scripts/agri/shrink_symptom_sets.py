"""Shrink downloaded symptom sets in place to make disk room: every JPEG/PNG whose long side is above
--max-side is resized to it and saved as JPEG (quality 92), inside zips and as loose files.
Training uses crops of at most ~1024 px, so 2048 px keeps all lesion detail we use. Originals are re-downloadable.
Pixels stay as stored (EXIF rotation ignored), so label coordinates keep pointing at the same spot after scaling.

Usage: python scripts/agri/shrink_symptom_sets.py data/agri/rgb_symptoms/soybean_asdid [more folders] [--max-side 2048]
       python scripts/agri/shrink_symptom_sets.py archive.tar.gz [more .zip/.tar*] --unpack-to DIR
  --unpack-to extracts with images shrunk on the way and writes DIR/sizes.csv (file, orig_w, orig_h, w, h)
  so pixel labels can be scaled by w / orig_w.
"""
import argparse
import csv
import os
import re
import shutil
import subprocess
import tarfile
import zipfile

import cv2
import numpy as np

IMG = (".jpg", ".jpeg", ".png")


def shrink(data, max_side):
    """bytes -> smaller JPEG bytes, or None if the image is small enough / unreadable."""
    return shrink_im(data, max_side)[0]


def shrink_im(data, max_side):
    """-> (smaller JPEG bytes or None, original (w, h) or None, new (w, h) or None)"""
    # raw pixel order: label files (e.g. maize NLB drone) use stored coordinates, not EXIF-rotated ones
    im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if im is None:
        return None, None, None
    h, w = im.shape[:2]
    if max(h, w) <= max_side:
        return None, (w, h), (w, h)
    s = max_side / max(h, w)
    im = cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes(), (w, h), (im.shape[1], im.shape[0])


def members(archive):
    """yield (name, bytes) for every file in a zip or tar(.gz), streamed"""
    if archive.lower().endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            for n in z.namelist():
                if not n.endswith("/"):
                    yield n, z.read(n)
    elif archive.lower().endswith((".rar", ".7z")):
        # shortcut: Python reads neither; Windows tar (libarchive) re-streams them as tar. On Linux use bsdtar.
        p = subprocess.Popen(["tar", "-cf", "-", "@" + archive], stdout=subprocess.PIPE)
        yield from tar_members(tarfile.open(fileobj=p.stdout, mode="r|"))
        assert p.wait() == 0, f"tar failed on {archive}"
    else:
        yield from tar_members(tarfile.open(archive, "r|*"))


def tar_members(t):
    with t:
        for m in t:
            if m.isfile():
                yield m.name, t.extractfile(m).read()


def unpack(archive, out, max_side):
    rows, n = [], 0
    for name, data in members(archive):
        dest = os.path.realpath(os.path.join(out, re.sub(r'[?*:<>|"]', "_", name)))  # PlantDoc has "?" in names
        assert dest.startswith(os.path.realpath(out) + os.sep), f"unsafe path in archive: {name}"
        small, orig, new = shrink_im(data, max_side) if name.lower().endswith(IMG) else (None, None, None)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, "wb") as f:
            f.write(small if small is not None else data)
        if orig:
            rows.append((name, *orig, *new))
        n += 1
        if n % 500 == 0:
            print(f"  {archive}: {n} files", flush=True)
    with open(os.path.join(out, "sizes.csv"), "a", newline="") as f:
        csv.writer(f).writerows([("file", "orig_w", "orig_h", "w", "h")] + rows)
    print(f"{archive}: {n} files -> {out}, free {shutil.disk_usage(out).free / 1e9:.0f} GB", flush=True)


def shrink_zip(path, max_side):
    tmp = path + ".tmp"
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as zout:
        names = zin.namelist()
        for n in names:
            data = zin.read(n)
            small = shrink(data, max_side) if n.lower().endswith(IMG) else None
            # keep the name so labels that point at files still match; content is JPEG either way for .jpg
            zout.writestr(n, small if small is not None else data)
    with zipfile.ZipFile(tmp) as z:
        assert len(z.namelist()) == len(names), f"entry count changed: {path}"
    os.replace(tmp, path)


def main(a):
    if getattr(a, "unpack_to", None):
        for arc in a.folders:
            unpack(arc, a.unpack_to, a.max_side)
        return
    for root in a.folders:
        before = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(root) for f in fs)
        for d, _, fs in os.walk(root):
            for f in fs:
                p = os.path.join(d, f)
                if f.lower().endswith(".zip"):
                    shrink_zip(p, a.max_side)
                elif f.lower().endswith((".jpg", ".jpeg")):  # png stays png: renaming would break label paths
                    small = shrink(open(p, "rb").read(), a.max_side)
                    if small is not None:
                        open(p, "wb").write(small)
        after = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(root) for f in fs)
        print(f"{root}: {before / 1e9:.2f} GB -> {after / 1e9:.2f} GB, free {shutil.disk_usage(root).free / 1e9:.0f} GB",
              flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folders", nargs="+")
    p.add_argument("--max-side", type=int, default=2048)
    p.add_argument("--unpack-to", default="")
    main(p.parse_args())
