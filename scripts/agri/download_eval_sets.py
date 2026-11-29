"""Independent test sets for the symptom classifier: field photos from sources never used in training (user 2026-11-28:
non-commercial / unclear licences are fine, test only, never train on them).

Each photo is saved as data/agri/eval_public/<set>/<class>/<name>.jpg, long side <= 1024 px, at most --per-class per
class (random, seed 0). Classes are our class names; "<crop>__diseased" = the source only says "diseased"
(scored as sick vs healthy). MSWDD2022 (wheat) is cloned separately (see eval_public.py).

Usage: python scripts/agri/download_eval_sets.py [--only grape_esca_it,...] [--per-class 600]
"""
import argparse
import os
import random
import re
import sys
import tempfile
import time
import zipfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import download_symptom_sets as D  # noqa: E402  (file_list / fetch / session)

OUT = "data/agri/eval_public"
# (set, repo, id, [(path regex, class)])  first matching regex wins; paths use "/"
SETS = [
    ("grape_esca_it", "mendeley", "89cnxc58kj", [(r"esca_dataset/esca/", "grape__esca"),
                                                 (r"esca_dataset/healthy/", "grape__healthy")]),  # Italy, Alessandrini 2021
    ("grape_fd_fr", "mendeley", "3dr9r3w3jn", [(r"image_scale/[^/]+/ESCA/", "grape__esca")]),  # France, Tardif 2023
    ("maize_mld_bd", "mendeley", "3myfctrgk3", [(r"(?i)/leaf.?blight/", "maize__northern_leaf_blight"),
                                                (r"(?i)/fall.?armyworm/", "maize__chewing_insect_damage"),
                                                (r"(?i)/gray.?spot/", "maize__gray_leaf_spot"),
                                                (r"(?i)/healthy/", "maize__healthy")]),  # Bangladesh 2026, zip
    ("maize_cds_us", "osfdir", "s6ru5/60be295acb2a5e0501690f31", [(r"/nlb/", "maize__northern_leaf_blight"),  # Dataset_Original
                                                                (r"/gls/", "maize__gray_leaf_spot")]),  # Purdue CD&S 2021
    ("potato_tz", "zenodo", "8286529", [(r"lateblt", "potato__late_blight"), (r"healthy", "potato__healthy")]),  # Tanzania
    ("soynet_in", "mendeley", "w2r855hpx8", [(r"Raw_SoyNet_Data/Camera Clicks/Healthy_pic/", "soybean__healthy"),
                                             (r"Raw_SoyNet_Data/Camera Clicks/Disease_Pic/", "soybean__diseased")]),  # India
    ("soy_leaf_in", "mendeley", "bshkvgbzpt", [(r"/1\.Healthy/", "soybean__healthy"),
                                               (r"/4\.Septoria_Brown_Spot/", "soybean__septoria_brown_spot"),
                                               (r"/6\.Bacterial leaf Blight/", "soybean__bacterial_blight")]),  # Maharashtra
    ("maize_tz", "zenodo", "17085836", [(r"healthy", "maize__healthy"),
                                        (r"turcicum", "maize__northern_leaf_blight")]),  # Tanzania, EWA-BELT 2025
]
IMG = re.compile(r"(?i)\.(jpe?g|png)$")


def osf_walk(folder, url=None, path=""):
    """[(path, size, download url)] of every file under an OSF "<node>/<folder id>", following folders and pages"""
    node, fid = folder.split("/")
    url = url or f"https://api.osf.io/v2/nodes/{node}/files/osfstorage/{fid}/?page[size]=100"
    out = []
    while url:
        time.sleep(1)  # OSF answers 429 to fast listing
        d = D.get_json(url)
        for f in d["data"]:
            a = f["attributes"]
            if a["kind"] == "folder":
                out += osf_walk(folder, f["relationships"]["files"]["links"]["related"]["href"] + "?page[size]=100",
                                f"{path}{a['name']}/")
            else:
                out.append((path + a["name"], a["size"], f["links"]["download"]))
        url = d["links"].get("next")
    return out


def save(data, dest):
    im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        return False
    s = 1024 / max(im.shape[:2])
    if s < 1:
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return cv2.imwrite(dest, im, [cv2.IMWRITE_JPEG_QUALITY, 92])


def pick(paths, rules, per_class, rng):
    """{class: [item]} sampled; items are (path, ...) tuples"""
    by = {}
    for it in paths:
        p = it[0].replace("\\", "/")
        if not IMG.search(p):
            continue
        for rx, cls in rules:
            if re.search(rx, p):
                by.setdefault(cls, []).append(it)
                break
    return {c: rng.sample(v, min(per_class, len(v))) for c, v in by.items()}


def from_zip(zpath, rules, per_class, rng, out):
    with zipfile.ZipFile(zpath) as z:
        for cls, items in pick([(n,) for n in z.namelist()], rules, per_class, rng).items():
            os.makedirs(f"{out}/{cls}", exist_ok=True)
            n = sum(save(z.read(name), f"{out}/{cls}/{i:05d}.jpg") for i, (name,) in enumerate(items))
            print(f"  {cls}: {n}", flush=True)


def main(a):
    only = set(a.only.split(",")) if a.only else None
    for name, repo, rid, rules in SETS:
        if only and name not in only:
            continue
        rng = random.Random(0)
        out = f"{OUT}/{name}"
        files = osf_walk(rid) if repo == "osfdir" else D.file_list(repo, rid)
        zips = [f for f in files if f[0].lower().endswith(".zip")]
        print(f"{name}: {len(files)} files", flush=True)
        if zips:  # archives: download whole (needed rules only), sample inside, delete
            for zname, size, url in zips:
                if repo == "zenodo" and not any(re.search(rx, zname) for rx, _ in rules):
                    continue
                with tempfile.TemporaryDirectory(dir=OUT) as tmp:
                    zp = os.path.join(tmp, "a.zip")
                    D.fetch(zp, size, url, a.min_free_gb * 1e9)
                    if repo == "zenodo":  # one class per archive: prefix the archive name so the rule matches
                        cls = next(c for rx, c in rules if re.search(rx, zname))
                        from_zip(zp, [(r".", cls)], a.per_class, rng, out)
                    else:
                        from_zip(zp, rules, a.per_class, rng, out)
            continue
        for cls, items in pick(files, rules, a.per_class, rng).items():
            os.makedirs(f"{out}/{cls}", exist_ok=True)
            n = 0
            for i, (p, size, url) in enumerate(items):
                dest = f"{out}/{cls}/{i:05d}.jpg"
                if os.path.exists(dest):
                    n += 1
                    continue
                for attempt in range(5):
                    try:
                        r = D.S.get(url, timeout=300)
                        r.raise_for_status()
                        if not save(r.content, dest):  # Mendeley sends error pages with 200 when overloaded
                            raise ValueError("not an image")
                        n += 1
                        break
                    except Exception as e:  # noqa: BLE001  network hiccups: retry, then skip the photo
                        print(f"  retry {attempt + 1}: {p}: {str(e)[:80]}", flush=True)
                        time.sleep(10 * (attempt + 1))
            print(f"  {cls}: {n}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--only", default="")
    p.add_argument("--per-class", type=int, default=600)
    p.add_argument("--min-free-gb", type=float, default=30)
    main(p.parse_args())
