"""Build the disease / pest-damage classification dataset from data/agri/rgb_symptoms (see docs/agri/RGB_Symptom_Datasets.md).

- One label per photo, class = "<crop>__<problem>". Only Romanian field crops and diseases that occur in Europe;
  vague labels ("leaf spot", "other", "wilted") are dropped. Classes with fewer than --min-images unique photos are dropped.
- Exact duplicate files (same bytes) are kept once.
- Split 80/10/10 per class on unique photos, before any copying, so val/test never see a copy of a train photo.
- Train: every unique photo is used (no cap, user 2026-11-28). The biggest class sets the target; smaller classes are
  filled towards it with copies that are slightly zoomed in (5-25 %), flipped, rotated (+-10 deg) and re-lit (+-10 %), so
  no two copies are identical, but at most --max-copies per original: past that a class stays smaller rather than
  repeating its few photos into overfitting. Healthy classes are filled to at least --min-train with copies; disease
  classes below it are filled by transfer_symptoms.py with their symptoms pasted onto other healthy leaves of the crop
  (new leaves, so the model cannot memorise a few; user 2026-11-28). --per-class N instead cuts every class to exactly N (old behaviour).
  val/test keep their natural counts, no copies.
- Held out as near-domain test (UAV photos like ours, not trained on): soybean MH-SoyaHealthVision UAV.
- Photos are written at --side px long side, JPEG 92, EXIF rotation applied.

Usage: python scripts/agri/build_symptom_dataset.py [--per-class N] [--dry-run]
Output: data/agri/symptom_dataset/{train,val,test,neardomain_soy_uav}/<class>/*.jpg, manifest.csv, classes.csv
"""
import argparse
import collections
import csv
import fnmatch
import glob
import hashlib
import multiprocessing as mp
import os
import random
import re
import shutil

import cv2
import numpy as np

SRC = "data/agri/rgb_symptoms"
OUT = "data/agri/symptom_dataset"
IMG = (".jpg", ".jpeg", ".png")

# (folder glob under SRC, class). First match wins; folders matching nothing are not used.
FOLDERS = [
    # barley_netblotch_scald_et: every photo is one leaf on white / blue paper (user 2026-11-28: no lab photos); its
    # lesions are pasted onto real barley field drone tiles instead (scripts/agri/barley_field_tiles.py, BARLEY_TILES)
    ("grape_gvlid/GVLiD/DATASET/Black rot", "grape__black_rot"),
    ("grape_gvlid/GVLiD/DATASET/esca", "grape__esca"),
    ("grape_gvlid/GVLiD/DATASET/healthy", "grape__healthy"),
    ("grape_gvlid/GVLiD/DATASET/leaf blight", "grape__leaf_blight"),
    # maize: chewing damage of any insect is one class; which pest is decided by rules (crop, date, region)
    ("maize_beet_armyworm/*/healthy", "maize__healthy"),
    ("maize_beet_armyworm/*/health", "maize__healthy"),
    ("maize_beet_armyworm/*/moderate", "maize__chewing_insect_damage"),
    ("maize_beet_armyworm/*/serious", "maize__chewing_insect_damage"),
    ("maize_ccmt_gh/*/Maize/healthy", "maize__healthy"),
    # its Common Rust / Corn Leaf Blight / Gray Leaf Spot / Healthy folders are 256x256 PlantVillage-style lab photos
    # (up to 90 % on a plain background, user 2026-11-28: no lab photos); only the field insect-damage photos are used
    ("maize_leaf_insect_damage/*/Insects damage", "maize__chewing_insect_damage"),
    # multiformat: "Converted raw Images" only; RAW_Image and Annotation hold the same photos again
    ("maize_seasonal_bd/Final corn dataset/Common_rust", "maize__common_rust"),  # Natore, Bangladesh, field (2026-11-28)
    ("maize_seasonal_bd/Final corn dataset/Gray_leaf_spot", "maize__gray_leaf_spot"),
    ("maize_seasonal_bd/Final corn dataset/Healthy", "maize__healthy"),
    ("maize_multiformat_bd/*/Converted raw Images/2. Common Rust", "maize__common_rust"),
    ("maize_multiformat_bd/*/Converted raw Images/3. Gray Leaf Spot", "maize__gray_leaf_spot"),
    ("maize_multiformat_bd/*/Converted raw Images/4. Eyespot", "maize__eyespot"),
    ("maize_multiformat_bd/*/Converted raw Images/7. Healthy Leaf", "maize__healthy"),
    ("maize_npk_in/*/Helathy", "maize__healthy"),
    ("maize_npk_in/*/Magnessium", "maize__magnesium_deficiency"),
    ("maize_npk_in/*/Nitrogen", "maize__nitrogen_deficiency"),
    ("maize_npk_in/*/Phosphorous", "maize__phosphorus_deficiency"),
    ("maize_npk_in/*/Pottasium", "maize__potassium_deficiency"),
    # Removed after a visual check of every class (2026-11-27), see docs/agri/RGB_Symptom_Datasets.md:
    # PlantDoc (web stock photos, watermarks, tomato leaves as potato, NLB as gray leaf spot), CCMT insects
    # (photos of the insect, not damage), CCMT maize "leaf blight" (not NLB), multiformat "Corn Leaf Blight" (dry leaves),
    # beet armyworm "mild" (no visible damage), wheat N-deficient set (no visible difference),
    # India wheat "leaf rust" (pustules in stripes: looks like stripe rust).
    # grape_leaf_in (mendeley 378c69nwk5, 2026-11-28): every leaf cut out onto black, "black rot" shows no lesions.
    # maize Kandahar (zkgh9tddf6): no per-photo labels (folders are districts); "Burmese grape" (k6gy38xv89) is
    # Baccaurea ramiflora, not grapevine.
    # Peru potato (1.5 m, field) is trained on: without it potato has no healthy class at all
    ("potato_lateblight_pe/*/Health", "potato__healthy"),
    ("potato_lateblight_pe/*/Phytophthora", "potato__late_blight"),
    ("soybean_asdid/*/__MACOSX/*", None),  # macOS metadata files, not photos
    ("soybean_asdid/bacterial_blight/*", "soybean__bacterial_blight"),
    ("soybean_asdid/cercospora_leaf_blight/*", "soybean__cercospora_leaf_blight"),
    ("soybean_asdid/downey_mildew/*", "soybean__downy_mildew"),
    ("soybean_asdid/frogeye/*", "soybean__frogeye_leaf_spot"),
    ("soybean_asdid/healthy/healthy", "soybean__healthy"),
    ("soybean_asdid/potassium_deficiency/*", "soybean__potassium_deficiency"),
    ("soybean_asdid/soybean_rust/*", "soybean__rust"),
    ("soybean_asdid/target_spot/*", "soybean__target_spot"),
    ("soybean_mh_uav_in/Soyabean_Leaf_Image_Dataset/Caterpillar*/*", "soybean__caterpillar_damage"),
    ("soybean_mh_uav_in/Soyabean_Leaf_Image_Dataset/Healthy*/*", "soybean__healthy"),
    ("soybean_mh_uav_in/Soyabean_Leaf_Image_Dataset/Soyabean_Frog*/*", "soybean__frogeye_leaf_spot"),
    ("soybean_mh_uav_in/Soyabean_Leaf_Image_Dataset/Soyabean_Mosaic/*", "soybean__mosaic"),
    ("soybean_mh_uav_in/Soyabean_Leaf_Image_Dataset/Soyabean_Rust/*", "soybean__rust"),
    ("soybean_mh_uav_in/Soyabean_Leaf_Image_Dataset/Soyabean_Spectoria*/*", "soybean__septoria_brown_spot"),
    ("soybean_multiclass/*/Bacterial Blight", "soybean__bacterial_blight"),
    ("soybean_multiclass/*/Cercospora Leaf Blight", "soybean__cercospora_leaf_blight"),
    ("soybean_multiclass/*/Healthy", "soybean__healthy"),
    ("soybean_multiclass/*/Rust", "soybean__rust"),
    ("soybean_multiclass/*/Sudden Death Syndrome", "soybean__sudden_death_syndrome"),
    ("soybean_pests_br/Caterpillar", "soybean__caterpillar_damage"),
    ("soybean_pests_br/Diabrotica speciosa", "soybean__diabrotica_damage"),
    ("soybean_pests_br/Healthy", "soybean__healthy"),
    ("sunflower_bari_bd/*/Downy mildew", "sunflower__downy_mildew"),
    ("sunflower_bari_bd/*/Fresh Leaf", "sunflower__healthy"),
    ("sunflower_bari_bd/*/Gray mold", "sunflower__gray_mold"),
    ("sunflower_leaf_bd/*/Alternaria Leaf Spot", "sunflower__alternaria_leaf_spot"),
    ("sunflower_leaf_bd/*/Downy Mildew", "sunflower__downy_mildew"),
    ("sunflower_leaf_bd/*/Healthy", "sunflower__healthy"),
    ("sunflower_leaf_bd/*/Powdery Mildew", "sunflower__powdery_mildew"),
    ("wheat_leaf_et/*/Healthy", "wheat__healthy"),
    ("wheat_leaf_et/*/septoria", "wheat__septoria"),
    ("wheat_leaf_et/*/stripe_rust", "wheat__stripe_rust"),
    # wheat_n_leafrust_in "control": all leaves cut out onto black (not field-looking), and its diseased half is already
    # dropped, so black background would mean "healthy wheat" (user 2026-11-28: no lab photos)
]
# label in the file name
WHEAT_JIC = {"Septoria": "wheat__septoria", "YellowRust": "wheat__stripe_rust", "BrownRust": "wheat__leaf_rust", "Healthy": "wheat__healthy",
             "Mildew": "wheat__powdery_mildew"}
NLB_TILES = "data/agri/nlb_tiles"  # scripts/agri/nlb_drone_tiles.py; only background-flight dates, never its test dates
NLB_DRONE_MAX = 300  # per class: real drone tiles next to the leaf photos, not so many that "drone look" = this class
BARLEY_TILES = "data/agri/barley_tiles"  # scripts/agri/barley_field_tiles.py: <class>/*.jpg
MAIZE_N = {}  # N0 / N75 / NFull are fertiliser rates: the canopy photos show no visible difference
# South African maize: multi-label table; only photos with exactly one of these columns set are used
ZA = {"GLS": "maize__gray_leaf_spot", "NCLB": "maize__northern_leaf_blight", "PLS": "maize__phaeosphaeria_leaf_spot",
      "CR": "maize__common_rust", "SR": "maize__southern_rust", "NoFoliarSymptoms": "maize__healthy"}
NEARDOMAIN = {"soybean_mh_uav_in/Soyabean_UAV-Based_Image_Dataset/Healthy*/*": "soybean__healthy",
              "soybean_mh_uav_in/Soyabean_UAV-Based_Image_Dataset/*Pest_Attack/*": "soybean__caterpillar_damage",
              "soybean_mh_uav_in/Soyabean_UAV-Based_Image_Dataset/Soyabean_Mosaic/*": "soybean__mosaic",
              "soybean_mh_uav_in/Soyabean_UAV-Based_Image_Dataset/Soyabean_Rust/*": "soybean__rust"}


def images_in(d):
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(IMG))


def collect():
    """-> [(src path, class, source set)], [(src path, class)] near-domain"""
    items, near = [], []
    for d, _, _ in os.walk(SRC):
        rel = os.path.relpath(d, SRC).replace(os.sep, "/")
        for pat, cls in NEARDOMAIN.items():
            if fnmatch.fnmatch(rel, pat):
                near += [(p, cls) for p in images_in(d)]
                break
        else:
            for pat, cls in FOLDERS:
                if fnmatch.fnmatch(rel, pat):
                    if cls:
                        items += [(p, cls, rel.split("/")[0]) for p in images_in(d)]
                    break
    d = f"{SRC}/wheat_jic/Long 2023 Plant Path 999 photos"
    for p in images_in(d):
        cls = WHEAT_JIC.get(re.match(r"[A-Za-z]+", os.path.basename(p)).group())
        if cls:
            items.append((p, cls, "wheat_jic"))
    for p in images_in(f"{SRC}/maize_n_deficiency/Images"):
        cls = MAIZE_N.get(os.path.basename(p).split(" ")[0])
        if cls:
            items.append((p, cls, "maize_n_deficiency"))
    d = f"{SRC}/maize_field_za/leaf_images/leaf_images"
    on_disk = {f.lower(): f for f in os.listdir(d)}
    za, missing = 0, 0
    for r in csv.DictReader(open(f"{SRC}/maize_field_za/Database.csv", encoding="utf-8", errors="replace")):
        hit = [c for c in ZA if r[c] == "1"]
        extra = r["Other"] == "1" or r["UnidentifiedDisease"] == "1"
        if len(hit) == 1 and not extra:
            f = on_disk.get(os.path.basename(r["filePath"]).lower())
            if f:
                items.append((f"{d}/{f}", ZA[hit[0]], "maize_field_za")); za += 1
            else:
                missing += 1
    assert missing < 0.05 * max(za, 1), f"maize_field_za: {missing} labelled photos not found on disk"
    # grapevine esca, Spain: phone photos of whole vines in the field, esca YES / NO per plant
    d = f"{SRC}/grape_escayard/PLANTs_SmartPhonePhotos_JPG/PLANTs_SmartPhonePhotos_JPG"
    for r in csv.DictReader(open(f"{SRC}/grape_escayard/datasheet.csv", encoding="utf-8-sig")):
        if r["Esca"] in ("YES", "NO") and os.path.exists(f"{d}/{r['File']}"):
            items.append((f"{d}/{r['File']}", "grape__esca" if r["Esca"] == "YES" else "grape__healthy", "grape_escayard"))
    # real drone tiles of maize NLB and healthy canopy
    rng = random.Random(0)
    tiles = list(csv.DictReader(open(f"{NLB_TILES}/index.csv")))
    for split, cls in (("train", "maize__northern_leaf_blight"), ("bg", "maize__healthy")):
        fs = sorted(r["file"] for r in tiles if r["split"] == split)
        items += [(f"{NLB_TILES}/{f}", cls, "maize_nlb_drone") for f in rng.sample(fs, min(NLB_DRONE_MAX, len(fs)))]
    for d in sorted(glob.glob(f"{BARLEY_TILES}/*/")):
        items += [(p, "barley__" + os.path.basename(d.rstrip("/\\")), "barley_mt_drone") for p in images_in(d)]
    return items, near


def file_hash(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def split_and_balance(items, per_class, min_images, max_copies=4, min_train=0, seed=0):
    """items: [(path, class, set)] unique photos -> ([(path, class, set, split, copy_no)], kept classes, dropped classes)
    per_class 0 = no cap: target = the biggest class's train count, small classes get <= max_copies copies per original"""
    rng = random.Random(seed)
    by = collections.defaultdict(list)
    for it in items:
        by[it[1]].append(it)
    out, dropped, trains = [], {}, {}
    for cls in sorted(by):
        its = sorted(by[cls])
        if len(its) < min_images:
            dropped[cls] = len(its)
            continue
        rng.shuffle(its)
        nv = nt = max(1, round(0.1 * len(its)))
        # a file named "grp-<g>__..." goes to the same split as the rest of its group (near-copies: overlapping drone
        # frames, many views of one plot); any other file is its own group, which gives the plain 80/10/10 cut
        groups = collections.defaultdict(list)
        for it in its:
            b = os.path.basename(it[0])
            groups[b.split("__")[0] if b.startswith("grp-") else it[0]].append(it)
        val, test, train = [], [], []
        for g in groups.values():
            (val if len(val) < nv else test if len(test) < nt else train).extend(g)
        out += [(*it, "val", 0) for it in val] + [(*it, "test", 0) for it in test]
        trains[cls] = train
    target = per_class or max(len(t) for t in trains.values())
    for cls, train in trains.items():
        if len(train) >= target:
            out += [(*it, "train", 0) for it in rng.sample(train, target)]
        else:  # every original once, then copies spread evenly over the originals
            out += [(*it, "train", 0) for it in train]
            floor = min_train if cls.endswith("__healthy") else 0  # disease classes: filled by transfer_symptoms.py
            want = target if per_class else min(target, max(len(train) * (1 + max_copies), floor))
            for k in range(want - len(train)):
                out.append((*train[k % len(train)], "train", 1 + k // len(train)))
    return out, sorted({o[1] for o in out}), dropped


def load(p, side):
    im = cv2.imread(p, cv2.IMREAD_COLOR)  # EXIF rotation applied: classification only, no coordinates
    if im is None:
        return None
    s = side / max(im.shape[:2])
    if s < 1:
        im = cv2.resize(im, (round(im.shape[1] * s), round(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return im


def vary(im, rng):
    """a varied copy: quarter turn + rotate +-15 deg, zoom out 0.85x to in 1.4x, shifted centre, flips, sometimes a
    lower resolution (as if seen from further away) or a slight blur, brightness / contrast / saturation +-15 %.
    Hue is left alone: the colour of a symptom (yellow, brown) is part of its label."""
    im = np.rot90(im, rng.randint(0, 3))
    h, w = im.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2 + rng.uniform(-0.1, 0.1) * w, h / 2 + rng.uniform(-0.1, 0.1) * h),
                                rng.uniform(-15, 15), rng.uniform(0.85, 1.4))
    im = cv2.warpAffine(np.ascontiguousarray(im), M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    if rng.random() < 0.5:
        im = im[:, ::-1]
    if rng.random() < 0.3:
        im = im[::-1]
    if rng.random() < 0.3:
        s = rng.uniform(0.4, 0.8)
        im = cv2.resize(cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
    elif rng.random() < 0.2:
        im = cv2.GaussianBlur(im, (0, 0), rng.uniform(0.5, 1.2))
    im = im.astype(np.float32) * rng.uniform(0.85, 1.15) + rng.uniform(-15, 15)
    sat = rng.uniform(0.85, 1.15)
    im = im.mean(2, keepdims=True) * (1 - sat) + im * sat
    return np.clip(im, 0, 255).astype(np.uint8)


def write_one(job):
    src, dest, copy_no, side = job
    im = load(src, side)
    if im is None or broken(im):
        return dest, False
    if copy_no:
        im = vary(im, random.Random(f"{dest}#{copy_no}"))
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    cv2.imwrite(dest, im, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return dest, True


def on_paper(p):
    """leaf on white paper / board (> 15 % bright colourless): lab-style, not a field photo (user 2026-11-28)"""
    from transfer_symptoms import paper, read_small
    im = read_small(p, 512)
    return p, im is not None and paper(im)


def broken(im):
    """truncated JPEGs decode with a flat mid-grey (128) block at the bottom; white lab backgrounds are not grey"""
    tail = im[-max(4, im.shape[0] // 8):]
    return float(tail.std()) < 1.0 and 120 < float(tail.mean()) < 136


def main(a):
    items, near = collect()
    seen, uniq, dups = set(), [], 0
    for it in sorted(items):
        h = file_hash(it[0])
        if h in seen:
            dups += 1
            continue
        seen.add(h)
        uniq.append(it)
    with mp.Pool(a.workers) as pool:
        flat = {p for p, f in pool.imap_unordered(on_paper, [it[0] for it in uniq], chunksize=64) if f}
    print(f"{len(flat)} leaf-on-paper photos dropped: {collections.Counter(it[2] for it in uniq if it[0] in flat)}")
    uniq = [it for it in uniq if it[0] not in flat]
    rows, classes, dropped = split_and_balance(uniq, a.per_class, a.min_images, a.max_copies, a.min_train)
    cnt = collections.Counter((r[1], r[3]) for r in rows)
    uniq_train = collections.Counter(r[1] for r in rows if r[3] == "train" and r[4] == 0)
    print(f"{len(items)} labelled photos, {dups} exact duplicates removed, {len(classes)} classes, "
          f"dropped (< {a.min_images}): {dropped}")
    print(f"{'class':40s} unique_train  copies  val  test")
    for c in classes:
        print(f"{c:40s} {uniq_train[c]:12d} {cnt[c, 'train'] - uniq_train[c]:7d} {cnt[c, 'val']:4d} {cnt[c, 'test']:5d}")
    print(f"near-domain soybean UAV: {collections.Counter(c for _, c in near)}")
    if a.dry_run:
        return
    if os.path.exists(a.out):
        shutil.rmtree(a.out)
    jobs, meta = [], []
    for i, (src, cls, sset, split, copy_no) in enumerate(rows):
        name = f"{sset}_{i:06d}" + (f"_copy{copy_no}" if copy_no else "") + ".jpg"
        jobs.append((src, f"{a.out}/{split}/{cls}/{name}", copy_no, a.side))
        meta.append((f"{split}/{cls}/{name}", split, cls, sset, os.path.relpath(src, SRC), copy_no))
    for i, (src, cls) in enumerate(near):
        name = f"soybean_mh_uav_{i:06d}.jpg"
        jobs.append((src, f"{a.out}/neardomain_soy_uav/{cls}/{name}", 0, a.side))
        meta.append((f"neardomain_soy_uav/{cls}/{name}", "neardomain_soy_uav", cls, "soybean_mh_uav_in", os.path.relpath(src, SRC), 0))
    with mp.Pool(a.workers) as pool:
        ok = dict(pool.imap_unordered(write_one, jobs, chunksize=64))
    bad = [m for m, j in zip(meta, jobs) if not ok[j[1]]]
    with open(f"{a.out}/manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "split", "class", "source_set", "source_file", "copy_no"])
        w.writerows(m for m, j in zip(meta, jobs) if ok[j[1]])
    with open(f"{a.out}/classes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "crop", "unique_train", "train", "val", "test"])
        for c in classes:
            w.writerow([c, c.split("__")[0], uniq_train[c], cnt[c, "train"], cnt[c, "val"], cnt[c, "test"]])
    print(f"written {len(jobs) - len(bad)} photos to {a.out}; {len(bad)} unreadable or truncated skipped: "
          f"{collections.Counter((b[1], b[2]) for b in bad)}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--per-class", type=int, default=0, help="0 = no cap (all photos; biggest class = target)")
    p.add_argument("--max-copies", type=int, default=4, help="per original, filling small classes (each photo seen <= 5x per epoch)")
    p.add_argument("--min-train", type=int, default=1500, help="healthy classes get at least this many train images")
    p.add_argument("--min-images", type=int, default=80)
    p.add_argument("--side", type=int, default=768)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default=OUT)
    p.add_argument("--dry-run", action="store_true")
    main(p.parse_args())
