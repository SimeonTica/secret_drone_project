"""Build cleaned, leakage-safe manifests for all solar PV datasets (fixes from the 2026-11-16 data audit).

    python scripts/pv/build_clean.py            # all datasets
    python scripts/pv/build_clean.py vn india   # only some

Writes data/pv/clean/<dataset>/... and data/pv/clean/SUMMARY.md. Nothing in the raw folders is modified.

Unified detection classes: 0 hotspot (Vietnam SingleHotSpot + MultiHotSpot, India F1), 1 bypass, 2 module
(whole module hot: Vietnam ModuleOpenCircuit). Box coordinates are pixels of the (possibly cropped) window.
"Ignore" regions are areas where the label is unreliable: the model is neither rewarded nor punished there.

Fixes applied (see memory/pv-data-audit):
  vn     merge Single/Multi -> hotspot; drop the duplicated box; boxes with dT <= 1 degC -> ignore; missed-label
         candidates (review task vn_missed) -> ignore, or a real box in val/test once reviewed as a fault;
         unlabelled small hot spots on panels >= 4 degC (e.g. junction boxes at Thien Tan) -> ignore; buffer frames dropped,
         crop frames used only through their crop windows; low-sun flight flagged; val/test frames (or crop
         windows) that overlap a train frame of the same flight by > 20 % (ORB registration, +-5 frames) dropped.
         Note: the same plant was flown several times the same day, so vn test = "same plants, other flight".
  india  only the 967 labelled frames with a real radiometric JPEG (no embedded 8-bit copies, no empty files),
         decoded to degC; keyed by full path. Split by plant: Plot_17 -> train, Plot_16 + Plot_18 -> test (the
         unseen-plant numbers). Labels are hotspot-only; weak boxes (dT <= 1) and unlabelled hot spots -> ignore.
  certh  re-split by original DJI frame + near-duplicates (union-find), so no frame is in two splits.
  raptor drop the 6 duplicate pairs with conflicting classes, keep one copy of the other 16; stratified split.
  suas   stratified split.
  dtu    frame table with irradiance/altitude parsed from the file name, usable = irradiance >= 600 W/m2,
         module Pmax from the IV curve.
  brazil per-frame linear counts->degC calibration from the 6 SDK points; split by site-day.
  alfaro / italy  frame tables (Italy boxes come from the review task italy_boxes).
"""
import collections
import csv
import glob
import hashlib
import io
import json
import os
import random
import re
import sys
import zipfile

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flir_rjpeg import decode as flir_decode  # noqa: E402
from pv_common import (PV, VN, W, H, hot_spots, register, seq_no, vn_frame_split,  # noqa: E402
                       vn_index, vn_labels, vn_reviewed, vn_temp)

OUT = PV / "clean"
SUMMARY = []
VN_MAP = {0: 0, 1: 0, 2: 1, 3: 2}
VN_NAMES = ["SingleHotSpot", "MultiHotSpot", "Bypass", "ModuleOpenCircuit"]
CLASSES = ["hotspot", "bypass", "module"]


def rel(p):
    return os.path.relpath(p, PV).replace(os.sep, "/")


def dump(obj, *parts):
    p = OUT.joinpath(*parts); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1 if isinstance(obj, dict) else None), encoding="utf-8")
    return p


def square(x, y, r):
    return [[x - r, y - r], [x + r, y - r], [x + r, y + r], [x - r, y + r]]


def box_dt(t, poly):
    x0, y0 = np.floor(poly.min(0)).astype(int); x1, y1 = np.ceil(poly.max(0)).astype(int)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, t.shape[1]), min(y1, t.shape[0])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    g = 15
    bx0, by0, bx1, by1 = max(x0 - g, 0), max(y0 - g, 0), min(x1 + g, t.shape[1]), min(y1 + g, t.shape[0])
    ring = t[by0:by1, bx0:bx1].copy(); ring[y0 - by0:y1 - by0, x0 - bx0:x1 - bx0] = np.nan
    return float(np.percentile(t[y0:y1, x0:x1], 99) - np.nanmedian(ring))


def near_any(x, y, polys, pad=10):
    for p in polys:
        p = np.asarray(p)
        if p[:, 0].min() - pad <= x <= p[:, 0].max() + pad and p[:, 1].min() - pad <= y <= p[:, 1].max() + pad:
            return True
    return False


def load_review(task):
    """Latest answer per item over all annotators of a review task (None if not reviewed)."""
    ans = {}
    for f in sorted(glob.glob(str(PV / "review" / task / "answers_*.jsonl"))):
        for line in open(f, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if r["id"] not in ans or r["time"] >= ans[r["id"]]["time"]:
                    ans[r["id"]] = r
    return ans


# ====================================================================== Vietnam
def build_vn():
    idx, labs, rev, split = vn_index(), vn_labels(), vn_reviewed(), vn_frame_split()
    task_p = PV / "review" / "vn_missed" / "task.json"
    cands = json.loads(task_p.read_text(encoding="utf-8"))["items"] if task_p.exists() else []
    answers = load_review("vn_missed")
    by_dst = collections.defaultdict(list)
    for c in cands:
        by_dst[(c["flight"], c["dst"])].append(c)
    crops = collections.defaultdict(list)
    for r in csv.DictReader(open(VN / "metadata/splits/frame_label_split_crops.csv", encoding="utf-8")):
        crops[(r["flight_id"], r["thermal_file"][:-4])].append(r)
    crop_boxes = collections.defaultdict(list)
    for r in csv.DictReader(open(VN / "metadata/splits/frame_label_split_crop_boxes.csv", encoding="utf-8")):
        crop_boxes[r["crop_id"]].append((int(r["class_id"]), np.array([float(r[k]) for k in ("x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4")]).reshape(4, 2)))
    flights_low_sun = {"TN19_20260411_31M_T1"}

    # ---- leakage: val/test frames or crop windows that overlap a training frame of the same flight
    seq = collections.defaultdict(dict)
    for (f, st_), r in split.items():
        seq[f][seq_no(st_)] = st_
    train_like = {k for k, r in split.items() if r["split"] == "train" or
                  (r["split"] == "crop" and any(c["split"] == "train" for c in crops.get(k, [])))}

    def overlap(key, region):
        f, st_ = key; n = seq_no(st_); t0 = None; best = 0.0
        x0, y0, x1, y1 = region
        for k in range(1, 6):
            for m in (n - k, n + k):
                nb = seq[f].get(m)
                if nb is None or (f, nb) not in train_like:
                    continue
                if t0 is None:
                    t0 = vn_temp(idx[key])
                M = register(vn_temp(idx[(f, nb)]), t0)
                if M is None:
                    continue
                c = np.float32([[0, 0], [W, 0], [W, H], [0, H]]); q = (M[:, :2] @ c.T).T + M[:, 2]
                a = np.zeros((H, W), np.uint8); cv2.fillPoly(a, [np.int32(q)], 1)
                best = max(best, float(a[y0:y1, x0:x1].mean()))
        return best

    stats = collections.Counter(); out = collections.defaultdict(list)
    for key, status in sorted(rev.items()):
        fl, st = key
        sp = split[key]["split"]
        if sp == "buffer":
            stats["dropped_buffer_frames"] += 1; continue
        t = vn_temp(idx[key])
        # ---- boxes of the full frame (dedupe, merge classes, weak boxes -> ignore)
        boxes, ignore, seen = [], [], set()
        for c, p in labs.get(key, []):
            k2 = (c, tuple(np.round(p, 1).ravel()))
            if k2 in seen:
                stats["duplicate_boxes_removed"] += 1; continue
            seen.add(k2)
            d = box_dt(t, p)
            if c in (0, 1) and d <= 1.0:
                ignore.append({"poly": p.round(2).tolist(), "reason": f"weak_{VN_NAMES[c]}_dT{d:.1f}"}); stats["weak_boxes_to_ignore"] += 1
            else:
                boxes.append({"cls": VN_MAP[c], "cls_orig": VN_NAMES[c], "poly": p.round(2).tolist(), "dt": round(d, 2)})
        # ---- missed-label candidates in this frame (reviewed faults become real boxes in every split)
        added = []
        for c in by_dst.get(key, []):
            a = answers.get(c["id"])
            choice = a["choice"] if a else None
            cls = {"hotspot": 0, "bypass": 1, "open_circuit": 2}.get(choice)
            if cls is not None:
                # add a real box: the source box carried over to this frame
                ts = vn_temp(idx[(fl, c["src"])]); M = register(ts, t)
                srcs = [p for cc, p in labs[(fl, c["src"])] if M is not None and np.linalg.norm(M[:, :2] @ p.mean(0) + M[:, 2] - [c["x"], c["y"]]) < 3]
                if srcs:
                    q = (M[:, :2] @ srcs[0].T).T + M[:, 2]
                    nb = {"cls": cls, "cls_orig": "reviewed_missed", "poly": q.round(2).tolist(), "dt": round(c["dt"], 2)}
                    boxes.append(nb); added.append(nb)
                    stats[f"reviewed_missed_added_as_box_{sp}"] += 1; continue
            if choice in ("not_fault", "misplaced"):
                stats["reviewed_not_fault"] += 1; continue
            ignore.append({"poly": square(c["x"], c["y"], 24), "reason": "missed_label_candidate" + ("" if a is None else "_" + str(choice))})
            stats["missed_candidates_to_ignore"] += 1
        # ---- other unlabelled hot spots (>= 4 degC above the local panel level) -> ignore
        #      (small blobs whose surroundings look like panel, so vegetation/ground is not picked up)
        polys = [b["poly"] for b in boxes] + [g["poly"] for g in ignore]
        for x, y, d, area in hot_spots(t):
            if not near_any(x, y, polys):
                ignore.append({"poly": square(x, y, max(12, int(np.sqrt(area)) + 8)), "reason": f"unlabelled_hot_spot_dT{d:.0f}"})
                stats["unlabelled_hot_spots_to_ignore"] += 1
        flags = (["low_sun"] if fl in flights_low_sun else []) + (["reviewed_negative"] if status != "positive" else [])
        base = {"dataset": "vn", "farm": fl.split("_")[0], "flight": fl, "file": st + ".JPG", "temp": rel(idx[key]),
                "flags": flags}

        def emit(item_split, window, bxs, ign, suffix=""):
            out[item_split].append(dict(base, id=f"vn|{fl}|{st}{suffix}", window=window, boxes=bxs, ignore=ign,
                                        negative=not bxs))
            stats[f"{item_split}_items"] += 1; stats[f"{item_split}_boxes"] += len(bxs)

        if sp == "crop":
            for cr in crops.get(key, []):
                x0, y0, x1, y1 = (int(cr[k]) for k in ("x0", "y0", "x1", "y1"))
                if cr["split"] in ("val", "test") and overlap(key, (x0, y0, x1, y1)) > 0.2:
                    stats[f"{cr['split']}_crop_windows_dropped_overlap_with_train"] += 1; continue
                bx = [{"cls": VN_MAP[c], "cls_orig": VN_NAMES[c], "poly": p.round(2).tolist(), "dt": None} for c, p in crop_boxes[cr["crop_id"]]]
                for nb in added:                      # reviewed missed faults whose centre lies in this window
                    q = np.array(nb["poly"]) - [x0, y0]; cx, cy = q.mean(0)
                    if 0 <= cx < x1 - x0 and 0 <= cy < y1 - y0:
                        bx.append(dict(nb, poly=q.round(2).tolist()))
                ig = []
                for g in ignore:
                    q = np.array(g["poly"]) - [x0, y0]
                    if (q[:, 0].max() > 0) and (q[:, 1].max() > 0) and (q[:, 0].min() < x1 - x0) and (q[:, 1].min() < y1 - y0):
                        ig.append({"poly": q.round(2).tolist(), "reason": g["reason"]})
                emit(cr["split"], [x0, y0, x1, y1], bx, ig, "|" + cr["crop_id"])
        else:
            if sp in ("val", "test") and overlap(key, (0, 0, W, H)) > 0.2:
                stats[f"{sp}_frames_dropped_overlap_with_train"] += 1; continue
            emit(sp, [0, 0, W, H], boxes, ignore)
    for sp, items in out.items():
        dump(items, "vn", f"{sp}.json")
    cls_counts = {sp: dict(collections.Counter(CLASSES[b["cls"]] for it in items for b in it["boxes"])) for sp, items in out.items()}
    neg = {sp: sum(it["negative"] for it in items) for sp, items in out.items()}
    SUMMARY.append(("Vietnam UAVPV", dict(stats), {"classes per split": cls_counts, "negative items per split": neg,
                                                    "missed-label answers so far": len(answers)}))


# ====================================================================== India
def build_india():
    stats = collections.Counter(); items = []
    tdir = OUT / "india" / "temps"; tdir.mkdir(parents=True, exist_ok=True)
    for zp in sorted(glob.glob(str(PV / "india_hf" / "Plot_*.zip"))):
        z = zipfile.ZipFile(zp); inf = {i.filename: i for i in z.infolist() if not i.is_dir()}
        imgs = {os.path.splitext(n)[0]: n for n in inf if n.lower().endswith(".jpg")}
        for j in sorted(n for n in inf if n.lower().endswith(".json")):
            img = imgs.get(os.path.splitext(j)[0])
            if img is None:
                stats["labels_without_radiometric_image_dropped"] += 1; continue
            if inf[img].file_size == 0:
                stats["empty_image_dropped"] += 1; continue
            try:
                t, m = flir_decode(z.read(img))
            except Exception:
                stats["decode_failed_dropped"] += 1; continue
            d = json.loads(z.read(j))
            boxes, ignore = [], []
            for s in d.get("shapes", []):
                p = np.array(s["points"], float)
                x0, y0 = p.min(0); x1, y1 = p.max(0)
                if x1 - x0 < 1 or y1 - y0 < 1:
                    stats["degenerate_box_dropped"] += 1; continue
                poly = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
                dt = round(box_dt(t, np.array([[x0, y0], [x1, y1]])), 2)
                if dt <= 1.0:
                    ignore.append({"poly": poly, "reason": f"weak_F1_dT{dt:.1f}"}); stats["weak_boxes_to_ignore"] += 1
                else:
                    boxes.append({"cls": 0, "cls_orig": s.get("label"), "poly": poly, "dt": dt})
            polys = [b["poly"] for b in boxes] + [g["poly"] for g in ignore]
            for x, y, dd, area in hot_spots(t):
                if not near_any(x, y, polys):
                    ignore.append({"poly": square(x, y, max(12, int(np.sqrt(area)) + 8)), "reason": f"unlabelled_hot_spot_dT{dd:.0f}"})
                    stats["unlabelled_hot_spots_to_ignore"] += 1
            plot = os.path.basename(zp).split("_50")[0]
            uid = hashlib.md5(img.encode()).hexdigest()[:12]
            tp = tdir / f"{plot}_{uid}.npz"
            if not tp.exists():
                np.savez_compressed(tp, temp_c=t.astype(np.float16))
            items.append({"dataset": "india", "id": f"india|{img}", "zip": rel(zp), "member": img, "plot": plot,
                          "temp": rel(tp), "window": [0, 0, t.shape[1], t.shape[0]], "boxes": boxes, "ignore": ignore,
                          "negative": not boxes, "flags": ["hotspot_only_boxes"], "emissivity": round(m["emissivity"], 3)})
            stats[f"{plot}_frames"] += 1; stats["boxes"] += len(boxes)
    train = [i for i in items if i["plot"] == "Plot_17"]; test = [i for i in items if i["plot"] != "Plot_17"]
    dump(train, "india", "train.json"); dump(test, "india", "test.json")
    stats["train_frames(Plot_17)"] = len(train); stats["train_boxes"] = sum(len(i["boxes"]) for i in train)
    stats["test_frames(Plot_16+18)"] = len(test); stats["test_boxes"] = sum(len(i["boxes"]) for i in test)
    dts = np.array([b["dt"] for it in items for b in it["boxes"]])
    SUMMARY.append(("India 3x50 MW (Plot_17 train, Plot_16 + 18 unseen-plant test)", dict(stats), {"labelled hotspot dT median": round(float(np.median(dts)), 2) if len(dts) else None}))


# ====================================================================== CERTH
def ahash(im, n=8):
    a = np.asarray(im.convert("L").resize((n + 1, n), Image.BILINEAR), np.float32)
    return (a[:, 1:] > a[:, :-1]).ravel()


def build_certh(seed=0):
    root = glob.glob(str(PV / "zenodo_certh/raw/*"))[0]
    files = []
    for sp in ("train", "val", "test"):
        for p in sorted(glob.glob(os.path.join(root, sp, "images", "*"))):
            lab = os.path.join(root, sp, "labels", os.path.splitext(os.path.basename(p))[0] + ".txt")
            files.append((p, lab if os.path.exists(lab) else None))
    stats = collections.Counter()
    files = [f for f in files if f[1] or stats.update(["image_without_label_dropped"])]
    # union-find over: same original DJI frame name, byte-identical, aHash distance <= 2
    parent = list(range(len(files)))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    def union(a, b):
        parent[find(a)] = find(b)
    keyidx = {}
    hs = []
    for i, (p, _) in enumerate(files):
        for key in (re.sub(r"\.rf\..*", "", os.path.basename(p)), hashlib.md5(open(p, "rb").read()).hexdigest()):
            if key in keyidx:
                union(i, keyidx[key])
            else:
                keyidx[key] = i
        hs.append(ahash(Image.open(p)))
    Hm = np.array(hs)
    for i in range(len(files)):
        for j in np.where((Hm[i + 1:] != Hm[i]).sum(1) <= 2)[0] + i + 1:
            union(i, int(j))
    groups = collections.defaultdict(list)
    for i in range(len(files)):
        groups[find(i)].append(i)
    keys = sorted(groups, key=lambda g: min(files[i][0] for i in groups[g]))
    random.Random(seed).shuffle(keys)
    n = len(keys); cut = {"train": keys[:int(.7 * n)], "val": keys[int(.7 * n):int(.85 * n)], "test": keys[int(.85 * n):]}
    for sp, ks in cut.items():
        # keep ONE file per group (the copies are identical or near-identical)
        sel = [files[min(groups[g], key=lambda i: files[i][0])] for g in ks]
        dump([{"image": rel(p), "label": rel(l)} for p, l in sel], "certh", f"{sp}.json")
        stats[f"{sp}_groups(images)"] = len(sel)
    stats["files_before"] = len(files); stats["groups_after_dedup"] = n
    SUMMARY.append(("CERTH (panel boxes, re-split)", dict(stats), {}))


# ====================================================================== Raptor Maps / sUAS (classification crops)
def stratified(items, key, seed=0, fr=(0.7, 0.15)):
    by = collections.defaultdict(list)
    for it in items:
        by[it[key]].append(it)
    out = {"train": [], "val": [], "test": []}
    rng = random.Random(seed)
    for k in sorted(by):
        v = sorted(by[k], key=lambda x: x["file"]); rng.shuffle(v)
        a, b = int(round(fr[0] * len(v))), int(round((fr[0] + fr[1]) * len(v)))
        out["train"] += v[:a]; out["val"] += v[a:b]; out["test"] += v[b:]
    return out


def build_raptor():
    mp = glob.glob(str(PV / "raptor_maps/raw/**/module_metadata.json"), recursive=True)[0]; base = os.path.dirname(mp)
    meta = json.load(open(mp))
    groups = collections.defaultdict(list)
    for k, v in meta.items():
        p = os.path.join(base, v["image_filepath"])
        groups[hashlib.md5(open(p, "rb").read()).hexdigest()].append({"file": rel(p), "cls": v["anomaly_class"]})
    stats = collections.Counter(); items = []
    for g in groups.values():
        if len({x["cls"] for x in g}) > 1:
            stats["conflicting_duplicates_dropped"] += len(g); continue
        if len(g) > 1:
            stats["same_class_duplicates_removed"] += len(g) - 1
        items.append(g[0])
    sp = stratified(items, "cls")
    for k, v in sp.items():
        dump(v, "raptor", f"{k}.json"); stats[f"{k}"] = len(v)
    SUMMARY.append(("Raptor Maps crops", dict(stats), {"classes": dict(collections.Counter(x["cls"] for x in items))}))


def build_suas():
    z = zipfile.ZipFile(PV / "suas" / "suas.zip")
    names = {"1": "Cell", "2": "Multi-Cell", "3": "Open-Circuit Substring", "4": "Open-Circuit", "5": "Open-Circuit Multi-Substring",
             "6": "Short-Circuit Substring", "7": "Short-Circuit", "8": "Normal"}
    outdir = PV / "suas" / "raw"
    items = []
    for i in z.infolist():
        if i.is_dir() or not i.filename.lower().endswith((".jpg", ".png")):
            continue
        dst = outdir / i.filename
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True); dst.write_bytes(z.read(i.filename))
        c = os.path.basename(os.path.dirname(i.filename))
        items.append({"file": rel(dst), "cls": names.get(c, c)})
    sp = stratified(items, "cls")
    stats = {k: len(v) for k, v in sp.items()}
    for k, v in sp.items():
        dump(v, "suas", f"{k}.json")
    SUMMARY.append(("sUAS crops", stats, {"classes": dict(collections.Counter(x["cls"] for x in items))}))


# ====================================================================== DTU
def build_dtu():
    root = PV / "dtu_irt/raw/IRT DATASET"
    frames, modules = [], []
    for irt in sorted(glob.glob(str(root / "*" / "*" / "IRT"))):
        mod = os.path.dirname(irt); cat = os.path.basename(os.path.dirname(mod)); mname = os.path.basename(mod)
        pmax = None
        for c in glob.glob(os.path.join(mod, "*.csv")):
            rows = []
            for line in open(c, encoding="utf-8", errors="replace"):
                v = re.split(r"[;,\t]", line)
                try:
                    rows.append([float(v[0]), float(v[1])])
                except (ValueError, IndexError):
                    pass
            if len(rows) >= 10:
                a = np.array(rows); pmax = round(float((a[:, 0] * a[:, 1]).max()), 1)
        modules.append({"category": cat, "module": mname, "pmax_w": pmax, "iv_measured": pmax is not None})
        for r in sorted(glob.glob(os.path.join(irt, "*.raw"))):
            nm = os.path.basename(r)
            irr = re.search(r"_(abv800|800|600|200)(?:_|\.|$)", nm.replace(" - Copy", ""))
            alt = re.search(r"_(\d+)m", nm)
            irr_v = irr.group(1) if irr else None
            t = np.fromfile(r, np.float32).reshape(363, 605)
            frames.append({"category": cat, "module": mname, "raw": rel(r), "irradiance": irr_v,
                           "altitude_m": int(alt.group(1)) if alt else None,
                           "usable": irr_v in ("600", "800", "abv800"),
                           "dt_p995": round(float(np.percentile(t, 99.5) - np.median(t)), 2)})
    dump(frames, "dtu", "frames.json"); dump(modules, "dtu", "modules.json")
    st = collections.Counter(f["category"] for f in frames if f["usable"])
    SUMMARY.append(("DTU lab (severity check)", {"frames": len(frames), "usable_frames_>=600Wm2": sum(f["usable"] for f in frames),
                                                  "modules": len(modules), "modules_with_IV": sum(m["iv_measured"] for m in modules)},
                    {"usable frames per category": dict(st)}))


# ====================================================================== Brazil
def build_brazil():
    br = PV / "br_m30t"
    pts = collections.defaultdict(list)
    for r in csv.DictReader(open(br / "points.csv", encoding="utf-8")):
        pts[r["frame_id"]].append((int(r["x"]), int(r["y"]), float(r["temp_c"])))
    fr = list(csv.DictReader(open(br / "frames.csv", encoding="utf-8")))
    sessions = sorted({r["session"] for r in fr})
    test_session = sessions[-1]
    tdir = OUT / "brazil" / "temps"; tdir.mkdir(parents=True, exist_ok=True)
    items = collections.defaultdict(list); resid = []
    for r in fr:
        a = np.array(Image.open(br / "frames_png" / f"{r['frame_id']}.png")).astype(np.float64)
        p = pts[r["frame_id"]]; c = np.array([a[y, x] for x, y, _ in p]); tt = np.array([q[2] for q in p])
        k, b = np.linalg.lstsq(np.c_[c, np.ones_like(c)], tt, rcond=None)[0]
        resid.append(np.abs(k * c + b - tt).max())
        tp = tdir / f"{r['frame_id']}.npz"
        if not tp.exists():
            np.savez_compressed(tp, temp_c=(k * a + b).astype(np.float16))
        sp = "test" if r["session"] == test_session else "train"
        items[sp].append({"dataset": "brazil", "id": f"brazil|{r['frame_id']}", "flight": r["flight"], "session": r["session"],
                          "temp": rel(tp), "window": [0, 0, 640, 512], "boxes": [], "ignore": [], "negative": None,
                          "flags": ["unlabelled", "calibrated_from_6_points"], "calib_max_err_c": round(float(resid[-1]), 2)})
    for sp, v in items.items():
        dump(v, "brazil", f"{sp}.json")
    SUMMARY.append(("Brazil M30T (unlabelled)", {k: len(v) for k, v in items.items()},
                    {"split": f"by site-day; test session = {test_session}", "calib max err median degC": round(float(np.median(resid)), 2)}))


# ====================================================================== Alfaro / Italy
def build_alfaro():
    items = []
    for p in sorted(glob.glob(str(PV / "mendeley_alfaro/raw/**/*.jpg"), recursive=True)):
        parts = rel(p).split("/")
        items.append({"dataset": "alfaro", "file": rel(p), "day": parts[3], "side": parts[5]})
    dump(items, "alfaro", "frames.json")
    SUMMARY.append(("Alfaro Colombia (4-panel string)", {"frames": len(items)}, {"days": dict(collections.Counter(i["day"] for i in items))}))


def build_italy():
    ans = load_review("italy_boxes")
    items = []
    for p in sorted(glob.glob(str(PV / "mendeley_catanzaro/raw/*/*.JPG"))):
        a = ans.get(os.path.basename(p))
        if a is None:                         # only the reviewed images are used (decided 2026-11-16: 8 of 30)
            continue
        items.append({"dataset": "italy", "file": rel(p), "reviewed": a is not None,
                      "boxes_norm": a["boxes"] if a else None, "flags": ["temps_need_dji_sdk"]})
    dump(items, "italy", "test.json")
    SUMMARY.append(("Italy Catanzaro (unseen-farm test)", {"images": len(items), "boxes": sum(len(i["boxes_norm"] or []) for i in items)}, {}))


# ======================================================================
BUILDERS = {"vn": build_vn, "india": build_india, "certh": build_certh, "raptor": build_raptor, "suas": build_suas,
            "dtu": build_dtu, "brazil": build_brazil, "alfaro": build_alfaro, "italy": build_italy}

if __name__ == "__main__":
    which = sys.argv[1:] or list(BUILDERS)
    for w in which:
        print(f"== {w}", flush=True)
        BUILDERS[w]()
        print("  ", SUMMARY[-1][1], SUMMARY[-1][2], flush=True)
    if not sys.argv[1:]:
        lines = ["# Cleaned solar PV data (generated by scripts/pv/build_clean.py)", "",
                 "Classes: 0 hotspot, 1 bypass, 2 module. Fixes: see the docstring of build_clean.py.", ""]
        for name, st, extra in SUMMARY:
            lines += [f"## {name}", ""] + [f"- {k}: {v}" for k, v in st.items()] + [f"- {k}: {v}" for k, v in extra.items()] + [""]
        (OUT / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
        print("wrote", OUT / "SUMMARY.md")
