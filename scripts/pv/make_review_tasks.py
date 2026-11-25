"""Build review tasks for scripts/pv/review_server.py.

    python scripts/pv/make_review_tasks.py vn_missed      # Vietnam: spots labelled in one frame but not in the next
    python scripts/pv/make_review_tasks.py italy_boxes    # Catanzaro (Italy): draw fault boxes on 30 images
    python scripts/pv/make_review_tasks.py false_alarms --pred outputs/deim_dfine_s_pv/pred_last [--thr 0.4]
                                                          # detections that hit no label: real fault or false alarm?

Output: data/pv/review/<task>/task.json + img/. A task folder that already holds answers is NOT rebuilt
unless --force is given (rebuilding deletes the folder, answers included).
"""
import argparse
import glob
import json
import os
import pathlib
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pv_common import (PV, VN_CLASSES, W, H, local_dt, register, render_dt, seq_no,  # noqa: E402
                       vn_frame_split, vn_index, vn_labels, vn_temp)

OUT = PV / "review"
FORCE = False


def fresh(out):
    """Empty task folder; refuses to delete one that already holds answers (unless --force)."""
    if not FORCE and list(out.glob("answers_*.jsonl")):
        raise SystemExit(f"{out} already has answers ({', '.join(p.name for p in out.glob('answers_*.jsonl'))}); "
                         "rebuilding would delete them. Use --force (copy the answers somewhere first).")
    shutil.rmtree(out, ignore_errors=True); (out / "img").mkdir(parents=True)
COL = [(60, 60, 255), (0, 176, 255), (255, 208, 0), (0, 255, 124)]   # BGR per Vietnam class


def draw_boxes(im, boxes, scale=1, thick=1):
    for c, p in boxes:
        cv2.polylines(im, [np.int32(p * scale)], True, COL[c], thick)
    return im


def crop(im, x, y, r=48, zoom=4):
    h, w = im.shape[:2]
    x0, y0 = int(np.clip(x - r, 0, w - 2 * r)), int(np.clip(y - r, 0, h - 2 * r))
    return cv2.resize(im[y0:y0 + 2 * r, x0:x0 + 2 * r], None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST), (x0, y0)


def vn_missed(min_dt: float):
    """Boxes of frame A that, mapped into the neighbouring frame B, land on a spot with no box but that is as hot
    as a typical labelled spot. Both directions (n->n+1 and n+1->n) are checked; candidates are de-duplicated."""
    idx, labs, split = vn_index(), vn_labels(), vn_frame_split()
    by = {}
    for (fl, st) in labs:
        by.setdefault(fl, []).append(st)
    cands = []
    for fl, sts in by.items():
        d = {seq_no(s): s for s in sts}
        for s in sts:
            n = d.get(seq_no(s) + 1)
            if not n:
                continue
            ta, tb = vn_temp(idx[(fl, s)]), vn_temp(idx[(fl, n)])
            for (A, B, tA, tB) in ((s, n, ta, tb), (n, s, tb, ta)):
                M = register(tA, tB)
                if M is None:
                    continue
                for c, p in labs[(fl, A)]:
                    q = M[:, :2] @ p.mean(0) + M[:, 2]
                    if not (25 < q[0] < W - 25 and 25 < q[1] < H - 25):
                        continue
                    if any(np.linalg.norm(q - pb.mean(0)) < 12 for _, pb in labs[(fl, B)]):
                        continue
                    dt = local_dt(tB, *q)
                    if dt >= min_dt:
                        cands.append(dict(flight=fl, src=A, dst=B, cls=c, x=float(q[0]), y=float(q[1]), dt=dt,
                                          src_box=p, M=M))
    # de-duplicate: the same missing spot can be found from both neighbours
    keep = []
    for c in sorted(cands, key=lambda c: -c["dt"]):
        if not any(k["flight"] == c["flight"] and k["dst"] == c["dst"] and np.hypot(k["x"] - c["x"], k["y"] - c["y"]) < 15 for k in keep):
            keep.append(c)
    order = {"test": 0, "val": 1, "train": 2}
    for c in keep:
        c["split"] = split.get((c["flight"], c["dst"]), {}).get("split", "?")
    keep.sort(key=lambda c: (order.get(c["split"], 3), -c["dt"]))

    out = OUT / "vn_missed"; fresh(out)
    items = []
    for k, c in enumerate(keep):
        fl = c["flight"]
        ta, tb = vn_temp(idx[(fl, c["src"])]), vn_temp(idx[(fl, c["dst"])])
        a = draw_boxes(render_dt(ta), labs[(fl, c["src"])])
        cv2.polylines(a, [np.int32(c["src_box"])], True, (255, 255, 255), 2)
        b = draw_boxes(render_dt(tb), labs[(fl, c["dst"])])
        sx, sy = c["src_box"].mean(0)
        za, za_off = crop(render_dt(ta), sx, sy); zb, (x0, y0) = crop(render_dt(tb), c["x"], c["y"])
        cv2.circle(b, (int(c["x"]), int(c["y"])), 22, (255, 0, 255), 2)
        cv2.circle(zb, (int((c["x"] - x0) * 4), int((c["y"] - y0) * 4)), 60, (255, 0, 255), 2)
        cv2.polylines(za, [np.int32((c["src_box"] - za_off) * 4)], True, (255, 255, 255), 2)
        names = [f"{k:04d}_a.png", f"{k:04d}_b.png", f"{k:04d}_za.png", f"{k:04d}_zb.png"]
        for nm, im in zip(names, (a, b, za, zb)):
            cv2.imwrite(str(out / "img" / nm), im)
        items.append({
            "id": f"{fl}|{c['dst']}|{int(c['x'])}|{int(c['y'])}",
            "info": f"split: {c['split']} · flight {fl}\nlabelled in {c['src']} as {VN_CLASSES[c['cls']]} · "
                    f"NO box in {c['dst']} at the circle · spot there is {c['dt']:.1f} °C above its surroundings",
            "images": [
                {"src": "img/" + names[2], "caption": f"ZOOM frame {c['src'][-9:]}: labelled box (white)"},
                {"src": "img/" + names[3], "caption": f"ZOOM frame {c['dst'][-9:]}: same place (magenta), no box"},
                {"src": "img/" + names[0], "caption": f"frame {c['src'][-9:]} (white = the labelled box)"},
                {"src": "img/" + names[1], "caption": f"frame {c['dst'][-9:]} (magenta circle = where it should be)"},
            ],
            "split": c["split"], "flight": fl, "dst": c["dst"], "src": c["src"], "x": c["x"], "y": c["y"],
            "src_class": VN_CLASSES[c["cls"]], "dt": round(c["dt"], 2),
        })
    task = {
        "title": "Vietnam: missed labels",
        "mode": "choice",
        "question": "Is there a real fault inside the magenta circle (right zoom), the same one as in the white box (left zoom)?",
        "help": "Colours = temperature relative to the panels (black/purple = normal, orange/yellow = hotter).\n"
                "Box colours: red = single hotspot, orange = multi hotspot, blue = bypass, green = open circuit.\n"
                "Items are ordered test first, then val, then train. Test + val matter most; train is optional.",
        "options": [
            {"key": "hotspot", "label": "Fault: hotspot (missed label)"},
            {"key": "bypass", "label": "Fault: bypass / substring (missed label)"},
            {"key": "open_circuit", "label": "Fault: whole module hot (missed label)"},
            {"key": "not_fault", "label": "Not a fault (nothing hot / reflection / ground)"},
            {"key": "misplaced", "label": "Circle is in the wrong place"},
            {"key": "unsure", "label": "Unsure"},
        ],
        "items": items,
    }
    (out / "task.json").write_text(json.dumps(task, indent=1), encoding="utf-8")
    from collections import Counter
    print(f"vn_missed: {len(items)} candidates (min dT {min_dt} °C) by split {dict(Counter(i['split'] for i in items))} -> {out}")


def italy_boxes():
    src = sorted(glob.glob(str(PV / "mendeley_catanzaro/raw/*/*.JPG")))
    out = OUT / "italy_boxes"; fresh(out)
    items = []
    for p in src:
        im = cv2.imread(p)                    # the visible preview inside the DJI R-JPEG (temperatures need the DJI SDK)
        nm = os.path.basename(p)[:-4] + ".png"
        cv2.imwrite(str(out / "img" / nm), im)
        items.append({"id": os.path.basename(p), "info": os.path.basename(p), "images": [{"src": "img/" + nm, "caption": "DJI H20T preview, 1.8 MW rooftop plant, Catanzaro (Italy)"}]})
    task = {
        "title": "Italy (Catanzaro): draw fault boxes",
        "mode": "boxes",
        "question": "Draw a box around every faulty module (or the faulty part of it), then pick its class. If there is no fault, press N.",
        "help": "Drag on the image to draw a box; the selected class button is used for new boxes. Click a box to select it, "
                "then a class button (or 1-5) to change it, Delete to remove it. S = save and next.\n"
                "Hotspot = one or a few hot cells · Bypass = a hot third of a module (one substring) · "
                "Module hot = whole module uniformly warm (open or short circuit) · String/sub-string = several modules in a row warm.",
        "classes": [
            {"key": "hotspot", "label": "Hotspot"},
            {"key": "bypass", "label": "Bypass (1/3 module)"},
            {"key": "module", "label": "Whole module hot"},
            {"key": "string", "label": "Several modules in a row"},
            {"key": "other", "label": "Other / unsure"},
        ],
        "items": items,
    }
    (out / "task.json").write_text(json.dumps(task, indent=1), encoding="utf-8")
    print(f"italy_boxes: {len(items)} images -> {out}")


def false_alarms(pred_dir, sets, thr, with_ignored, name):
    """Detections (scripts/pv/eval_pv.py predictions) that hit no labelled fault: is it a real (unlabelled) fault
    or a false alarm? Answers turn into new labels or confirmed false alarms. Images come from the exported COCO
    PNGs (their red channel is dT -3..+9 degC, the same scale as render_dt)."""
    from eval_pv import _xyxy, hit
    coco_dir = PV / "coco"
    out = OUT / name; fresh(out)
    items = []
    for s in sets:
        coco = json.load(open(coco_dir / f"{s}.json", encoding="utf-8"))
        preds = json.load(open(pathlib.Path(pred_dir) / f"{s}.json", encoding="utf-8"))
        ims = {im["id"]: im for im in coco["images"]}
        gt, ign = {}, {}
        for a in coco["annotations"]:
            if a["iscrowd"]:
                if a["category_id"] == 1:
                    ign.setdefault(a["image_id"], []).append(_xyxy(a["bbox"]))
            else:
                gt.setdefault(a["image_id"], []).append((a["category_id"], _xyxy(a["bbox"])))
        cand = {}
        for d in sorted(preds, key=lambda d: -d["score"]):
            if d["score"] < thr:
                continue
            b = _xyxy(d["bbox"]); iid = d["image_id"]
            # (India: bypass/module detections never hit its hotspot-only labels, so they are always reviewed)
            if any(hit(b, g) for _, g in gt.get(iid, [])):
                continue
            in_ign = any(hit(b, g) for g in ign.get(iid, []))
            if in_ign and not with_ignored:
                continue
            c = (b[:2] + b[2:]) / 2
            if any(np.hypot(*(c - (k[:2] + k[2:]) / 2)) < 10 for k, _ in cand.get(iid, [])):
                continue
            cand.setdefault(iid, []).append((b, dict(d, in_ignore=in_ign)))
        for iid, lst in cand.items():
            im = ims[iid]
            r = cv2.imread(str(coco_dir / im["file_name"]))[:, :, 2]            # BGR on disk -> red = dT -3..+9
            vis = cv2.applyColorMap(r, cv2.COLORMAP_INFERNO)
            full = vis.copy()
            for _, g in gt.get(iid, []):
                cv2.rectangle(full, (int(g[0]), int(g[1])), (int(g[2]), int(g[3])), (0, 255, 0), 1)
            for b, d in lst:
                cv2.rectangle(full, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 0, 255), 1)
            for b, d in lst:
                k = len(items)
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                z, (x0, y0) = crop(vis, cx, cy)
                cv2.rectangle(z, (int((b[0] - x0) * 4) - 3, int((b[1] - y0) * 4) - 3),
                              (int((b[2] - x0) * 4) + 3, int((b[3] - y0) * 4) + 3), (255, 0, 255), 2)
                f = full.copy(); cv2.circle(f, (int(cx), int(cy)), 22, (255, 0, 255), 2)
                names = [f"{k:04d}_z.png", f"{k:04d}_f.png"]
                cv2.imwrite(str(out / "img" / names[0]), z); cv2.imwrite(str(out / "img" / names[1]), f)
                cls = {1: "hotspot", 2: "bypass", 3: "module"}[d["category_id"]]
                items.append({
                    "id": f"{s}|{im['item_id']}|{int(cx)}|{int(cy)}",
                    "info": f"{s} · {im['item_id']}\nmodel says {cls} (score {d['score']:.2f}) · no label here"
                            + (" · inside an ignore region (unlabelled hot spot)" if d["in_ignore"] else ""),
                    "images": [{"src": "img/" + names[0], "caption": "ZOOM: detection (magenta box)"},
                               {"src": "img/" + names[1], "caption": "frame: green = labelled faults, magenta = detection"}],
                    "set": s, "item_id": im["item_id"], "bbox_xyxy": [round(float(v), 1) for v in b],
                    "pred_class": cls, "score": d["score"], "in_ignore": d["in_ignore"],
                })
    task = {
        "title": f"False alarms ({', '.join(sets)})",
        "mode": "choice",
        "question": "The model found a fault here, but there is no label. What is inside the magenta box?",
        "help": "Colours = temperature relative to the panels (black/purple = normal, orange/yellow = hotter).\n"
                "Green boxes = existing labels. A real fault the labellers missed is NOT a false alarm.",
        "options": [
            {"key": "hotspot", "label": "Real fault: hotspot"},
            {"key": "bypass", "label": "Real fault: bypass / substring"},
            {"key": "module", "label": "Real fault: whole module hot"},
            {"key": "other_fault", "label": "Real, but another kind (junction box, connector, soiling, shadow edge)"},
            {"key": "not_fault", "label": "Not a fault (false alarm)"},
            {"key": "unsure", "label": "Unsure"},
        ],
        "items": items,
    }
    (out / "task.json").write_text(json.dumps(task, indent=1), encoding="utf-8")
    from collections import Counter
    print(f"{name}: {len(items)} unlabelled detections >= {thr} by set {dict(Counter(i['set'] for i in items))} -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["vn_missed", "italy_boxes", "false_alarms"])
    ap.add_argument("--min-dt", type=float, default=1.5, help="vn_missed: minimum spot dT (degC) to become a candidate")
    ap.add_argument("--pred", help="false_alarms: folder of eval_pv.py predictions")
    ap.add_argument("--sets", default="vn_test,india_test,brazil_unlabelled", help="false_alarms: COCO sets")
    ap.add_argument("--thr", type=float, default=0.4, help="false_alarms: minimum detection score")
    ap.add_argument("--with-ignored", action="store_true", help="false_alarms: also detections inside ignore regions")
    ap.add_argument("--name", default="false_alarms", help="false_alarms: task folder name")
    ap.add_argument("--force", action="store_true", help="rebuild even if the task folder already has answers")
    a = ap.parse_args()
    FORCE = a.force
    if a.task == "vn_missed":
        vn_missed(a.min_dt)
    elif a.task == "italy_boxes":
        italy_boxes()
    else:
        false_alarms(a.pred, a.sets.split(","), a.thr, a.with_ignored, a.name)
