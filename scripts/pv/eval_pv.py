"""Score a PV fault detector on the exported COCO sets (data/pv/coco, scripts/pv/export_coco.py).

Two steps, so the GPU part can run on Modal and the numbers locally:

    # 1. predictions (GPU; on Modal: modal run scripts/modal_train.py::pv_score ...)
    python scripts/pv/eval_pv.py predict --cfg detection/configs/deim/deim_dfine_s_pv.yml \
        --ckpt outputs/deim_dfine_s_pv/checkpoint0019.pth --coco data/pv/coco --sets vn_test,india_test \
        --out outputs/deim_dfine_s_pv/pred_e19
    # 2. metrics (CPU, seconds)
    python scripts/pv/eval_pv.py metrics --coco data/pv/coco --pred outputs/deim_dfine_s_pv/pred_e19

Metrics per set (what a client cares about, not only COCO AP):
    found      share of labelled faults hit by a detection of ANY class at the score threshold
               (a hit = IoU >= 0.1 or the centre of one box inside the other; hot spots are a few px, and the
               Vietnam boxes are cell-sized, so a strict IoU would count good detections as misses)
    found_cls  same, but the detection must have the right class
    fa/frame   detections that hit no labelled fault and no ignore region, per frame
    AP50       COCO AP at IoU 0.5 (pycocotools, iscrowd ignore regions honoured)
India is labelled for hot spots only: its bypass/module detections are counted separately ("other_cls_dets"),
not as false alarms, and only the hotspot class is scored.
"""
import argparse
import json
import pathlib
import sys

import numpy as np

THRESHOLDS = (0.3, 0.4, 0.5, 0.6)
NAMES = {1: "hotspot", 2: "bypass", 3: "module"}


# ---------------------------------------------------------------- predict
def predict(cfg_path, ckpt_path, coco_dir, sets, out_dir, device="cuda", batch=16, min_score=0.05):
    import cv2
    import torch
    root = pathlib.Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "third_party" / "DEIM"))
    from engine.core import YAMLConfig
    cfg = YAMLConfig(str(cfg_path))
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg.model.load_state_dict(ck["ema"]["module"] if "ema" in ck else ck["model"])
    dev = torch.device(device)
    model = cfg.model.deploy().to(dev).eval()
    post = cfg.postprocessor.deploy().to(dev).eval()
    out_dir = pathlib.Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    coco_dir = pathlib.Path(coco_dir)
    for s in sets:
        coco = json.load(open(coco_dir / f"{s}.json", encoding="utf-8"))
        preds = []
        ims = coco["images"]
        for k in range(0, len(ims), batch):
            chunk = ims[k:k + batch]
            x = np.stack([cv2.resize(cv2.imread(str(coco_dir / im["file_name"]))[:, :, ::-1], (640, 640),
                                     interpolation=cv2.INTER_LINEAR) for im in chunk])
            xt = torch.from_numpy(x).to(dev).permute(0, 3, 1, 2).float().div_(255)
            sizes = torch.tensor([[im["width"], im["height"]] for im in chunk], device=dev)
            with torch.inference_mode():
                labels, boxes, scores = post(model(xt), sizes)
            for im, lab, box, sc in zip(chunk, labels, boxes, scores):
                keep = sc >= min_score
                for l, b, c in zip(lab[keep].tolist(), box[keep].tolist(), sc[keep].tolist()):
                    if l not in NAMES:
                        continue
                    preds.append({"image_id": im["id"], "category_id": int(l), "score": round(c, 4),
                                  "bbox": [round(b[0], 1), round(b[1], 1), round(b[2] - b[0], 1), round(b[3] - b[1], 1)]})
        json.dump(preds, open(out_dir / f"{s}.json", "w"))
        print(f"{s}: {len(ims)} images, {len(preds)} detections >= {min_score}", flush=True)


# ---------------------------------------------------------------- metrics
def _xyxy(b):
    return np.array([b[0], b[1], b[0] + b[2], b[1] + b[3]], np.float64)


def hit(a, b):
    """a, b xyxy: IoU >= 0.1, or the centre of one inside the other."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    if union > 0 and inter / union >= 0.1:
        return True
    inside = lambda p, q: q[0] <= (p[0] + p[2]) / 2 <= q[2] and q[1] <= (p[1] + p[3]) / 2 <= q[3]
    return inside(a, b) or inside(b, a)


def ap50(coco_path, preds, cats):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(coco_path))
        dt = gt.loadRes(preds) if preds else None
    out = {}
    for c in cats:
        if not gt.getAnnIds(catIds=[c], iscrowd=False):
            out[NAMES[c]] = None                              # no labelled fault of this class in the set
            continue
        if dt is None:
            out[NAMES[c]] = 0.0
            continue
        e = COCOeval(gt, dt, "bbox"); e.params.catIds = [c]; e.params.iouThrs = np.array([0.5])
        with contextlib.redirect_stdout(io.StringIO()):
            e.evaluate(); e.accumulate(); e.summarize()
        out[NAMES[c]] = round(float(e.stats[1]) if e.stats[1] >= 0 else 0.0, 3)
    return out


def metrics(coco_dir, pred_dir, sets=None):
    coco_dir, pred_dir = pathlib.Path(coco_dir), pathlib.Path(pred_dir)
    sets = sets or sorted(p.stem for p in pred_dir.glob("*.json") if p.stem != "metrics")
    result = {}
    for s in sets:
        coco = json.load(open(coco_dir / f"{s}.json", encoding="utf-8"))
        preds = json.load(open(pred_dir / f"{s}.json", encoding="utf-8"))
        hotspot_only = s.startswith("india")
        cats = [1] if hotspot_only else [1, 2, 3]
        gt, ign = {}, {}
        for a in coco["annotations"]:
            if a["iscrowd"]:
                if a["category_id"] == 1:                     # ignore regions are stored once per class
                    ign.setdefault(a["image_id"], []).append(_xyxy(a["bbox"]))
            elif a["category_id"] in cats:
                gt.setdefault(a["image_id"], []).append((a["category_id"], _xyxy(a["bbox"])))
        det = {}
        for p in preds:
            det.setdefault(p["image_id"], []).append((p["category_id"], p["score"], _xyxy(p["bbox"])))
        n_img = len(coco["images"]); n_gt = sum(len(v) for v in gt.values())
        rows = {}
        for thr in THRESHOLDS:
            found = found_cls = fa = other = 0
            per_cls = {c: [0, 0] for c in cats}
            for im in coco["images"]:
                g = gt.get(im["id"], []); d = [x for x in det.get(im["id"], []) if x[1] >= thr]
                for gc, gb in g:
                    per_cls[gc][1] += 1
                    if any(hit(db, gb) for _, _, db in d):
                        found += 1
                    if any(dc == gc and hit(db, gb) for dc, _, db in d):
                        found_cls += 1; per_cls[gc][0] += 1
                for dc, _, db in d:
                    if hotspot_only and dc != 1:
                        other += 1; continue
                    if any(hit(db, gb) for _, gb in g) or any(hit(db, ib) for ib in ign.get(im["id"], [])):
                        continue
                    fa += 1
            rows[str(thr)] = {"found": round(found / max(n_gt, 1), 3), "found_cls": round(found_cls / max(n_gt, 1), 3),
                              "fa_per_frame": round(fa / max(n_img, 1), 3), "false_alarms": fa,
                              "recall_per_class": {NAMES[c]: round(v[0] / v[1], 3) if v[1] else None for c, v in per_cls.items()},
                              **({"other_cls_dets": other} if hotspot_only else {})}
        result[s] = {"images": n_img, "faults": n_gt, "AP50": ap50(coco_dir / f"{s}.json", preds, cats) if n_gt else None,
                     "by_threshold": rows}
    json.dump(result, open(pred_dir / "metrics.json", "w"), indent=1)
    for s, r in result.items():
        print(f"\n== {s}: {r['images']} frames, {r['faults']} labelled faults, AP50 {r['AP50']}")
        print("   thr  found  found_cls  FA/frame  per-class recall")
        for thr, v in r["by_threshold"].items():
            print(f"   {thr:4s} {v['found']:6.3f} {v['found_cls']:9.3f} {v['fa_per_frame']:9.3f}  {v['recall_per_class']}"
                  + (f"  other-class dets {v['other_cls_dets']}" if "other_cls_dets" in v else ""))
    return result


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--cfg", required=True); p.add_argument("--ckpt", required=True)
    p.add_argument("--coco", default="data/pv/coco"); p.add_argument("--sets", default="vn_val,vn_test,india_test")
    p.add_argument("--out", required=True); p.add_argument("--device", default="cuda")
    m = sub.add_parser("metrics")
    m.add_argument("--coco", default="data/pv/coco"); m.add_argument("--pred", required=True); m.add_argument("--sets", default="")
    a = ap.parse_args()
    if a.cmd == "predict":
        predict(a.cfg, a.ckpt, a.coco, a.sets.split(","), a.out, a.device)
    else:
        metrics(a.coco, a.pred, [s for s in a.sets.split(",") if s] or None)


if __name__ == "__main__":
    main()
