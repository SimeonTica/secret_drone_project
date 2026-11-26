"""Full-frame evaluation (never on tiles). Milestone D2.

Runs the real pipeline (`detect_frame`: tile → model → back to frame → merge) on every
full test frame, so what we measure is what we fly.

Matching: detections are taken in descending score; each takes the unmatched person with
the highest IoU, a hit if IoU ≥ `iou_thr` (0.3 by default: on 12-px people a 2–3 px offset
already costs 0.3 IoU, and for search what matters is "someone is here"). Because matching
is greedy by score, matching at a low threshold and then raising the threshold gives the
same result as re-matching, so one pass gives the whole threshold sweep.

Metrics:
  - MAIN: recall at a fixed false-alarm rate per frame (e.g. ≤ 0.5 FA/frame), and the
    confidence threshold that achieves it. (FA/km² needs altitude + camera; added with WiSARD.)
  - recall by person size (sqrt(w·h): <10, 10–20, 20–40, ≥40 px) and by group, at that threshold
  - AP at IoU 0.3 and 0.5 (101-point COCO interpolation) for comparison
  - speed: seconds per frame, tiles per frame

Usage:
    python -m detection.eval.evaluate --config detection/configs/deim/deim_dfine_s_kios.yml \
        --checkpoint outputs/deim_dfine_s_kios/best_stg1.pth --data data/splits/test.json --out outputs/eval/smoke
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from detection.models.base import Detector
from detection.pipeline.detect import detect_frame
from detection.pipeline.scale import person_px_from_labels
from detection.pipeline.tiler import SMALL_PERSON_TARGET, THERMAL_WIDTH, tile_grid, tile_src_for

SIZE_BINS = [(0, 10), (10, 20), (20, 40), (40, float("inf"))]


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between xyxy boxes a (N, 4) and b (M, 4) → (N, M)."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def match(gt: np.ndarray, boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> tuple[np.ndarray, np.ndarray]:
    """Greedy matching by descending score.

    Returns:
        det_tp: (N,) bool, True if detection i matched a person.
        gt_score: (M,) score of the detection that found person j, -inf if missed.
    """
    det_tp = np.zeros(len(boxes), bool)
    gt_score = np.full(len(gt), -np.inf)
    if len(gt) == 0 or len(boxes) == 0:
        return det_tp, gt_score
    ious = iou_matrix(boxes, gt)
    taken = np.zeros(len(gt), bool)
    for i in np.argsort(-scores, kind="stable"):
        cand = np.where(taken, -1.0, ious[i])
        j = int(np.argmax(cand))
        if cand[j] >= iou_thr:
            taken[j] = True
            det_tp[i] = True
            gt_score[j] = scores[i]
    return det_tp, gt_score


def average_precision(scores: np.ndarray, tp: np.ndarray, n_gt: int) -> float:
    """COCO-style AP: precision envelope sampled at 101 recall points."""
    if n_gt == 0:
        return float("nan")
    order = np.argsort(-scores, kind="stable")
    ctp = np.cumsum(tp[order])
    cfp = np.cumsum(~tp[order])
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]       # envelope
    ap = 0.0
    for r in np.linspace(0, 1, 101):
        idx = np.searchsorted(recall, r, side="left")
        ap += precision[idx] if idx < len(precision) else 0.0
    return float(ap / 101)


def operating_points(scores: np.ndarray, tp: np.ndarray, gt_scores: np.ndarray, n_frames: int,
                     fa_rates: tuple[float, ...]) -> list[dict]:
    """For each allowed false-alarm rate (per frame): best recall and its score threshold."""
    order = np.argsort(-scores, kind="stable")
    s, cfp = scores[order], np.cumsum(~tp[order])
    points = []
    for rate in fa_rates:
        allowed = int(np.floor(rate * n_frames))
        # all detections with score ≥ thr are accepted; pick the lowest thr with ≤ allowed FAs.
        # Ties: a threshold can't split equal scores, so only cut where the score changes.
        ok = np.where((cfp <= allowed) & (np.r_[s[1:] < s[:-1], True]))[0]
        thr = float(s[ok[-1]]) if len(ok) else float("inf")
        found = gt_scores >= thr
        points.append({
            "fa_per_frame_max": rate,
            "threshold": thr,
            "recall": float(found.mean()) if len(gt_scores) else float("nan"),
            "fa_per_frame": float((~tp[scores >= thr]).sum() / n_frames),
        })
    return points


def evaluate(
    detector: Detector,
    coco_json: str | Path,
    image_dir: str | Path = "data/raw",
    tile_src: int | None = None,
    overlap: float = 0.2,
    ios_thr: float = 0.6,
    det_thr: float = 0.05,
    iou_thr: float = 0.3,
    fa_rates: tuple[float, ...] = (0.1, 0.5, 1.0, 2.0),
    batch_size: int = 8,
    limit: int | None = None,
    merge_mode: str = "edge_aware",
    thermal_width: int | None = THERMAL_WIDTH,
    small_target: float | None = None,
) -> dict:
    """Evaluate a detector on full frames of a COCO split (e.g. data/splits/test.json).

    `det_thr` is the lowest score kept, so the threshold sweep can only go down to it.
    `small_target`: visible frames whose expected person size (from the labels, standing in for
    the altitude the drone knows; scale.person_px_from_labels) is below it are upscaled.

    Returns:
        {"summary": {...metrics...}, "frames": [per-frame detections and matches]}
        (`frames` feeds eval/report.py).
    """
    data = json.loads(Path(coco_json).read_text(encoding="utf-8"))
    images = data["images"][:limit] if limit else data["images"]
    gts = defaultdict(list)
    for a in data["annotations"]:
        x, y, w, h = a["bbox"]
        gts[a["image_id"]].append([x, y, x + w, y + h])

    person_px = person_px_from_labels(data["images"], data["annotations"]) if small_target else {}
    frames, seconds, n_tiles, n_up = [], 0.0, 0, 0
    for k, img in enumerate(images):
        bgr = cv2.imread(str(Path(image_dir) / img["file_name"]))
        if bgr is None:
            raise FileNotFoundError(Path(image_dir) / img["file_name"])
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter()
        src = tile_src or tile_src_for(rgb.shape[1], detector.input_size, img.get("modality"), thermal_width,
                                       person_px.get(img["id"]), small_target)
        n_up += img.get("modality") != "thermal" and src < detector.input_size
        dets = detect_frame(rgb, detector, tile_src=src, overlap=overlap, det_thr=det_thr,
                            ios_thr=ios_thr, batch_size=batch_size, merge_mode=merge_mode)
        seconds += time.perf_counter() - t0
        n_tiles += len(tile_grid(rgb.shape[1], rgb.shape[0], src, overlap))
        gt = np.array(gts[img["id"]], np.float32).reshape(-1, 4)
        frames.append({"image": img, "gt": gt, "boxes": dets.boxes, "scores": dets.scores})
        if (k + 1) % 50 == 0:
            print(f"  {k + 1}/{len(images)} frames, {seconds / (k + 1):.2f} s/frame")

    summary = {
        "frames": len(frames),
        "people": int(sum(len(f["gt"]) for f in frames)),
        "settings": {"tile_src": tile_src or detector.input_size, "overlap": overlap, "ios_thr": ios_thr,
                     "merge_mode": merge_mode, "det_thr": det_thr, "iou_thr": iou_thr,
                     "thermal_width": thermal_width, "small_target": small_target},
        "visible_frames_upscaled": int(n_up),
        "seconds_per_frame": seconds / max(len(frames), 1),
        "tiles_per_frame": n_tiles / max(len(frames), 1),
    }
    for thr in sorted({iou_thr, 0.5}):
        summary[f"AP@{thr}"] = _sweep(frames, thr, fa_rates, keep=False)["ap"]
    main = _sweep(frames, iou_thr, fa_rates, keep=True)        # also writes matches into frames
    summary["operating_points"] = main["points"]

    # breakdowns at the operating point for the middle FA rate (0.5 FA/frame by default)
    ref = main["points"][min(1, len(main["points"]) - 1)]
    summary["breakdown_at"] = {"fa_per_frame_max": ref["fa_per_frame_max"], "threshold": ref["threshold"]}
    summary["recall_by_size"] = _recall_by(frames, ref["threshold"], _size_bin)
    summary["recall_by_group"] = _recall_by(frames, ref["threshold"], lambda f, j: f["image"].get("group") or "-")
    return {"summary": summary, "frames": frames}


def _sweep(frames: list[dict], iou_thr: float, fa_rates, keep: bool) -> dict:
    scores, tps, gt_scores = [], [], []
    for f in frames:
        det_tp, gt_score = match(f["gt"], f["boxes"], f["scores"], iou_thr)
        scores.append(f["scores"]); tps.append(det_tp); gt_scores.append(gt_score)
        if keep:
            f["det_tp"], f["gt_score"] = det_tp, gt_score
    s, tp, g = np.concatenate(scores), np.concatenate(tps), np.concatenate(gt_scores)
    return {"ap": average_precision(s, tp, len(g)),
            "points": operating_points(s, tp, g, len(frames), fa_rates)}


def _size_bin(f: dict, j: int) -> str:
    x1, y1, x2, y2 = f["gt"][j]
    size = float(np.sqrt(max(x2 - x1, 0) * max(y2 - y1, 0)))
    lo, hi = next(b for b in SIZE_BINS if b[0] <= size < b[1])
    return f"{lo}-{hi:g}px" if hi != float("inf") else f">={lo}px"


def _recall_by(frames: list[dict], thr: float, key) -> dict:
    found, total = defaultdict(int), defaultdict(int)
    for f in frames:
        for j in range(len(f["gt"])):
            k = key(f, j)
            total[k] += 1
            found[k] += bool(f["gt_score"][j] >= thr)
    return {k: {"people": total[k], "recall": round(found[k] / total[k], 4)} for k in sorted(total)}


def print_summary(s: dict) -> None:
    print(f"\n{s['frames']} frames, {s['people']} people | {s['tiles_per_frame']:.1f} tiles/frame, "
          f"{s['seconds_per_frame']:.2f} s/frame")
    print("  ".join(f"{k}={v:.3f}" for k, v in s.items() if k.startswith("AP@")))
    print(f"\nrecall at a fixed false-alarm rate (IoU >= {s['settings']['iou_thr']}):")
    for p in s["operating_points"]:
        print(f"  <= {p['fa_per_frame_max']:>4} FA/frame: recall {p['recall']:.3f}  "
              f"(threshold {p['threshold']:.3f}, actual {p['fa_per_frame']:.2f} FA/frame)")
    print(f"\nat <= {s['breakdown_at']['fa_per_frame_max']} FA/frame - recall by size:")
    for k, v in s["recall_by_size"].items():
        print(f"  {k:>9}: {v['recall']:.3f}  ({v['people']} people)")
    print("recall by group:")
    for k, v in s["recall_by_group"].items():
        print(f"  {k:>12}: {v['recall']:.3f}  ({v['people']} people)")


def save(result: dict, out_dir: str | Path) -> None:
    """summary.json (metrics) + frames.json (per-frame boxes, scores, matches for report.py)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(result["summary"], indent=2), encoding="utf-8")
    frames = [{"file_name": f["image"]["file_name"], "group": f["image"].get("group"),
               "gt": f["gt"].round(1).tolist(), "gt_score": [None if np.isinf(v) else round(float(v), 4) for v in f["gt_score"]],
               "boxes": f["boxes"].round(1).tolist(), "scores": f["scores"].round(4).tolist(),
               "det_tp": f["det_tp"].tolist()} for f in result["frames"]]
    (out / "frames.json").write_text(json.dumps(frames), encoding="utf-8")


def main() -> None:
    import sys
    sys.stdout.reconfigure(errors="replace")   # Windows console (cp1252) cannot print → × ≥
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="DEIM training config")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", default="data/splits/test.json")
    p.add_argument("--image-dir", default="data/raw")
    p.add_argument("--out", required=True, help="folder for summary.json and frames.json")
    p.add_argument("--tile-src", type=int, default=None)
    p.add_argument("--overlap", type=float, default=0.2)
    p.add_argument("--thermal-width", type=int, default=THERMAL_WIDTH,
                   help="thermal frames are upscaled to this width like the training tiles (0 = off)")
    p.add_argument("--small-target", type=float, default=0,
                   help="upscale visible frames whose labelled people are below this size in px, "
                        f"at most 2x ({SMALL_PERSON_TARGET} = the drone rule; 0 = off)")
    p.add_argument("--ios-thr", type=float, default=0.6)
    p.add_argument("--iou-thr", type=float, default=0.3)
    p.add_argument("--merge", choices=["edge_aware", "greedy"], default="edge_aware")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--limit", type=int, default=None, help="only the first N frames (quick check)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--mlflow", metavar="RUN_NAME", help="also log the summary to local MLflow")
    args = p.parse_args()

    from detection.models.dfine import DFineDetector
    detector = DFineDetector(args.config, args.checkpoint, device=args.device)
    result = evaluate(detector, args.data, args.image_dir, tile_src=args.tile_src, overlap=args.overlap,
                      ios_thr=args.ios_thr, iou_thr=args.iou_thr, batch_size=args.batch_size, limit=args.limit,
                      merge_mode=args.merge, thermal_width=args.thermal_width or None,
                      small_target=args.small_target or None)
    save(result, args.out)
    print_summary(result["summary"])
    print(f"\nsaved to {args.out}")

    if args.mlflow:
        from detection import tracking
        s = result["summary"]
        params = {**s["settings"], "config": args.config, "checkpoint": args.checkpoint, "data": args.data}
        with tracking.run(args.mlflow, params=params, experiment="full_frame_eval") as r:
            import mlflow
            mlflow.log_metrics({k.replace("@", "_iou"): v for k, v in s.items() if k.startswith("AP@")})
            for pt in s["operating_points"]:
                mlflow.log_metric(f"recall_at_{pt['fa_per_frame_max']}fa", pt["recall"])
            mlflow.log_metric("seconds_per_frame", s["seconds_per_frame"])
            mlflow.log_artifact(str(Path(args.out) / "summary.json"))


if __name__ == "__main__":
    main()
