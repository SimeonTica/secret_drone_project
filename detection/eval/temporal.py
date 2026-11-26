"""Multi-frame alerts: one alert per OBJECT, not one per box.

The detector sees the same thing in many consecutive processed frames. Today every box above
the threshold is an alert, so a stump that looks like a person costs the operator one check
per frame. If the drone links boxes into tracks and alerts once per track, the operator checks
each false object once, and the threshold can go lower for the same workload.

Measured here (on evaluate.py's frames.json; WiSARD frames without labels dropped, wisard_clean):
  - Tracks: boxes with score >= `min_score`, linked within each video folder by Hungarian
    matching on centre distance, gated at `gate` x box size + 40 px, surviving `max_gap`
    processed frames without a box.
  - Operator load = distinct false objects per 100 processed frames: the tracks with at least
    one false box (IoU < 0.3 with every labelled person) above the threshold. Every box above
    the threshold still marks a person as found (per_person.per_person, k = 1).
  - The same load measured per box (every false box is a check) gives today's behaviour, so the
    two rows compare at equal operator work. The threshold is picked on the test set, as for
    the per-frame operating points.

Tried and NOT better (2026-11-10, v4 e4): re-scoring each box by its track history (mean of
the best scores over the last 2-5 frames). False alarms are as persistent as people (70-80 %
of false boxes sit in tracks seen >= 3 times: stumps, rocks, warm spots), so history does not
separate them; single-frame scores were as good or better on WiSARD vis/IR and SARD.

Needs continuous video: NOMAD's test frames are 10-20 s apart, so it is not measured here.

Usage (frames.json from evaluate.py, labels as for per_person.py):
    python -m detection.eval.temporal <eval dir> --labels data/splits_v3/test.json
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
from scipy.optimize import linear_sum_assignment

from detection.data.wisard_clean import keep_frame
from detection.eval.evaluate import match
from detection.eval.per_person import per_person

def folder(file_name: str) -> str:
    return str(PurePosixPath(file_name).parent)


def link(frames: list[dict], min_score: float = 0.05, gate: float = 3.0, max_gap: int = 2) -> dict[tuple[int, int], int]:
    """(frame index, box index) -> track id, for boxes with score >= min_score."""
    by_folder = defaultdict(list)
    for k, f in enumerate(frames):
        by_folder[folder(f["file_name"])].append(k)
    track_of, next_id = {}, 0
    for ks in by_folder.values():
        ks.sort(key=lambda k: frames[k]["file_name"])
        live = []                                   # [track id, last box, frames since seen]
        for k in ks:
            f = frames[k]
            idx = [i for i, s in enumerate(f["scores"]) if s >= min_score]
            boxes = np.array([f["boxes"][i] for i in idx], np.float32).reshape(-1, 4)
            for t in live:
                t[2] += 1
            pairs = []
            if len(boxes) and live:
                c = (boxes[:, :2] + boxes[:, 2:]) / 2
                s = np.sqrt(np.prod(boxes[:, 2:] - boxes[:, :2], axis=1))
                cost = np.full((len(live), len(boxes)), 1e9)
                for r, (_, lb, _) in enumerate(live):
                    d = np.hypot(*(c - (lb[:2] + lb[2:]) / 2).T)
                    ok = d <= gate * np.maximum(s, math.sqrt(float(np.prod(lb[2:] - lb[:2])))) + 40
                    cost[r, ok] = d[ok]
                rows, cols = linear_sum_assignment(cost)
                pairs = [(r, c) for r, c in zip(rows, cols) if cost[r, c] < 1e9]
            used = set()
            for r, c in pairs:
                track_of[(k, idx[c])] = live[r][0]
                live[r][1], live[r][2] = boxes[c], 0
                used.add(c)
            for c in range(len(boxes)):
                if c not in used:
                    track_of[(k, idx[c])] = next_id
                    live.append([next_id, boxes[c], 0])
                    next_id += 1
            live = [t for t in live if t[2] <= max_gap]
    return track_of


def operating_point(frames: list[dict], fa_per_frame: float, iou_thr: float = 0.3) -> float:
    """Threshold with at most fa_per_frame false boxes per frame. Also (re)writes each frame's
    gt_score and det_tp (as evaluate.py does), which per_person and the alert counts use."""
    fp = []
    for f in frames:
        gt = np.array(f["gt"], np.float32).reshape(-1, 4)
        boxes = np.array(f["boxes"], np.float32).reshape(-1, 4)
        scores = np.array(f["scores"], np.float32)
        tp, gs = match(gt, boxes, scores, iou_thr)
        f["gt_score"] = [None if np.isinf(v) else float(v) for v in gs]
        f["det_tp"] = tp.tolist()
        fp.extend(scores[~tp].tolist())
    fp = np.sort(fp)[::-1]
    n = int(fa_per_frame * len(frames))
    return float(fp[n]) + 1e-6 if n < len(fp) else 0.0


def false_scores(frames: list[dict], track_of: dict | None) -> list[tuple[float, object]]:
    """(score, object) of every false box; object = its track, or the box itself if untracked."""
    out = []
    for k, f in enumerate(frames):
        for i, (s, tp) in enumerate(zip(f["scores"], f["det_tp"])):
            if not tp:
                out.append((s, (track_of or {}).get((k, i), ("box", k, i))))
    return sorted(out, key=lambda x: -x[0])


def threshold_for_load(fs: list[tuple[float, object]], load: float, lowest: float) -> float:
    """Lowest threshold at which at most `load` distinct objects among the false boxes fire."""
    seen = set()
    for s, obj in fs:
        if obj not in seen:
            if len(seen) + 1 > load:
                return s + 1e-6
            seen.add(obj)
    return lowest


def evaluate_alerts(frames: list[dict], labels: dict, loads=(2, 5, 10, 20, 50), min_score: float = 0.05,
                    gate: float = 3.0, max_gap: int = 2, min_frames: int = 3) -> dict:
    frames = [dict(f) for f in frames if keep_frame(f["file_name"])]   # old frames.json: drop unlabelled WiSARD
    operating_point(frames, 0.5)                    # fills gt_score / det_tp
    track_of = link(frames, min_score, gate, max_gap)
    per_box, per_obj = false_scores(frames, None), false_scores(frames, track_of)
    res = {"frames": len(frames), "settings": {"min_score": min_score, "gate": gate, "max_gap": max_gap,
                                               "min_frames": min_frames}}
    for load in loads:
        n = load * len(frames) / 100
        row = {}
        for name, fs in (("per_box", per_box), ("per_object", per_obj)):
            thr = threshold_for_load(fs, n, min_score)
            pp = per_person(frames, labels, thr, ks=(1,), min_frames=min_frames)
            row[name] = {"threshold": thr, "people": pp["people"], "recall": pp["k1"]["recall"],
                         "by_size": pp["k1"]["by_size"]}
        res[f"load{load}"] = row
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("eval_dir")
    p.add_argument("--labels", default="data/splits_v3/test.json")
    p.add_argument("--loads", type=float, nargs="+", default=[2, 5, 10, 20, 50],
                   help="false alerts the operator checks per 100 processed frames")
    p.add_argument("--min-score", type=float, default=0.05)
    p.add_argument("--gate", type=float, default=3.0)
    p.add_argument("--max-gap", type=int, default=2)
    p.add_argument("--min-frames", type=int, default=3)
    args = p.parse_args()
    d = Path(args.eval_dir)
    frames = json.loads((d / "frames.json").read_text(encoding="utf-8"))
    labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    r = evaluate_alerts(frames, labels, tuple(args.loads), args.min_score, args.gate, args.max_gap, args.min_frames)
    print(f"{d}: {r['frames']} labelled frames; per-person recall (in view >= {args.min_frames} frames) "
          f"when the operator checks N false alerts per 100 frames")
    for load in args.loads:
        row = r[f"load{load}"]
        sizes = " ".join(f"{k} {v['found']}/{v['people']}" for k, v in row["per_object"]["by_size"].items())
        print(f"  N={load:<4g} every box alerts {row['per_box']['recall']:.3f} (thr {row['per_box']['threshold']:.2f})"
              f"  | one alert per object {row['per_object']['recall']:.3f} (thr {row['per_object']['threshold']:.2f})  [{sizes}]")
    (d / "alerts.json").write_text(json.dumps(r, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
