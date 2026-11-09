"""Per-person recall over a search: is each person found at least once while in view? Milestone D7.

Per-frame recall undercounts what matters: the rescue team gets the signal when a person is
detected in ANY frame of the pass, and a person is usually in view for many frames (other angles,
other light, other background). So:

  1. People are linked into tracks across consecutive labelled frames of the same video folder
     (no dataset ships person ids): one person per frame on both sides -> same person (NOMAD:
     one actor per folder); otherwise Hungarian matching on centre distance, gated at
     3 x person size + 40 px, and a track may skip up to `max_gap` frames. Camera cuts and
     re-entries still split a person into several tracks, so the result errs on the strict side.
  2. On the evaluated frames (e.g. every 8th: a drone processing a frame every few seconds),
     a track is FOUND if it is detected at the threshold in >= k frames (k = 1: a single hit
     sends the alert; k = 2: also passes a 2-hit confirmation).
  3. The threshold is the per-frame operating point from evaluate.py (e.g. 0.5 false alarms per
     frame), so the false-alarm cost is the same as for the per-frame numbers.

Usage (after detection.eval.evaluate wrote frames.json + summary.json into <eval dir>):
    python -m detection.eval.per_person <eval dir> --labels data/splits_v3/test.json [--k 1 2]
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
from scipy.optimize import linear_sum_assignment


def _centre_size(b: list[float]) -> tuple[float, float, float]:
    x, y, w, h = b
    return x + w / 2, y + h / 2, math.sqrt(w * h)


def link_tracks(images: list[dict], annotations: list[dict], max_gap: int = 30) -> dict[int, int]:
    """Annotation id -> track id. Links people across consecutive frames of each folder."""
    anns = defaultdict(list)
    for a in annotations:
        anns[a["image_id"]].append(a)
    folders = defaultdict(list)
    for i in images:
        folders[str(PurePosixPath(i["file_name"]).parent)].append(i)

    track_of, next_id = {}, 0
    for frames in folders.values():
        frames.sort(key=lambda i: i["file_name"])
        live = []                                   # [track id, last box, frames since seen]
        for img in frames:
            cur = anns[img["id"]]
            for t in live:
                t[2] += 1
            pairs = []
            if cur and live:
                if len(cur) == 1 and len(live) == 1:
                    pairs = [(0, 0)]
                else:
                    cost = np.zeros((len(live), len(cur)))
                    for r, (_, box, _) in enumerate(live):
                        cx, cy, s = _centre_size(box)
                        for c, a in enumerate(cur):
                            ax, ay, s2 = _centre_size(a["bbox"])
                            d = math.hypot(ax - cx, ay - cy)
                            cost[r, c] = d if d <= 3 * max(s, s2) + 40 else 1e9
                    rows, cols = linear_sum_assignment(cost)
                    pairs = [(r, c) for r, c in zip(rows, cols) if cost[r, c] < 1e9]
            used = set()
            for r, c in pairs:
                track_of[cur[c]["id"]] = live[r][0]
                live[r][1], live[r][2] = cur[c]["bbox"], 0
                used.add(c)
            for c, a in enumerate(cur):
                if c not in used:
                    track_of[a["id"]] = next_id
                    live.append([next_id, a["bbox"], 0])
                    next_id += 1
            live = [t for t in live if t[2] <= max_gap]
    return track_of


def per_person(frames: list[dict], labels: dict, thr: float, ks=(1, 2), min_frames: int = 1) -> dict:
    """frames: evaluate.py frames.json; labels: COCO with ALL frames of the folders (for linking).
    Only people in view in >= `min_frames` evaluated frames are counted."""
    by_file = {i["file_name"]: i for i in labels["images"]}
    anns = defaultdict(list)
    for a in labels["annotations"]:
        anns[a["image_id"]].append(a)
    track_of = link_tracks(labels["images"], labels["annotations"])

    hits, seen, sizes, folder_of = defaultdict(int), defaultdict(int), defaultdict(list), {}
    for f in frames:
        img = by_file[f["file_name"]]
        cand = anns[img["id"]]
        for g, score in zip(f["gt"], f["gt_score"]):
            # frames.json keeps xyxy boxes rounded to 0.1 px: find the same label
            a = min(cand, key=lambda a: abs(a["bbox"][0] - g[0]) + abs(a["bbox"][1] - g[1])
                    + abs(a["bbox"][0] + a["bbox"][2] - g[2]) + abs(a["bbox"][1] + a["bbox"][3] - g[3]))
            t = track_of[a["id"]]
            seen[t] += 1
            hits[t] += score is not None and score >= thr
            sizes[t].append(math.sqrt(a["bbox"][2] * a["bbox"][3]))
            folder_of[t] = str(PurePosixPath(f["file_name"]).parent)
    seen = {t: n for t, n in seen.items() if n >= min_frames}

    def size_bin(t):
        m = float(np.median(sizes[t]))
        return "0-10px" if m < 10 else "10-20px" if m < 20 else "20-40px" if m < 40 else ">=40px"

    out = {"threshold": thr, "people": len(seen),
           "frames_per_person_median": float(np.median(list(seen.values()))) if seen else 0,
           "per_frame_recall": sum(hits.values()) / max(sum(seen.values()), 1)}
    for k in ks:
        found = {t for t in seen if hits[t] >= k}
        bins = defaultdict(lambda: [0, 0])
        for t in seen:
            bins[size_bin(t)][0] += t in found
            bins[size_bin(t)][1] += 1
        out[f"k{k}"] = {"recall": len(found) / max(len(seen), 1),
                        "by_size": {b: {"found": v[0], "people": v[1]} for b, v in sorted(bins.items())},
                        "missed": sorted(({"folder": folder_of[t], "frames": seen[t],
                                           "size_px": round(float(np.median(sizes[t])), 1)}
                                          for t in seen if t not in found), key=lambda m: m["size_px"])}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("eval_dir", help="folder with frames.json and summary.json from evaluate.py")
    p.add_argument("--labels", default="data/splits_v3/test.json",
                   help="COCO with all labelled frames of the test folders (tracks are linked on it)")
    p.add_argument("--fa", type=float, nargs="+", default=[0.1, 0.5, 2.0], help="per-frame operating points")
    p.add_argument("--k", type=int, nargs="+", default=[1, 2])
    p.add_argument("--min-frames", type=int, nargs="+", default=[1, 3],
                   help="also report only people in view in >= N evaluated frames")
    args = p.parse_args()
    d = Path(args.eval_dir)
    frames = json.loads((d / "frames.json").read_text(encoding="utf-8"))
    summary = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    results = {}
    for op in summary["operating_points"]:
        if op["fa_per_frame_max"] not in args.fa:
            continue
        for mf in args.min_frames:
            r = per_person(frames, labels, op["threshold"], args.k, mf)
            results[f"fa{op['fa_per_frame_max']}_min{mf}"] = r
            line = "  ".join(f"k={k}: {r[f'k{k}']['recall']:.3f}" for k in args.k)
            sizes = "  ".join(f"{b} {v['found']}/{v['people']}" for b, v in r[f"k{args.k[0]}"]["by_size"].items())
            print(f"FA {op['fa_per_frame_max']:<4} thr {op['threshold']:.3f}  in view >= {mf} frames: {r['people']:4d} people "
                  f"(median {r['frames_per_person_median']:.0f} frames)  per-frame {r['per_frame_recall']:.3f}  "
                  f"PER PERSON {line}   [k={args.k[0]} by size: {sizes}]")
    (d / "per_person.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
