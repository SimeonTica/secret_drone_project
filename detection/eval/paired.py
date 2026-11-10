"""Visible + thermal together: is each person found by EITHER camera during the pass?

The drone carries both cameras, so the alert the rescue team gets is the union of both.
WiSARD's DJI Enterprise flights record both at once (VIS_0405 and IR_0406 = same flight):

  1. Mapping thermal -> visible pixels: the cameras sit side by side, so at drone altitude a
     fixed affine map (scale ~1.95, shift) is enough. It is fitted on the labels (people in
     both cameras at the same moment), together with the frame offset between the two videos.
  2. People are linked into tracks within each camera (per_person.link_tracks), then a
     thermal track and a visible track are the SAME person when the mapped thermal box lies
     on the visible box in most frames they share. Linked tracks (also several fragments of
     one person) are merged into one person (connected components).
  3. On the processed frames of evaluate.py (frames.json of each camera), a person is FOUND
     if any of its tracks has a box >= the camera's threshold; counted if in view in >= 3
     processed frames of either camera. Thresholds per camera: false alarms per frame, as
     in evaluate.py, without WiSARD frames that have no labels (wisard_clean).

Usage (eval dirs with frames.json from evaluate.py for both cameras):
    python -m detection.eval.paired <visible eval dir> <thermal eval dir>
"""

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
from scipy.optimize import linear_sum_assignment

from detection.eval.per_person import link_tracks
from detection.data.wisard_clean import keep_frame
from detection.eval.temporal import folder, operating_point

# (visible folder, thermal folder): both labelled, same flight
PAIRS = [
    ("wisard/210924_FHL_Enterprise_VIS_0134", "wisard/210924_FHL_Enterprise_IR_0135"),
    ("wisard/210924_FHL_Enterprise_VIS_0401", "wisard/210924_FHL_Enterprise_IR_0402"),
    ("wisard/210924_FHL_Enterprise_VIS_0405", "wisard/210924_FHL_Enterprise_IR_0406"),
    ("wisard/220109_Baker_Enterprise_VIS_1", "wisard/220109_Baker_Enterprise_IR_1"),
]


def frame_index(file_name: str) -> int:
    return int(re.findall(r"(\d+)\.jpe?g$", file_name)[0])


def boxes_by_frame(labels: dict, fold: str) -> dict[int, list[dict]]:
    ims = {i["id"]: frame_index(i["file_name"]) for i in labels["images"] if folder(i["file_name"]) == fold}
    out = defaultdict(list)
    for a in labels["annotations"]:
        if a["image_id"] in ims:
            out[ims[a["image_id"]]].append(a)
    return out


def _centre(b):
    return np.array([b[0] + b[2] / 2, b[1] + b[3] / 2])


def fit_mapping(pairs_boxes, offset: int, iters: int = 5) -> tuple[np.ndarray, float]:
    """Affine thermal->visible (3x2) fitted on all pairs: start from frames with one person in
    both cameras, then re-match people with Hungarian under the current map and refit."""
    P = [(_centre(v[0]["bbox"]), _centre(t[0]["bbox"])) for vb, tb in pairs_boxes
         for k, v in vb.items() if len(v) == 1 and len(t := tb.get(k + offset, [])) == 1]
    M = None
    for _ in range(iters):
        if M is not None:
            P = []
            for vb, tb in pairs_boxes:
                for k, v in vb.items():
                    t = tb.get(k + offset, [])
                    if not v or not t:
                        continue
                    mt = np.array([np.r_[_centre(a["bbox"]), 1] @ M for a in t])
                    cv = np.array([_centre(a["bbox"]) for a in v])
                    d = np.linalg.norm(cv[:, None] - mt[None], axis=2)
                    for r, c in zip(*linear_sum_assignment(d)):
                        if d[r, c] < 60:
                            P.append((cv[r], _centre(t[c]["bbox"])))
        A = np.array([np.r_[p[1], 1] for p in P])
        B = np.array([p[0] for p in P])
        M, *_ = np.linalg.lstsq(A, B, rcond=None)
    res = float(np.median(np.linalg.norm(A @ M - B, axis=1)))
    return M, res


def link_cameras(vis_boxes, ir_boxes, vis_track, ir_track, M, offset: int) -> list[set]:
    """Persons as sets of ('v', track) / ('t', track): union of tracks linked across cameras."""
    votes = defaultdict(lambda: defaultdict(int))          # ir track -> vis track -> frames
    shared = defaultdict(int)
    for k, v in vis_boxes.items():
        t = ir_boxes.get(k + offset, [])
        if not v or not t:
            continue
        mt = np.array([np.r_[_centre(a["bbox"]), 1] @ M for a in t])
        cv = np.array([_centre(a["bbox"]) for a in v])
        d = np.linalg.norm(cv[:, None] - mt[None], axis=2)
        for r, c in zip(*linear_sum_assignment(d)):
            gate = 1.5 * math.sqrt(v[r]["bbox"][2] * v[r]["bbox"][3]) + 30
            if d[r, c] <= gate:
                votes[ir_track[t[c]["id"]]][vis_track[v[r]["id"]]] += 1
        for a in t:
            shared[ir_track[a["id"]]] += 1
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for v in vis_boxes.values():                        # only this pair's tracks
        for a in v:
            find(("v", vis_track[a["id"]]))
    for t in ir_boxes.values():
        for a in t:
            find(("t", ir_track[a["id"]]))
    for it, vs in votes.items():
        vt, n = max(vs.items(), key=lambda x: x[1])
        if n >= 3 and n >= 0.5 * shared[it]:
            parent[find(("t", it))] = find(("v", vt))
    groups = defaultdict(set)
    for x in list(parent):
        groups[find(x)].add(x)
    return list(groups.values())


def hits_per_track(frames: list[dict], labels: dict, thr: float, folds: set[str]) -> tuple[dict, dict]:
    """track id -> (processed frames in view, frames found at thr), for the given folders."""
    track_of = link_tracks(labels["images"], labels["annotations"])
    by_file = {i["file_name"]: i for i in labels["images"]}
    anns = defaultdict(list)
    for a in labels["annotations"]:
        anns[a["image_id"]].append(a)
    seen, hit = defaultdict(int), defaultdict(int)
    for f in frames:
        if folder(f["file_name"]) not in folds:
            continue
        cand = anns[by_file[f["file_name"]]["id"]]
        for g, s in zip(f["gt"], f["gt_score"]):
            a = min(cand, key=lambda a: abs(a["bbox"][0] - g[0]) + abs(a["bbox"][1] - g[1])
                    + abs(a["bbox"][0] + a["bbox"][2] - g[2]) + abs(a["bbox"][1] + a["bbox"][3] - g[3]))
            seen[track_of[a["id"]]] += 1
            hit[track_of[a["id"]]] += s is not None and s >= thr
    return seen, hit


def evaluate_paired(vis_frames, ir_frames, vis_labels, ir_labels, fa=(0.1, 0.5, 2.0), min_frames: int = 3) -> dict:
    vis_frames = [f for f in vis_frames if keep_frame(f["file_name"])]
    ir_frames = [f for f in ir_frames if keep_frame(f["file_name"])]
    pb = [(boxes_by_frame(vis_labels, v), boxes_by_frame(ir_labels, t)) for v, t in PAIRS]
    fits = {d: fit_mapping(pb, d) for d in range(-4, 5)}
    offset = min(fits, key=lambda d: fits[d][1])
    M, residual = fits[offset]
    vis_track = link_tracks(vis_labels["images"], vis_labels["annotations"])
    ir_track = link_tracks(ir_labels["images"], ir_labels["annotations"])
    persons = []
    for (vb, tb) in pb:
        persons += link_cameras(vb, tb, vis_track, ir_track, M, offset)
    vis_folds = {v for v, _ in PAIRS}
    ir_folds = {t for _, t in PAIRS}
    out = {"offset_frames": offset, "residual_px": residual, "map": M.tolist()}
    # thresholds per camera on ALL labelled frames of that camera (as the single-camera numbers)
    thr_v = {r: operating_point(vis_frames, r) for r in fa}
    thr_t = {r: operating_point(ir_frames, r) for r in fa}
    for rv in fa:
        for rt in fa:
            sv, hv = hits_per_track(vis_frames, vis_labels, thr_v[rv], vis_folds)
            st, ht = hits_per_track(ir_frames, ir_labels, thr_t[rt], ir_folds)
            n = {"vis": 0, "ir": 0, "both": 0, "people": 0, "only_vis_in_view": 0, "only_ir_in_view": 0}
            for p in persons:
                seen_v = sum(sv[t] for c, t in p if c == "v")
                seen_t = sum(st[t] for c, t in p if c == "t")
                if seen_v + seen_t < min_frames:
                    continue
                n["people"] += 1
                n["only_vis_in_view"] += seen_t == 0
                n["only_ir_in_view"] += seen_v == 0
                fv = any(hv[t] for c, t in p if c == "v")
                ft = any(ht[t] for c, t in p if c == "t")
                n["vis"] += fv
                n["ir"] += ft
                n["both"] += fv or ft
            out[f"vis{rv}_ir{rt}"] = n
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("vis_dir")
    p.add_argument("ir_dir")
    p.add_argument("--vis-labels", default="data/splits_v3/test.json")
    p.add_argument("--ir-labels", default="data/splits_ir/test_ir.json")
    p.add_argument("--fa", type=float, nargs="+", default=[0.1, 0.5, 2.0])
    args = p.parse_args()
    load = lambda x: json.loads(Path(x).read_text(encoding="utf-8"))
    r = evaluate_paired(load(Path(args.vis_dir) / "frames.json"), load(Path(args.ir_dir) / "frames.json"),
                        load(args.vis_labels), load(args.ir_labels), tuple(args.fa))
    print(f"thermal frame = visible frame {r['offset_frames']:+d}; map residual {r['residual_px']:.1f} px")
    for key, n in r.items():
        if key.startswith("vis") and isinstance(n, dict):
            P = max(n["people"], 1)
            print(f"{key:14s} {n['people']} people ({n['only_vis_in_view']} only in visible view, "
                  f"{n['only_ir_in_view']} only in thermal view): visible {n['vis'] / P:.3f}  "
                  f"thermal {n['ir'] / P:.3f}  EITHER {n['both'] / P:.3f}")
    (Path(args.vis_dir) / "paired.json").write_text(json.dumps(r, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
