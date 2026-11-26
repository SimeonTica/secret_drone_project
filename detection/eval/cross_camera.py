"""Cross-camera check of candidates (Person_Detection_Plan.md, D7b): before the drone descends
for a candidate seen in one camera, look at the same spot in the other camera at the same moment.

WiSARD's 4 paired DJI Enterprise flights (paired.PAIRS) record visible (1920x1080) and thermal
(640x512) together. For every box of one camera (score >= 0.05) the spot is mapped into the
other camera's frame of the same frame index (affine map fitted on the labels, ~11 px visible /
~6 px thermal error), a 640 crop around it is scored there (at the first-look scale, and with
the spot scaled to 48 px), and the best score of a box whose centre is within
size + map error of the spot is the AGREEMENT score. Spots outside the other camera's view
(the thermal camera sees only the middle ~2/3 of the visible frame) cannot be checked.

Then, per camera: how many real people and how many false boxes keep agreement >= a, for the
first-look alerts and for the descent queue (weak boxes confirmed by the software re-look,
detection.eval.relook), and how many of the people the first look misses survive the check.

    1. python -m detection.eval.cross_camera build <vis eval dir> <ir eval dir> --out <dir>
       (writes <dir>/xcam_cands.json and <dir>/xcam.tar with the other camera's frames)
    2. modal run scripts/modal_train.py::relook --cands <dir>/xcam_cands.json --images <dir>/xcam.tar --targets 0,48 --out <dir>/xcam.json
    3. python -m detection.eval.cross_camera analyse <vis eval dir> <ir eval dir> --out <dir> --relook <relook.json>
"""

import argparse
import json
import math
import os
import tarfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

import numpy as np

from detection.eval.paired import PAIRS, boxes_by_frame, fit_mapping, frame_index
from detection.eval.per_person import link_tracks
from detection.eval.relook import load
from detection.eval.temporal import folder

RAW = Path("data/raw")
VIS_LABELS, IR_LABELS = "data/splits_v3/test.json", "data/splits_ir/test_ir.json"
SIZE = {"v": (1920, 1080), "t": (640, 512)}
MAP_ERR = {"v": 11.0, "t": 5.5}              # median map residual in each camera's pixels
FIRST_LOOK = {"v": 1.0, "t": 3.2}            # thermal frames are upscaled 3.2x at inference


def mapping(lv: dict, lt: dict) -> tuple[np.ndarray, int]:
    pb = [(boxes_by_frame(lv, v), boxes_by_frame(lt, t)) for v, t in PAIRS]
    fits = {d: fit_mapping(pb, d) for d in range(-4, 5)}
    off = min(fits, key=lambda d: fits[d][1])
    return fits[off][0], off


def to_other(box, cam: str, M: np.ndarray):
    """Map an xyxy box of camera `cam` into the other camera (M: thermal -> visible, 3x2)."""
    A, b = M[:2].T, M[2]                     # visible = A @ thermal + b
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    s = math.sqrt(abs(np.linalg.det(A)))
    if cam == "t":
        c, k = A @ np.array([cx, cy]) + b, s
    else:
        c, k = np.linalg.solve(A, np.array([cx, cy]) - b), 1 / s
    w, h = (box[2] - box[0]) * k, (box[3] - box[1]) * k
    return [c[0] - w / 2, c[1] - h / 2, c[0] + w / 2, c[1] + h / 2]


def frames_on_disk(fold: str) -> dict[int, str]:
    out = {}
    for n in os.listdir(RAW / fold):
        if n.lower().endswith((".jpg", ".jpeg")):
            try:
                out[frame_index(n)] = f"{fold}/{n}"
            except IndexError:
                pass
    return out


def build(vis_dir: str, ir_dir: str, out: Path, lo: float = 0.05, make_tar: bool = True) -> None:
    lv, lt = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (VIS_LABELS, IR_LABELS))
    M, off = mapping(lv, lt)
    other = {**{v: (t, "t") for v, t in PAIRS}, **{t: (v, "v") for v, t in PAIRS}}
    disk = {f: frames_on_disk(f) for pair in PAIRS for f in pair}
    cands, files, no_view = [], set(), 0
    for cam, d in (("v", vis_dir), ("t", ir_dir)):
        frames, _ = load(d, 0.5)
        for k, f in enumerate(frames):
            fold = folder(f["file_name"])
            if fold not in other:
                continue
            ofold, ocam = other[fold]
            idx = frame_index(f["file_name"]) + (off if cam == "v" else -off)
            ofile = disk[ofold].get(idx)
            for i, (b, s) in enumerate(zip(f["boxes"], f["scores"])):
                if s < lo:
                    continue
                ob = to_other(b, cam, M)
                cx, cy = (ob[0] + ob[2]) / 2, (ob[1] + ob[3]) / 2
                W, H = SIZE[ocam]
                if ofile is None or not (0 <= cx < W and 0 <= cy < H):
                    no_view += 1
                    continue
                size = math.sqrt(max((ob[2] - ob[0]) * (ob[3] - ob[1]), 1.0))
                cands.append({"id": f"{cam}:{k}:{i}", "file_name": ofile, "box": [round(v, 1) for v in ob],
                              "f": FIRST_LOOK[ocam], "gate": round(size + MAP_ERR[ocam], 1)})
                files.add(ofile)
    out.mkdir(parents=True, exist_ok=True)
    (out / "xcam_cands.json").write_text(json.dumps(cands), encoding="utf-8")
    if make_tar:                                   # only for Modal; locally the frames are in data/raw
        with tarfile.open(out / "xcam.tar", "w") as tar:
            for fn in sorted(files):
                tar.add(RAW / fn, arcname=fn)
    print(f"offset {off}, {len(cands)} candidates with a view in the other camera, {no_view} without; "
          f"{len(files)} frames of the other camera -> {out / 'xcam.tar'}")


def _iou_any(b, gts) -> int:
    """index of the label with IoU >= 0.3 (best), else -1"""
    best, bi = 0.3, -1
    for j, g in enumerate(gts):
        ix = max(0.0, min(b[2], g[2]) - max(b[0], g[0]))
        iy = max(0.0, min(b[3], g[3]) - max(b[1], g[1]))
        inter = ix * iy
        u = (b[2] - b[0]) * (b[3] - b[1]) + (g[2] - g[0]) * (g[3] - g[1]) - inter
        if u > 0 and inter / u >= best:
            best, bi = inter / u, j
    return bi


def gt_track(frames, labels):
    """(frame idx, label idx) -> track id, as in per_person / misses."""
    by_file = {i["file_name"]: i for i in labels["images"]}
    anns = defaultdict(list)
    for a in labels["annotations"]:
        anns[a["image_id"]].append(a)
    tr = link_tracks(labels["images"], labels["annotations"])
    out = {}
    for k, f in enumerate(frames):
        cand = anns[by_file[f["file_name"]]["id"]]
        for gi, g in enumerate(f["gt"]):
            a = min(cand, key=lambda a: abs(a["bbox"][0] - g[0]) + abs(a["bbox"][1] - g[1])
                    + abs(a["bbox"][0] + a["bbox"][2] - g[2]) + abs(a["bbox"][1] + a["bbox"][3] - g[3]))
            out[(k, gi)] = tr[a["id"]]
    return out


def analyse(vis_dir: str, ir_dir: str, out: Path, relook_path: str, t2: float = 0.4,
            agree=(0.1, 0.2, 0.3, 0.5)) -> dict:
    xc = json.loads((out / "xcam.json").read_text(encoding="utf-8"))
    rl = json.loads(Path(relook_path).read_text(encoding="utf-8"))
    pair_folds = {f for p in PAIRS for f in p}
    res = {}
    for cam, d, name, lab in (("v", vis_dir, "wisard_every8", VIS_LABELS), ("t", ir_dir, "wisard_ir_every8", IR_LABELS)):
        labels = json.loads(Path(lab).read_text(encoding="utf-8"))
        frames, thr = load(d, 0.5)
        track = gt_track(frames, labels)
        missed = {m["track"] for m in json.loads((Path(d) / "misses.json").read_text(encoding="utf-8"))["missed"]}
        stages = defaultdict(list)          # stage -> [(is person, track or None, agreement [f, 48] or None)]
        for k, f in enumerate(frames):
            if folder(f["file_name"]) not in pair_folds:
                continue
            for i, (b, s) in enumerate(zip(f["boxes"], f["scores"])):
                if s < 0.05:
                    continue
                gi = _iou_any(b, f["gt"])
                item = (gi >= 0, track.get((k, gi)) if gi >= 0 else None, xc.get(f"{cam}:{k}:{i}"))
                if s >= thr:
                    stages["alerts (first look)"].append(item)
                else:
                    r = rl.get(f"{name}:{k}:{i}")
                    if r is not None and r[1] >= t2:
                        stages["descent queue (re-look >= %.1f)" % t2].append(item)
        cam_res = {}
        print(f"\n{'VISIBLE' if cam == 'v' else 'THERMAL'} candidates on the 4 paired flights (thr {thr:.3f}):")
        for st, items in stages.items():
            P = [x for x in items if x[0]]
            F = [x for x in items if not x[0]]
            nv_p = sum(x[2] is None for x in P)
            nv_f = sum(x[2] is None for x in F)
            print(f"  {st}: {len(P)} on people, {len(F)} false; not in the other camera's view: "
                  f"{nv_p} people / {nv_f} false (kept, cannot be checked)")
            rows = []
            for ti, tname in ((0, "same scale"), (1, "spot at 48 px")):
                for a in agree:
                    kp = sum(x[2] is not None and x[2][ti] >= a for x in P)
                    kf = sum(x[2] is not None and x[2][ti] >= a for x in F)
                    cp, cf = len(P) - nv_p, len(F) - nv_f
                    rec_tracks = {x[1] for x in P if x[1] in missed}
                    kept_tracks = {x[1] for x in P if x[1] in missed and (x[2] is None or x[2][ti] >= a)}
                    rows.append({"other_cam": tname, "agree": a, "people_kept": kp, "people_checkable": cp,
                                 "false_kept": kf, "false_checkable": cf,
                                 "missed_people_in_stage": len(rec_tracks), "missed_people_kept": len(kept_tracks)})
                    print(f"    other camera {tname:13s} agree >= {a}: people boxes kept {kp}/{cp} "
                          f"({kp / max(cp, 1):.0%}), false boxes kept {kf}/{cf} ({kf / max(cf, 1):.0%})"
                          + (f"; first-look-missed people still queued {len(kept_tracks)}/{len(rec_tracks)}"
                             if "queue" in st else ""))
            cam_res[st] = rows
        res[cam] = cam_res
    (out / "cross_camera.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["build", "analyse"])
    p.add_argument("vis_dir")
    p.add_argument("ir_dir")
    p.add_argument("--out", required=True)
    p.add_argument("--relook", help="relook.json from modal_train.py::relook (analyse)")
    p.add_argument("--t2", type=float, default=0.4)
    p.add_argument("--no-tar", action="store_true", help="build: no frame tar (scoring on this machine)")
    a = p.parse_args()
    if a.cmd == "build":
        build(a.vis_dir, a.ir_dir, Path(a.out), make_tar=not a.no_tar)
    else:
        analyse(a.vis_dir, a.ir_dir, Path(a.out), a.relook, a.t2)


if __name__ == "__main__":
    main()
