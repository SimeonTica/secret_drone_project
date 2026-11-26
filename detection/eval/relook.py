"""Software re-look of uncertain candidates (Person_Detection_Plan.md, D7b), measured offline.

Every box below the alert threshold (score >= `lo`) is a candidate. Its neighbourhood is cut out
of the same frame and scaled so the box is `target` px (never smaller than the first look), the
detector runs on that one 640 crop, and the candidate's re-look score is the best box at
IoU >= 0.3 with it (0 if none). No new pixels: this only tests whether a bigger, centred view
of the same pixels makes the model surer. The drone's physical re-look (descend / zoom) adds
real detail on top (NOMAD shows people missed at 70-90 m found lower down).

Two-stage alerting: a box alerts if score >= thr (first look) or, for candidates, if its re-look
score >= T2. Swept over T2 and compared with first-look-only at the same false alarms per frame.

    1. python -m detection.eval.relook build <eval dir> --labels <coco> --name <set> --out cand.json
    2. modal run scripts/modal_train.py::relook --cands cand.json --out relook.json
    3. python -m detection.eval.relook analyse <eval dir> --labels <coco> --name <set> --relook relook.json
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from detection.data.wisard_clean import keep_frame
from detection.eval.per_person import per_person
from detection.eval.temporal import operating_point
from detection.pipeline.tiler import tile_src_for

THERMAL_WIDTH = 2048
TARGETS = (32, 48)


def load(eval_dir: str, fa: float):
    frames = [dict(f) for f in json.loads((Path(eval_dir) / "frames.json").read_text(encoding="utf-8"))
              if keep_frame(f["file_name"])]
    thr = operating_point(frames, fa)
    return frames, thr


def first_look_scale(labels: dict) -> dict[str, float]:
    """file_name -> how much the frame was upscaled at the first look (thermal 640 px: 3.2)."""
    return {i["file_name"]: 640 / tile_src_for(i["width"], 640, i.get("modality"), THERMAL_WIDTH)
            for i in labels["images"]}


def build(eval_dir: str, labels: dict, name: str, fa: float, lo: float) -> list[dict]:
    frames, thr = load(eval_dir, fa)
    scale = first_look_scale(labels)
    cands = []
    for k, f in enumerate(frames):
        for i, (b, s) in enumerate(zip(f["boxes"], f["scores"])):
            if lo <= s < thr:
                cands.append({"id": f"{name}:{k}:{i}", "file_name": f["file_name"],
                              "box": [round(v, 1) for v in b], "f": scale[f["file_name"]]})
    return cands


def two_stage(frames, thr, relook: dict, name: str, t2: float, target_idx: int) -> list[dict]:
    """frames with scores rewritten: kept if >= thr, candidates get thr + re-look score if the
    re-look score >= t2 (so they alert), else their first score scaled below thr (they don't)."""
    out = []
    for k, f in enumerate(frames):
        g = dict(f)
        sc = []
        for i, s in enumerate(f["scores"]):
            r = relook.get(f"{name}:{k}:{i}")
            if s >= thr or r is None:
                sc.append(s if s >= thr else s * 1e-3)        # not re-looked (< lo): never alerts
            else:
                sc.append(thr + r[target_idx] if r[target_idx] >= t2 else s * 1e-3)
        g["scores"] = sc
        out.append(g)
    return out


def fa_and_recall(frames, labels, thr):
    """false boxes per frame at thr, and per-person recall (in view >= 3 frames, k = 1)."""
    fa = 0
    for f in frames:
        fa += sum(1 for s, tp in zip(f["scores"], f["det_tp"]) if s >= thr and not tp)
    pp = per_person(frames, labels, thr, ks=(1,), min_frames=3)
    return fa / len(frames), pp["k1"]["recall"], pp["people"]


def analyse(eval_dir: str, labels: dict, name: str, relook: dict, fa: float = 0.5):
    frames, thr = load(eval_dir, fa)                         # also sets det_tp / gt_score
    base_fa, base_rec, people = fa_and_recall(frames, labels, thr)
    print(f"{name}: {people} people, first look at {fa} FA/frame: thr {thr:.3f}, "
          f"FA {base_fa:.2f}/frame, per person {base_rec:.3f}")
    # first look only, at more false alarms: the fair comparison
    for f_more in (1.0, 2.0):
        fr2, thr2 = load(eval_dir, f_more)
        fa2, rec2, _ = fa_and_recall(fr2, labels, thr2)
        print(f"   first look only at {f_more} FA/frame: FA {fa2:.2f}, per person {rec2:.3f}")
    n_c = sum(1 for k in relook if k.startswith(name + ":"))
    print(f"   candidates re-looked: {n_c} ({n_c / len(frames):.1f} per frame)")
    rows = []
    for ti, target in enumerate(TARGETS):
        for t2 in (0.3, 0.4, 0.5, 0.6, 0.7):
            fr = two_stage(frames, thr, relook, name, t2, ti)
            operating_point(fr, fa)                          # re-match: gt_score / det_tp follow the new scores
            fa_, rec, _ = fa_and_recall(fr, labels, thr)
            rows.append({"target": target, "t2": t2, "fa": fa_, "recall": rec})
            print(f"   re-look to {target} px, alert if re-look >= {t2}: FA {fa_:.2f}/frame, per person {rec:.3f}")
    return {"people": people, "thr": thr, "base": [base_fa, base_rec], "rows": rows}


def score_crops(cands: list[dict], detector, image_root: str, targets=(48,), batch: int = 16,
                log_every: int = 2000) -> dict:
    """Local (laptop) version of scripts/modal_train.py::relook_remote: for each candidate
    ({id, file_name, box, f[, gate]}) a 640 crop centred on the box, scaled so the box is
    `target` px (at least the first-look scale f; target 0 = f only), is run through the
    detector; returns {id: [best score per target]}. With "gate" (cross-camera check) a box
    counts if its centre is within gate px (in the candidate's frame) of the crop centre,
    otherwise if IoU >= 0.3 with the candidate box."""
    import time

    import cv2

    from detection.eval.evaluate import iou_matrix

    by_file = defaultdict(list)
    for c in cands:
        by_file[c["file_name"]].append(c)
    res = defaultdict(lambda: [0.0] * len(targets))
    pending, done, t0 = [], 0, time.time()

    def flush(items):
        for (cid, ti, _, box, gate), d in zip(items, detector.predict(np.stack([x[2] for x in items]))):
            s = 0.0
            if len(d.boxes):
                if gate:
                    c = np.stack([(d.boxes[:, 0] + d.boxes[:, 2]) / 2, (d.boxes[:, 1] + d.boxes[:, 3]) / 2], 1)
                    ok = np.hypot(c[:, 0] - 320, c[:, 1] - 320) <= gate
                else:
                    ok = iou_matrix(box, d.boxes)[0] >= 0.3
                if ok.any():
                    s = float(d.scores[ok].max())
            res[cid][ti] = round(s, 4)

    for fn in sorted(by_file):
        im = cv2.cvtColor(cv2.imread(str(Path(image_root) / fn)), cv2.COLOR_BGR2RGB)
        for c in by_file[fn]:
            x1, y1, x2, y2 = c["box"]
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            size = max(((x2 - x1) * (y2 - y1)) ** 0.5, 1.0)
            for ti, t in enumerate(targets):
                r = min(max(t / size, c["f"]), 12.0)
                M = np.float32([[r, 0, 320 - r * cx], [0, r, 320 - r * cy]])
                crop = cv2.warpAffine(im, M, (640, 640), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
                box = np.float32([[(x1 - cx) * r + 320, (y1 - cy) * r + 320, (x2 - cx) * r + 320, (y2 - cy) * r + 320]])
                pending.append((c["id"], ti, crop, box, c.get("gate", 0) * r))
                if len(pending) >= batch:
                    flush(pending)
                    done += len(pending)
                    pending = []
                    if done % log_every < batch:
                        print(f"  {done} crops, {time.time() - t0:.0f} s", flush=True)
    if pending:
        flush(pending)
    return dict(res)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["build", "analyse", "crops"])
    p.add_argument("eval_dir", nargs="?", help="build / analyse: eval dir with frames.json")
    p.add_argument("--labels")
    p.add_argument("--name")
    p.add_argument("--fa", type=float, default=0.5)
    p.add_argument("--lo", type=float, default=0.05)
    p.add_argument("--out")
    p.add_argument("--relook")
    p.add_argument("--cands", help="crops: candidates json (from build / cross_camera build)")
    p.add_argument("--config", help="crops: DEIM config")
    p.add_argument("--checkpoint", help="crops: checkpoint")
    p.add_argument("--image-root", default="data/raw")
    p.add_argument("--targets", default="48")
    a = p.parse_args()
    if a.cmd == "crops":                                 # score crops on this machine's GPU
        from detection.models.dfine import DFineDetector
        det = DFineDetector(a.config, a.checkpoint)
        cands = json.loads(Path(a.cands).read_text(encoding="utf-8"))
        r = score_crops(cands, det, a.image_root, tuple(int(t) for t in a.targets.split(",")))
        Path(a.out).write_text(json.dumps(r), encoding="utf-8")
        print(f"{len(r)} candidates scored -> {a.out}")
        return
    labels = json.loads(Path(a.labels).read_text(encoding="utf-8"))
    if a.cmd == "build":
        c = build(a.eval_dir, labels, a.name, a.fa, a.lo)
        Path(a.out).write_text(json.dumps(c), encoding="utf-8")
        print(f"{a.name}: {len(c)} candidates -> {a.out}")
    else:
        r = json.loads(Path(a.relook).read_text(encoding="utf-8"))
        res = analyse(a.eval_dir, labels, a.name, r, a.fa)
        (Path(a.eval_dir) / "relook.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
