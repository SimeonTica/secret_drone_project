"""Which people does the model miss over a search, and what do they look like? (D4/D7 review)

For every person (track, as in per_person) that is in view in >= min_frames evaluated frames and
never detected at the per-frame operating point, this writes:
  - misses.json: folder, size, frames in view, best score the person ever got (near miss =
    a box at IoU >= 0.3 below the threshold), best IoU of any box (a box nearby but misplaced),
    contrast of the person against the ring around it, distance to the frame edge;
  - misses_<n>.jpg: contact sheets, one crop per missed person (the frame where the person is
    largest), label in green, the model's boxes in red with their score, threshold in the title.
The categories (too small, under trees, low contrast, label error ...) are then set by eye.

    python -m detection.eval.misses <eval dir> --labels data/splits_v3/test.json [--fa 0.5] [--min-frames 3]
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from detection.data.wisard_clean import keep_frame
from detection.eval.per_person import link_tracks
from detection.eval.temporal import operating_point

RAW = Path("data/raw")


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _contrast(img: Image.Image, g) -> float:
    """|mean inside - mean of a ring 1 box-size around| / std of the ring (grey levels)."""
    a = np.asarray(img.convert("L"), np.float32)
    x0, y0, x1, y1 = [int(round(v)) for v in g]
    w, h = max(x1 - x0, 1), max(y1 - y0, 1)
    X0, Y0 = max(x0 - w, 0), max(y0 - h, 0)
    X1, Y1 = min(x1 + w, a.shape[1]), min(y1 + h, a.shape[0])
    ring = a[Y0:Y1, X0:X1].copy()
    mask = np.ones_like(ring, bool)
    mask[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = False
    inside = a[max(y0, 0):y1, max(x0, 0):x1]
    if inside.size == 0 or not mask.any():
        return 0.0
    return float(abs(inside.mean() - ring[mask].mean()) / (ring[mask].std() + 1.0))


def find_misses(frames: list[dict], labels: dict, fa: float, min_frames: int):
    frames = [dict(f) for f in frames if keep_frame(f["file_name"])]
    thr = operating_point(frames, fa)                      # rewrites gt_score on the kept frames
    by_file = {i["file_name"]: i for i in labels["images"]}
    anns = defaultdict(list)
    for a in labels["annotations"]:
        anns[a["image_id"]].append(a)
    track_of = link_tracks(labels["images"], labels["annotations"])

    obs = defaultdict(list)                                # track -> [(frame idx, gt idx, size, score, best iou)]
    for k, f in enumerate(frames):
        cand = anns[by_file[f["file_name"]]["id"]]
        for gi, (g, s) in enumerate(zip(f["gt"], f["gt_score"])):
            a = min(cand, key=lambda a: abs(a["bbox"][0] - g[0]) + abs(a["bbox"][1] - g[1])
                    + abs(a["bbox"][0] + a["bbox"][2] - g[2]) + abs(a["bbox"][1] + a["bbox"][3] - g[3]))
            best_iou = max((_iou(g, b) for b in f["boxes"]), default=0.0)
            obs[track_of[a["id"]]].append((k, gi, math.sqrt((g[2] - g[0]) * (g[3] - g[1])), s, best_iou))

    people = {t: o for t, o in obs.items() if len(o) >= min_frames}
    missed = []
    for t, o in people.items():
        if any(s is not None and s >= thr for _, _, _, s, _ in o):
            continue
        k, gi, size, _, _ = max(o, key=lambda x: x[2])            # frame where the person is largest
        scores = [s for *_, s, _ in o if s is not None]
        missed.append({"track": t, "frame": k, "gt": gi, "file_name": frames[k]["file_name"],
                       "folder": str(PurePosixPath(frames[k]["file_name"]).parent),
                       "frames": len(o), "size_px": round(float(np.median([x[2] for x in o])), 1),
                       "best_score": round(max(scores), 3) if scores else None,
                       "best_iou": round(max(x[4] for x in o), 2)})
    missed.sort(key=lambda m: (m["folder"], m["size_px"]))
    return frames, thr, len(people), missed


def crop(frames, m, thr, side=192) -> Image.Image:
    f = frames[m["frame"]]
    img = Image.open(RAW / f["file_name"]).convert("RGB")
    g = f["gt"][m["gt"]]
    m["contrast"] = round(_contrast(img, g), 2)
    m["edge_px"] = round(min(g[0], g[1], img.width - g[2], img.height - g[3]), 1)
    cx, cy = (g[0] + g[2]) / 2, (g[1] + g[3]) / 2
    half = max(6 * max(g[2] - g[0], g[3] - g[1]), 64) / 2
    box = (cx - half, cy - half, cx + half, cy + half)
    sc = side / (2 * half)
    c = img.crop(tuple(int(round(v)) for v in box)).resize((side, side), Image.BILINEAR)
    d = ImageDraw.Draw(c)
    tr = lambda b: [(b[0] - box[0]) * sc, (b[1] - box[1]) * sc, (b[2] - box[0]) * sc, (b[3] - box[1]) * sc]
    for b, s in zip(f["boxes"], f["scores"]):
        if _iou(b, box) > 0 and s >= 0.05:
            d.rectangle(tr(b), outline=(255, 40, 40))
            d.text((tr(b)[0] + 1, tr(b)[3] + 1), f"{s:.2f}", fill=(255, 40, 40))
    d.rectangle(tr(g), outline=(40, 255, 40))
    return c


def sheets(frames, missed, thr, out: Path, cols=6, side=192, per=36):
    font = ImageFont.load_default()
    for n in range(0, len(missed), per):
        part = missed[n:n + per]
        rows = math.ceil(len(part) / cols)
        sheet = Image.new("RGB", (cols * side, rows * (side + 26)), (20, 20, 20))
        d = ImageDraw.Draw(sheet)
        for i, m in enumerate(part):
            x, y = (i % cols) * side, (i // cols) * (side + 26)
            sheet.paste(crop(frames, m, thr, side), (x, y))
            bs = "-" if m["best_score"] is None else f"{m['best_score']:.2f}"
            d.text((x + 2, y + side + 1), f"#{n + i} {m['size_px']:.0f}px {m['frames']}fr best {bs}", fill="white", font=font)
            d.text((x + 2, y + side + 13), PurePosixPath(m["folder"]).name[-26:], fill=(170, 170, 170), font=font)
        sheet.save(out / f"misses_{n // per}.jpg", quality=88)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("eval_dir")
    p.add_argument("--labels", required=True, help="COCO with all labelled frames of the test folders")
    p.add_argument("--fa", type=float, default=0.5)
    p.add_argument("--min-frames", type=int, default=3)
    args = p.parse_args()
    d = Path(args.eval_dir)
    frames = json.loads((d / "frames.json").read_text(encoding="utf-8"))
    labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    frames, thr, n_people, missed = find_misses(frames, labels, args.fa, args.min_frames)
    sheets(frames, missed, thr, d)
    (d / "misses.json").write_text(json.dumps({"threshold": thr, "people": n_people, "missed": missed}, indent=1),
                                   encoding="utf-8")
    near = sum(m["best_score"] is not None for m in missed)
    print(f"{d.name}: thr {thr:.3f}, {n_people} people, {len(missed)} missed "
          f"({len(missed) / max(n_people, 1):.1%}); {near} had a box below the threshold, "
          f"{len(missed) - near} none at IoU >= 0.3")


if __name__ == "__main__":
    main()
