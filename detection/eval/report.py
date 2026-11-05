"""Visual report of a full-frame evaluation. Milestone D2.

Reads `summary.json` and `frames.json` written by `detection.eval.evaluate` and builds
`report.html` with image crops at one operating point:
  - misses (red), smallest people first, with any detection nearby drawn thin yellow
    (a near miss below the threshold looks very different from "nothing there")
  - false alarms (orange), most confident first, real people nearby in green
  - a sample of hits (green)
  - the worst full frames (most misses + false alarms), everything drawn

Numbers say how much is wrong; the crops say why (shadows, rooftops, crowds, label errors).

Usage:
    python -m detection.eval.report outputs/eval/kios_32e --image-dir data/raw
    python -m detection.eval.report outputs/eval/kios_32e --fa 1.0     # other operating point
"""

import argparse
import html
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

RED, ORANGE, GREEN, YELLOW = (40, 40, 230), (0, 140, 255), (60, 200, 60), (0, 230, 255)   # BGR


def pick_threshold(summary: dict, fa: float | None) -> tuple[float, float]:
    """Score threshold of the operating point for `fa` false alarms per frame (default: the breakdown point)."""
    if fa is None:
        b = summary["breakdown_at"]
        return b["threshold"], b["fa_per_frame_max"]
    for p in summary["operating_points"]:
        if abs(p["fa_per_frame_max"] - fa) < 1e-9:
            return p["threshold"], fa
    raise ValueError(f"no operating point for {fa} FA/frame; available: "
                     f"{[p['fa_per_frame_max'] for p in summary['operating_points']]}")


def classify(frames: list[dict], thr: float) -> dict[str, list[dict]]:
    """Split every person and detection into hits, misses and false alarms at threshold `thr`."""
    items = defaultdict(list)
    for fi, f in enumerate(frames):
        boxes = np.array(f["boxes"], np.float32).reshape(-1, 4)
        scores = np.array(f["scores"], np.float32)
        for j, (box, s) in enumerate(zip(f["gt"], f["gt_score"])):
            found = s is not None and s >= thr
            size = float(np.sqrt(max(box[2] - box[0], 0) * max(box[3] - box[1], 0)))
            near = _nearby_score(np.array(box, np.float32), boxes, scores)
            items["hits" if found else "misses"].append(
                {"frame": fi, "box": box, "size": size, "score": s, "near": near})
        for i, (box, s, tp) in enumerate(zip(f["boxes"], f["scores"], f["det_tp"])):
            if s >= thr and not tp:
                items["false_alarms"].append({"frame": fi, "box": box, "score": s})
    items["misses"].sort(key=lambda m: m["size"])
    items["false_alarms"].sort(key=lambda a: -a["score"])
    return items


def _nearby_score(box: np.ndarray, boxes: np.ndarray, scores: np.ndarray) -> float | None:
    """Highest score of any detection overlapping this person (a sub-threshold near miss)."""
    if not len(boxes):
        return None
    ix = np.clip(np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0]), 0, None)
    iy = np.clip(np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1]), 0, None)
    overlapping = (ix * iy) > 0
    return float(scores[overlapping].max()) if overlapping.any() else None


def crop(img: np.ndarray, box, radius: int = 48, out: int = 192) -> tuple[np.ndarray, float, int, int]:
    """Square crop centred on a box, padded at frame borders; returns crop, scale, x0, y0."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    r = int(max(radius, (box[2] - box[0]), (box[3] - box[1])))
    x0, y0 = int(cx) - r, int(cy) - r
    padded = cv2.copyMakeBorder(img, r, r, r, r, cv2.BORDER_CONSTANT, value=(30, 30, 30))
    c = padded[y0 + r:y0 + 3 * r, x0 + r:x0 + 3 * r]
    scale = out / c.shape[0]
    return cv2.resize(c, (out, out), interpolation=cv2.INTER_NEAREST), scale, x0, y0


def draw(c: np.ndarray, box, scale: float, x0: int, y0: int, color, thick: int = 2) -> None:
    p1 = (int((box[0] - x0) * scale), int((box[1] - y0) * scale))
    p2 = (int((box[2] - x0) * scale), int((box[3] - y0) * scale))
    cv2.rectangle(c, p1, p2, color, thick)


def make_report(eval_dir: str | Path, image_dir: str | Path = "data/raw", fa: float | None = None,
                max_items: int = 150, n_hits: int = 40, n_frames: int = 10, seed: int = 0) -> Path:
    """Write report.html (+ crops/) into `eval_dir` and return its path."""
    eval_dir, image_dir = Path(eval_dir), Path(image_dir)
    summary = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
    frames = json.loads((eval_dir / "frames.json").read_text(encoding="utf-8"))
    thr, fa_used = pick_threshold(summary, fa)
    items = classify(frames, thr)
    hits = items["hits"]
    random.Random(seed).shuffle(hits)
    shown = {"misses": items["misses"][:max_items], "false_alarms": items["false_alarms"][:max_items],
             "hits": hits[:n_hits]}

    errors = defaultdict(int)
    for k in ("misses", "false_alarms"):
        for it in items[k]:
            errors[it["frame"]] += 1
    worst = sorted(errors, key=lambda fi: -errors[fi])[:n_frames]

    crop_dir = eval_dir / "crops"
    crop_dir.mkdir(exist_ok=True)
    by_frame = defaultdict(list)
    for kind, lst in shown.items():
        for n, it in enumerate(lst):
            by_frame[it["frame"]].append((kind, n, it))
    for fi in worst:
        by_frame[fi].append(("frame", fi, None))

    cards = defaultdict(dict)
    for fi, todo in by_frame.items():                      # read each frame once
        f = frames[fi]
        img = cv2.imread(str(image_dir / f["file_name"]))
        if img is None:
            raise FileNotFoundError(image_dir / f["file_name"])
        boxes = np.array(f["boxes"], np.float32).reshape(-1, 4)
        scores = np.array(f["scores"], np.float32)
        for kind, n, it in todo:
            if kind == "frame":
                cards["frames"][fi] = _frame_image(img, f, thr, crop_dir / f"frame_{fi}.jpg")
                continue
            c, sc, x0, y0 = crop(img, it["box"])
            for b, s in zip(boxes, scores):                # context: every detection in view
                if s >= thr:
                    draw(c, b, sc, x0, y0, ORANGE, 1)
                elif kind == "misses":
                    draw(c, b, sc, x0, y0, YELLOW, 1)
            for b in f["gt"]:
                draw(c, b, sc, x0, y0, GREEN, 1)
            draw(c, it["box"], sc, x0, y0, {"misses": RED, "false_alarms": ORANGE, "hits": GREEN}[kind], 2)
            name = f"{kind}_{n}.jpg"
            cv2.imwrite(str(crop_dir / name), c)
            cards[kind][n] = (name, f["file_name"], it)

    out = eval_dir / "report.html"
    out.write_text(_html(summary, thr, fa_used, items, shown, cards, worst, frames), encoding="utf-8")
    return out


def _frame_image(img: np.ndarray, f: dict, thr: float, path: Path) -> str:
    img = img.copy()
    for b, s in zip(f["gt"], f["gt_score"]):
        cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])),
                      GREEN if s is not None and s >= thr else RED, 3)
    for b, s, tp in zip(f["boxes"], f["scores"], f["det_tp"]):
        if s >= thr and not tp:
            cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), ORANGE, 3)
    scale = 1600 / img.shape[1]
    cv2.imwrite(str(path), cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 85])
    return path.name


def _html(summary, thr, fa_used, items, shown, cards, worst, frames) -> str:
    e = html.escape
    pts = "".join(f"<tr><td>&le; {p['fa_per_frame_max']}</td><td>{p['recall']:.3f}</td>"
                  f"<td>{p['threshold']:.3f}</td><td>{p['fa_per_frame']:.2f}</td></tr>"
                  for p in summary["operating_points"])
    sizes = "".join(f"<tr><td>{e(k)}</td><td>{v['recall']:.3f}</td><td>{v['people']}</td></tr>"
                    for k, v in summary["recall_by_size"].items())
    groups = "".join(f"<tr><td>{e(k)}</td><td>{v['recall']:.3f}</td><td>{v['people']}</td></tr>"
                     for k, v in summary["recall_by_group"].items())
    aps = " &middot; ".join(f"{e(k)} = {v:.3f}" for k, v in summary.items() if k.startswith("AP@"))

    def grid(kind, caption):
        out = []
        for n in range(len(shown[kind])):
            name, file_name, it = cards[kind][n]
            out.append(f'<figure><img src="crops/{name}" loading="lazy"><figcaption>{caption(it)}'
                       f'<br><span class="f">{e(file_name)}</span></figcaption></figure>')
        return "".join(out)

    def miss_cap(it):
        near = "nothing detected" if it["near"] is None else f"nearby score {it['near']:.2f}"
        return f"{it['size']:.0f} px &middot; {near}"

    worst_html = "".join(
        f'<figure class="wide"><img src="crops/{cards["frames"][fi]}" loading="lazy"><figcaption>'
        f'{e(frames[fi]["file_name"])}</figcaption></figure>' for fi in worst)
    s = summary["settings"]
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Detection report</title>
<style>
:root {{ --bg:#fff; --fg:#1d1d1f; --muted:#666; --line:#ddd; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#141414; --fg:#eee; --muted:#999; --line:#333; }} }}
body {{ background:var(--bg); color:var(--fg); font:14px/1.45 system-ui,sans-serif; margin:0 auto; padding:16px; max-width:1400px; }}
h1 {{ font-size:22px; }} h2 {{ font-size:18px; margin-top:32px; border-bottom:1px solid var(--line); padding-bottom:4px; }}
table {{ border-collapse:collapse; margin:8px 24px 8px 0; display:inline-table; vertical-align:top; }}
td,th {{ border:1px solid var(--line); padding:3px 8px; text-align:right; }} th {{ text-align:left; }}
.grid {{ display:flex; flex-wrap:wrap; gap:8px; }}
figure {{ margin:0; width:192px; }} figure img {{ width:192px; height:192px; image-rendering:pixelated; display:block; }}
figure.wide {{ width:100%; }} figure.wide img {{ width:100%; height:auto; image-rendering:auto; }}
figcaption {{ font-size:12px; color:var(--muted); overflow-wrap:anywhere; }} .f {{ font-size:11px; }}
.key span {{ display:inline-block; padding:1px 6px; margin-right:8px; border-radius:3px; color:#000; }}
</style></head><body>
<h1>Full-frame detection report</h1>
<p>{summary['frames']} frames, {summary['people']} people &middot; {aps} &middot;
{summary['tiles_per_frame']:.1f} tiles/frame, {summary['seconds_per_frame']:.2f} s/frame<br>
Settings: tile {s['tile_src']}, overlap {s['overlap']}, merge {e(str(s.get('merge_mode', 'greedy')))}
(IoS {s['ios_thr']}), match IoU &ge; {s['iou_thr']}</p>
<p><b>Operating point shown: &le; {fa_used} false alarms per frame &rarr; score threshold {thr:.3f}.</b>
{len(items['hits'])} found, {len(items['misses'])} missed, {len(items['false_alarms'])} false alarms.</p>
<table><tr><th>FA/frame</th><th>recall</th><th>threshold</th><th>actual FA</th></tr>{pts}</table>
<table><tr><th>size</th><th>recall</th><th>people</th></tr>{sizes}</table>
<table><tr><th>group</th><th>recall</th><th>people</th></tr>{groups}</table>
<p class="key"><span style="background:#e62828">missed person</span><span style="background:#ff8c00">false alarm / detection</span>
<span style="background:#3cc83c">real person</span><span style="background:#ffe600">detection below threshold</span></p>
<h2>Misses ({len(shown['misses'])} of {len(items['misses'])}, smallest first)</h2>
<div class="grid">{grid('misses', miss_cap)}</div>
<h2>False alarms ({len(shown['false_alarms'])} of {len(items['false_alarms'])}, most confident first)</h2>
<div class="grid">{grid('false_alarms', lambda it: f"score {it['score']:.2f}")}</div>
<h2>Hits (random {len(shown['hits'])} of {len(items['hits'])})</h2>
<div class="grid">{grid('hits', lambda it: f"{it['size']:.0f} px &middot; score {it['score']:.2f}")}</div>
<h2>Worst frames (most misses + false alarms)</h2>
{worst_html}
</body></html>"""


def main() -> None:
    import sys
    sys.stdout.reconfigure(errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("eval_dir", help="folder with summary.json and frames.json from detection.eval.evaluate")
    p.add_argument("--image-dir", default="data/raw")
    p.add_argument("--fa", type=float, default=None, help="false alarms per frame of the operating point")
    p.add_argument("--max-items", type=int, default=150)
    args = p.parse_args()
    out = make_report(args.eval_dir, args.image_dir, args.fa, args.max_items)
    print(f"report: {out}")


if __name__ == "__main__":
    main()
