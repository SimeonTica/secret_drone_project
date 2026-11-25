"""Hard-case mining for the PV detector: which training faults resemble the faults it misses.

    python scripts/pv/mine_hard.py [--pred outputs/deim_dfine_s_pv_5e/pred_e4] -> data/pv/coco/hard_weights.json

Misses are measured on VALIDATION (vn_val), never on the test sets, so the tests stay an honest measure.
1. Every fault is described by a cell: class x contrast (dT bin) x box size bin x near the frame border.
2. vn_val: the miss rate per cell (a fault is found when a prediction >= --score hits it: IoU >= 0.1 or one box's centre
   inside the other, the eval_pv rule).
3. Training faults (vn_train, india_train):
     hardness = 1.0                         if the model misses it on its own training frame (hardest: not even learnt)
              = val miss rate of its cell   otherwise (Vietnam only; India has no validation set)
4. Frame multiplier = 1 + GAIN * sum(hardness), capped at --cap. epoch_list.py --hard multiplies the frame's weight.
"""
import argparse
import json
import pathlib
import sys
from collections import Counter, defaultdict

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eval_pv import _xyxy, hit  # noqa: E402
from pv_common import PV  # noqa: E402

NAMES = {1: "hotspot", 2: "bypass", 3: "module"}


def cell(a, w, h):
    x, y, bw, bh = a["bbox"]
    dt = a.get("dt")
    dtb = "dt?" if dt is None else ("dt<1" if dt < 1 else "dt1-2" if dt < 2 else "dt2-5" if dt < 5 else "dt>5")
    ar = bw * bh
    sz = "s<100" if ar < 100 else "s<400" if ar < 400 else "s<1600" if ar < 1600 else "s>=1600"
    edge = "edge" if (x < 16 or y < 16 or x + bw > w - 16 or y + bh > h - 16) else "in"
    return (NAMES[a["category_id"]], dtb, sz, edge)


def faults(coco_dir, pred_dir, name, score):
    coco = json.load(open(coco_dir / f"{name}.json", encoding="utf-8"))
    preds = defaultdict(list)
    for p in json.load(open(pred_dir / f"{name}.json", encoding="utf-8")):
        if p["score"] >= score:
            preds[p["image_id"]].append(p["bbox"])
    ims = {im["id"]: im for im in coco["images"]}
    out = []
    for a in coco["annotations"]:
        if a.get("iscrowd"):
            continue
        im = ims[a["image_id"]]
        found = any(hit(_xyxy(a["bbox"]), _xyxy(p)) for p in preds[a["image_id"]])
        out.append((im["item_id"], cell(a, im["width"], im["height"]), found))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="outputs/deim_dfine_s_pv_5e/pred_e4")
    ap.add_argument("--score", type=float, default=0.3)
    ap.add_argument("--gain", type=float, default=1.0)
    ap.add_argument("--cap", type=float, default=4.0)
    a = ap.parse_args()
    coco_dir, pred_dir = PV / "coco", pathlib.Path(a.pred)

    val = faults(coco_dir, pred_dir, "vn_val", a.score)
    n, miss = Counter(), Counter()
    for _, c, f in val:
        n[c] += 1; miss[c] += not f
    rate = {c: miss[c] / n[c] for c in n if n[c] >= 3}       # cells with too few val faults: no estimate
    print(f"vn_val: {len(val)} faults, missed {sum(miss.values())} ({sum(miss.values()) / len(val):.0%}) at score >= {a.score}")
    print("  worst cells (class, contrast, size, border): miss rate (val faults)")
    for c in sorted(rate, key=lambda c: -rate[c])[:10]:
        print(f"    {c}: {rate[c]:.0%} ({n[c]})")

    weights, st = defaultdict(float), Counter()
    for name in ("vn_train", "india_train"):
        for item, c, found in faults(coco_dir, pred_dir, name, a.score):
            if not found:
                hard = 1.0; st[f"{name}_self_missed"] += 1
            elif name == "vn_train":
                hard = rate.get(c, 0.0)
            else:
                hard = 0.0
            weights[item] += hard
            st[f"{name}_faults"] += 1
    mult = {i: round(min(1 + a.gain * h, a.cap), 3) for i, h in weights.items() if h > 0}
    json.dump(mult, open(coco_dir / "hard_weights.json", "w", encoding="utf-8"), indent=0)
    hist = Counter(min(int(m), 4) for m in mult.values())
    print(dict(st))
    print(f"{len(mult)} frames up-weighted -> {coco_dir / 'hard_weights.json'}; multiplier histogram {dict(sorted(hist.items()))}")


if __name__ == "__main__":
    main()
