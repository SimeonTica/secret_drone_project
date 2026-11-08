"""Rebalance a tiled COCO training file so each dataset gets a chosen number of tiles per epoch.

Small datasets are repeated (each copy gets new image / annotation ids, same image file), large
ones are randomly subsampled. A repeated tile sees different augmentation each time, but it is
still the same picture, so heavy repetition (> ~4x) mostly adds overfitting, not information.

Why: in train.json WiSARD is 72 % of the tiles (people ~56 px) and KIOS 19 % (people ~15 px);
training longer on that mix made the model lose the tiny people (full-frame KIOS recall for
0-10 px people 0.17 -> 0.02).

Nature-focused mix (KIOS crowd scenes with 13-19 people per tile left out):
    python -m detection.data.balance data/tiles_all/train.json --out data/tiles_all/train_nature.json         --per-dataset wisard=60000 sard=25000 kios=8000         --exclude-groups people_0049 people_0050 people_0085 --seed 0

Usage (equal thirds, ~32k tiles each):
    python -m detection.data.balance data/tiles_all/train.json --out data/tiles_all/train_bal.json \
        --per-dataset kios=32000 wisard=32000 sard=32000 --seed 0
"""

import argparse
import json
import random
from collections import defaultdict


def balance(coco: dict, targets: dict[str, int], seed: int = 0, exclude_groups: set[str] = frozenset()) -> dict:
    rng = random.Random(seed)
    anns_by_img = defaultdict(list)
    for a in coco["annotations"]:
        anns_by_img[a["image_id"]].append(a)
    by_ds = defaultdict(list)
    for img in coco["images"]:
        if img.get("group") not in exclude_groups:
            by_ds[img["dataset"]].append(img)
    missing = set(targets) - set(by_ds)
    if missing:
        raise ValueError(f"no tiles for {sorted(missing)}; datasets present: {sorted(by_ds)}")

    images, annotations = [], []
    for ds, n in targets.items():
        pool = by_ds[ds]
        full, rest = divmod(n, len(pool))
        picked = pool * full + rng.sample(pool, rest)   # whole copies, then a random remainder
        for img in picked:
            new_id = len(images) + 1                   # 1-based: COCO eval uses id 0 as "unmatched"
            images.append({**img, "id": new_id, "orig_id": img["id"]})
            for a in anns_by_img[img["id"]]:
                annotations.append({**a, "id": len(annotations) + 1, "image_id": new_id})
    rng.shuffle(images)
    return {**{k: v for k, v in coco.items() if k not in ("images", "annotations")},
            "images": images, "annotations": annotations}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("coco_json")
    p.add_argument("--out", required=True)
    p.add_argument("--per-dataset", nargs="+", required=True, metavar="NAME=TILES",
                   help="tiles per epoch for each dataset; datasets not listed are dropped")
    p.add_argument("--exclude-groups", nargs="*", default=[], metavar="GROUP",
                   help="leave out these groups (scenes / flights) entirely, e.g. KIOS crowd scenes")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    targets = {k: int(v) for k, v in (s.split("=") for s in args.per_dataset)}
    with open(args.coco_json, encoding="utf-8") as f:
        coco = json.load(f)
    out = balance(coco, targets, args.seed, set(args.exclude_groups))

    counts = defaultdict(lambda: [0, 0])
    orig = defaultdict(int)
    for img in coco["images"]:
        if img.get("group") not in set(args.exclude_groups):
            orig[img["dataset"]] += 1
    ds_of = {img["id"]: img["dataset"] for img in out["images"]}
    for img in out["images"]:
        counts[img["dataset"]][0] += 1
    for a in out["annotations"]:
        counts[ds_of[a["image_id"]]][1] += 1
    total = len(out["images"])
    for ds, (n_img, n_ann) in counts.items():
        print(f"{ds:8s} {n_img:7d} tiles ({100 * n_img / total:4.1f} %, {n_img / orig[ds]:.2f}x of {orig[ds]}), "
              f"{n_ann} boxes")
    print(f"total    {total:7d} tiles, {len(out['annotations'])} boxes")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
