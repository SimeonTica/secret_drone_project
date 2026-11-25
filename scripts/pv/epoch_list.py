"""Build a PV training list with the same epoch size as the rescue training (v6: 5,550 steps x batch 32).

Every training frame is repeated (new image / annotation ids, same PNG), so one epoch = --steps x --batch images.
Each repeat gets different augmentation (RandomIoUCrop, flips), but it is still the same picture: this changes how
often val runs and checkpoints are saved, not how much information the model sees.

Weights per frame (multiplied):
  source      human-labelled 1, detector pseudo-labelled --pseudo-weight, agent-labelled --agent-weight,
              synthetic: set so synthetic frames fill --synth-share of the epoch
  hard cases  --hard data/pv/coco/hard_weights.json (mine_hard.py): x1..4 for frames whose faults the model misses
  module      frames with a whole-module box x --module-weight, or with --module-match bypass the weight that makes
              module boxes per epoch ~= bypass boxes per epoch (never below 1)

    python scripts/pv/epoch_list.py data/pv/coco/train_all_pseudo.json data/pv/coco/synth_train.json         --hard data/pv/coco/hard_weights.json --synth-share 0.4 --pseudo-weight 0.5 --module-match bypass         --out data/pv/coco/train_epoch.json
"""
import argparse
import json
import random
from collections import Counter, defaultdict


def merge(cocos):
    images, anns = [], []
    for name, c in cocos:
        remap = {}
        for im in c["images"]:
            remap[im["id"]] = len(images) + 1
            images.append(dict(im, id=len(images) + 1, set=im.get("set", name)))
        for a in c["annotations"]:
            if not a.get("iscrowd"):
                anns.append(dict(a, id=len(anns) + 1, image_id=remap[a["image_id"]]))
        c["annotations"] = None
    return {"categories": cocos[0][1]["categories"], "images": images, "annotations": anns}


def build(coco, total, module_w=3.0, agent_w=1.0, seed=0, pseudo_w=1.0, module_match=None, hard=None, synth_share=None):
    rng = random.Random(seed)
    anns = defaultdict(list)
    for a in coco["annotations"]:
        anns[a["image_id"]].append(a)
    module_cat = next(c["id"] for c in coco["categories"] if c["name"] == "module")
    cat_id = {c["name"]: c["id"] for c in coco["categories"]}
    synth = {im["id"] for im in coco["images"] if "synthetic" in im.get("flags", [])}
    base = {}
    for im in coco["images"]:
        x = pseudo_w if (im.get("set") == "pseudo_train" or "pseudo" in im.get("flags", [])) else 1.0
        if "agent_labelled" in im.get("flags", []):
            x *= agent_w
        if hard and im["id"] not in synth:
            x *= hard.get(im.get("item_id"), 1.0)
        base[im["id"]] = x
    if synth and synth_share:   # one weight for all synthetic frames so they fill synth_share of the epoch
        real = sum(x for i, x in base.items() if i not in synth)
        sw = synth_share / (1 - synth_share) * real / len(synth)
        for i in synth:
            base[i] = sw
        print(f"  synthetic frame weight x{sw:.2f} (a human-labelled frame = 1) -> {synth_share:.0%} of the epoch")
    if module_match:   # module weight so that module boxes per epoch ~= <module_match> boxes per epoch
        cnt = lambda name: sum(base[a["image_id"]] for a in coco["annotations"] if a["category_id"] == cat_id[name] and not a.get("iscrowd"))
        module_w = max(1.0, cnt(module_match) / max(cnt("module"), 1))
        print(f"  module weight x{module_w:.1f} (module boxes matched to {module_match})")
    w = {}
    for im in coco["images"]:
        x = base[im["id"]]
        if any(a["category_id"] == module_cat and not a.get("iscrowd") for a in anns[im["id"]]):
            x *= module_w
        w[im["id"]] = x
    scale = total / sum(w.values())
    copies = {i: int(x * scale) for i, x in w.items()}            # whole copies
    rest = total - sum(copies.values())
    frac = [(x * scale - copies[i], i) for i, x in w.items()]
    ids = [i for _, i in frac]
    for i in rng.choices(ids, weights=[f for f, _ in frac], k=rest):  # random remainder by fractional part
        copies[i] += 1
    IM = ("file_name", "width", "height", "set", "item_id", "flags")
    AN = ("category_id", "bbox", "area", "iscrowd")                 # all the DEIM loader reads
    by_id = {im["id"]: {k: im[k] for k in IM if k in im} for im in coco["images"]}
    # ignore regions (iscrowd) are dropped: training images already have them inpainted, and the DEIM loader skips
    # iscrowd anyway (third_party/DEIM/engine/data/dataset/coco_dataset.py:122). Keeping ~1.4 M of them x the repeats
    # ran the laptop out of memory (2026-11-17).
    anns = {i: [{k: a[k] for k in AN if k in a} for a in v if not a.get("iscrowd")] for i, v in anns.items()}
    images, annotations = [], []
    for i, n in copies.items():
        for _ in range(n):
            nid = len(images) + 1
            images.append({**by_id[i], "id": nid, "orig_id": i})
            for a in anns.get(i, []):
                annotations.append({**a, "id": len(annotations) + 1, "image_id": nid})
    rng.shuffle(images)
    return {**{k: v for k, v in coco.items() if k not in ("images", "annotations")}, "images": images,
            "annotations": annotations}, copies


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("coco_json", nargs="+", help="one or more COCO files (merged)")
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=5550, help="steps per epoch (rescue v6: 5,550)")
    p.add_argument("--batch", type=int, default=32, help="batch size (rescue v6: 32)")
    p.add_argument("--module-weight", type=float, default=3.0)
    p.add_argument("--agent-weight", type=float, default=1.0)
    p.add_argument("--pseudo-weight", type=float, default=1.0, help="weight of detector pseudo-labelled frames")
    p.add_argument("--module-match", choices=["bypass", "hotspot"], help="set the module weight so module boxes "
                   "per epoch ~= this class (overrides --module-weight)")
    p.add_argument("--hard", help="hard_weights.json from mine_hard.py (item_id -> multiplier)")
    p.add_argument("--synth-share", type=float, help="fraction of the epoch filled with synthetic frames")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    import pathlib
    coco = merge([(pathlib.Path(f).stem, json.load(open(f, encoding="utf-8"))) for f in a.coco_json])
    hard = json.load(open(a.hard, encoding="utf-8")) if a.hard else None
    out, copies = build(coco, a.steps * a.batch, a.module_weight, a.agent_weight, a.seed, a.pseudo_weight,
                        a.module_match, hard, a.synth_share)
    json.dump(out, open(a.out, "w", encoding="utf-8"))
    sets = Counter(im.get("set") for im in out["images"])
    cats = Counter(x["category_id"] for x in out["annotations"] if not x.get("iscrowd"))
    rep = sorted(copies.values())
    print(f"{len(coco['images'])} frames -> {len(out['images'])} images per epoch "
          f"({a.steps} steps x {a.batch}); repeats per frame min {rep[0]} median {rep[len(rep) // 2]} max {rep[-1]}")
    print("  images by set:", dict(sets))
    print("  boxes by class:", {c["name"]: cats.get(c["id"], 0) for c in out["categories"]})


if __name__ == "__main__":
    main()
