"""Train/val/test split BY GROUP (flight / sequence / location), never by random frame. Milestone D1.

Frames from the same group are near-duplicates; if a group lands in both train and test,
results look far better than reality. So whole groups are assigned to one split.

How it works:
  - Each dataset is split on its own (so every dataset appears in every split), then the
    datasets are merged and image/annotation ids renumbered.
  - Groups are assigned greedily, largest first (by number of people), each to the split
    that is furthest below its target share. Ratios are approximate with few groups.
  - Assignments are saved in a manifest that is TRACKED IN GIT (default
    `detection/configs/split_manifest.json`), because it defines the test set. Re-running
    keeps every existing assignment (the test set stays fixed) and only assigns groups it
    hasn't seen, e.g. a new dataset. Pass `reset=True` to start over.
  - train/val/test.json are NOT tracked: they are rebuilt exactly from the converted data
    plus the manifest.

Usage:
    python -m detection.data.split data/coco/kios.json [more.json ...] --out data/splits
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from detection.data.convert import CocoDataset

SPLITS = ("train", "val", "test")
DEFAULT_MANIFEST = Path(__file__).resolve().parents[1] / "configs" / "split_manifest.json"


def _group_key(img: dict) -> str:
    if not img.get("group"):
        raise ValueError(f"image {img['file_name']} has no group; the converter must set it")
    return f"{img['dataset']}/{img['group']}"


def assign_groups(
    weights: dict[str, float],
    ratios: tuple[float, float, float],
    seed: int = 0,
    fixed: dict[str, str] | None = None,
) -> dict[str, str]:
    """Assign each group to a split, keeping `fixed` assignments as they are.

    Args:
        weights: group key → size (number of people, or images if a dataset has none).
        ratios: target shares for train, val, test.
        fixed: group key → split, kept unchanged (pinned groups, earlier assignments).
    """
    fixed = {g: s for g, s in (fixed or {}).items() if g in weights}
    total = sum(weights.values()) or 1.0
    target = {s: r * total for s, r in zip(SPLITS, ratios)}
    filled = {s: 0.0 for s in SPLITS}
    for g, s in fixed.items():
        filled[s] += weights[g]

    free = [g for g in weights if g not in fixed]
    random.Random(seed).shuffle(free)                      # seed breaks ties between equal sizes
    free.sort(key=lambda g: weights[g], reverse=True)      # stable: largest first

    out = dict(fixed)
    for g in free:
        candidates = [s for s in SPLITS if target[s] > 0]
        # furthest below target (relative); ties go to the split with the larger target
        s = min(candidates, key=lambda s: (filled[s] / target[s], -target[s]))
        out[g] = s
        filled[s] += weights[g]
    return out


def split_by_group(
    coco_jsons: list[str | Path],
    out_dir: str | Path,
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 0,
    pinned: dict[str, str] | None = None,
    reset: bool = False,
    manifest_path: str | Path = DEFAULT_MANIFEST,
) -> dict:
    """Split one or more converted datasets by group and write train/val/test COCO files.

    Args:
        coco_jsons: outputs of `convert.py`, one per dataset.
        out_dir: where train.json, val.json and test.json are written (git-ignored).
        ratios: target shares (train, val, test), measured in people.
        seed: makes the split reproducible.
        pinned: "dataset/group" → split, to force groups into a split (e.g. a night flight → test).
        reset: ignore an existing manifest and re-split everything (changes the test set!).
        manifest_path: group → split assignments; keep it in git.

    Returns:
        The manifest (assignments + per-split summary).
    """
    if abs(sum(ratios) - 1) > 1e-6:
        raise ValueError(f"ratios must sum to 1, got {ratios}")
    for g, s in (pinned or {}).items():
        if s not in SPLITS:
            raise ValueError(f"pinned group {g}: unknown split {s!r}")
    out_dir = Path(out_dir)
    manifest_path = Path(manifest_path)
    previous = {}
    if manifest_path.exists() and not reset:
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))["assignments"]

    datasets = [json.loads(Path(p).read_text(encoding="utf-8")) for p in coco_jsons]

    # 1. assign groups, dataset by dataset
    assignments: dict[str, str] = {}
    for d in datasets:
        people = defaultdict(int)
        for a in d["annotations"]:
            people[a["image_id"]] += 1
        weights = defaultdict(float)
        for img in d["images"]:
            weights[_group_key(img)] += people[img["id"]]
        if not any(weights.values()):                      # no people at all: weigh by images
            for img in d["images"]:
                weights[_group_key(img)] += 1
        fixed = {**previous, **(pinned or {})}
        assignments.update(assign_groups(dict(weights), ratios, seed, fixed))

    # 2. merge datasets per split with fresh ids
    outputs = {s: {"images": [], "annotations": [], "categories": datasets[0]["categories"]} for s in SPLITS}
    next_img = {s: 0 for s in SPLITS}
    next_ann = {s: 0 for s in SPLITS}
    for d in datasets:
        if d["categories"] != datasets[0]["categories"]:
            raise ValueError("datasets have different categories; convert them to the same ones")
        new_id = {}
        for img in d["images"]:
            s = assignments[_group_key(img)]
            new_id[img["id"]] = (s, next_img[s])
            outputs[s]["images"].append({**img, "id": next_img[s]})
            next_img[s] += 1
        for a in d["annotations"]:
            s, image_id = new_id[a["image_id"]]
            outputs[s]["annotations"].append({**a, "id": next_ann[s], "image_id": image_id})
            next_ann[s] += 1

    # 3. checks
    n_in_img = sum(len(d["images"]) for d in datasets)
    n_in_ann = sum(len(d["annotations"]) for d in datasets)
    if sum(len(o["images"]) for o in outputs.values()) != n_in_img:
        raise AssertionError("image count changed while splitting")
    if sum(len(o["annotations"]) for o in outputs.values()) != n_in_ann:
        raise AssertionError("annotation count changed while splitting")
    seen = defaultdict(set)
    for s, o in outputs.items():
        for img in o["images"]:
            seen[_group_key(img)].add(s)
    leaks = {g: sorted(s) for g, s in seen.items() if len(s) > 1}
    if leaks:
        raise AssertionError(f"groups in more than one split: {leaks}")
    for o in outputs.values():
        CocoDataset.model_validate(o)                       # ids, references, boxes

    # 4. write
    summary = _summary(outputs)
    manifest = {"seed": seed, "ratios": list(ratios), "assignments": dict(sorted(assignments.items())),
                "summary": summary}
    out_dir.mkdir(parents=True, exist_ok=True)
    for s, o in outputs.items():
        (out_dir / f"{s}.json").write_text(json.dumps(o), encoding="utf-8")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _summary(outputs: dict) -> dict:
    """Images, people and groups per split and dataset, plus the share of people achieved."""
    total_people = sum(len(o["annotations"]) for o in outputs.values()) or 1
    summary = {}
    for s, o in outputs.items():
        per_ds = defaultdict(lambda: {"images": 0, "people": 0, "groups": set()})
        img_ds = {}
        for img in o["images"]:
            ds = per_ds[img["dataset"]]
            ds["images"] += 1
            ds["groups"].add(img["group"])
            img_ds[img["id"]] = img["dataset"]
        for a in o["annotations"]:
            per_ds[img_ds[a["image_id"]]]["people"] += 1
        summary[s] = {
            "people_share": round(len(o["annotations"]) / total_people, 3),
            "datasets": {k: {**v, "groups": sorted(v["groups"])} for k, v in per_ds.items()},
        }
    return summary


def _print_summary(manifest: dict) -> None:
    print(f"{'split':6} {'dataset':10} {'groups':>6} {'images':>7} {'people':>7}")
    for s, info in manifest["summary"].items():
        for ds, v in info["datasets"].items():
            print(f"{s:6} {ds:10} {len(v['groups']):6d} {v['images']:7d} {v['people']:7d}")
        print(f"{s:6} {'(share)':10} {'':6} {'':7} {info['people_share']:7.1%}")


def main() -> None:
    import sys
    sys.stdout.reconfigure(errors="replace")   # Windows console (cp1252) cannot print → × ≥
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("coco_jsons", nargs="+")
    p.add_argument("--out", default="data/splits")
    p.add_argument("--ratios", nargs=3, type=float, default=(0.7, 0.15, 0.15))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--manifest", default=str(DEFAULT_MANIFEST), help="tracked group → split assignments")
    p.add_argument("--reset", action="store_true", help="re-split everything (changes the test set)")
    args = p.parse_args()
    _print_summary(split_by_group(args.coco_jsons, args.out, tuple(args.ratios), args.seed,
                                  reset=args.reset, manifest_path=args.manifest))


if __name__ == "__main__":
    main()
