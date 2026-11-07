"""Merge COCO files into one, with fresh image and annotation ids.

Used to combine tile sets made separately (e.g. visible and thermal tiles) into one training
file. `file_name`s are kept as they are, so all inputs must be relative to the same folder
(e.g. all made by `tile.py` with the same `--out`).

Usage:
    python -m detection.data.merge data/tiles_all/train.json data/tiles_all/train_ir.json --out data/tiles_all/train_all.json
"""

import argparse
import json
from pathlib import Path

from detection.data.convert import CocoDataset


def merge_coco(paths: list[str | Path]) -> dict:
    datasets = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
    out = {"images": [], "annotations": [], "categories": datasets[0]["categories"]}
    for p, d in zip(paths, datasets):
        if d["categories"] != out["categories"]:
            raise ValueError(f"{p}: categories differ from {paths[0]}")
        new_id = {}
        for img in d["images"]:
            new_id[img["id"]] = len(out["images"])
            out["images"].append({**img, "id": new_id[img["id"]]})
        for a in d["annotations"]:
            out["annotations"].append({**a, "id": len(out["annotations"]), "image_id": new_id[a["image_id"]]})
    CocoDataset.model_validate(out)            # unique ids and file names, valid boxes
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("coco_jsons", nargs="+")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    out = merge_coco(args.coco_jsons)
    Path(args.out).write_text(json.dumps(out), encoding="utf-8")
    print(f"{args.out}: {len(out['images'])} images, {len(out['annotations'])} boxes")


if __name__ == "__main__":
    main()
