"""Drop training/val tiles that contain a person the labels miss.

`scripts/modal_train.py::check_tiles` runs a checkpoint over every tile and keeps detections
that overlap no label box. Review of v4 e4 on all 177,090 train/val tiles (2026-11-10): at
score >= 0.5 these are mostly real unlabelled people in HERIDAL (park bystanders: only the
search targets are labelled), KIOS (crowds), SARD (people in forest shade) and WiSARD (both
cameras), but real false alarms (summit crosses, tyres, animals) in AIResQ and NOMAD. A tile
with an unlabelled person teaches "person = background", so such tiles are dropped in the
first group; AIResQ / NOMAD keep them as hard negatives.

Usage:
    python -m detection.data.drop_tiles outputs/check_tiles_unlabelled.json data/tiles_all/*.json
    (a copy of each changed list goes to data/backup_drop_tiles/; the dropped tile names to
     data/tiles_all/dropped_unlabelled_people.txt)
"""

import argparse
import json
import shutil
from pathlib import Path

DATASETS = ("heridal", "kios", "sard", "wisard", "wisard_ir")


def tiles_to_drop(check: dict, items: dict, min_score: float = 0.5, datasets=DATASETS) -> set[str]:
    """check: check_tiles output; items: the check_tiles.json tile list (tile -> dataset, boxes)."""
    return {t for t, boxes in check["detections"].items()
            if items.get(t, {}).get("ds") in datasets and any(b[4] >= min_score for b in boxes)}


def filter_list(data: dict, drop: set[str]) -> tuple[dict, int]:
    gone = {i["id"] for i in data["images"] if i["file_name"] in drop}
    if not gone:
        return data, 0
    return {**data, "images": [i for i in data["images"] if i["id"] not in gone],
            "annotations": [a for a in data["annotations"] if a["image_id"] not in gone]}, len(gone)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("check", help="check_tiles output json")
    p.add_argument("lists", nargs="+", help="tile COCO lists to filter in place")
    p.add_argument("--items", default="data/tiles_all/check_tiles.json")
    p.add_argument("--min-score", type=float, default=0.5)
    p.add_argument("--backup", default="data/backup_drop_tiles")
    p.add_argument("--dropped", default="data/tiles_all/dropped_unlabelled_people.txt")
    args = p.parse_args()
    check = json.loads(Path(args.check).read_text(encoding="utf-8"))
    items = json.loads(Path(args.items).read_text(encoding="utf-8"))
    drop = tiles_to_drop(check, items, args.min_score)
    Path(args.dropped).write_text("\n".join(sorted(drop)) + "\n", encoding="utf-8")
    print(f"{len(drop)} tiles to drop (score >= {args.min_score}, datasets {', '.join(DATASETS)}) -> {args.dropped}")
    for f in args.lists:
        path = Path(f)
        if path.name == Path(args.items).name:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if "images" not in data:
            continue
        new, n = filter_list(data, drop)
        if not n:
            print(f"{f}: unchanged")
            continue
        backup = Path(args.backup) / path.name
        backup.parent.mkdir(parents=True, exist_ok=True)
        if not backup.exists():
            shutil.copy2(path, backup)
        path.write_text(json.dumps(new), encoding="utf-8")
        print(f"{f}: dropped {n} tiles ({len(new['images'])} left)")


if __name__ == "__main__":
    main()
