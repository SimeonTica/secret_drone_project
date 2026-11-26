"""Drop WiSARD frames whose labels are missing, so they are neither trained as background
nor scored as empty frames.

WiSARD ships a YOLO label file per frame. Audit of all 80 folders (2026-11-10):
  - 12 folders have NO label files (only count.txt), 1 has label files that are ALL empty
    (220109_Baker_Enterprise_IR_2). Crops of v4 e4 detections there show people in
    every one checked: they were never labelled, they are not empty. -> whole folder dropped.
  - 3 test folders stop being labelled part-way: after the last labelled frame the empty label
    files cover frames with people (crops checked). -> frames after the last labelled frame
    dropped. (FHL IR_0404: 216 labelled, then 1,201 empty frames.)
  - Single frames without a label file inside a labelled folder (2 in FHL VIS_0126): unknown
    content -> dropped.
  - Empty label files elsewhere are kept as real empty frames. Some TRAINING folders have long
    empty stretches too (Carnation FLIR IR_3/4/6/7, Airfield FLIR IR_1/4/5/6, VIS_4); these are
    NOT verified (no detections on training frames yet), see `audit`.

Usage:
    python -m detection.data.wisard_clean --audit                      # table of all folders
    python -m detection.data.wisard_clean data/splits_v3/*.json ...    # filter COCO files in place
        (split files by file_name, tile files by source_file; a copy of each changed file is
         kept in data/backup_wisard_clean/)
"""

import argparse
import json
import os
import shutil
from functools import lru_cache
from pathlib import Path, PurePosixPath

RAW = Path("data/raw")
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}

# whole folder: no label files, or only empty ones, although people are in the frames
UNLABELLED_FOLDERS = {
    # test (visible / thermal)
    "210924_FHL_Enterprise_VIS_0403", "210924_FHL_Enterprise_VIS_0409",
    "210924_FHL_Enterprise_VIS_0564", "210924_FHL_Enterprise_VIS_0566",
    "210924_FHL_Enterprise_IR_0127", "210924_FHL_Enterprise_IR_0408",
    "210924_FHL_Enterprise_IR_0410", "220109_Baker_Enterprise_IR_2",
    # train
    "210529_Carnation_Enterprise_IR_0026", "210812_Hannegan_Enterprise_IR_0054",
    "210812_Hannegan_Enterprise_IR_0056", "210812_Hannegan_Enterprise_VIS_0053",
    "210812_Hannegan_Enterprise_VIS_0055",
}
# labelling stopped part-way: drop frames after the last non-empty label file (checked by eye)
LABELLING_STOPPED = {
    "210924_FHL_Enterprise_IR_0404", "210924_FHL_Enterprise_VIS_0407", "220109_Baker_Enterprise_IR_1",
}


@lru_cache(maxsize=None)
def _folder_state(folder: str, raw: str = str(RAW)) -> tuple[frozenset, frozenset]:
    """(stems with a label file, stems kept) for data/raw/wisard/<folder>."""
    d = Path(raw) / "wisard" / folder
    files = os.listdir(d)
    images = sorted(os.path.splitext(f)[0] for f in files if os.path.splitext(f)[1].lower() in IMAGE_EXTS)
    labelled = {os.path.splitext(f)[0] for f in files if f.endswith(".txt") and f != "count.txt"}
    keep = [s for s in images if s in labelled]
    if folder in LABELLING_STOPPED:
        nonempty = [i for i, s in enumerate(images) if s in labelled and (d / f"{s}.txt").stat().st_size > 0]
        last = images[nonempty[-1]] if nonempty else None
        keep = [s for s in keep if last is not None and s <= last]
    return frozenset(labelled), frozenset(keep)


def keep_frame(file_name: str, raw: str = str(RAW)) -> bool:
    """False for WiSARD frames without trustworthy labels; True for everything else.
    `file_name`: path relative to data/raw, e.g. wisard/<folder>/<frame>.jpg."""
    p = PurePosixPath(file_name.replace("\\", "/"))
    if len(p.parts) < 3 or p.parts[0] != "wisard":
        return True
    folder = p.parts[1]
    if folder in UNLABELLED_FOLDERS:
        return False
    return p.stem in _folder_state(folder, raw)[1]


def filter_coco(data: dict, raw: str = str(RAW)) -> tuple[dict, int, int]:
    """Remove dropped frames (or tiles of them: `source_file`) and their boxes."""
    drop = {i["id"] for i in data["images"] if not keep_frame(i.get("source_file") or i["file_name"], raw)}
    if not drop:
        return data, 0, 0
    images = [i for i in data["images"] if i["id"] not in drop]
    anns = [a for a in data["annotations"] if a["image_id"] not in drop]
    return {**data, "images": images, "annotations": anns}, len(drop), len(data["annotations"]) - len(anns)


def audit(raw: str = str(RAW)) -> list[dict]:
    rows = []
    root = Path(raw) / "wisard"
    for folder in sorted(os.listdir(root)):
        files = os.listdir(root / folder)
        images = sorted(os.path.splitext(f)[0] for f in files if os.path.splitext(f)[1].lower() in IMAGE_EXTS)
        labelled, keep = _folder_state(folder, raw)
        nonempty = [s for s in images if s in labelled and (root / folder / f"{s}.txt").stat().st_size > 0]
        run = best = 0
        for s in images:                          # longest stretch without a person labelled
            run = 0 if s in nonempty else run + 1
            best = max(best, run)
        status = ("dropped: unlabelled" if folder in UNLABELLED_FOLDERS
                  else "cut: labelling stopped" if folder in LABELLING_STOPPED
                  else "check: long empty stretch" if best >= 150 else "ok")
        rows.append({"folder": folder, "frames": len(images), "label_files": len(labelled & set(images)),
                     "with_people": len(nonempty), "longest_empty": best,
                     "kept": 0 if folder in UNLABELLED_FOLDERS else len(keep), "status": status})
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="*", help="COCO json files to filter in place")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--raw", default=str(RAW))
    p.add_argument("--backup", default="data/backup_wisard_clean")
    args = p.parse_args()
    if args.audit:
        print(f"{'folder':40s} {'frames':>6s} {'labels':>6s} {'people':>6s} {'empty run':>9s} {'kept':>5s}  status")
        for r in audit(args.raw):
            print(f"{r['folder']:40s} {r['frames']:6d} {r['label_files']:6d} {r['with_people']:6d} "
                  f"{r['longest_empty']:9d} {r['kept']:5d}  {r['status']}")
    for f in args.files:
        path = Path(f)
        data = json.loads(path.read_text(encoding="utf-8"))
        new, n_img, n_box = filter_coco(data, args.raw)
        if not n_img:
            print(f"{f}: unchanged")
            continue
        backup = Path(args.backup) / path.parent.name / path.name
        backup.parent.mkdir(parents=True, exist_ok=True)
        if not backup.exists():
            shutil.copy2(path, backup)
        path.write_text(json.dumps(new), encoding="utf-8")
        print(f"{f}: dropped {n_img} images/tiles and {n_box} boxes ({len(new['images'])} images left)")


if __name__ == "__main__":
    main()
