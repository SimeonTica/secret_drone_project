"""Offline tiling of a COCO dataset for training. Milestone D1.

Why: DEIM resizes every image to 640×640. A 1920×1080 KIOS frame would shrink 3×, and
12-px people would become ~4 px. Training on full-resolution 640 tiles keeps people at the
same size the drone pipeline sees at inference (detection/pipeline/tiler.py).

Rules (Person_Detection_Technical.md, section 10.1):
  - Same tile grid as inference: `tile_grid(width, height, tile, overlap)`.
  - A box cut by the tile edge is kept (clipped) if ≥ `min_visible` of it is inside.
    Smaller slivers are dropped AND painted over with the tile's mean colour, so the model
    is never punished for spotting an unlabelled half-person.
  - Keep every tile with people; per frame keep ~`empty_per_positive` empty tiles per
    positive tile (deterministic per frame, so re-runs give identical datasets).
  - Thermal frames narrower than `thermal_width` (2048) are upscaled exactly like at
    inference: smaller source tiles resized to `tile` (tiler.THERMAL_WIDTH explains why).
  - With `--small-target 28`, visible frames whose people are small (median below 28 px) are
    upscaled the same way, up to 2x (tiler.SMALL_PERSON_TARGET).
  - Run it on train and val only. Test is always evaluated on FULL frames through the real
    pipeline (tiler → model → merge).

Output (`out_dir`):
    images/<name>/<srcid>_<stem>_x<x0>_y<y0>.jpg
    <name>.json   COCO, file_name relative to out_dir; each tile keeps dataset, group,
                  split_orig, modality plus source_file, source_id, tile_x0, tile_y0.

Usage:
    python -m detection.data.tile data/splits/train.json --image-dir data/raw --out data/tiles
"""

import argparse
import json
import math
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from detection.data.convert import CocoDataset
from detection.pipeline.scale import person_px_from_labels
from detection.pipeline.tiler import SMALL_PERSON_TARGET, THERMAL_WIDTH, Tile, make_tiles, tile_grid, tile_src_for


def clip_box(bbox: list[float], tile: Tile, width: int, height: int) -> tuple[list[float], float]:
    """Clip a COCO [x, y, w, h] frame box to the tile (inside the frame).

    Returns the box in tile coordinates and the fraction of the original box inside it.
    """
    x, y, w, h = bbox
    tx1, ty1 = min(tile.x0 + tile.size, width), min(tile.y0 + tile.size, height)
    x1, y1 = max(x, tile.x0), max(y, tile.y0)
    x2, y2 = min(x + w, tx1), min(y + h, ty1)
    if x2 <= x1 or y2 <= y1:
        return [], 0.0
    visible = (x2 - x1) * (y2 - y1) / (w * h)
    return [x1 - tile.x0, y1 - tile.y0, x2 - x1, y2 - y1], visible


def tile_frame(
    img: dict,
    anns: list[dict],
    frame: np.ndarray,
    tile: int = 640,
    overlap: float = 0.2,
    min_visible: float = 0.5,
    empty_per_positive: float = 1.5,
    seed: int = 0,
    thermal_width: int | None = THERMAL_WIDTH,
    person_px: float | None = None,
    small_target: float | None = None,
) -> list[tuple[np.ndarray, Tile, list[dict]]]:
    """Cut one frame into training tiles: (tile image, position, annotations in tile coords).

    Positions (`Tile`) are in frame pixels; images and boxes are in output-tile pixels
    (`tile`), which differ only for upscaled frames: thermal, and visible frames whose expected
    person size `person_px` is below `small_target` (tiler.SMALL_PERSON_TARGET).
    """
    h, w = frame.shape[:2]
    if (w, h) != (img["width"], img["height"]):
        raise ValueError(f"{img['file_name']}: image is {w}×{h}, json says {img['width']}×{img['height']}")
    src = tile_src_for(w, tile, img.get("modality"), thermal_width, person_px, small_target)
    scale = tile / src
    crops, tiles = make_tiles(frame, src, overlap, tile)

    positive, empty = [], []
    for crop, t in zip(crops, tiles):
        kept, slivers = [], []
        for a in anns:
            box, visible = clip_box(a["bbox"], t, w, h)
            box = [v * scale for v in box]
            if visible >= min_visible and box[2] >= 1 and box[3] >= 1:
                kept.append({**a, "bbox": [round(v, 2) for v in box], "area": round(box[2] * box[3], 2)})
            elif visible > 0:
                slivers.append(box)
        if slivers:
            crop = crop.copy()
            fill = crop.reshape(-1, 3).mean(axis=0).astype(np.uint8).tolist()
            for bx, by, bw, bh in slivers:
                cv2.rectangle(crop, (int(bx), int(by)), (math.ceil(bx + bw), math.ceil(by + bh)), fill, -1)
        (positive if kept else empty).append((crop, t, kept))

    rng = random.Random(seed * 1_000_003 + img["id"])     # same frame → same choice every run
    n_empty = min(len(empty), round(empty_per_positive * max(len(positive), 1)))
    return positive + rng.sample(empty, n_empty)


def tile_coco_dataset(
    coco_json: str | Path,
    image_dir: str | Path,
    out_dir: str | Path,
    name: str | None = None,
    tile: int = 640,
    overlap: float = 0.2,
    min_visible: float = 0.5,
    empty_per_positive: float = 1.5,
    seed: int = 0,
    jpeg_quality: int = 95,
    workers: int = 8,
    thermal_width: int | None = THERMAL_WIDTH,
    small_target: float | None = None,
    only_small: bool = False,
) -> dict:
    """Tile every frame of a COCO split and write tile images plus `<name>.json`.

    Args:
        coco_json: a split from split.py (e.g. data/splits/train.json).
        image_dir: root that `file_name` is relative to (data/raw).
        out_dir: output root (data/tiles).
        name: output name, defaults to the json's stem ("train").
        only_small: tile only the visible frames that `small_target` upscales (to add them to
            an existing tile set).

    Returns:
        The written COCO dict.
    """
    coco_json, image_dir, out_dir = Path(coco_json), Path(image_dir), Path(out_dir)
    name = name or coco_json.stem
    src = json.loads(coco_json.read_text(encoding="utf-8"))
    by_image = {img["id"]: [] for img in src["images"]}
    for a in src["annotations"]:
        by_image[a["image_id"]].append(a)
    person_px = person_px_from_labels(src["images"], src["annotations"]) if small_target else {}
    if only_small:
        keep = {i["id"] for i in src["images"] if i.get("modality") != "thermal"
                and tile_src_for(i["width"], tile, i.get("modality"), thermal_width,
                                 person_px.get(i["id"]), small_target) < tile}
        src = {**src, "images": [i for i in src["images"] if i["id"] in keep],
               "annotations": [a for a in src["annotations"] if a["image_id"] in keep]}
        by_image = {i: anns for i, anns in by_image.items() if i in keep}
    img_out = out_dir / "images" / name
    img_out.mkdir(parents=True, exist_ok=True)

    def work(img: dict) -> list[tuple[str, Tile, list[dict]]]:
        frame = cv2.imread(str(image_dir / img["file_name"]))   # BGR in, BGR out: colours unchanged
        if frame is None:
            raise FileNotFoundError(image_dir / img["file_name"])
        out = []
        for crop, t, anns in tile_frame(img, by_image[img["id"]], frame, tile, overlap,
                                        min_visible, empty_per_positive, seed, thermal_width,
                                        person_px.get(img["id"]), small_target):
            rel = f"images/{name}/{img['id']:06d}_{Path(img['file_name']).stem}_x{t.x0}_y{t.y0}.jpg"
            if not cv2.imwrite(str(out_dir / rel), crop, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]):
                raise OSError(f"could not write {out_dir / rel}")
            out.append((rel, t, anns))
        return out

    images, annotations = [], []
    with ThreadPoolExecutor(workers) as pool:                    # map keeps input order → stable ids
        for img, tiles in zip(src["images"], pool.map(work, src["images"])):
            for rel, t, anns in tiles:
                tile_id = len(images)
                images.append({
                    **{k: v for k, v in img.items() if k not in ("id", "file_name", "width", "height")},
                    "id": tile_id, "file_name": rel, "width": tile, "height": tile,
                    "source_file": img["file_name"], "source_id": img["id"],
                    "tile_x0": t.x0, "tile_y0": t.y0, "tile_src": t.size,
                })
                for a in anns:
                    annotations.append({**a, "id": len(annotations), "image_id": tile_id})

    out = {"images": images, "annotations": annotations, "categories": src["categories"]}
    CocoDataset.model_validate(out)                              # ids, references, boxes inside tiles
    (out_dir / f"{name}.json").write_text(json.dumps(out), encoding="utf-8")
    return out


def main() -> None:
    import sys
    sys.stdout.reconfigure(errors="replace")   # Windows console (cp1252) cannot print → × ≥
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("coco_jsons", nargs="+", help="split files, e.g. data/splits/train.json data/splits/val.json")
    p.add_argument("--image-dir", default="data/raw")
    p.add_argument("--out", default="data/tiles")
    p.add_argument("--tile", type=int, default=640)
    p.add_argument("--overlap", type=float, default=0.2)
    p.add_argument("--min-visible", type=float, default=0.5)
    p.add_argument("--empty-per-positive", type=float, default=1.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--thermal-width", type=int, default=THERMAL_WIDTH,
                   help="upscale thermal frames to this width, as at inference (0 = off)")
    p.add_argument("--only-small", action="store_true", help="tile only the frames --small-target upscales")
    p.add_argument("--name-suffix", default="", help="output name = json stem + this")
    p.add_argument("--small-target", type=float, default=0,
                   help=f"upscale visible frames whose people are below this size, at most 2x "
                        f"({SMALL_PERSON_TARGET} = the drone rule; 0 = off)")
    args = p.parse_args()
    for path in args.coco_jsons:
        d = tile_coco_dataset(path, args.image_dir, args.out, tile=args.tile, overlap=args.overlap,
                              min_visible=args.min_visible, empty_per_positive=args.empty_per_positive,
                              seed=args.seed, thermal_width=args.thermal_width or None,
                              small_target=args.small_target or None, only_small=args.only_small,
                              name=Path(path).stem + args.name_suffix)
        n_empty = len({i["id"] for i in d["images"]} - {a["image_id"] for a in d["annotations"]})
        print(f"{Path(path).stem + args.name_suffix}: {len(d['images'])} tiles ({n_empty} empty), {len(d['annotations'])} boxes")


if __name__ == "__main__":
    main()
