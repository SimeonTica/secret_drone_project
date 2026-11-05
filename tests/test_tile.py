import json

import cv2
import numpy as np

from detection.data.tile import clip_box, tile_coco_dataset, tile_frame
from detection.pipeline.tiler import Tile

# 1000×600 frame, tile 400, overlap 0.5 → step 200: x0 ∈ {0, 200, 400, 600}, y0 ∈ {0, 200}
IMG = {"id": 0, "file_name": "x/f.jpg", "width": 1000, "height": 600, "dataset": "x", "group": "g",
       "split_orig": None, "modality": "visible"}


def ann(i, bbox):
    return {"id": i, "image_id": 0, "category_id": 1, "bbox": bbox, "area": bbox[2] * bbox[3],
            "iscrowd": 0, "pose": None}


def test_clip_box_shifts_and_reports_visible_fraction():
    t = Tile(400, 0, 400)
    assert clip_box([450, 10, 20, 10], t, 1000, 600) == ([50, 10, 20, 10], 1.0)
    box, vis = clip_box([390, 10, 20, 10], t, 1000, 600)                 # half outside on the left
    assert box == [0, 10, 10, 10] and vis == 0.5
    assert clip_box([10, 10, 20, 10], t, 1000, 600) == ([], 0.0)         # entirely outside


def test_boxes_follow_the_tile_and_slivers_are_masked():
    frame = np.full((600, 1000, 3), 255, np.uint8)
    frame[300:310, 192:202] = 0                                            # dark person at x 192..202
    anns = [ann(0, [500, 100, 10, 20]), ann(1, [192, 300, 10, 10])]
    tiles = {(t.x0, t.y0): (crop, a) for crop, t, a in
             tile_frame(IMG, anns, frame, tile=400, overlap=0.5, empty_per_positive=0)}

    assert tiles[(400, 0)][1][0]["bbox"] == [100, 100, 10, 20]             # frame box shifted by the tile origin
    assert tiles[(0, 200)][1][0]["bbox"] == [192, 100, 10, 10]             # fully inside → kept

    # tile (200, 200) sees only 2 of the 10 px → dropped, and the sliver is painted over
    assert (200, 200) not in tiles or all(a["id"] != 1 for a in tiles[(200, 200)][1])
    full = tile_frame(IMG, anns, frame, tile=400, overlap=0.5, empty_per_positive=100)
    crop = next(c for c, t, _ in full if (t.x0, t.y0) == (200, 200))
    assert crop[105, 0].min() > 200                                        # was black, now ~mean (white)


def test_empty_tiles_are_sampled_deterministically():
    frame = np.full((600, 1000, 3), 128, np.uint8)
    a = tile_frame(IMG, [], frame, tile=400, overlap=0.5, empty_per_positive=1.5)
    b = tile_frame(IMG, [], frame, tile=400, overlap=0.5, empty_per_positive=1.5)
    assert len(a) == 2                                                      # round(1.5 × max(0, 1))
    assert [t for _, t, _ in a] == [t for _, t, _ in b]


def test_tile_coco_dataset_end_to_end(tmp_path):
    raw = tmp_path / "raw"
    (raw / "x").mkdir(parents=True)
    frame = np.full((600, 1000, 3), 255, np.uint8)
    cv2.imwrite(str(raw / "x" / "f.jpg"), frame)
    split = {"images": [IMG], "annotations": [ann(0, [500, 100, 10, 20])],
             "categories": [{"id": 1, "name": "person"}]}
    (tmp_path / "train.json").write_text(json.dumps(split))

    d = tile_coco_dataset(tmp_path / "train.json", raw, tmp_path / "tiles", tile=400, overlap=0.5)
    written = json.loads((tmp_path / "tiles" / "train.json").read_text())
    assert written == d
    assert all((tmp_path / "tiles" / i["file_name"]).exists() for i in d["images"])
    assert all(i["width"] == i["height"] == 400 and i["group"] == "g" for i in d["images"])
    assert {a["image_id"] for a in d["annotations"]} <= {i["id"] for i in d["images"]}
    # the person is in tiles x0=200 and x0=400 (both y0=0) → 2 positive tiles, 3 empty ones sampled
    assert len(d["annotations"]) == 2 and len(d["images"]) == 5
