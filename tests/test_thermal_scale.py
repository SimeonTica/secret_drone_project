import numpy as np

from detection.data.tile import tile_frame
from detection.pipeline.tiler import make_tiles, tile_src_for


def test_tile_src_for():
    assert tile_src_for(640, 640, "thermal", 2048) == 200        # 3.2x
    assert tile_src_for(1024, 640, "thermal", 2048) == 320       # 2x
    assert tile_src_for(2048, 640, "thermal", 2048) == 640       # already at scale
    assert tile_src_for(640, 640, "visible", 2048) == 640        # visible never scaled
    assert tile_src_for(640, 640, "thermal", None) == 640        # switched off


def test_thermal_training_tiles_match_inference_and_boxes_scale():
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (512, 640, 3), dtype=np.uint8)
    img = {"id": 1, "file_name": "x.png", "width": 640, "height": 512, "modality": "thermal"}
    ann = {"id": 0, "image_id": 1, "category_id": 1, "bbox": [50.0, 60.0, 10.0, 20.0]}   # 10 x 20 px person
    out = tile_frame(img, [ann], frame, tile=640, overlap=0.2, empty_per_positive=100)
    batch, tiles = make_tiles(frame, 200, 0.2, 640)                # what inference does
    assert len(out) == len(tiles) and all(t.size == 200 for _, t, _ in out)
    by_pos = {(t.x0, t.y0): crop for crop, t, _ in out}
    for crop, t in zip(batch, tiles):
        if (t.x0, t.y0) == (0, 0):
            assert np.array_equal(by_pos[(0, 0)], crop)            # identical pixels
    first = next(a for crop, t, anns in out if (t.x0, t.y0) == (0, 0) for a in anns)
    assert first["bbox"] == [160.0, 192.0, 32.0, 64.0]             # 3.2x, in tile pixels


def test_visible_tiles_unchanged():
    frame = np.zeros((700, 700, 3), np.uint8)
    img = {"id": 1, "file_name": "v.jpg", "width": 700, "height": 700, "modality": "visible"}
    out = tile_frame(img, [{"id": 0, "image_id": 1, "bbox": [10.0, 10.0, 12.0, 12.0]}], frame)
    assert all(t.size == 640 for _, t, _ in out)
    assert out[0][2][0]["bbox"] == [10.0, 10.0, 12.0, 12.0]
