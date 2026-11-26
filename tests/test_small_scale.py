import numpy as np
import pytest

from detection.data.tile import tile_frame
from detection.pipeline.scale import person_px_from_altitude, person_px_from_labels
from detection.pipeline.tiler import make_tiles, tile_src_for


def test_visible_rule():
    assert tile_src_for(3840, 640, "visible", 2048, person_px=14, small_target=28) == 320   # 2x
    assert tile_src_for(3840, 640, "visible", 2048, person_px=8, small_target=28) == 320    # capped at 2x
    assert tile_src_for(3840, 640, "visible", 2048, person_px=21, small_target=28) == 480   # 1.33x
    assert tile_src_for(3840, 640, "visible", 2048, person_px=40, small_target=28) == 640   # big: unchanged
    assert tile_src_for(3840, 640, "visible", 2048, person_px=None, small_target=28) == 640  # unknown
    assert tile_src_for(3840, 640, "visible", 2048, person_px=14, small_target=None) == 640  # off
    assert tile_src_for(640, 640, "thermal", 2048, person_px=5, small_target=28) == 200     # thermal rule only


def test_person_px_from_labels_fills_empty_frames_from_folder():
    images = [{"id": 1, "file_name": "a/f1.jpg"}, {"id": 2, "file_name": "a/f2.jpg"},
              {"id": 3, "file_name": "a/f3.jpg"}, {"id": 4, "file_name": "b/f1.jpg"}]
    anns = [{"image_id": 1, "bbox": [0, 0, 10, 10]}, {"image_id": 1, "bbox": [0, 0, 20, 20]},
            {"image_id": 1, "bbox": [0, 0, 30, 30]}, {"image_id": 2, "bbox": [0, 0, 16, 16]}]
    px = person_px_from_labels(images, anns)
    assert px[1] == 20 and px[2] == 16
    assert px[3] == 18                     # empty frame: median of its folder (20, 16)
    assert px[4] is None                   # empty folder: no scaling


def test_person_px_from_altitude():
    # 84 deg HFOV, 4000 px wide, 100 m: GSD ~4.5 cm/px -> a 0.6 m person ~13 px
    assert person_px_from_altitude(100, 84, 4000) == pytest.approx(13.3, abs=0.2)
    assert person_px_from_altitude(50, 84, 4000) == pytest.approx(2 * person_px_from_altitude(100, 84, 4000))


def test_small_visible_frame_tiles_match_inference():
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (700, 900, 3), dtype=np.uint8)
    img = {"id": 1, "file_name": "x.jpg", "width": 900, "height": 700, "modality": "visible"}
    ann = {"id": 0, "image_id": 1, "category_id": 1, "bbox": [50.0, 60.0, 14.0, 14.0]}
    out = tile_frame(img, [ann], frame, empty_per_positive=100, person_px=14, small_target=28)
    batch, tiles = make_tiles(frame, 320, 0.2, 640)
    assert len(out) == len(tiles) and all(t.size == 320 for _, t, _ in out)
    crop0 = next(c for c, t, _ in out if (t.x0, t.y0) == (0, 0))
    assert np.array_equal(crop0, batch[0])
    box = next(a for _, t, anns in out if (t.x0, t.y0) == (0, 0) for a in anns)["bbox"]
    assert box == [100.0, 120.0, 28.0, 28.0]                       # 2x
