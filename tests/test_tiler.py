import numpy as np

from detection.pipeline.tiler import Tile, make_tiles, tile_grid, to_frame_coords


def test_4k_frame_gives_32_tiles_covering_everything():
    tiles = tile_grid(3840, 2160, 640, 0.2)
    assert len(tiles) == 8 * 4
    assert max(t.x0 + t.size for t in tiles) == 3840
    assert max(t.y0 + t.size for t in tiles) == 2160


def test_small_frame_is_padded_to_one_tile():
    frame = np.full((300, 500, 3), 7, np.uint8)
    batch, tiles = make_tiles(frame, 640, 0.2)
    assert batch.shape == (1, 640, 640, 3)
    assert tiles == [Tile(0, 0, 640)]
    assert batch[0, :300, :500].min() == 7 and batch[0, 300:].max() == 0


def test_upscaled_tile_boxes_map_back_to_frame():
    tile = Tile(x0=512, y0=256, size=320)
    box_in_tile = np.array([[100, 100, 140, 120]], np.float32)  # in 640-px tile space
    assert np.allclose(to_frame_coords(box_in_tile, tile, 640), [[562, 306, 582, 316]])
