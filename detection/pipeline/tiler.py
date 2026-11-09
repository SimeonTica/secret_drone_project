"""Cut full-resolution frames into overlapping square tiles.

Tiling is for accuracy, not speed: people stay at full camera resolution instead of
shrinking to a few pixels (Person_Detection_Technical.md, section 8).
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Tile:
    """Region of the source frame a tile was cut from."""

    x0: int
    y0: int
    size: int  # side length in source-frame pixels (before any resize)


def _starts(length: int, size: int, step: int) -> list[int]:
    if length <= size:
        return [0]
    starts = list(range(0, length - size, step))
    starts.append(length - size)  # last tile snaps to the edge
    return starts


def tile_grid(width: int, height: int, size: int, overlap: float) -> list[Tile]:
    """Tile positions covering a width × height frame with the given overlap ratio."""
    if not 0 <= overlap < 1:
        raise ValueError(f"overlap must be in [0, 1), got {overlap}")
    step = max(1, int(size * (1 - overlap)))
    return [
        Tile(x, y, size)
        for y in _starts(height, size, step)
        for x in _starts(width, size, step)
    ]


THERMAL_WIDTH = 2048
"""Thermal frames are processed as if upscaled to this width (2026-11-08). Thermal cameras are
~640 px wide, so people are often ~10 px: too small for the model. AIResQ's labelled images are
640-px thermal upscaled ~3.2× to 2048, so training and the drone use that scale for all thermal
frames. Implemented with smaller source tiles resized to the model input (no full-frame copy)."""


SMALL_PERSON_TARGET = 28
"""Visible frames whose expected person size is below this many pixels are upscaled so a
typical person reaches it, at most 2x (2026-11-09). The model misses most visible people under
20 px, and these sit almost entirely in frames where *all* people are small (high altitude), so
the scale is chosen per frame from the expected person size, never for the whole camera
(uniform 2x hurt big people). On the drone the expected size comes from altitude and camera
(scale.person_px_from_altitude); in training and tests from the labels
(scale.person_px_from_labels)."""


def tile_src_for(
    width: int,
    out_size: int,
    modality: str | None,
    thermal_width: int | None,
    person_px: float | None = None,
    small_target: float | None = None,
) -> int:
    """Source tile side for one frame: `out_size` (no scaling), except
      - thermal frames narrower than `thermal_width`: proportionally smaller tiles (= upscaled);
      - visible frames whose expected person size `person_px` is below `small_target`:
        upscaled by small_target / person_px, at most 2x.

    >>> tile_src_for(640, 640, "thermal", 2048)   # 640-px thermal camera -> 3.2x
    200
    >>> tile_src_for(3840, 640, "visible", 2048, person_px=14, small_target=28)   # 2x
    320
    """
    if modality == "thermal":
        if not thermal_width or width >= thermal_width:
            return out_size
        return max(1, round(out_size * width / thermal_width))
    if person_px and small_target and person_px < small_target:
        return max(out_size // 2, round(out_size * person_px / small_target))
    return out_size


def make_tiles(
    frame: np.ndarray, tile_src: int, overlap: float, out_size: int | None = None
) -> tuple[np.ndarray, list[Tile]]:
    """Cut a frame into a batch of tiles.

    Args:
        frame: (H, W, 3) uint8 RGB.
        tile_src: tile side in source pixels.
        overlap: overlap ratio between neighbouring tiles (e.g. 0.2).
        out_size: resize each tile to this side (e.g. tile_src=320, out_size=640
            for 2× upscaled tiles). Defaults to tile_src.

    Returns:
        (B, out_size, out_size, 3) uint8 batch and the matching tile positions.
        Frames smaller than a tile are zero-padded.
    """
    out_size = out_size or tile_src
    h, w = frame.shape[:2]
    tiles = tile_grid(w, h, tile_src, overlap)
    batch = np.zeros((len(tiles), out_size, out_size, 3), np.uint8)
    for i, t in enumerate(tiles):
        crop = frame[t.y0 : t.y0 + t.size, t.x0 : t.x0 + t.size]
        if crop.shape[0] != t.size or crop.shape[1] != t.size:
            padded = np.zeros((t.size, t.size, 3), np.uint8)
            padded[: crop.shape[0], : crop.shape[1]] = crop
            crop = padded
        if out_size != tile_src:
            crop = cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_LINEAR)
        batch[i] = crop
    return batch, tiles


def to_frame_coords(boxes: np.ndarray, tile: Tile, out_size: int) -> np.ndarray:
    """Map xyxy boxes from (possibly resized) tile pixels back to frame pixels."""
    scale = tile.size / out_size
    return boxes * scale + np.array([tile.x0, tile.y0, tile.x0, tile.y0], np.float32)
