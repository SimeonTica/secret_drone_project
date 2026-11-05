"""Merge duplicate detections from overlapping tiles.

Uses IoS (intersection over the smaller box) rather than IoU: a person cut by a tile
border appears as a small partial box mostly inside the full one, which has low IoU
but high IoS.

Edge-aware merging (default in `detect_frame`): a box touching an INNER tile edge (a tile
border that is not the frame border) may be a cut-off person. Tiles overlap, so the same
person is usually seen whole in a neighbouring tile. Within a group of duplicates the
complete box is kept even if the cut one scored higher, and the kept box takes the
group's highest score, so a person is never lost when the confidence threshold is swept.
"""

import numpy as np

from detection.models.base import Detections
from detection.pipeline.tiler import Tile


def ios(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Intersection over the smaller area between one xyxy box and many."""
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(np.minimum(area, areas), 1e-6)


def touches_inner_edge(boxes: np.ndarray, tile: Tile, width: int, height: int, margin: float = 2.0) -> np.ndarray:
    """Which frame-coordinate xyxy boxes touch a tile border that is not the frame border.

    Args:
        boxes: (N, 4) boxes in FRAME pixels, all from `tile`.
        width, height: frame size (a tile side lying on the frame border is not an inner edge).
        margin: a box within this many pixels of the edge counts as touching it.
    """
    x1, y1 = tile.x0, tile.y0
    x2, y2 = tile.x0 + tile.size, tile.y0 + tile.size
    left = (boxes[:, 0] <= x1 + margin) & (x1 > 0)
    top = (boxes[:, 1] <= y1 + margin) & (y1 > 0)
    right = (boxes[:, 2] >= x2 - margin) & (x2 < width)
    bottom = (boxes[:, 3] >= y2 - margin) & (y2 < height)
    return left | top | right | bottom


def merge(dets: Detections, ios_thr: float = 0.6, at_edge: np.ndarray | None = None) -> Detections:
    """Greedy suppression with IoS.

    Args:
        dets: detections in frame coordinates, from all tiles.
        ios_thr: two boxes with IoS ≥ this are the same person.
        at_edge: (N,) bool from `touches_inner_edge`. If given, complete boxes are kept in
            preference to cut ones, and each kept box gets its group's highest score.
            If None, plain greedy by score (the original behaviour).
    """
    if len(dets) == 0:
        return dets
    if at_edge is None:
        order = np.argsort(-dets.scores, kind="stable")
    else:
        order = np.lexsort((-dets.scores, at_edge))       # complete boxes first, then by score
    keep, scores = [], []
    while order.size:
        i, rest = order[0], order[1:]
        same = ios(dets.boxes[i], dets.boxes[rest]) >= ios_thr
        keep.append(i)
        group_max = max(dets.scores[i], dets.scores[rest[same]].max(initial=-np.inf))
        scores.append(group_max if at_edge is not None else dets.scores[i])
        order = rest[~same]
    keep = np.array(keep)
    out = Detections(dets.boxes[keep], np.asarray(scores, np.float32))
    order = np.argsort(-out.scores, kind="stable")     # keep output sorted by score
    return Detections(out.boxes[order], out.scores[order])
