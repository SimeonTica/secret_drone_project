"""Merge duplicate detections from overlapping tiles.

Uses IoS (intersection over the smaller box) rather than IoU: a person cut by a tile
border appears as a small partial box mostly inside the full one, which has low IoU
but high IoS.
"""

import numpy as np

from detection.models.base import Detections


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


def merge(dets: Detections, ios_thr: float = 0.6) -> Detections:
    """Greedy suppression by score using IoS.

    TODO (D4): edge-aware filtering (drop a box touching a tile edge when another
    tile fully contains that area) and NMM-style box merging; compare on full frames.
    """
    if len(dets) == 0:
        return dets
    order = np.argsort(-dets.scores)
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        order = rest[ios(dets.boxes[i], dets.boxes[rest]) < ios_thr]
    keep = np.array(keep)
    return Detections(dets.boxes[keep], dets.scores[keep])
