"""Full-frame detection: tile → batch inference → back to frame coords → merge.

The same function is used by evaluation and on the drone, so what we measure is
what we fly.
"""

from typing import Literal

import numpy as np

from detection.models.base import Detections, Detector
from detection.pipeline.merge import merge, touches_inner_edge
from detection.pipeline.tiler import SMALL_PERSON_TARGET, THERMAL_WIDTH, make_tiles, tile_src_for, to_frame_coords


def detect_frame(
    frame: np.ndarray,
    detector: Detector,
    tile_src: int | None = None,
    overlap: float = 0.2,
    det_thr: float = 0.25,
    ios_thr: float = 0.6,
    batch_size: int = 16,
    merge_mode: Literal["edge_aware", "greedy"] = "edge_aware",
    modality: str | None = None,
    thermal_width: int | None = THERMAL_WIDTH,
    person_px: float | None = None,
    small_target: float | None = SMALL_PERSON_TARGET,
) -> Detections:
    """Detect people in one full-resolution frame.

    Args:
        frame: (H, W, 3) uint8 RGB.
        detector: any `Detector`.
        tile_src: tile side in source pixels; defaults to the model input size.
            Smaller values upscale tiles (e.g. 320 with a 640 model = 2×).
        overlap: tile overlap ratio.
        det_thr: low on purpose; the confirmation step filters weak candidates.
        ios_thr: duplicate threshold for merging tiles.
        batch_size: tiles per model call (match the TensorRT engine batch).
        merge_mode: "edge_aware" prefers complete boxes over boxes cut by an inner tile
            edge (see merge.py); "greedy" is plain score-ordered suppression.
        modality: "thermal" frames narrower than `thermal_width` are upscaled to it (smaller
            source tiles), like the training tiles (tiler.THERMAL_WIDTH). An explicit
            `tile_src` wins. None or 0 disables it.
        person_px: expected person size in this frame (scale.person_px_from_altitude);
            visible frames below `small_target` px are upscaled (tiler.SMALL_PERSON_TARGET).
    """
    h, w = frame.shape[:2]
    out_size = detector.input_size
    tile_src = tile_src or tile_src_for(w, out_size, modality, thermal_width, person_px, small_target)
    tiles, positions = make_tiles(frame, tile_src, overlap, out_size)

    boxes, scores, edges = [], [], []
    for start in range(0, len(tiles), batch_size):
        results = detector.predict(tiles[start : start + batch_size])
        for tile, det in zip(positions[start : start + batch_size], results):
            mask = det.scores >= det_thr
            if mask.any():
                frame_boxes = to_frame_coords(det.boxes[mask], tile, out_size)
                boxes.append(frame_boxes)
                scores.append(det.scores[mask])
                edges.append(touches_inner_edge(frame_boxes, tile, w, h))

    if not boxes:
        return Detections.empty()
    dets = Detections(np.concatenate(boxes), np.concatenate(scores))
    at_edge = np.concatenate(edges) if merge_mode == "edge_aware" else None
    return merge(dets, ios_thr, at_edge)
