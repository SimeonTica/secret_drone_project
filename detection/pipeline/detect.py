"""Full-frame detection: tile → batch inference → back to frame coords → merge.

The same function is used by evaluation and on the drone, so what we measure is
what we fly.
"""

import numpy as np

from detection.models.base import Detections, Detector
from detection.pipeline.merge import merge
from detection.pipeline.tiler import make_tiles, to_frame_coords


def detect_frame(
    frame: np.ndarray,
    detector: Detector,
    tile_src: int | None = None,
    overlap: float = 0.2,
    det_thr: float = 0.25,
    ios_thr: float = 0.6,
    batch_size: int = 16,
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
    """
    out_size = detector.input_size
    tiles, positions = make_tiles(frame, tile_src or out_size, overlap, out_size)

    boxes, scores = [], []
    for start in range(0, len(tiles), batch_size):
        results = detector.predict(tiles[start : start + batch_size])
        for tile, det in zip(positions[start : start + batch_size], results):
            mask = det.scores >= det_thr
            if mask.any():
                boxes.append(to_frame_coords(det.boxes[mask], tile, out_size))
                scores.append(det.scores[mask])

    if not boxes:
        return Detections.empty()
    return merge(Detections(np.concatenate(boxes), np.concatenate(scores)), ios_thr)
