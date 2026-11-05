import numpy as np

from detection.models.base import Detections, Detector
from detection.pipeline.detect import detect_frame


class BrightSpotDetector(Detector):
    """Fake model: reports a 20×20 box wherever a tile has a bright pixel."""

    input_size = 640

    def predict(self, tiles):
        out = []
        for t in tiles:
            ys, xs = np.nonzero(t[..., 0] > 200)
            if len(xs):
                x, y = xs.mean(), ys.mean()
                out.append(Detections(np.array([[x - 10, y - 10, x + 10, y + 10]], np.float32),
                                      np.array([0.9], np.float32)))
            else:
                out.append(Detections.empty())
        return out


def test_person_in_tile_overlap_is_reported_once_at_frame_position():
    frame = np.zeros((2160, 3840, 3), np.uint8)
    frame[595:605, 595:605] = 255  # inside the overlap of several tiles
    dets = detect_frame(frame, BrightSpotDetector())
    assert len(dets) == 1
    cx = (dets.boxes[0, 0] + dets.boxes[0, 2]) / 2
    cy = (dets.boxes[0, 1] + dets.boxes[0, 3]) / 2
    assert abs(cx - 599.5) < 1 and abs(cy - 599.5) < 1
