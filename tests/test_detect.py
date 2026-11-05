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


class VisiblePartDetector(Detector):
    """Fake model that boxes the visible bright pixels; a person cut by the tile edge
    gets the HIGHER score (the hard case for plain greedy merging)."""

    input_size = 640

    def predict(self, tiles):
        out = []
        for t in tiles:
            ys, xs = np.nonzero(t[..., 0] > 200)
            if not len(xs):
                out.append(Detections.empty())
                continue
            box = np.array([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]], np.float32)
            cut = box[0, 2] >= 639 or box[0, 0] <= 1
            out.append(Detections(box, np.array([0.9 if cut else 0.6], np.float32)))
        return out


def test_edge_aware_merge_keeps_the_complete_person():
    # 1920 px wide, 640 tiles, overlap 0.2 → x0 = 0, 512, 1024, 1280. A person at x 630–642
    # is cut by tile 0's right edge (x = 640) and seen whole in tile 1.
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[300:312, 630:642] = 255
    edge = detect_frame(frame, VisiblePartDetector(), merge_mode="edge_aware")
    assert len(edge) == 1
    assert np.allclose(edge.boxes[0], [630, 300, 642, 312]) and edge.scores[0] == np.float32(0.9)

    greedy = detect_frame(frame, VisiblePartDetector(), merge_mode="greedy")
    assert len(greedy) == 1 and np.allclose(greedy.boxes[0], [630, 300, 640, 312])   # the cut box wins
