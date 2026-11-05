import numpy as np

from detection.models.base import Detections
from detection.pipeline.merge import merge


def test_partial_border_box_is_merged_into_full_box():
    full = [100, 100, 150, 115]
    partial = [130, 100, 150, 115]  # low IoU with `full`, but fully inside it
    dets = Detections(np.array([full, partial], np.float32), np.array([0.9, 0.6], np.float32))
    out = merge(dets)
    assert len(out) == 1 and np.allclose(out.boxes[0], full)


def test_separate_people_are_kept():
    dets = Detections(
        np.array([[0, 0, 20, 10], [100, 100, 120, 110]], np.float32),
        np.array([0.8, 0.7], np.float32),
    )
    assert len(merge(dets)) == 2
