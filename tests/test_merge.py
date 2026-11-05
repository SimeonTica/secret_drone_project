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


def test_complete_box_beats_higher_scoring_cut_box():
    full = [100, 100, 112, 112]
    cut = [104, 100, 112, 112]       # same person, cut by a tile edge, but scored higher
    dets = Detections(np.array([cut, full], np.float32), np.array([0.9, 0.6], np.float32))
    out = merge(dets, at_edge=np.array([True, False]))
    assert len(out) == 1
    assert np.allclose(out.boxes[0], full)          # the complete box is kept …
    assert out.scores[0] == np.float32(0.9)         # … with the group's best score


def test_plain_greedy_keeps_the_higher_score():
    cut, full = [104, 100, 112, 112], [100, 100, 112, 112]
    dets = Detections(np.array([cut, full], np.float32), np.array([0.9, 0.6], np.float32))
    out = merge(dets)                                # at_edge=None → original behaviour
    assert np.allclose(out.boxes[0], cut) and out.scores[0] == np.float32(0.9)


def test_lone_edge_box_is_kept():
    dets = Detections(np.array([[630, 10, 640, 22]], np.float32), np.array([0.5], np.float32))
    assert len(merge(dets, at_edge=np.array([True]))) == 1


def test_touches_inner_edge_ignores_frame_borders():
    from detection.pipeline.merge import touches_inner_edge
    from detection.pipeline.tiler import Tile
    boxes = np.array([[0, 300, 10, 310],       # on the frame's left border → not an inner edge
                      [630, 300, 640, 310],    # on the tile's right edge, inside the frame → inner edge
                      [300, 300, 310, 310]],   # in the middle
                     np.float32)
    flags = touches_inner_edge(boxes, Tile(0, 0, 640), width=1920, height=1080)
    assert flags.tolist() == [False, True, False]
