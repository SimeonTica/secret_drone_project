import json

import cv2
import numpy as np
import pytest

from detection.eval.evaluate import average_precision, evaluate, match, operating_points
from detection.models.base import Detections, Detector

GT = np.array([[100, 100, 112, 112], [300, 300, 312, 312]], np.float32)


def test_match_greedy_by_score_and_iou_threshold():
    boxes = np.array([[101, 101, 113, 113],      # good hit on person 0
                      [100, 100, 112, 112],      # duplicate of person 0, lower score → false alarm
                      [500, 500, 512, 512]],     # nothing there → false alarm
                     np.float32)
    scores = np.array([0.9, 0.8, 0.7], np.float32)
    det_tp, gt_score = match(GT, boxes, scores, iou_thr=0.3)
    assert det_tp.tolist() == [True, False, False]
    assert gt_score[0] == pytest.approx(0.9) and np.isinf(gt_score[1])      # person 1 missed


def test_match_iou_threshold_matters_for_tiny_boxes():
    shifted = np.array([[103, 103, 115, 115]], np.float32)                 # 3 px off diagonally on a 12 px box
    assert match(GT[:1], shifted, np.array([1.0]), iou_thr=0.3)[0][0]      # IoU = 81/207 ≈ 0.39 → hit at 0.3
    assert not match(GT[:1], shifted, np.array([1.0]), iou_thr=0.5)[0][0]  # … miss at 0.5


def test_average_precision_perfect_and_half():
    assert average_precision(np.array([0.9, 0.8]), np.array([True, True]), n_gt=2) == pytest.approx(1.0)
    ap = average_precision(np.array([0.9]), np.array([True]), n_gt=2)      # finds half, no FAs
    assert ap == pytest.approx(51 / 101)                                    # precision 1 up to recall 0.5


def test_operating_point_respects_false_alarm_budget():
    scores = np.array([0.9, 0.8, 0.7, 0.6])
    tp = np.array([True, False, True, False])
    gt_scores = np.array([0.9, 0.7, -np.inf])                               # 3 people, 2 findable
    p0, p1 = operating_points(scores, tp, gt_scores, n_frames=1, fa_rates=(0.0, 1.0))
    assert p0["threshold"] == pytest.approx(0.9) and p0["recall"] == pytest.approx(1 / 3)
    assert p1["threshold"] == pytest.approx(0.7) and p1["recall"] == pytest.approx(2 / 3)
    assert p1["fa_per_frame"] == 1.0


class OracleDetector(Detector):
    """Returns a fixed box in every tile that contains the person, plus one fake in tile 0."""

    input_size = 640

    def __init__(self):
        self.calls = 0

    def predict(self, tiles):
        out = []
        for t in tiles:
            ys, xs = np.where(t[:, :, 0] > 128)                              # the white person
            dets = Detections.empty()
            if len(xs):
                box = np.array([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]], np.float32)
                dets = Detections(box, np.array([0.9], np.float32))
            if self.calls == 0:                                              # one false alarm, low score
                dets = Detections(np.r_[dets.boxes, [[10, 10, 22, 22]]].astype(np.float32),
                                  np.r_[dets.scores, [0.3]].astype(np.float32))
            self.calls += 1
            out.append(dets)
        return out


def test_evaluate_end_to_end_on_full_frame(tmp_path):
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[700:712, 1000:1012] = 255
    (tmp_path / "x").mkdir()
    cv2.imwrite(str(tmp_path / "x" / "f.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 100])
    split = {"images": [{"id": 0, "file_name": "x/f.jpg", "width": 1920, "height": 1080, "group": "g"}],
             "annotations": [{"id": 0, "image_id": 0, "bbox": [1000, 700, 12, 12]}],
             "categories": [{"id": 1, "name": "person"}]}
    (tmp_path / "test.json").write_text(json.dumps(split))

    s = evaluate(OracleDetector(), tmp_path / "test.json", tmp_path, fa_rates=(0.0, 1.0))["summary"]
    assert s["people"] == 1 and s["tiles_per_frame"] == 8
    strict, loose = s["operating_points"]
    assert strict["recall"] == 1.0 and strict["fa_per_frame"] == 0.0        # duplicates merged, fake excluded
    assert loose["fa_per_frame"] == 1.0                                       # fake allowed at 1 FA/frame
    assert s["recall_by_size"]["10-20px"]["recall"] == 1.0
