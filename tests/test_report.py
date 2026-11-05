import json

import cv2
import numpy as np

from detection.eval.evaluate import evaluate, save
from detection.eval.report import classify, make_report
from tests.test_evaluate import OracleDetector


def test_classify_splits_hits_misses_and_false_alarms():
    frames = [{"file_name": "a.jpg", "group": "g",
               "gt": [[10, 10, 22, 22], [100, 100, 106, 106]], "gt_score": [0.9, 0.2],
               "boxes": [[10, 10, 22, 22], [100, 100, 106, 106], [300, 300, 312, 312]],
               "scores": [0.9, 0.2, 0.7], "det_tp": [True, True, False]}]
    items = classify(frames, thr=0.5)
    assert len(items["hits"]) == 1
    assert len(items["misses"]) == 1 and items["misses"][0]["near"] == np.float32(0.2)   # sub-threshold near miss
    assert len(items["false_alarms"]) == 1 and items["false_alarms"][0]["score"] == 0.7


def test_report_end_to_end(tmp_path):
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[700:712, 1000:1012] = 255
    (tmp_path / "x").mkdir()
    cv2.imwrite(str(tmp_path / "x" / "f.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 100])
    split = {"images": [{"id": 0, "file_name": "x/f.jpg", "width": 1920, "height": 1080, "group": "g"}],
             "annotations": [{"id": 0, "image_id": 0, "bbox": [1000, 700, 12, 12]},
                             {"id": 1, "image_id": 0, "bbox": [50, 900, 10, 10]}],      # nobody there → a miss
             "categories": [{"id": 1, "name": "person"}]}
    (tmp_path / "test.json").write_text(json.dumps(split))
    result = evaluate(OracleDetector(), tmp_path / "test.json", tmp_path, fa_rates=(0.0, 1.0))
    save(result, tmp_path / "eval")

    out = make_report(tmp_path / "eval", tmp_path, fa=1.0)
    page = out.read_text(encoding="utf-8")
    assert "1 found, 1 missed, 1 false alarms" in page
    crops = sorted(p.name for p in (tmp_path / "eval" / "crops").iterdir())
    assert crops == ["false_alarms_0.jpg", "frame_0.jpg", "hits_0.jpg", "misses_0.jpg"]
    assert cv2.imread(str(tmp_path / "eval" / "crops" / "misses_0.jpg")).shape == (192, 192, 3)
