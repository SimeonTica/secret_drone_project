import numpy as np

from detection.eval.paired import fit_mapping, link_cameras
from detection.eval.temporal import evaluate_alerts, false_scores, link, operating_point, threshold_for_load


def _frame(i, boxes, scores, gt, folder="v"):
    return {"file_name": f"{folder}/f{i:03d}.jpg", "boxes": boxes, "scores": scores, "gt": gt}


def test_link_follows_moving_box_and_splits_far_one():
    frames = [_frame(i, [[10 + 5 * i, 10, 30 + 5 * i, 50], [500, 500, 520, 540]], [0.9, 0.3], []) for i in range(4)]
    tr = link(frames, min_score=0.1)
    assert len({tr[(k, 0)] for k in range(4)}) == 1
    assert len({tr[(k, 1)] for k in range(4)}) == 1
    assert tr[(0, 0)] != tr[(0, 1)]


def test_one_alert_per_object_lowers_threshold_at_same_load():
    # a stump seen in all 10 frames at 0.6, a person in all 10 frames at 0.4
    gt = [[100, 100, 120, 140]]
    frames = [_frame(i, [[300, 300, 320, 340], [100, 100, 120, 140]], [0.6, 0.4], gt) for i in range(10)]
    operating_point(frames, 0.5)
    tr = link(frames, min_score=0.05)
    per_box = false_scores(frames, None)
    per_obj = false_scores(frames, tr)
    # the operator may check 1 false alert: per box the stump already uses it up at 0.6
    assert threshold_for_load(per_box, 1, 0.05) > 0.4
    assert threshold_for_load(per_obj, 1, 0.05) == 0.05


def test_evaluate_alerts_finds_person_per_object_only():
    gt = [[100, 100, 120, 140]]
    frames = [_frame(i, [[300, 300, 320, 340], [100, 100, 120, 140]], [0.6, 0.4], gt) for i in range(10)]
    labels = {"images": [{"id": i, "file_name": f"v/f{i:03d}.jpg"} for i in range(10)],
              "annotations": [{"id": i, "image_id": i, "bbox": [100, 100, 20, 40]} for i in range(10)]}
    r = evaluate_alerts(frames, labels, loads=(10,))
    assert r["load10"]["per_box"]["recall"] == 0.0     # 1 check per 10 frames: spent on the stump
    assert r["load10"]["per_object"]["recall"] == 1.0


def test_fit_mapping_recovers_affine_and_links_cameras():
    M_true = np.array([[1.95, 0.0], [0.0, 1.95], [345.0, 50.0]])
    vis, ir, k = {}, {}, 0
    for f in range(20):
        vis[f], ir[f] = [], []
        for p, (x, y) in enumerate([(50 + 3 * f, 60 + 5 * (f * f % 17)), (300, 200 + 2 * f)]):
            vx, vy = np.r_[x, y, 1] @ M_true
            ir[f].append({"id": k, "bbox": [x - 5, y - 10, 10, 20]})
            vis[f].append({"id": k + 1000, "bbox": [vx - 10, vy - 20, 20, 40]})
            k += 1
        if f % 2:                                      # only one person in some frames
            vis[f], ir[f] = vis[f][:1], ir[f][:1]
    M, res = fit_mapping([(vis, ir)], 0)
    assert np.allclose(M, M_true, atol=1e-3) and res < 1e-3
    vis_track = {a["id"]: a["id"] % 2 for f in vis.values() for a in f}
    ir_track = {a["id"]: 10 + a["id"] % 2 for f in ir.values() for a in f}
    persons = link_cameras(vis, ir, vis_track, ir_track, M, 0)
    assert len(persons) == 2 and all(len(p) == 2 for p in persons)
