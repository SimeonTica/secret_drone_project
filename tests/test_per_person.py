from detection.eval.per_person import link_tracks, per_person


def _img(i, folder="v"):
    return {"id": i, "file_name": f"{folder}/f{i:03d}.jpg"}


def test_link_tracks_two_people_and_gap():
    images = [_img(i) for i in range(6)]
    anns, k = [], 0
    for i in range(6):
        if i == 3:                       # person B not labelled in frame 3 (gap)
            boxes = [[10 + 2 * i, 10, 10, 20]]
        else:
            boxes = [[10 + 2 * i, 10, 10, 20], [300 - 2 * i, 200, 12, 24]]
        for b in boxes:
            anns.append({"id": k, "image_id": i, "bbox": b}); k += 1
    tr = link_tracks(images, anns)
    a = {tr[x["id"]] for x in anns if x["bbox"][1] == 10}
    b = {tr[x["id"]] for x in anns if x["bbox"][1] == 200}
    assert len(a) == 1 and len(b) == 1 and a != b


def test_per_person_found_once_counts():
    images = [_img(i) for i in range(4)]
    anns = [{"id": i, "image_id": i, "bbox": [50, 50, 10, 20]} for i in range(4)]
    labels = {"images": images, "annotations": anns}
    gt = [[50, 50, 60, 70]]
    frames = [{"file_name": f"v/f{i:03d}.jpg", "gt": gt, "gt_score": [0.9 if i == 2 else None]} for i in range(4)]
    r = per_person(frames, labels, thr=0.5)
    assert r["people"] == 1 and r["per_frame_recall"] == 0.25
    assert r["k1"]["recall"] == 1.0 and r["k2"]["recall"] == 0.0
