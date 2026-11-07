import json

import pytest

from detection.data.merge import merge_coco

CATS = [{"id": 1, "name": "person"}]


def coco(names, boxes_per_image):
    images = [{"id": i, "file_name": n, "width": 640, "height": 640, "dataset": "x", "modality": "visible"}
              for i, n in enumerate(names)]
    anns = [{"id": k, "image_id": i, "category_id": 1, "bbox": [1, 1, 5, 5]}
            for k, i in enumerate(i for i, n in enumerate(boxes_per_image) for _ in range(n))]
    return {"images": images, "annotations": anns, "categories": CATS}


def write(tmp_path, name, d):
    p = tmp_path / name
    p.write_text(json.dumps(d))
    return p


def test_merge_renumbers_ids_and_keeps_links(tmp_path):
    a = write(tmp_path, "a.json", coco(["a0.jpg", "a1.jpg"], [1, 2]))
    b = write(tmp_path, "b.json", coco(["b0.jpg"], [1]))
    m = merge_coco([a, b])
    assert [i["id"] for i in m["images"]] == [0, 1, 2]
    assert [x["id"] for x in m["annotations"]] == [0, 1, 2, 3]
    by_id = {i["id"]: i["file_name"] for i in m["images"]}
    assert [by_id[x["image_id"]] for x in m["annotations"]] == ["a0.jpg", "a1.jpg", "a1.jpg", "b0.jpg"]


def test_merge_rejects_duplicate_files(tmp_path):
    a = write(tmp_path, "a.json", coco(["same.jpg"], [0]))
    with pytest.raises(ValueError):
        merge_coco([a, a])
