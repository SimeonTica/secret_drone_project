import json

import pytest

from detection.data.split import assign_groups, split_by_group


def make_dataset(path, name, group_sizes):
    """A converted dataset with one image per person-count entry; group g has n people per image."""
    images, annotations = [], []
    for g, people_per_image in group_sizes.items():
        for n in people_per_image:
            img_id = len(images)
            images.append({"id": img_id, "file_name": f"{name}/{g}_{img_id}.jpg", "width": 100, "height": 100,
                           "dataset": name, "group": g, "split_orig": None, "modality": "visible"})
            for _ in range(n):
                annotations.append({"id": len(annotations), "image_id": img_id, "category_id": 1,
                                    "bbox": [10, 10, 5, 5], "area": 25, "iscrowd": 0, "pose": None})
    path.write_text(json.dumps({"images": images, "annotations": annotations,
                                "categories": [{"id": 1, "name": "person"}]}))
    return path


def load(out, split):
    return json.loads((out / f"{split}.json").read_text())


def test_groups_never_leak_and_everything_is_assigned(tmp_path):
    src = make_dataset(tmp_path / "a.json", "a", {f"g{i}": [i + 1] * (i + 2) for i in range(10)})
    split_by_group([src], tmp_path / "out", manifest_path=tmp_path / "out" / "manifest.json")
    groups = {s: {img["group"] for img in load(tmp_path / "out", s)["images"]} for s in ("train", "val", "test")}
    assert not (groups["train"] & groups["val"]) and not (groups["train"] & groups["test"])
    assert not (groups["val"] & groups["test"])
    assert all(groups.values())                                   # every split gets a group
    total = sum(len(load(tmp_path / "out", s)["images"]) for s in ("train", "val", "test"))
    assert total == 10 * 11 // 2 + 10                             # sum of (i + 2) for i in 0..9


def test_ids_are_renumbered_when_merging_datasets(tmp_path):
    a = make_dataset(tmp_path / "a.json", "a", {"x": [1, 1], "y": [2], "z": [1]})
    b = make_dataset(tmp_path / "b.json", "b", {"p": [1], "q": [3], "r": [1, 1]})
    split_by_group([a, b], tmp_path / "out", manifest_path=tmp_path / "out" / "manifest.json")
    for s in ("train", "val", "test"):
        d = load(tmp_path / "out", s)
        ids = [img["id"] for img in d["images"]]
        assert ids == list(range(len(ids)))
        assert {a["image_id"] for a in d["annotations"]} <= set(ids)
    assert {img["dataset"] for img in load(tmp_path / "out", "train")["images"]} == {"a", "b"}


def test_same_seed_same_split_and_pinning(tmp_path):
    src = make_dataset(tmp_path / "a.json", "a", {f"g{i}": [1] * 3 for i in range(8)})
    m1 = split_by_group([src], tmp_path / "o1", manifest_path=tmp_path / "o1" / "manifest.json", seed=3)
    m2 = split_by_group([src], tmp_path / "o2", manifest_path=tmp_path / "o2" / "manifest.json", seed=3)
    assert m1["assignments"] == m2["assignments"]
    m3 = split_by_group([src], tmp_path / "o3", manifest_path=tmp_path / "o3" / "manifest.json", pinned={"a/g0": "test"})
    assert m3["assignments"]["a/g0"] == "test"


def test_rerun_keeps_test_set_and_adds_new_dataset(tmp_path):
    a = make_dataset(tmp_path / "a.json", "a", {f"g{i}": [1] * (i + 1) for i in range(6)})
    first = split_by_group([a], tmp_path / "out", manifest_path=tmp_path / "out" / "manifest.json")
    b = make_dataset(tmp_path / "b.json", "b", {f"h{i}": [2] * 2 for i in range(5)})
    second = split_by_group([a, b], tmp_path / "out", manifest_path=tmp_path / "out" / "manifest.json", seed=99)    # different seed: old groups must not move
    for g, s in first["assignments"].items():
        assert second["assignments"][g] == s
    assert any(g.startswith("b/") for g in second["assignments"])


def test_greedy_assignment_respects_ratios_roughly():
    weights = {f"g{i}": 10.0 for i in range(20)}
    out = assign_groups(weights, (0.7, 0.15, 0.15))
    counts = {s: sum(1 for v in out.values() if v == s) for s in ("train", "val", "test")}
    assert counts == {"train": 14, "val": 3, "test": 3}


def test_missing_group_is_an_error(tmp_path):
    src = make_dataset(tmp_path / "a.json", "a", {"g": [1]})
    d = json.loads(src.read_text())
    d["images"][0]["group"] = None
    src.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="no group"):
        split_by_group([src], tmp_path / "out", manifest_path=tmp_path / "out" / "manifest.json")
