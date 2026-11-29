"""Shrinking downloaded symptom sets keeps every file and only makes big images smaller."""
import collections
import importlib.util
import zipfile

import cv2
import numpy as np


def _shrink_module():
    spec = importlib.util.spec_from_file_location("shrink", "scripts/agri/shrink_symptom_sets.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_shrink_zip_and_loose_files(tmp_path):
    S = _shrink_module()
    rng = np.random.default_rng(0)
    big = cv2.imencode(".jpg", rng.integers(0, 255, (3000, 4000, 3), np.uint8))[1].tobytes()
    small = cv2.imencode(".jpg", rng.integers(0, 255, (300, 400, 3), np.uint8))[1].tobytes()
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as z:
        z.writestr("cls/big.jpg", big)
        z.writestr("cls/small.jpg", small)
        z.writestr("labels.csv", b"x,y\n")
    (tmp_path / "loose.jpg").write_bytes(big)
    S.main(type("A", (), {"folders": [str(tmp_path)], "max_side": 2048}))
    with zipfile.ZipFile(tmp_path / "a.zip") as z:
        assert sorted(z.namelist()) == ["cls/big.jpg", "cls/small.jpg", "labels.csv"]
        im = cv2.imdecode(np.frombuffer(z.read("cls/big.jpg"), np.uint8), cv2.IMREAD_COLOR)
        assert im.shape[:2] == (1536, 2048)
        assert z.read("cls/small.jpg") == small and z.read("labels.csv") == b"x,y\n"
    assert cv2.imread(str(tmp_path / "loose.jpg")).shape[:2] == (1536, 2048)


def test_unpack_tar_shrinks_and_records_sizes(tmp_path):
    import csv, io, tarfile
    S = _shrink_module()
    rng = np.random.default_rng(0)
    big = cv2.imencode(".jpg", rng.integers(0, 255, (4000, 6000, 3), np.uint8))[1].tobytes()
    with tarfile.open(tmp_path / "a.tar.gz", "w:gz") as t:
        for name, data in [("imgs/x.jpg", big), ("notes.txt", b"hi")]:
            ti = tarfile.TarInfo(name); ti.size = len(data); t.addfile(ti, io.BytesIO(data))
    out = tmp_path / "out"
    S.main(type("A", (), {"folders": [str(tmp_path / "a.tar.gz")], "max_side": 2048, "unpack_to": str(out)}))
    assert cv2.imread(str(out / "imgs/x.jpg")).shape[:2] == (1365, 2048)
    assert (out / "notes.txt").read_bytes() == b"hi"
    assert list(csv.reader(open(out / "sizes.csv"))) == [["file", "orig_w", "orig_h", "w", "h"],
                                                         ["imgs/x.jpg", "6000", "4000", "2048", "1365"]]


def test_split_and_balance_equal_train_no_leak():
    import importlib.util
    spec = importlib.util.spec_from_file_location("build", "scripts/agri/build_symptom_dataset.py")
    B = importlib.util.module_from_spec(spec); spec.loader.exec_module(B)
    items = [(f"big{i}.jpg", "a__big", "s") for i in range(500)] + [(f"small{i}.jpg", "a__small", "s") for i in range(90)] \
        + [(f"tiny{i}.jpg", "a__tiny", "s") for i in range(10)]
    rows, classes, dropped = B.split_and_balance(items, per_class=200, min_images=80)
    assert classes == ["a__big", "a__small"] and dropped == {"a__tiny": 10}
    for c in classes:
        train = [r for r in rows if r[1] == c and r[3] == "train"]
        assert len(train) == 200
        held = {r[0] for r in rows if r[1] == c and r[3] != "train"}
        assert not held & {r[0] for r in train}  # no train photo or copy of it in val/test
        assert all(r[4] == 0 for r in rows if r[3] != "train")  # val/test: originals only
    small_train = [r for r in rows if r[1] == "a__small" and r[3] == "train"]
    assert max(collections.Counter(r[0] for r in small_train).values()) - min(collections.Counter(r[0] for r in small_train).values()) <= 1
    # no cap: the biggest class keeps all its photos, small classes stop at 1 + max_copies views per original
    rows, _, _ = B.split_and_balance(items, per_class=0, min_images=80, max_copies=4)
    n = collections.Counter(r[1] for r in rows if r[3] == "train")
    assert n["a__big"] == 400 and n["a__small"] == 72 * 5
    # healthy classes: the floor beats the copy limit; disease classes are left to transfer_symptoms.py
    items2 = items + [(f"h{i}.jpg", "a__healthy", "s") for i in range(90)]
    rows, _, _ = B.split_and_balance(items2, per_class=0, min_images=80, max_copies=4, min_train=380)
    n = collections.Counter(r[1] for r in rows if r[3] == "train")
    assert n["a__healthy"] == 380 and n["a__small"] == 72 * 5
    # grouped files ("grp-<g>__"): a group never spans two splits
    items3 = [(f"d/grp-g{i % 12}__t{i}.jpg", "a__grp", "s") for i in range(240)]
    rows, _, _ = B.split_and_balance(items3, per_class=0, min_images=80)
    split_of = collections.defaultdict(set)
    for r in rows:
        split_of[r[0].split("__")[0]].add(r[3])
    assert all(len(v) == 1 for v in split_of.values()) and {"val", "test", "train"} <= set.union(*split_of.values())


def test_transfer_fills_spots_and_stays_on_leaf():
    import random
    import sys
    sys.path.insert(0, "scripts/agri")
    import transfer_symptoms as T
    # green leaf disc with a brown spot inside, on grey soil
    im = np.full((336, 336, 3), (110, 120, 125), np.uint8)
    cv2.circle(im, (168, 168), 120, (40, 160, 60), -1)
    cv2.circle(im, (168, 168), 15, (40, 90, 140), -1)
    leaf, green = T.leaf_mask(im)
    assert leaf[168, 168] and not green[168, 168]  # spot inside the leaf counts as leaf
    assert not leaf[5, 5]                          # soil does not
    # pasting only ever changes leaf pixels
    lab = T.lab_f(im)
    dt = cv2.distanceTransform(np.pad(leaf.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    p = {"D": np.full((40, 40, 3), 30, np.float32), "mask": np.ones((40, 40), np.float32), "w": 40.0, "base_L": 120.0,
         "Dm": np.array([20, 10, 30], np.float32)}
    rng = random.Random(0)
    assert any(T.paste(lab, leaf.astype(np.float32), dt, cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), p, False, rng,
                       green.astype(np.float32)) for _ in range(50))
    changed = np.abs(lab - T.lab_f(im)).sum(2) > 1
    assert changed.any() and not (changed & ~cv2.dilate(leaf.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)).any()
