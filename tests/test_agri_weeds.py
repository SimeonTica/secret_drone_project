"""Synthetic tests for the weed row rule, resampling and data checks."""
import numpy as np

from agri.drone import weeds as W


def field(angle_deg=20, gsd=0.01, size=300):
    """Bands R,G,B,RE,NIR: soil everywhere, maize rows every 0.75 m (0.12 m wide), weed strips midway between rows."""
    yy, xx = np.mgrid[:size, :size] * gsd
    a = np.deg2rad(angle_deg)
    across = np.mod(xx * np.cos(a) - yy * np.sin(a), 0.75)
    row = across < 0.12
    weed = (np.abs(across - 0.43) < 0.04) & (np.mod(yy * np.cos(a) + xx * np.sin(a), 0.6) < 0.08)  # small blobs
    veg = row | weed
    b = np.empty((5, size, size), np.float32)  # R, G, B, RE, NIR
    b[0] = np.where(veg, 0.05, 0.20); b[1] = 0.10; b[2] = 0.08; b[3] = 0.25; b[4] = np.where(veg, 0.50, 0.25)
    return b, weed.astype(np.uint8), row


def test_row_rule_finds_weed_between_rows_not_the_rows():
    for ang in (0, 20, 75):
        b, weed, row = field(ang)
        pred = W.row_rule(b, 0.01)
        assert pred[weed == 1].mean() > 0.9, ang
        assert pred[row].mean() < 0.05, ang


def test_resample_keeps_weed_and_ignore():
    s = W.Sample("a", "a", "", np.ones((5, 100, 100), np.float32), np.zeros((100, 100), np.uint8), 0.0025)
    s.label[:40, :40] = 1
    s.label[60:, 60:] = W.IGNORE
    r = W.resample(s, 0.01)
    assert r.bands.shape == (5, 25, 25) and r.label.shape == (25, 25)
    assert r.label[:10, :10].all() and (r.label[15:, 15:] == W.IGNORE).all() and r.label[0, 20] == 0


def test_check_flags_bad_samples():
    good = W.Sample("a", "a", "", np.random.rand(5, 8, 8).astype(np.float32), np.zeros((8, 8), np.uint8), 0.05)
    assert W.check(good) == []
    bad = W.Sample("b", "b", "", good.bands.copy(), np.full((8, 8), 3, np.uint8), 0.05)
    bad.bands[:, :6] = np.nan
    p = W.check(bad)
    assert any("label" in x for x in p) and any("nodata" in x for x in p)


def test_check_allows_missing_nir_but_not_missing_rgb():
    b = np.random.rand(5, 8, 8).astype(np.float32)
    b[3:] = np.nan
    assert W.check(W.Sample("a", "a", "", b, np.zeros((8, 8), np.uint8), 0.01)) == []
    b[0] = np.nan
    assert W.check(W.Sample("a", "a", "", b, np.zeros((8, 8), np.uint8), 0.01))


def test_camelina_gsd_and_site_split():
    assert abs(W.camelina_gsd("Summer 2025/Thessaloniki/Phantom Flight at 10 m Altitude") - 0.00274) < 1e-6
    assert abs(W.camelina_gsd("Winter 2025-2026/Thessaloniki/Mavic 3M Flight_1 at 2 m Altitude") - 0.00146) < 1e-6
    assert W.camelina_split("Winter 2025-2026/Chalkidiki/Phantom Flight at 3 m Altitude") == "test"
    assert W.camelina_split("Summer 2025/Thessaloniki/Phantom Flight at 5 m Altitude") == "val"
    assert W.camelina_split("Summer 2025/Thessaloniki/Phantom Flight at 10 m Altitude") == "train"


def test_block_split_is_contiguous():
    sp = [W.block_split(i, 20) for i in range(20)]
    assert sp == ["train"] * 14 + ["val"] * 3 + ["test"] * 3


def test_green_separates_plants_from_soil():
    bgr = np.full((20, 20, 3), (90, 110, 140), np.uint8)  # soil (B, G, R)
    bgr[5:10, 5:10] = (40, 160, 60)  # plant
    m = W.green(bgr)
    assert m[5:10, 5:10].all() and m.sum() == 25


def _train_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("train_weeds", "scripts/agri/train_weeds.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_train_weeds_pipeline_runs_end_to_end(tmp_path):
    """Tiny fake set, CPU, 2 epochs of 2 steps: crops, loss, val, checkpoints, test scoring all run."""
    import argparse
    import csv
    import json
    T = _train_module()
    rng = np.random.default_rng(0)
    rows = []
    for i, (src, split) in enumerate([(s, sp) for s in T.PLANT_SOURCES for sp in ("train", "val", "test")]):
        h, w = (150, 300) if i % 2 else (320, 200)
        bands = np.full((5, h, w), np.nan, np.float16)
        bands[:3] = rng.uniform(0, 1, (3, h, w))
        label = (rng.uniform(size=(h, w)) < 0.05).astype(np.uint8)
        label[:5] = W.IGNORE
        (tmp_path / "sub").mkdir(exist_ok=True)
        np.savez_compressed(tmp_path / "sub" / f"{i}.npz", bands=bands, label=label)
        rows.append(dict(source=src, split=split, gsd_m=0.01, path=f"sub\\{i}.npz"))  # Windows-style path
    with open(tmp_path / "index.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    x, y = T.Crops(str(tmp_path), [rows[0]], size=64)[0]
    assert x.shape == (3, 64, 64) and y.shape == (64, 64) and set(np.unique(y.numpy())) <= {0, 1, 255}
    a = argparse.Namespace(data=str(tmp_path), out=str(tmp_path / "out"), epochs=2, steps_per_epoch=2, batch=2,
                           size=64, lr=1e-3, weed_weight=3.0, weed_crops=0.5, workers=0, limit=0, no_pretrained=True)
    T.main(a)
    res = json.load(open(tmp_path / "out" / "results.json"))
    assert len(list((tmp_path / "out").glob("epoch_*.pth"))) == 2
    assert "model/usu_corn/1.6cm" in res["test"] and "all_vegetation/ewis1/3.0cm" in res["baseline"] and len(res["test_per_epoch"]) == 2


def test_weed_crops_contain_the_weed(tmp_path):
    T = _train_module()
    bands = np.zeros((5, 1000, 1000), np.float16)
    label = np.zeros((1000, 1000), np.uint8)
    label[900:903, 100:103] = 1  # one small weed far from the centre
    np.savez_compressed(tmp_path / "a.npz", bands=bands, label=label)
    ds = T.Crops(str(tmp_path), [dict(path="a.npz", gsd_m=0.01)], size=128, gsd_range=(0.01, 0.01), weed_crops=1.0)
    assert all((ds[0][1] == 1).any() for _ in range(20))


def test_fewshot_runs_and_reports_precision_recall(tmp_path):
    """Tiny fake site: 0 and 2 shots, 2 fine-tune steps on CPU; results carry IoU, precision, recall, per-weed scores."""
    import argparse
    import csv
    import importlib.util
    import json
    import torch
    T = _train_module()
    rng = np.random.default_rng(0)
    rows = []
    for i, grp in enumerate(["A"] * 3 + ["B"] * 2):
        bands = np.full((5, 96, 96), np.nan, np.float16)
        bands[:3] = rng.uniform(0, 1, (3, 96, 96))
        label = (rng.uniform(size=(96, 96)) < 0.05).astype(np.uint8)
        np.savez_compressed(tmp_path / f"{i}.npz", bands=bands, label=label)
        rows.append(dict(source="camelina", id=f"x/{i}", group=grp, split="test", gsd_m=0.01, path=f"{i}.npz"))
    with open(tmp_path / "index.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    torch.save({"model": T.UNet(pretrained=False).state_dict()}, tmp_path / "base.pth")
    spec = importlib.util.spec_from_file_location("fewshot_weeds", "scripts/agri/fewshot_weeds.py")
    F = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(F)
    a = argparse.Namespace(ckpt=str(tmp_path / "base.pth"), data=str(tmp_path), out=str(tmp_path / "out"),
                           train_group="A", test_group="B", shots="0,2", seeds=1, steps=2, batch=2, size=64,
                           lr=1e-3, weed_weight=3.0, weed_crops=0.5, workers=0)
    F.main(a)
    res = json.load(open(tmp_path / "out" / "results.json"))
    assert [r["shots"] for r in res] == [0, 2]
    k = "model/camelina/1.6cm"
    assert all(0 <= res[1][k + s] <= 1 for s in ("", "/precision", "/recall", "/weed_recall", "/weed_precision"))
    assert "all_vegetation/camelina/1.6cm/recall" in res[0]


def test_weed_counts_per_plant():
    T = _train_module()
    lab = np.zeros((20, 20), np.uint8)
    lab[2:4, 2:4] = 1      # weed 1: found
    lab[10:12, 10:12] = 1  # weed 2: missed
    pred = np.zeros_like(lab)
    pred[3, 3] = 1         # touches weed 1
    pred[16:18, 2:4] = 1   # false spot
    assert T.weed_counts(pred, lab).tolist() == [2, 1, 2, 1]
