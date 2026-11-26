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
