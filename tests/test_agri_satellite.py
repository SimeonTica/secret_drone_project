"""Synthetic tests for the Sentinel-2 crop watch (no network)."""
from datetime import date, timedelta

import numpy as np
import pytest

from agri.satellite import anomaly as an
from agri.satellite.cause import guess
from agri.satellite.fields import Field, Grid, area_ha, grid_for, inner, rasterize
from agri.satellite.indices import clear_mask, cloud_nearby, norm_diff, reflectance
from agri.satellite.monitor import FieldData, Obs, neighbour_test, run_field
from agri.satellite.phenology import crop_group, stages
from agri.satellite.report import mask_polygons

RNG = np.random.default_rng(0)
P = an.Params()


def field_img(value=0.8, noise=0.02, shape=(60, 60)):
    return (value + RNG.normal(0, noise, shape)).astype(np.float32)


def test_robust_z_is_small_on_a_healthy_field():
    x = field_img()
    z, med, sd = an.robust_z(x, np.ones_like(x, bool))
    assert abs(med - 0.8) < 0.01
    assert np.mean(np.abs(z) > 3) < 0.01


def test_low_patch_is_found_and_small_one_is_not():
    x = field_img()
    x[10:16, 10:16] -= 0.2   # 36 px = 0.36 ha
    x[40:43, 40:43] -= 0.2   # 9 px = 0.09 ha, below the 0.2 ha minimum
    m = np.ones_like(x, bool)
    flag, z, _, _ = an.spatial_flag(x, m, P)
    ps = an.patches(flag, P, {"z": z})
    assert len(ps) == 1
    assert ps[0].area_ha == pytest.approx(0.36, abs=0.1)
    assert ps[0].stats["z"] < -3


def test_tiny_spread_is_not_flagged():
    # a very uniform field: 0.03 lower is many SDs but below min_abs_gap -> ignored
    x = field_img(noise=0.002)
    x[10:20, 10:20] -= 0.03
    flag, *_ = an.spatial_flag(x, np.ones_like(x, bool), P)
    assert not an.patches(flag, P)


def test_history_suppresses_zone_that_is_weak_every_year():
    x = field_img()
    x[10:20, 10:20] -= 0.2
    m = np.ones_like(x, bool)
    z, _, _ = an.robust_z(x, m)
    hist = an.history_z([z, z, z], min_obs=3)
    flag, *_ = an.spatial_flag(x, m, P, hist)
    assert not an.patches(flag, P)
    # but a new zone elsewhere still shows
    x2 = x.copy(); x2[40:50, 40:50] -= 0.2
    flag2, *_ = an.spatial_flag(x2, m, P, hist)
    ps = an.patches(flag2, P)
    assert len(ps) == 1 and ps[0].centroid_rc[0] > 40


def test_history_needs_min_observations():
    a = np.zeros((5, 5), np.float32); b = np.full((5, 5), np.nan, np.float32)
    assert np.isnan(an.history_z([a, b, b], 3)).all()
    assert np.isfinite(an.history_z([a, a, a], 3)).all()


def test_sudden_drop_and_global_drop():
    prev = field_img(0.8)
    now = prev - 0.01
    now[20:30, 20:30] -= 0.3
    m = np.ones_like(prev, bool)
    flag, rel, big = an.drop_flag(now, prev, m, P)
    assert flag[20:30, 20:30].mean() > 0.9 and big[20:30, 20:30].mean() > 0.9
    assert flag.sum() < 110
    # the whole field going down together (ripening) is not a zone
    flag2, _, _ = an.drop_flag(prev - 0.2, prev, m, P)
    assert flag2.sum() == 0


def test_elongation_stripe_vs_blob():
    r, c = np.mgrid[0:2, 0:40]
    assert an.elongation(r.ravel(), c.ravel()) > 5
    r, c = np.mgrid[0:8, 0:8]
    assert an.elongation(r.ravel(), c.ravel()) < 1.5


def test_indices_and_clear_mask():
    dn = np.array([[0, 1000 + 500]], np.uint16)
    r = reflectance(dn)
    assert np.isnan(r[0, 0]) and r[0, 1] == pytest.approx(0.05)
    assert norm_diff(np.array([0.5]), np.array([0.1]))[0] == pytest.approx(0.6667, abs=1e-3)
    scl = np.full((9, 9), 4, np.uint8); scl[4, 4] = 9
    cm = clear_mask(scl, dilate_px=1)
    assert cloud_nearby(scl) and not cloud_nearby(np.full((3, 3), 4, np.uint8))
    assert not cm[4, 4] and not cm[4, 5] and cm[0, 0]


def test_stages_and_crop_group():
    d0 = date(2024, 3, 1)
    days = [d0 + timedelta(days=10 * i) for i in range(16)]
    ndvi = [0.2, 0.25, 0.4, 0.55, 0.7, 0.8, 0.82, 0.8, 0.7, 0.6, 0.5, 0.4, 0.2, 0.18, 0.18, 0.2]
    st = stages(days, ndvi)
    assert st[0] == "bare" and st[5] == "active" and st[-1] == "harvested"
    assert crop_group(days, ndvi) == "winter"     # peak in mid-May
    late = [0.15] * 10 + [0.4, 0.6, 0.8, 0.85, 0.88, 0.8]   # peak mid-July
    assert crop_group(days, late) == "summer"


def test_rasterize_inner_area():
    # ~500 m x 500 m square near Slobozia
    lon0, lat0 = 27.60, 44.55
    dlon, dlat = 500 / (111320 * np.cos(np.radians(lat0))), 500 / 110950
    f = Field("t", "t", "unknown", [[(lon0, lat0), (lon0 + dlon, lat0), (lon0 + dlon, lat0 + dlat), (lon0, lat0 + dlat), (lon0, lat0)]])
    g = grid_for([f])
    m = rasterize(f, g)
    assert area_ha(m) == pytest.approx(25, rel=0.08)
    assert area_ha(inner(m, 20)) < area_ha(m) - 2
    rings = mask_polygons(m, g)
    assert len(rings) == 1 and rings[0][0] == rings[0][-1]
    lons = [p[0] for p in rings[0]]
    assert min(lons) == pytest.approx(lon0, abs=0.0003) and max(lons) == pytest.approx(lon0 + dlon, abs=0.0003)


def _fd(series):
    """series: list of (day, ndvi image) -> FieldData with constant NDRE/NDMI."""
    shape = series[0][1].shape
    m = np.ones(shape, bool)
    obs = []
    for d, nd in series:
        idx = {"ndvi": nd, "ndre": nd * 0.5, "ndmi": nd * 0.4}
        obs.append(Obs(d, f"S2_{d}", m.copy(), idx, None, 1.0, {k: float(np.median(v)) for k, v in idx.items()}))
    return FieldData(Field("F", "F", "unknown", [[(0, 0)]]), Grid(32635, 0, 0, shape[1], shape[0]), m, m, obs)


def test_run_field_confirms_zone_on_second_image():
    d0 = date(2024, 4, 1)
    series = []
    for i, base in enumerate([0.5, 0.6, 0.65, 0.7, 0.7]):
        x = field_img(base)
        if i >= 3:
            x[20:30, 20:30] -= 0.2
        series.append((d0 + timedelta(days=10 * i), x))
    r = run_field(_fd(series), (d0, d0 + timedelta(days=60)), {}, P)
    assert len(r["alerts"]) == 1
    a = r["alerts"][0]
    assert a["alert_day"] == series[4][0] and a["first_seen"] == series[3][0]
    assert a["area_ha"] == pytest.approx(1.0, abs=0.3)


def test_run_field_single_noisy_date_is_not_an_alert():
    d0 = date(2024, 4, 1)
    series = [(d0 + timedelta(days=10 * i), field_img(0.7)) for i in range(4)]
    series[2][1][5:15, 5:15] -= 0.15   # one-off (e.g. haze missed by the cloud mask)
    r = run_field(_fd(series), (d0, d0 + timedelta(days=40)), {}, P)
    assert r["alerts"] == [] and r["unconfirmed"] == 1


def test_cause_rules():
    base = dict(elongation=1.2, growth=1.0, last_stats={"z_ndvi": -2.5, "z_ndre": -2.0, "z_ndmi": 0.0})
    assert guess(dict(base, sudden=True))[0] == "sudden"
    assert guess(dict(base, elongation=7))[0] == "stripe"
    assert guess(dict(base, first_active=True))[0] == "emergence"
    assert guess(dict(base, last_stats={"z_ndvi": -1.2, "z_ndmi": -2.6}))[0] == "water"
    assert guess(dict(base, last_stats={"z_ndvi": -2.0, "z_ndmi": -2.0}))[0] != "water"
    assert guess(dict(base, last_stats={"z_ndvi": -0.5, "z_ndre": -2.0}))[0] == "chlorophyll"
    assert guess(dict(base, growth=2.0))[0] == "spreading"
    assert guess(base)[0] == "weak"


def test_neighbour_test():
    def res(fid, vals):
        return dict(field=Field(fid, fid, "", [[(0, 0)]]), group="summer",
                    timeline=[dict(date=f"2024-07-0{i + 1}", stage="active", median_ndvi=v) for i, v in enumerate(vals)])
    rs = [res(f"N{i}", [0.80, 0.81]) for i in range(4)] + [res("BAD", [0.55, 0.5])]
    out = neighbour_test(rs)
    assert [o["field"] for o in out] == ["BAD"]


def test_slower_growth_is_not_a_sudden_drop():
    prev = field_img(0.4)
    now = prev + 0.2
    now[20:30, 20:30] -= 0.15   # this zone still grew (+0.05), just less than the rest
    flag, _, _ = an.drop_flag(now, prev, np.ones_like(prev, bool), P)
    assert flag.sum() == 0


def test_ripening_stage_and_early_green_crop_group():
    d0 = date(2024, 3, 1)
    days = [d0 + timedelta(days=10 * i) for i in range(12)]
    ndvi = [0.7, 0.72, 0.8, 0.85, 0.88, 0.86, 0.8, 0.72, 0.6, 0.4, 0.2, 0.18]
    st = stages(days, ndvi)
    assert st[4] == "active" and st[7] == "ripening" and st[-1] == "harvested"
    assert crop_group(days, ndvi) == "winter"


def test_zone_covering_a_third_of_the_field_is_a_note_not_an_alert():
    d0 = date(2024, 5, 1)
    series = []
    for i in range(4):
        x = field_img(0.7)
        x[:, :20] -= 0.3   # a third of the field: second crop inside the outline
        series.append((d0 + timedelta(days=10 * i), x))
    r = run_field(_fd(series), (d0, d0 + timedelta(days=40)), {}, P)
    assert r["alerts"] == [] and r["notes"]
