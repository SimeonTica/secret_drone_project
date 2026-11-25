"""Synthetic tests for the whole-field drop tests (neighbours, own history)."""
from datetime import date, timedelta

import numpy as np

from agri.satellite import fielddrop as fdp
from agri.satellite.fielddrop import DropParams, Point

RNG = np.random.default_rng(1)
P = DropParams()
DAYS = [date(2023, 4, 1) + timedelta(days=5 * i) for i in range(37)]  # 1 Apr .. 30 Sep, every 5 days


def summer_curve(d: date) -> float:
    """Bare until mid May, green-up to 0.85 by early July, plateau, decline from late August."""
    doy = d.timetuple().tm_yday
    if doy < 135:
        return 0.18
    if doy < 185:
        return 0.18 + 0.67 * (doy - 135) / 50
    if doy < 235:
        return 0.85
    return max(0.25, 0.85 - 0.012 * (doy - 235))


def make(year=2023, hit: date | None = None, drop=0.25, once=False, noise=0.01, cloudy=False):
    pts = []
    for d0 in DAYS:
        d = d0.replace(year=year)
        v = summer_curve(d) + RNG.normal(0, noise)
        if hit is not None and d > hit and (not once or d == min(x.replace(year=year) for x in DAYS if x.replace(year=year) > hit)):
            v -= drop
        pts.append(dict(day=d, ndvi=v))
    from agri.satellite.phenology import stages
    st = stages([q["day"] for q in pts], [q["ndvi"] for q in pts])
    return [Point(q["day"], q["ndvi"], s, cloudy) for q, s in zip(pts, st)]


def region(n=20, hit_ids=(), hit=date(2023, 7, 20), **kw):
    fields = {}
    for i in range(n):
        fid = f"F{i:02d}"
        pts = make(hit=hit if fid in hit_ids else None, **kw) if fid in hit_ids else make()
        fields[fid] = dict(points=pts, group=fdp.group_of(pts), crop="Corn",
                           centre=(27.0 + 0.02 * (i % 5), 44.3 + 0.02 * (i // 5)))
    return fields


def test_curve_is_summer_crop():
    assert fdp.group_of(make()) == "summer"


def test_neighbour_test_finds_hailed_fields_only():
    f = region(hit_ids={"F03", "F04"})
    hits = fdp.neighbour_drop(f, P)
    assert {h["field"] for h in hits} == {"F03", "F04"}
    assert all(h["day"] == date(2023, 7, 25) for h in hits)


def test_haze_on_one_image_is_not_a_drop():
    f = region(hit_ids={"F05"}, once=True)
    assert fdp.neighbour_drop(f, P) == []


def test_cut_crops_are_skipped():
    f = region(hit_ids={"F03"})
    f["F03"]["crop"] = "Alfalfa"
    assert fdp.neighbour_drop(f, P) == []


def test_whole_region_hit_is_missed_by_neighbours_but_found_by_history():
    ids = {f"F{i:02d}" for i in range(20)}
    f = region(hit_ids=ids)
    assert fdp.neighbour_drop(f, P) == []
    past = [make(year=y) for y in (2019, 2020, 2021, 2022)]
    h = fdp.history_drop(f["F00"]["points"], past, P)
    assert len(h) == 1 and h[0]["day"] == date(2023, 7, 25)


def test_history_ignores_normal_season_decline():
    past = [make(year=y) for y in (2019, 2020, 2021, 2022)]
    assert fdp.history_drop(make(), past, P) == []


def test_run_merges_tests_and_groups_events():
    f = region(hit_ids={"F03", "F04"})
    past = {fid: [make(year=y) for y in (2020, 2021, 2022)] for fid in f}
    drops = fdp.run(f, past)
    assert {d["field"] for d in drops} == {"F03", "F04"}
    assert all(set(d["tests"]) == {"neighbours", "history"} for d in drops)
    assert len({d["event"] for d in drops}) == 1 and drops[0]["event_fields"] == 2


def test_reference_fields_are_not_reported():
    f = region(hit_ids={"F03", "F04"})
    drops = fdp.run(f, {}, targets={"F04", "F10"})
    assert [d["field"] for d in drops] == ["F04"]


def test_unconfirmed_drop_needs_clear_sky():
    f = region(hit_ids={"F03"})
    last = date(2023, 7, 25)  # the drop is on the newest image: nothing after it yet
    for g in f.values():
        g["points"] = [q for q in g["points"] if q.day <= last]
    assert [h["field"] for h in fdp.neighbour_drop(f, P)] == ["F03"]  # clear sky: accepted
    f["F03"]["points"] = [Point(q.day, q.ndvi, q.stage, True) for q in f["F03"]["points"]]
    assert fdp.neighbour_drop(f, P) == []  # cloud nearby: wait for the next image
