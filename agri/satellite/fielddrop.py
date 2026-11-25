"""Whole-field sudden drops: hail, storm or flood swaths that cover the entire field.

The pixel tests compare a zone with the rest of the same field, so they cannot see damage that covers the whole
field (a hail swath can be 10-15 km wide). Two field-level tests on the field's median NDVI fill that gap:

1. Neighbours (`neighbour_drop`): the field's change between two clear images is compared with the change of
   same-crop-type fields nearby (within `radius_km`) between the SAME two images. Swaths are long but narrow, so most
   reference fields are untouched. Reference fields can be any outlines in the area, not only customers' fields:
   Sentinel-2 and the outlines are free, so the watch should include every field around.
2. Own history (`history_drop`): the field's change is compared with how this field normally changes at this time
   of year, from past seasons with the same crop type (winter / summer). Works even when the whole area was hit.

A drop counts only if the field was 'active' (growing / at peak, not ripening) at the earlier image, and only if it
is still there on the next clear image (haze the cloud mask missed recovers on the next image; hail damage does
not). Without a next image within `confirm_days`, it counts only if neither image had cloud near the field.
Crops that are cut several times a year (alfalfa, hay, grass) are skipped: a cut looks exactly like a drop.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

from .phenology import crop_group, stages

CUT_CROPS = re.compile(r"alfalfa|lucern|hay|grass|pasture|clover|trifoi|fân|fan\b|pajist|pajiș|pajiş", re.I)


@dataclass
class DropParams:
    min_own_drop: float = -0.08     # the field's own median NDVI must fall at least this much
    min_rel_drop: float = -0.10     # ... and this much more than expected (neighbours / own history)
    z_neigh: float = -2.5           # robust z against the neighbours' changes
    z_hist: float = -3.0            # robust z against the field's past changes at this time of year
    spread_floor: float = 0.04      # smallest spread used for z (image-to-image noise of a field median)
    radius_km: float = 50.0
    min_refs: int = 6
    max_gap_days: int = 20
    confirm_days: int = 25
    persist: float = -0.06          # next image still at least this much below the image before the drop
    doy_window: int = 15            # past changes within +- this many days of the year
    min_past_pairs: int = 3
    swath_km: float = 25.0          # fields dropping on the same date within this distance form one event


@dataclass
class Point:
    day: date
    ndvi: float
    stage: str
    cloudy: bool


def series(obs, season: tuple[date, date], active_min: float = 0.3, ripening_drop: float = 0.10) -> list[Point]:
    """Clear dates of one season -> (day, median NDVI, stage, cloud near). `obs` items need .day, .med, .cloudy."""
    o = [x for x in obs if season[0] <= x.day <= season[1]]
    st = stages([x.day for x in o], [x.med["ndvi"] for x in o], active_min, ripening_drop)
    return [Point(x.day, float(x.med["ndvi"]), s, bool(x.cloudy)) for x, s in zip(o, st)]


def group_of(pts: list[Point]) -> str:
    return crop_group([q.day for q in pts], [q.ndvi for q in pts])


def past_series(obs, season: tuple[date, date], years: range, group: str, **kw) -> list[list[Point]]:
    """The same season window in past years, kept only where the crop type (winter/summer) matches this season."""
    out = []
    if group == "unknown":
        return out
    for y in years:
        if y == season[0].year:
            continue
        try:
            win = (season[0].replace(year=y), season[1].replace(year=y + season[1].year - season[0].year))
        except ValueError:  # 29 February
            continue
        pts = series(obs, win, **kw)
        if len(pts) >= 4 and group_of(pts) == group:
            out.append(pts)
    return out


def field_entry(field, pts: list[Point]) -> dict:
    lon0, lat0, lon1, lat1 = field.lonlat_bounds
    return dict(points=pts, group=group_of(pts), crop=field.crop, centre=((lon0 + lon1) / 2, (lat0 + lat1) / 2))


def _robust(v: np.ndarray, floor: float) -> tuple[float, float]:
    med = float(np.median(v))
    return med, max(1.4826 * float(np.median(np.abs(v - med))), floor)


def _pairs(pts: list[Point], max_gap: int):
    """Consecutive clear images where the field was active at the first one."""
    for i in range(1, len(pts)):
        a, b = pts[i - 1], pts[i]
        if a.stage == "active" and 0 < (b.day - a.day).days <= max_gap:
            yield i, a, b


def _confirmed(pts: list[Point], i: int, p: DropParams) -> tuple[bool, str]:
    a, b = pts[i - 1], pts[i]
    nxt = [q for q in pts[i + 1:] if (q.day - b.day).days <= p.confirm_days]
    if nxt:
        ok = nxt[0].ndvi - a.ndvi < p.persist
        return ok, f"still low on {nxt[0].day}" if ok else f"recovered on {nxt[0].day}"
    ok = not (a.cloudy or b.cloudy)
    return ok, "no later image yet; no cloud near the field" if ok else "no later image yet and cloud nearby"


def history_drop(pts: list[Point], past: list[list[Point]], p: DropParams) -> list[dict]:
    """Test 2: drop far outside this field's own past changes at the same time of year (same crop type only)."""
    hist = []  # (mid day-of-year, rate per day)
    for ps in past:
        for _, a, b in _pairs(ps, p.max_gap_days):
            gap = (b.day - a.day).days
            mid = (a.day + timedelta(days=gap / 2)).timetuple().tm_yday
            hist.append((mid, (b.ndvi - a.ndvi) / gap))
    if not hist:
        return []
    hist_a = np.array(hist)
    out = []
    for i, a, b in _pairs(pts, p.max_gap_days):
        gap = (b.day - a.day).days
        d = b.ndvi - a.ndvi
        if d >= p.min_own_drop:
            continue
        mid = (a.day + timedelta(days=gap / 2)).timetuple().tm_yday
        near = hist_a[np.abs(hist_a[:, 0] - mid) <= p.doy_window, 1]
        if near.size < p.min_past_pairs:
            continue
        med, sd = _robust(near * gap, p.spread_floor)
        z = (d - med) / sd
        if d - med < p.min_rel_drop and z < p.z_hist:
            ok, why = _confirmed(pts, i, p)
            if ok:
                out.append(dict(test="history", day_before=a.day, day=b.day, change=round(d, 3),
                                expected=round(med, 3), z=round(z, 1), n_ref=int(near.size), confirm=why))
    return out


def _km(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot((a[0] - b[0]) * 111.32 * math.cos(math.radians((a[1] + b[1]) / 2)), (a[1] - b[1]) * 110.57)


def neighbour_drop(fields: dict[str, dict], p: DropParams, targets: set[str] | None = None) -> list[dict]:
    """Test 1. fields: id -> dict(points=[Point], group=str, crop=str, centre=(lon, lat)). Reference fields may be
    included and left out of `targets` (they are used for comparison only)."""
    by_day = {fid: {q.day: q for q in f["points"]} for fid, f in fields.items()}
    out = []
    for fid, f in fields.items():
        if targets is not None and fid not in targets:
            continue
        if CUT_CROPS.search(f.get("crop") or "") or f["group"] == "unknown":
            continue
        refs = [j for j, g in fields.items() if j != fid and g["group"] == f["group"]
                and not CUT_CROPS.search(g.get("crop") or "") and _km(f["centre"], g["centre"]) <= p.radius_km]
        pts = f["points"]
        for i, a, b in _pairs(pts, p.max_gap_days):
            d = b.ndvi - a.ndvi
            if d >= p.min_own_drop:
                continue
            rd = []
            for j in refs:
                qa, qb = by_day[j].get(a.day), by_day[j].get(b.day)
                if qa is not None and qb is not None and qa.stage in ("active", "ripening"):
                    rd.append(qb.ndvi - qa.ndvi)
            if len(rd) < p.min_refs:
                continue
            med, sd = _robust(np.array(rd), p.spread_floor)
            z = (d - med) / sd
            if d - med < p.min_rel_drop and z < p.z_neigh:
                ok, why = _confirmed(pts, i, p)
                if ok:
                    out.append(dict(field=fid, test="neighbours", day_before=a.day, day=b.day, change=round(d, 3),
                                    expected=round(med, 3), z=round(z, 1), n_ref=len(rd), confirm=why))
    return out


TEXT = ("Whole field dropped suddenly between {d0} and {d1} (NDVI {chg:+.2f}; {why}): hail, storm-flattened crop, "
        "flooding or spray damage, or an early harvest / cut. Fly the whole field.")


def run(fields: dict[str, dict], past: dict[str, list[list[Point]]], p: DropParams | None = None,
        targets: set[str] | None = None) -> list[dict]:
    """Both tests, merged per field and date, then grouped into events (same date, fields within `swath_km`)."""
    p = p or DropParams()
    hits = neighbour_drop(fields, p, targets)
    for fid, f in fields.items():
        if (targets is not None and fid not in targets) or CUT_CROPS.search(f.get("crop") or ""):
            continue
        for h in history_drop(f["points"], past.get(fid, []), p):
            hits.append(dict(field=fid, **h))
    merged: dict[tuple[str, date], dict] = {}
    for h in hits:
        k = (h["field"], h["day"])
        m = merged.setdefault(k, dict(field=h["field"], day_before=h["day_before"], day=h["day"], change=h["change"],
                                      tests={}, confirm=h["confirm"]))
        m["tests"][h["test"]] = dict(expected=h["expected"], z=h["z"], n_ref=h["n_ref"])
    drops = sorted(merged.values(), key=lambda m: (m["day"], m["field"]))
    # events: chain fields that dropped on the same date and lie within swath_km of each other
    ev = 0
    for day in sorted({m["day"] for m in drops}):
        same = [m for m in drops if m["day"] == day]
        for m in same:
            m.setdefault("event", None)
        for m in same:
            if m["event"] is None:
                ev += 1
                stack, m["event"] = [m], ev
                while stack:
                    c = stack.pop()
                    for o in same:
                        if o["event"] is None and _km(fields[c["field"]]["centre"], fields[o["field"]]["centre"]) <= p.swath_km:
                            o["event"] = ev
                            stack.append(o)
    for m in drops:
        n = sum(o["event"] == m["event"] for o in drops)
        why = " and ".join({"neighbours": "much more than nearby fields of the same crop type",
                            "history": "far outside this field's usual change at this time of year"}[t] for t in m["tests"])
        m["text"] = TEXT.format(d0=m["day_before"], d1=m["day"], chg=m["change"], why=why)
        if n > 1:
            m["text"] += f" {n} watched fields dropped on the same image: likely one storm swath."
        m["event_fields"] = n
    return drops
