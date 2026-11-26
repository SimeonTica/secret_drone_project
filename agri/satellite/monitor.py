"""Run the satellite watch for one season: clear dates -> zones -> tracked over dates -> alerts."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field as dc_field
from datetime import date, timedelta

import numpy as np

from . import anomaly as an
from .cause import guess
from .fields import Field, Grid, area_ha, inner, rasterize
from .indices import clear_mask, cloud_nearby, compute
from .phenology import crop_group, stages

INDICES = ("ndvi", "ndre", "ndmi")


@dataclass
class Obs:
    day: date
    item: str
    valid: np.ndarray
    idx: dict
    rgb: np.ndarray | None
    valid_frac: float
    med: dict
    stage: str = ""
    cloudy: bool = False   # cloud/shadow somewhere in the field window


@dataclass
class FieldData:
    field: Field
    grid: Grid
    mask: np.ndarray          # inner (buffered) field mask
    full_mask: np.ndarray     # whole outline, for pictures
    obs: list[Obs]


def prepare(field: Field, recs: list[dict], p: an.Params) -> FieldData | None:
    """Cached scenes -> clear observations (one per day) of the buffered field."""
    if not recs:
        return None
    grids = Counter(tuple(sorted(r["meta"]["grid"].items())) for r in recs)
    gkey = grids.most_common(1)[0][0]
    grid = Grid.from_dict(dict(gkey))
    full = rasterize(field, grid)
    mask = inner(full, p.buffer_m, grid.res)
    n_mask = int(mask.sum())
    if n_mask < 2 * p.min_px:
        return FieldData(field, grid, mask, full, [])
    by_day: dict[date, Obs] = {}
    for r in recs:
        if tuple(sorted(r["meta"]["grid"].items())) != gkey:
            continue
        valid = mask & clear_mask(r["scl"]) & (r["red"] > 0)
        frac = float(valid.sum()) / n_mask
        if frac < p.min_valid_frac:
            continue
        idx = compute(r)
        for v in idx.values():
            v[~valid] = np.nan
            valid &= np.isfinite(v)  # a band can be NaN where another is not (tile edge)
        frac = float(valid.sum()) / n_mask
        if frac < p.min_valid_frac:
            continue
        day = date.fromisoformat(r["meta"]["datetime"][:10])
        med = {k: float(np.nanmedian(v[valid])) for k, v in idx.items()}
        o = Obs(day, r["meta"]["item"], valid, idx, r.get("rgb"), frac, med, cloudy=cloud_nearby(r["scl"]))
        if day not in by_day or frac > by_day[day].valid_frac:
            by_day[day] = o
    return FieldData(field, grid, mask, full, [by_day[d] for d in sorted(by_day)])


def history_baseline(fd: FieldData, p: an.Params) -> dict[str, np.ndarray | None]:
    """Average robust z per pixel over past clear, green dates (NDVI >= 0.4), per index."""
    out = {}
    for k in INDICES:
        stack = []
        for o in fd.obs:
            if o.med["ndvi"] < 0.4:
                continue
            z, _, _ = an.robust_z(o.idx[k], o.valid, p.mad_floor)
            stack.append(z)
        out[k] = an.history_z(stack, p.hist_min_obs)
    return out


def history_same_crop(fd: FieldData, season: tuple[date, date], years: tuple[int, int], p: an.Params) -> tuple[dict, list[int]]:
    """History baseline from past years in the same season window and with the same crop type (winter/summer) as
    this season. Crop rotation makes other years look different, which would hide or invent zones."""
    from dataclasses import replace
    d0, d1 = season[0].timetuple().tm_yday - 15, season[1].timetuple().tm_yday + 15

    def in_window(o):
        return d0 <= o.day.timetuple().tm_yday <= d1

    cur = [o for o in fd.obs if season[0] <= o.day <= season[1]]
    group = crop_group([o.day for o in cur], [o.med["ndvi"] for o in cur])
    used, past = [], []
    for y in range(years[0], years[1] + 1):
        yo = [o for o in fd.obs if o.day.year == y and in_window(o)]
        if not yo:
            continue
        if group != "unknown" and crop_group([o.day for o in yo], [o.med["ndvi"] for o in yo]) != group:
            continue
        used.append(y)
        past += yo
    return history_baseline(replace(fd, obs=past), p), used


@dataclass
class Track:
    id: int
    first_day: date
    last_day: date
    last_mask: np.ndarray
    union: np.ndarray
    first_area: float
    last_area: float
    elongation: float
    last_stats: dict
    days: list = dc_field(default_factory=list)
    sudden: bool = False
    first_active: bool = False
    confirmed_day: date | None = None

    def summary(self) -> dict:
        return dict(sudden=self.sudden, first_active=self.first_active, elongation=self.elongation,
                    growth=self.last_area / max(self.first_area, 1e-9), last_stats=self.last_stats)


def run_field(fd: FieldData, season: tuple[date, date], hist: dict, p: an.Params, weather_days: dict | None = None) -> dict:
    from .weather import storm_between
    obs = [o for o in fd.obs if season[0] <= o.day <= season[1]]
    st = stages([o.day for o in obs], [o.med["ndvi"] for o in obs], p.active_min, p.ripening_drop)
    for o, s in zip(obs, st):
        o.stage = s
    group = crop_group([o.day for o in obs], [o.med["ndvi"] for o in obs])
    timeline, tracks, alerts = [], [], []
    prev: Obs | None = None
    n_active = 0
    seen_bare = False
    notes: list[str] = []
    for o in obs:
        seen_bare |= o.stage == "bare"
        row = dict(field=fd.field.id, date=str(o.day), item=o.item, clear_pct=round(100 * o.valid_frac, 1), cloud_near=o.cloudy,
                   stage=o.stage, **{f"median_{k}": round(v, 4) for k, v in o.med.items()}, zones=0, test="")
        timeline.append(row)
        if o.stage != "active":
            prev = None
            continue
        n_active += 1
        primary = "ndre" if o.med["ndvi"] > p.ndre_switch else "ndvi"
        row["test"] = primary
        flag, z, z_new, _ = an.spatial_flag(o.idx[primary], o.valid, p, hist.get(primary))
        zs = {f"z_{k}": an.robust_z(o.idx[k], o.valid, p.mad_floor)[0] for k in INDICES}
        rel, big = None, np.zeros_like(flag)
        if prev is not None and (o.day - prev.day).days <= p.max_gap_days:
            fb, rel, big = an.drop_flag(o.idx["ndvi"], prev.idx["ndvi"], o.valid, p)
            flag = flag | fb
        layers = dict(zs, z_new=z_new, drop=rel, z_hist=hist.get("ndvi"), ndvi=o.idx["ndvi"], primary=o.idx[primary])
        ps = an.patches(flag, p, layers)
        n_watch = int(fd.mask.sum())
        big_zones = [q for q in ps if q.n_px > p.max_zone_share * n_watch]
        if big_zones and not any(n.startswith(str(o.day)) for n in notes):
            notes.append(f"{o.day}: {100 * big_zones[0].n_px / n_watch:.0f}% of the field behaves differently from the rest: "
                         "two crops or sowing dates inside the outline, or a wrong outline. Check the parcel; not sent as an alert.")
        ps = [q for q in ps if q.n_px <= p.max_zone_share * n_watch]
        row["zones"] = len(ps)
        for q in ps:
            is_big = not o.cloudy and int((big & q.mask).sum()) >= max(1, p.min_px // 2)
            best, best_ov = None, 0.0
            for t in tracks:
                if (o.day - t.last_day).days > 45:
                    continue
                ov = max(an.overlap(q.mask, t.last_mask), an.overlap(t.last_mask, q.mask))
                if ov > best_ov:
                    best, best_ov = t, ov
            if best is not None and best_ov >= p.track_overlap and best.last_day != o.day:
                t = best
                t.last_day, t.last_mask, t.last_area = o.day, q.mask, q.area_ha
                t.union |= q.mask
                t.elongation, t.last_stats = q.elongation, q.stats
                t.sudden |= is_big
            else:
                t = Track(len(tracks) + 1, o.day, o.day, q.mask, q.mask.copy(), q.area_ha, q.area_ha,
                          q.elongation, q.stats, sudden=is_big, first_active=seen_bare and n_active <= 2)
                tracks.append(t)
            t.days.append(o.day)
            if t.confirmed_day is None and (len(t.days) >= 2 or is_big):
                t.confirmed_day = o.day
                storm = None
                if weather_days is not None:
                    d0 = prev.day if (t.sudden and prev is not None) else t.first_day - timedelta(days=10)
                    storm = storm_between(weather_days, d0, o.day)
                code, text = guess(t.summary(), storm)
                alerts.append(dict(field=fd.field.id, field_name=fd.field.name, track=t, alert_day=o.day,
                                   first_seen=t.first_day, area_ha=round(q.area_ha, 2), cause=code, cause_text=text,
                                   primary=primary, stats={k: round(v, 3) for k, v in q.stats.items()
                                                          if isinstance(v, float) and np.isfinite(v)},
                                   mask=q.mask.copy(), field_median_ndvi=round(o.med["ndvi"], 3)))
        prev = o
    # refresh alerts with how the zone developed after the alert
    for a in alerts:
        t = a["track"]
        a["last_seen"], a["times_seen"], a["last_area_ha"] = t.last_day, len(t.days), round(t.last_area, 2)
        a["union_mask"] = t.union.copy()
    # zones that are weak every year (soil, slope, old drainage): not alerts, useful for zone maps
    known = []
    if hist.get("ndvi") is not None:
        weak = (hist["ndvi"] < -1.0) & fd.mask
        known = [dict(field=fd.field.id, area_ha=round(q.area_ha, 2), mean_hist_z=round(q.stats["z"], 2), mask=q.mask)
                 for q in an.patches(weak, p, {"z": hist["ndvi"]})]
    single = sum(1 for t in tracks if t.confirmed_day is None)
    return dict(field=fd.field, fd=fd, obs=obs, group=group, timeline=timeline, alerts=alerts, known_zones=known, notes=notes,
                unconfirmed=single, area_ha=round(area_ha(fd.full_mask, fd.grid.res), 1),
                watched_ha=round(area_ha(fd.mask, fd.grid.res), 1), history=hist.get("ndvi") is not None)


def neighbour_test(results: list[dict], z_thr: float = -2.0, min_fields: int = 4) -> list[dict]:
    """Test D: whole field clearly below same-crop fields nearby, on 2 consecutive common clear dates."""
    by_day: dict[str, dict[str, float]] = {}
    group = {r["field"].id: r["group"] for r in results}
    for r in results:
        for row in r["timeline"]:
            if row["stage"] == "active":
                by_day.setdefault(row["date"], {})[r["field"].id] = row["median_ndvi"]
    hits: dict[str, list[str]] = {}
    for day in sorted(by_day):
        vals = by_day[day]
        for g in ("winter", "summer"):
            ids = [i for i in vals if group[i] == g]
            if len(ids) < min_fields:
                continue
            v = np.array([vals[i] for i in ids])
            med = np.median(v)
            sd = max(1.4826 * np.median(np.abs(v - med)), 0.03)
            for i, x in zip(ids, v):
                if (x - med) / sd < z_thr:
                    hits.setdefault(i, []).append(day)
    out = []
    for fid, days in hits.items():
        if len(days) >= 2:
            out.append(dict(field=fid, days=days, text="Whole field clearly below nearby fields of the same crop type "
                                                         "(late emergence, failed sowing, drought or a different crop)."))
    return out
