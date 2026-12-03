"""Sentinel-2 crop watch, command line.

1) Download (once; cached in data/agri/s2cache):
   python scripts/agri/sat_watch.py fetch --fields agri/fields/test_fields_baragan.geojson --start 2019-03-01 --end 2024-09-30

2) Analyse one season, with earlier years as history:
   python scripts/agri/sat_watch.py analyze --fields agri/fields/test_fields_baragan.geojson \
       --season 2024-03-01:2024-09-30 --history 2019:2023 --weather --out outputs/agri/baragan_2024

Outputs: report.md, alerts.geojson, flights.kml (drone areas for DJI Pilot 2), timeline.csv, PNG maps.
"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agri.satellite import fielddrop, report  # noqa: E402
from agri.satellite.anomaly import Params  # noqa: E402
from agri.satellite.fetch import DEFAULT_CACHE, fetch, load_cached  # noqa: E402
from agri.satellite.fields import load_fields  # noqa: E402
from agri.satellite.monitor import history_same_crop, neighbour_test, prepare, run_field  # noqa: E402


def months_arg(s: str | None) -> set[int] | None:
    if not s:
        return None
    a, b = (int(x) for x in s.split("-"))
    return set(range(a, b + 1))


def cmd_fetch(a) -> None:
    fields = load_fields(a.fields)
    n = fetch(fields, a.start, a.end, Path(a.cache), max_cloud=a.max_cloud, months=months_arg(a.months), workers=a.workers)
    print(f"done: {n} scenes read")


def cmd_analyze(a) -> None:
    results, nb, drops, (s0, s1), hy, p = analyse(a)
    out = Path(a.out)
    report.write_all(results, nb, out, (s0, s1), f"{hy[0]}-{hy[1]}" if hy else "", p.flight_buffer_m, drops)
    print(f"report: {out / 'report.md'}")


def analyse(a):
    """Run the watch for a.fields over a.season; also used by field_report_pdf.py."""
    fields = load_fields(a.fields)
    p = Params()
    s0, s1 = (date.fromisoformat(x) for x in a.season.split(":"))
    hy = tuple(int(x) for x in a.history.split(":")) if a.history else None
    results = []
    fdrop_fields, fdrop_past = {}, {}
    sk = dict(active_min=p.active_min, ripening_drop=p.ripening_drop)
    for f in fields:
        recs = load_cached(f.id, Path(a.cache))
        fd = prepare(f, recs, p)
        if fd is None or not fd.obs:
            print(f"{f.id}: no clear data (fetch first?)")
            continue
        # whole-field drop tests work on the field median only (computed before run_field sets stages in place)
        pts = fielddrop.series(fd.obs, (s0, s1), **sk)
        fdrop_fields[f.id] = fielddrop.field_entry(f, pts)
        if hy:
            fdrop_past[f.id] = fielddrop.past_series(fd.obs, (s0, s1), range(hy[0], hy[1] + 1),
                                                     fdrop_fields[f.id]["group"], **sk)
        hist, used = {}, []
        if hy:
            hist, used = history_same_crop(fd, (s0, s1), hy, p)
        wd = None
        if a.weather:
            from agri.satellite.weather import daily
            lon0, lat0, lon1, lat1 = f.lonlat_bounds
            try:
                wd = daily((lat0 + lat1) / 2, (lon0 + lon1) / 2, s0, s1, Path(a.cache) / "_weather")
            except Exception as e:  # weather is a nice-to-have
                print(f"{f.id}: weather unavailable ({e})")
        r = run_field(fd, (s0, s1), hist, p, wd)
        r["history_years"] = used
        results.append(r)
        print(f"{f.id}: {r['area_ha']} ha, {len(r['obs'])} clear dates, crop guess {r['group']}, "
              f"history {used or 'none'}, {len(r['alerts'])} alerts, {r['unconfirmed']} single-date flags, "
              f"{len(r['known_zones'])} weak-every-year zones")
        for i, al in enumerate(r["alerts"], 1):
            print(f"   A{i:02d} {al['alert_day']} {al['area_ha']:>6} ha  {al['cause']:<11} seen {al['times_seen']}x")
    nb = neighbour_test(results)
    for n in nb:
        print(f"field-level: {n['field']} on {n['days']}")
    targets = set(fdrop_fields)
    if a.reference:  # extra outlines nearby, used only as neighbours for the whole-field drop test
        n_ref = 0
        for f in load_fields(a.reference):
            if f.id in fdrop_fields:
                continue
            fd = prepare(f, load_cached(f.id, Path(a.cache)), p)
            if fd is not None and fd.obs:
                fdrop_fields[f.id] = fielddrop.field_entry(f, fielddrop.series(fd.obs, (s0, s1), **sk))
                n_ref += 1
            del fd
        print(f"reference fields for the whole-field drop test: {n_ref}")
    drops = fielddrop.run(fdrop_fields, fdrop_past, targets=targets)
    for d in drops:
        print(f"whole-field drop: {d['field']} {d['day_before']} -> {d['day']} NDVI {d['change']:+.2f} "
              f"tests {', '.join(d['tests'])} (event {d['event']}, {d['event_fields']} fields)")
    return results, nb, drops, (s0, s1), hy, p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download and cache Sentinel-2 windows for the fields")
    f.add_argument("--fields", required=True)
    f.add_argument("--start", required=True)
    f.add_argument("--end", required=True)
    f.add_argument("--months", default="3-9", help="only these months each year, e.g. 3-9 (default); '' for all")
    f.add_argument("--max-cloud", type=float, default=80.0, help="tile-level cloud cover filter, %%")
    f.add_argument("--workers", type=int, default=6)
    f.add_argument("--cache", default=str(DEFAULT_CACHE))
    f.set_defaults(fn=cmd_fetch)
    z = sub.add_parser("analyze", help="find zones and write the report")
    z.add_argument("--fields", required=True)
    z.add_argument("--season", required=True, help="START:END, e.g. 2024-03-01:2024-09-30")
    z.add_argument("--history", default="", help="FIRST:LAST years for the 'new this year' test, e.g. 2019:2023")
    z.add_argument("--weather", action="store_true", help="check storms on alert dates (Open-Meteo, rounded location)")
    z.add_argument("--reference", default="", help="extra field outlines nearby (fetched too), used only as neighbours "
                                                 "for the whole-field drop test; not reported")
    z.add_argument("--out", required=True)
    z.add_argument("--cache", default=str(DEFAULT_CACHE))
    z.set_defaults(fn=cmd_analyze)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
