"""Compare one area of a parcel with the rest of it, on every clear Sentinel-2 date (review step of the report).

The area is either the pixels above an NDVI threshold on the greenest date of the season (e.g. irrigated circles):
   python scripts/agri/measure_area.py --fields agri/fields/lpis_280839_ialomita.geojson --season 2025-03-01:2025-09-30 --ndvi-above 0.75
or a polygon drawn in lon/lat (GeoJSON):
   python scripts/agri/measure_area.py --fields ... --season ... --zone corner.geojson
Use --below to take the pixels below the threshold instead. Earlier years are shown at their greenest date.
Needs the images in the cache (run the report first).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from agri.satellite.anomaly import Params  # noqa: E402
from agri.satellite.fetch import DEFAULT_CACHE, load_cached  # noqa: E402
from agri.satellite.fields import area_ha, load_fields, rasterize  # noqa: E402
from agri.satellite.monitor import prepare  # noqa: E402

KEYS = ("ndvi", "ndre", "ndmi")


def means(o, m):
    m = m & o.valid
    if m.sum() < 3:
        return None
    return [float(np.nanmean(o.idx[k][m])) for k in KEYS]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fields", required=True, help="parcel GeoJSON (first feature is used)")
    ap.add_argument("--season", required=True, help="START:END, e.g. 2025-03-01:2025-09-30")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--ndvi-above", type=float, help="area = pixels with NDVI above this on the greenest season date")
    g.add_argument("--zone", help="area = this polygon (GeoJSON, lon/lat)")
    ap.add_argument("--below", action="store_true", help="with --ndvi-above: take the pixels below the threshold")
    ap.add_argument("--json", action="store_true", help="print one JSON object (for the report studio)")
    ap.add_argument("--cache", default=str(DEFAULT_CACHE))
    a = ap.parse_args()

    f = load_fields(a.fields)[0]
    fd = prepare(f, load_cached(f.id, Path(a.cache)), Params())
    if fd is None or not fd.obs:
        sys.exit("no cached images for this parcel: run the report first")
    s0, s1 = (date.fromisoformat(x) for x in a.season.split(":"))
    season = [o for o in fd.obs if s0 <= o.day <= s1 and o.valid_frac > 0.8]
    peak = max(season, key=lambda o: o.med["ndvi"])
    if a.zone:
        zone = rasterize(load_fields(a.zone)[0], fd.grid) & fd.mask
        how = f"polygon {a.zone}"
    else:
        v = np.where(fd.mask & peak.valid, peak.idx["ndvi"], np.nan)
        zone = (v < a.ndvi_above) if a.below else (v > a.ndvi_above)
        how = f"NDVI {'below' if a.below else 'above'} {a.ndvi_above} on {peak.day}"
    rest = fd.mask & ~zone
    res = fd.grid.res
    if zone.sum() < 3 or rest.sum() < 3:
        sys.exit("area or rest is (almost) empty")
    rows = []
    for o in season:
        za, ra = means(o, zone), means(o, rest)
        if za and ra:
            rows.append(dict(day=str(o.day), parcel=round(o.med["ndvi"], 3), area=[round(x, 3) for x in za],
                             rest=[round(x, 3) for x in ra]))
    years = []
    for y in sorted({o.day.year for o in fd.obs} - {s1.year}):
        obs = [o for o in fd.obs if o.day.year == y and o.valid_frac > 0.8]
        if obs:
            b = max(obs, key=lambda o: o.med["ndvi"])
            za, ra = means(b, zone), means(b, rest)
            if za and ra:
                years.append(dict(year=y, day=str(b.day), area=[round(x, 3) for x in za], rest=[round(x, 3) for x in ra]))
    if a.json:
        print(json.dumps(dict(parcel=f.id, how=how, area_ha=round(area_ha(zone, res), 2), rest_ha=round(area_ha(rest, res), 2),
                              keys=KEYS, dates=rows, years=years)))
        return
    print(f"parcel {f.id}: area = {how}: {area_ha(zone, res):.1f} ha; rest of the parcel {area_ha(rest, res):.1f} ha "
          f"(15 m edge buffer excluded)")
    print("\ndate        parcel  | area  NDVI  NDRE  NDMI | rest  NDVI  NDRE  NDMI | NDVI diff")
    for r in rows:
        print(f"{r['day']}  {r['parcel']:.2f}    |       " + "  ".join(f"{x:5.2f}" for x in r["area"]) + " |       "
              + "  ".join(f"{x:5.2f}" for x in r["rest"]) + f" | {r['area'][0] - r['rest'][0]:+.2f}")
    print("\nearlier years, greenest clear date:")
    for r in years:
        print(f"{r['year']} ({r['day']}): area NDVI {r['area'][0]:.2f} NDMI {r['area'][2]:.2f} | rest NDVI {r['rest'][0]:.2f} "
              f"NDMI {r['rest'][2]:.2f} | diff {r['area'][0] - r['rest'][0]:+.2f}")

if __name__ == "__main__":
    main()
