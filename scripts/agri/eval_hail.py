"""Test the satellite watch on known hail days (NOAA SPC hail reports + USDA field boundaries).

For each area, every field is analysed for the season without history. For each event window
(the days after a hail day), it counts:
  - fields with an alert first seen in the window (any cause, and 'sudden')
  - fields with a whole-field note in the window (zone > 25 % of the field: not an alert)
  - fields flagged by the neighbour test in the window
  - the field's own median NDVI change across the hail day (last clear image before vs first after)
The control area had no hail report within ~30 km all summer, so its numbers are the false-alarm rate.

    python scripts/agri/eval_hail.py --area A=agri/fields/hail_ks2023_A.geojson --area B=... --area C=... \
        --event 2023-07-20 --event 2023-08-07 --season 2023-04-01:2023-09-30 --out outputs/agri/hail_eval_2023
"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agri.satellite.anomaly import Params  # noqa: E402
from agri.satellite.fetch import DEFAULT_CACHE, load_cached  # noqa: E402
from agri.satellite.fields import load_fields  # noqa: E402
from agri.satellite.monitor import neighbour_test, prepare, run_field  # noqa: E402


@dataclass
class _Obs:
    day: date
    med: dict


def across(obs, ev: date, max_gap: int = 15):
    """Field median NDVI just before and just after the event day (clear images only)."""
    before = [o for o in obs if ev - timedelta(days=max_gap) <= o.day <= ev]
    after = [o for o in obs if ev < o.day <= ev + timedelta(days=max_gap)]
    if not before or not after:
        return None
    b, a = before[-1], after[0]
    return dict(before=str(b.day), after=str(a.day), ndvi_before=b.med["ndvi"], ndvi_after=a.med["ndvi"],
                change=a.med["ndvi"] - b.med["ndvi"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", action="append", required=True, help="NAME=fields.geojson")
    ap.add_argument("--event", action="append", required=True, help="hail day YYYY-MM-DD")
    ap.add_argument("--window", type=int, default=16, help="days after the event that count as a hit")
    ap.add_argument("--season", required=True)
    ap.add_argument("--cache", default=str(DEFAULT_CACHE))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    p = Params()
    s0, s1 = (date.fromisoformat(x) for x in a.season.split(":"))
    events = [date.fromisoformat(e) for e in a.event]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in a.area:
        name, path = spec.split("=", 1)
        results = []
        for f in load_fields(path):
            fd = prepare(f, load_cached(f.id, Path(a.cache)), p)
            if fd is None or not fd.obs:
                continue
            r = run_field(fd, (s0, s1), {}, p, None)
            # keep only what the scoring needs: the full image stacks of hundreds of fields do not fit in memory
            results.append(dict(field=r["field"], group=r["group"], timeline=r["timeline"], notes=r["notes"],
                                area_ha=r["area_ha"],
                                alerts=[dict(first_seen=al["first_seen"], alert_day=al["alert_day"], cause=al["cause"],
                                             area_ha=al["area_ha"]) for al in r["alerts"]],
                                obs=[_Obs(o.day, dict(o.med)) for o in r["obs"]]))
            del r, fd
        nb = {n["field"]: [date.fromisoformat(d) for d in n["days"]] for n in neighbour_test(results)}
        for r in results:
            f = r["field"]
            row = dict(area=name, field=f.id, crop=f.crop, ha=r["area_ha"], clear_dates=len(r["obs"]),
                       alerts_season=len(r["alerts"]))
            in_any = set()
            for ev in events:
                w0, w1 = ev + timedelta(days=1), ev + timedelta(days=a.window)
                hit = [al for al in r["alerts"] if w0 <= al["first_seen"] <= w1 or w0 <= al["alert_day"] <= w1]
                in_any |= {id(al) for al in hit}
                notes = [n for n in r["notes"] if w0 <= date.fromisoformat(n[:10]) <= w1]
                ac = across(r["obs"], ev)
                k = ev.strftime("%m%d")
                row[f"alert_{k}"] = len(hit)
                row[f"sudden_{k}"] = sum(al["cause"] == "sudden" for al in hit)
                row[f"alert_ha_{k}"] = round(sum(al["area_ha"] for al in hit), 1)
                row[f"note_{k}"] = len(notes)
                row[f"neigh_{k}"] = int(any(w0 <= d <= w1 for d in nb.get(f.id, [])))
                row[f"dndvi_{k}"] = round(ac["change"], 3) if ac else ""
                row[f"pair_{k}"] = f"{ac['before']}>{ac['after']}" if ac else ""
            row["alerts_other_times"] = len(r["alerts"]) - len(in_any)
            rows.append(row)
        print(f"{name}: {len(results)} fields analysed")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "fields.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    lines = ["| Area | Event | Fields | Any alert in window | 'sudden' alert | Whole-field note | Neighbour flag | "
             "Any signal | Median field NDVI change | Fields with drop < -0.10 |", "|" + "---|" * 10]
    for name in dict.fromkeys(r["area"] for r in rows):
        rs = [r for r in rows if r["area"] == name]
        for ev in events:
            k = ev.strftime("%m%d")
            n = len(rs)
            pct = lambda m: f"{m} ({100 * m / n:.0f} %)"  # noqa: E731
            anyal = sum(r[f"alert_{k}"] > 0 for r in rs)
            sud = sum(r[f"sudden_{k}"] > 0 for r in rs)
            note = sum(r[f"note_{k}"] > 0 for r in rs)
            nbf = sum(r[f"neigh_{k}"] > 0 for r in rs)
            sig = sum((r[f"alert_{k}"] + r[f"note_{k}"] + r[f"neigh_{k}"]) > 0 for r in rs)
            d = np.array([r[f"dndvi_{k}"] for r in rs if r[f"dndvi_{k}"] != ""], float)
            med = f"{np.median(d):+.3f} (n={len(d)})" if len(d) else "-"
            big = f"{int((d < -0.10).sum())} of {len(d)}" if len(d) else "-"
            lines.append(f"| {name} | {ev} | {n} | {pct(anyal)} | {pct(sud)} | {pct(note)} | {pct(nbf)} | {pct(sig)} | {med} | {big} |")
        tot = sum(r["alerts_season"] for r in rs)
        oth = sum(r["alerts_other_times"] for r in rs)
        ha = sum(r["ha"] for r in rs)
        lines.append(f"| {name} | whole season | {len(rs)} | {tot} alerts, {oth} outside the windows "
                     f"(1 per {ha / max(oth, 1):.0f} ha) | | | | | | |")
    table = "\n".join(lines)
    (out / "summary.md").write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
