"""Score the whole-field drop tests (neighbours, own history) on known hail days.

    python scripts/agri/eval_fielddrop.py --area A=agri/fields/hail_ks2023_A.geojson --area B=... --area C=... \
        --reference R1=agri/fields/hail_ks2023_R1.geojson --reference R2=... \
        --event 2023-07-20 --event 2023-08-07 --season 2023-04-01:2023-09-30 --history 2019:2022 \
        --out outputs/agri/fielddrop_eval_2023

Areas are scored; reference areas are only used as neighbours. For each area and event: fields with a whole-field
drop alert in the days after the event, by test; and all drop alerts at other times (false alarms, roughly).
"""
from __future__ import annotations

import argparse
import csv
import pickle
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agri.satellite import fielddrop  # noqa: E402
from agri.satellite.anomaly import Params  # noqa: E402
from agri.satellite.fetch import DEFAULT_CACHE, load_cached  # noqa: E402
from agri.satellite.fields import load_fields  # noqa: E402
from agri.satellite.monitor import prepare  # noqa: E402


def change_across(pts, ev: date, gap: int = 15):
    b = [q for q in pts if ev - timedelta(days=gap) <= q.day <= ev]
    a = [q for q in pts if ev < q.day <= ev + timedelta(days=gap)]
    return a[0].ndvi - b[-1].ndvi if a and b else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", action="append", required=True, help="NAME=fields.geojson (scored)")
    ap.add_argument("--reference", action="append", default=[], help="NAME=fields.geojson (neighbours only)")
    ap.add_argument("--event", action="append", required=True)
    ap.add_argument("--window", type=int, default=16)
    ap.add_argument("--season", required=True)
    ap.add_argument("--history", default="")
    ap.add_argument("--radius-km", type=float, default=50.0)
    ap.add_argument("--cache", default=str(DEFAULT_CACHE))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    p = Params()
    dp = fielddrop.DropParams(radius_km=a.radius_km)
    sk = dict(active_min=p.active_min, ripening_drop=p.ripening_drop)
    s0, s1 = (date.fromisoformat(x) for x in a.season.split(":"))
    hy = tuple(int(x) for x in a.history.split(":")) if a.history else None
    events = [date.fromisoformat(e) for e in a.event]
    entries, past, area_of, ha_of, targets = {}, {}, {}, {}, set()
    for spec, scored in [(s, True) for s in a.area] + [(s, False) for s in a.reference]:
        name, path = spec.split("=", 1)
        n = 0
        for f in load_fields(path):
            fd = prepare(f, load_cached(f.id, Path(a.cache)), p)
            if fd is None or not fd.obs:
                continue
            pts = fielddrop.series(fd.obs, (s0, s1), **sk)
            entries[f.id] = fielddrop.field_entry(f, pts)
            if hy and scored:
                past[f.id] = fielddrop.past_series(fd.obs, (s0, s1), range(hy[0], hy[1] + 1), entries[f.id]["group"], **sk)
            area_of[f.id], ha_of[f.id] = name, float(f.props.get("area_ha", 0))
            if scored:
                targets.add(f.id)
            n += 1
            del fd
        print(f"{name}: {n} fields{'' if scored else ' (reference)'}"
              + (f", median past seasons with the same crop type: {np.median([len(past[i]) for i in entries if area_of[i] == name]):.0f}"
                 if hy and scored else ""))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "series.pkl", "wb") as fh:  # per-field medians: re-score with other thresholds without re-reading images
        pickle.dump(dict(entries=entries, past=past, area_of=area_of, ha_of=ha_of, targets=targets), fh)
    drops = fielddrop.run(entries, past, dp, targets)
    with open(out / "drops.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["area", "field", "crop", "day_before", "day", "change", "tests", "event", "event_fields", "confirm"])
        for d in drops:
            w.writerow([area_of[d["field"]], d["field"], entries[d["field"]]["crop"], d["day_before"], d["day"], d["change"],
                        "+".join(d["tests"]), d["event"], d["event_fields"], d["confirm"]])
    L = ["| Area | Event | Fields | Fell > 0.10 | Drop alert (any test) | Neighbours | History | Both |", "|" + "---|" * 8]
    for name in [s.split("=", 1)[0] for s in a.area]:
        ids = [i for i in targets if area_of[i] == name]
        n = len(ids)
        pct = lambda m: f"{m} ({100 * m / max(n, 1):.0f} %)"  # noqa: E731
        in_win = set()
        for ev in events:
            w0, w1 = ev + timedelta(days=1), ev + timedelta(days=a.window)
            hit = [d for d in drops if area_of[d["field"]] == name and w0 <= d["day"] <= w1]
            in_win |= {id(d) for d in hit}
            by = lambda t: len({d["field"] for d in hit if t(d["tests"])})  # noqa: E731
            ch = [c for c in (change_across(entries[i]["points"], ev) for i in ids) if c is not None]
            fell = sum(c < -0.10 for c in ch)
            L.append(f"| {name} | {ev} | {n} | {fell} | {pct(by(lambda t: True))} | {pct(by(lambda t: 'neighbours' in t))} | "
                     f"{pct(by(lambda t: 'history' in t))} | {pct(by(lambda t: len(t) == 2))} |")
        other = [d for d in drops if area_of[d["field"]] == name and id(d) not in in_win]
        ha = sum(ha_of[i] for i in ids)
        L.append(f"| {name} | other dates | {n} | | {len(other)} alerts on {len({d['field'] for d in other})} fields "
                 f"({1000 * len(other) / max(ha, 1):.1f} per 1000 ha) | {sum('neighbours' in d['tests'] for d in other)} | "
                 f"{sum('history' in d['tests'] for d in other)} | {sum(len(d['tests']) == 2 for d in other)} |")
    table = "\n".join(L)
    (out / "summary.md").write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
