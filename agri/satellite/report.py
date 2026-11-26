"""Outputs: alerts.geojson, flights.kml (DJI Pilot 2 area import), timeline.csv, PNG maps, report.md."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from xml.sax.saxutils import escape

import cv2
import numpy as np
from pyproj import Transformer

from .fields import Grid

ATTRIBUTION = "Contains modified Copernicus Sentinel data {years}."


def mask_polygons(mask: np.ndarray, grid: Grid, grow_m: float = 0.0) -> list[list[tuple[float, float]]]:
    """Outer outlines of a pixel mask as lon/lat rings (pixel edges, optionally grown by grow_m)."""
    up = 4  # trace on a 4x upsampled mask so the outline follows pixel edges, not pixel centres
    m = cv2.resize(mask.astype(np.uint8), None, fx=up, fy=up, interpolation=cv2.INTER_NEAREST)
    g = int(round(grow_m / grid.res * up))
    off = g + 1  # pad so a grown zone at the window edge is not cut off
    m = cv2.copyMakeBorder(m, off, off, off, off, cv2.BORDER_CONSTANT, value=0)
    if g > 0:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1, 2 * g + 1)))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    tr = Transformer.from_crs(grid.epsg, 4326, always_xy=True)
    rings = []
    for c in cnts:
        c = cv2.approxPolyDP(c, 1.0, True)[:, 0, :].astype(float)
        if len(c) < 3:
            continue
        col = (c[:, 0] - off + 0.5) / up
        row = (c[:, 1] - off + 0.5) / up
        x, y = grid.to_map(col, row)
        lon, lat = tr.transform(x, y)
        ring = [(round(a, 7), round(b, 7)) for a, b in zip(lon, lat)]
        ring.append(ring[0])
        rings.append(ring)
    return rings


def write_geojson(results: list[dict], neighbours: list[dict], path: Path, flight_buffer_m: float) -> None:
    feats = []
    for r in results:
        grid = r["fd"].grid
        for i, a in enumerate(r["alerts"], 1):
            props = dict(kind="alert", alert=f"{r['field'].id}-A{i:02d}", field=r["field"].id, alert_date=str(a["alert_day"]),
                         first_seen=str(a["first_seen"]), last_seen=str(a["last_seen"]), times_seen=a["times_seen"],
                         area_ha=a["area_ha"], cause=a["cause"], cause_text=a["cause_text"], **a["stats"])
            for ring in mask_polygons(a["mask"], grid):
                feats.append(dict(type="Feature", properties=props, geometry=dict(type="Polygon", coordinates=[ring])))
            for ring in mask_polygons(a["mask"], grid, flight_buffer_m):
                feats.append(dict(type="Feature", properties=dict(kind="flight_area", alert=props["alert"]),
                                  geometry=dict(type="Polygon", coordinates=[ring])))
        for j, k in enumerate(r["known_zones"], 1):
            for ring in mask_polygons(k["mask"], grid):
                feats.append(dict(type="Feature", properties=dict(kind="known_weak_zone", field=r["field"].id,
                                  zone=f"{r['field'].id}-K{j:02d}", area_ha=k["area_ha"], mean_hist_z=k["mean_hist_z"]),
                                  geometry=dict(type="Polygon", coordinates=[ring])))
    for n in neighbours:
        feats.append(dict(type="Feature", properties=dict(kind="field_alert", field=n["field"], dates=n["days"], text=n["text"]),
                          geometry=None))
    path.write_text(json.dumps(dict(type="FeatureCollection", features=feats), indent=1), encoding="utf-8")


def write_kml(results: list[dict], path: Path, flight_buffer_m: float) -> None:
    """One polygon per alert, grown by the flight buffer. DJI Pilot 2: Route > Create > Import KML/KMZ (area route)."""
    marks = []
    for r in results:
        for i, a in enumerate(r["alerts"], 1):
            name = f"{r['field'].id}-A{i:02d} {a['alert_day']} {a['area_ha']} ha"
            for ring in mask_polygons(a["mask"], r["fd"].grid, flight_buffer_m):
                coords = " ".join(f"{x},{y},0" for x, y in ring)
                marks.append(f"<Placemark><name>{escape(name)}</name><description>{escape(a['cause_text'])}</description>"
                             f"<Polygon><outerBoundaryIs><LinearRing><coordinates>{coords}</coordinates>"
                             f"</LinearRing></outerBoundaryIs></Polygon></Placemark>")
    path.write_text('<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
                    "<name>Drone check areas</name>" + "".join(marks) + "</Document></kml>\n", encoding="utf-8")


def write_timeline(results: list[dict], path: Path) -> None:
    rows = [row for r in results for row in r["timeline"]]
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _outline(img: np.ndarray, mask: np.ndarray, color, scale: int) -> None:
    m = cv2.resize(mask.astype(np.uint8), None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cnts, -1, color, 2)


def _rgb(o, scale: int) -> np.ndarray:
    if o.rgb is None:
        v = np.nan_to_num(o.idx["ndvi"], nan=0)
        img = np.dstack([v * 0, v * 255, v * 0]).astype(np.uint8)
    else:
        img = np.clip(o.rgb.astype(float) * 1.6, 0, 255).astype(np.uint8)
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)


def alert_png(r: dict, a: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd, obs = r["fd"], r["obs"]
    o = next(x for x in obs if x.day == a["alert_day"])
    scale = max(1, int(round(400 / max(fd.grid.width, fd.grid.height))))
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.6), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.5]))
    rgb = _rgb(o, scale)
    _outline(rgb, fd.full_mask, (255, 255, 255), scale)
    _outline(rgb, a["mask"], (255, 0, 255), scale)
    ax[0].imshow(rgb); ax[0].set_title(f"True colour {o.day}")
    nd = np.where(fd.full_mask, o.idx["ndvi"], np.nan)
    im = ax[1].imshow(nd, cmap="RdYlGn", vmin=max(0.0, np.nanpercentile(nd, 2) - 0.05), vmax=min(1.0, np.nanpercentile(nd, 98) + 0.02))
    ax[1].contour(a["mask"], levels=[0.5], colors="magenta", linewidths=1.2)
    ax[1].set_title("NDVI"); fig.colorbar(im, ax=ax[1], fraction=0.046)
    from .anomaly import robust_z
    z, _, _ = robust_z(o.idx[a["primary"]], o.valid, 0.02)
    im = ax[2].imshow(z, cmap="RdBu", vmin=-4, vmax=4)
    ax[2].contour(a["mask"], levels=[0.5], colors="black", linewidths=1.2)
    ax[2].set_title(f"{a['primary'].upper()} z vs rest of field"); fig.colorbar(im, ax=ax[2], fraction=0.046)
    for k in range(3):
        ax[k].set_xticks([]); ax[k].set_yticks([])
    days = [x.day for x in obs]
    fmed = [x.med["ndvi"] for x in obs]
    zone = [float(np.nanmean(np.where(a["union_mask"] & x.valid, x.idx["ndvi"], np.nan))) if (a["union_mask"] & x.valid).any() else np.nan for x in obs]
    ax[3].plot(days, fmed, "o-", color="green", label="field median NDVI", ms=3)
    ax[3].plot(days, zone, "o-", color="magenta", label="zone mean NDVI", ms=3)
    ax[3].axvline(a["alert_day"], color="gray", ls="--", lw=1)
    ax[3].set_ylim(0, 1); ax[3].legend(loc="lower center", fontsize=8); ax[3].grid(alpha=.3)
    ax[3].set_title("Season curve (clear dates)")
    fig.autofmt_xdate()
    fig.suptitle(f"{r['field'].id} alert {a['alert_day']}: {a['area_ha']} ha, {a['cause']}", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def field_png(r: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd, obs = r["fd"], r["obs"]
    if not obs:
        return
    act = [o for o in obs if o.stage == "active"] or obs
    o = max(act, key=lambda x: x.med["ndvi"])
    scale = max(1, int(round(500 / max(fd.grid.width, fd.grid.height))))
    rgb = _rgb(o, scale)
    _outline(rgb, fd.full_mask, (255, 255, 255), scale)
    for k in r["known_zones"]:
        _outline(rgb, k["mask"], (0, 200, 255), scale)
    for a in r["alerts"]:
        _outline(rgb, a["union_mask"], (255, 0, 255), scale)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw=dict(width_ratios=[1, 1.4]))
    ax[0].imshow(rgb); ax[0].set_xticks([]); ax[0].set_yticks([])
    ax[0].set_title(f"{o.day} (greenest clear date): magenta = alert zones, cyan = weak every year", fontsize=9)
    days = [x.day for x in obs]
    for k, c in (("ndvi", "green"), ("ndre", "darkorange"), ("ndmi", "royalblue")):
        ax[1].plot(days, [x.med[k] for x in obs], "o-", ms=3, color=c, label=k.upper())
    for a in r["alerts"]:
        ax[1].axvline(a["alert_day"], color="magenta", lw=1, ls="--")
    ax[1].set_ylim(-0.2, 1); ax[1].grid(alpha=.3); ax[1].legend(fontsize=8)
    ax[1].set_title(f"Field medians ({r['group']} crop guess)")
    fig.autofmt_xdate(); fig.suptitle(f"{r['field'].id}: {r['field'].name}", fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=90); plt.close(fig)


def write_markdown(results: list[dict], neighbours: list[dict], path: Path, season: tuple, hist_years: str, years: str,
                   drops: list[dict] | None = None) -> None:
    L = [f"# Satellite crop watch: {season[0]} to {season[1]}", "",
         f"History used for 'new this year': {hist_years or 'none'}. Alerts are zones flagged on 2 clear images "
         "(or one very large sudden drop). Causes are hints for the drone visit, not a diagnosis.", ""]
    L += ["| Field | Area (ha) | Crop guess | History years (same crop type) | Clear dates | Alerts | Single-date flags | Zones weak every year |",
          "|---|---|---|---|---|---|---|---|"]
    for r in results:
        hy = ", ".join(str(y) for y in r.get("history_years", [])) or "none"
        L.append(f"| {r['field'].id} | {r['area_ha']} | {r['group']} | {hy} | {len(r['obs'])} | {len(r['alerts'])} | "
                 f"{r['unconfirmed']} | {len(r['known_zones'])} |")
    for r in results:
        L += ["", f"## {r['field'].id}: {r['field'].name}", "", f"![overview]({r['field'].id}_overview.png)", ""]
        if r.get("notes"):
            L += [f"> Note: {n}" for n in r["notes"][:3]] + [""]
        if not r["alerts"]:
            L.append("No confirmed alerts.")
            continue
        L += ["| Alert | Date | First seen | Area (ha) | Seen on | Cause hint |", "|---|---|---|---|---|---|"]
        for i, a in enumerate(r["alerts"], 1):
            aid = f"{r['field'].id}-A{i:02d}"
            L.append(f"| [{aid}]({aid}.png) | {a['alert_day']} | {a['first_seen']} | {a['area_ha']} | "
                     f"{a['times_seen']} images | {a['cause_text']} |")
    if neighbours:
        L += ["", "## Whole fields below their neighbours", ""]
        L += [f"- {n['field']}: {', '.join(n['days'])}. {n['text']}" for n in neighbours]
    L += drop_markdown(drops or [])
    L += ["", "---", ATTRIBUTION.format(years=years)]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def _drop_id(d: dict) -> str:
    return f"{d['field']}-D{d['day'].strftime('%m%d')}"


def drop_markdown(drops: list[dict]) -> list[str]:
    if not drops:
        return []
    L = ["", "## Whole-field sudden drops", "",
         "The whole field fell at once (a zone test cannot see this). Tests: *neighbours* = much more than nearby "
         "fields of the same crop type between the same two images; *history* = far outside this field's usual change "
         "at this time of year in past seasons.", "",
         "| Drop | Images | NDVI change | Expected | Tests | Event | Note |", "|---|---|---|---|---|---|---|"]
    for d in drops:
        exp = ", ".join(f"{t} {v['expected']:+.2f} (z {v['z']}, n={v['n_ref']})" for t, v in d["tests"].items())
        L.append(f"| {_drop_id(d)} | {d['day_before']} → {d['day']} | {d['change']:+.2f} | {exp} | "
                 f"{', '.join(d['tests'])} | E{d['event']} ({d['event_fields']} fields) | {d['confirm']} |")
    return L


def write_all(results: list[dict], neighbours: list[dict], out: Path, season: tuple, hist_years: str, flight_buffer_m: float,
              drops: list[dict] | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    drops = drops or []
    years = f"{season[0].year}" if season[0].year == season[1].year else f"{season[0].year}-{season[1].year}"
    if hist_years:
        years = f"{hist_years.split('-')[0]}-{season[1].year}"
    write_geojson(results, neighbours, out / "alerts.geojson", flight_buffer_m)
    write_kml(results, out / "flights.kml", flight_buffer_m)
    if drops:  # whole-field drops: the field outline is the flight area
        fields = {r["field"].id: r["field"] for r in results}
        gj = json.loads((out / "alerts.geojson").read_text(encoding="utf-8"))
        marks = []
        for d in drops:
            f = fields[d["field"]]
            props = dict(kind="field_drop", alert=_drop_id(d), field=d["field"], date_before=str(d["day_before"]),
                         alert_date=str(d["day"]), ndvi_change=d["change"], tests=",".join(d["tests"]),
                         event=d["event"], event_fields=d["event_fields"], cause="sudden_field", cause_text=d["text"])
            gj["features"].append(dict(type="Feature", properties=props,
                                       geometry=dict(type="Polygon", coordinates=[[list(p) for p in r] for r in f.rings])))
            coords = " ".join(f"{x},{y},0" for x, y in f.rings[0])
            marks.append(f"<Placemark><name>{escape(_drop_id(d))} {d['day']} whole field</name>"
                         f"<description>{escape(d['text'])}</description><Polygon><outerBoundaryIs><LinearRing>"
                         f"<coordinates>{coords}</coordinates></LinearRing></outerBoundaryIs></Polygon></Placemark>")
        (out / "alerts.geojson").write_text(json.dumps(gj, indent=1), encoding="utf-8")
        kml = (out / "flights.kml").read_text(encoding="utf-8")
        (out / "flights.kml").write_text(kml.replace("</Document>", "".join(marks) + "</Document>", 1), encoding="utf-8")
    write_timeline(results, out / "timeline.csv")
    for r in results:
        field_png(r, out / f"{r['field'].id}_overview.png")
        for i, a in enumerate(r["alerts"], 1):
            alert_png(r, a, out / f"{r['field'].id}-A{i:02d}.png")
    write_markdown(results, neighbours, out / "report.md", season, hist_years, years, drops)
