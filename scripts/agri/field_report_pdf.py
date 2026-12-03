"""Client-ready PDF crop-health report for one parcel, from the Sentinel-2 watch (sat_watch.py).

    python scripts/agri/field_report_pdf.py --fields parcel.geojson --reference refs.geojson \
        --season 2025-03-01:2025-09-30 --history 2022:2024 --out outputs/agri/report_x

Fetch first (sat_watch.py fetch) for the parcel and the reference parcels together.
Layout follows data/agri/report_example: cover, contents and method like the ONFARM report; per-layer pages with
layer details, histogram/legend and statistics, a zone (prescription) table and an annotations table like Pix4Dfields.
Writes report.pdf plus the exports it lists (alerts.geojson, flights.kml, zones.geojson, timeline.csv).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from pyproj import Transformer  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_RIGHT  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import mm  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether, NextPageTemplate, PageBreak,  # noqa: E402
                                PageTemplate, Paragraph, Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents  # noqa: E402

import sat_watch  # noqa: E402
from agri.satellite import report as sreport  # noqa: E402
from agri.satellite.anomaly import Params, robust_z  # noqa: E402
from agri.satellite.fetch import DEFAULT_CACHE, load_cached  # noqa: E402
from agri.satellite.fields import load_fields  # noqa: E402
from agri.satellite.monitor import prepare  # noqa: E402
from agri.satellite.phenology import crop_group  # noqa: E402

NAVY = "#131632"
ACCENT = "#2E7D4F"
GREY = "#5B6270"
LINE = "#C9CED8"
TABLE_HEAD = "#EEF1F6"
STAGE_COL = {"bare": "#E9E3D6", "active": "#E3F1E6", "ripening": "#F6ECD2", "harvested": "#ECECEC"}
ZONE_COL = ["#D7301F", "#FC8D59", "#FEE08B", "#A6D96A", "#1A9850"]
INDEX_INFO = {
    "ndvi": ("NDVI", "Normalized Difference Vegetation Index", "(B8 - B4) / (B8 + B4)", "10 m",
             "How much green, living plant cover there is. Saturates in dense canopies (above ~0.8)."),
    "ndre": ("NDRE", "Normalized Difference Red Edge index", "(B8A - B5) / (B8A + B5)", "20 m (resampled to 10 m)",
             "Chlorophyll in the leaves, linked to nitrogen status. Keeps separating dense canopies where NDVI saturates."),
    "ndmi": ("NDMI", "Normalized Difference Moisture Index", "(B8 - B11) / (B8 + B11)", "20 m (resampled to 10 m)",
             "Water held in the leaves. Falls with drought stress and as the crop dries down."),
}
CROP_TEXT = {"summer": "Summer crop (maize, sunflower or soybean type curve)",
             "winter": "Winter crop (wheat, barley or rapeseed type curve)", "unknown": "Not determined"}


# ---------------------------------------------------------------- data

def run(a) -> dict:
    ns = SimpleNamespace(fields=a.fields, season=a.season, history=a.history, weather=a.weather,
                         reference=a.reference, cache=a.cache)
    results, nb, drops, season, hy, p = sat_watch.analyse(ns)
    r = results[0]
    refs = []
    if a.reference:
        for f in load_fields(a.reference):
            fd = prepare(f, load_cached(f.id, Path(a.cache)), p)
            if fd is None or not fd.obs:
                continue
            obs = [o for o in fd.obs if season[0] <= o.day <= season[1]]
            refs.append(dict(id=f.id, days=[o.day for o in obs], ndvi=[o.med["ndvi"] for o in obs],
                             group=crop_group([o.day for o in obs], [o.med["ndvi"] for o in obs])))
            del fd
    return dict(r=r, results=results, nb=nb, drops=drops, season=season, hy=hy, p=p, refs=refs)


def lonlat(grid, col, row):
    x, y = grid.to_map(np.asarray(col, float), np.asarray(row, float))
    return Transformer.from_crs(grid.epsg, 4326, always_xy=True).transform(x, y)


def key_dates(r) -> dict:
    obs = r["obs"]
    act = [o for o in obs if o.stage == "active"] or obs
    peak = max(act, key=lambda o: o.med["ndvi"])
    emerg = next((o.day for o in obs if o.med["ndvi"] >= 0.3), None)
    harv = next((o.day for o in obs if o.stage == "harvested"), None)
    return dict(peak=peak, emergence=emerg, harvest=harv)


def zone_layer(r):
    """Stable zones: per-pixel mean NDVI over the active dates, as % deviation from the field mean.
    Class limits at +-0.5 and +-1.5 SD of the deviation (rounded to 0.5 %), so a uniform field still gets 5 zones."""
    fd = r["fd"]
    act = [o for o in r["obs"] if o.stage == "active"]
    stack = np.stack([np.where(o.valid, o.idx["ndvi"], np.nan) for o in act])
    with np.errstate(all="ignore"):
        mean = np.nanmean(stack, axis=0)
    mean[~fd.mask] = np.nan
    fm = float(np.nanmean(mean))
    dev = 100 * (mean - fm) / fm
    sd = float(np.nanstd(dev))
    e1, e2 = max(0.5, round(sd) / 2), max(1.0, round(3 * sd) / 2)  # 0.5 and 1.5 SD, rounded to 0.5 %
    edges = [-e2, -e1, e1, e2]
    cls = np.full(mean.shape, -1, int)
    ok = np.isfinite(dev)
    cls[ok] = np.digitize(dev[ok], edges)
    return mean, dev, cls, fm, len(act), edges


def merge_alerts(alerts: list[dict], min_overlap: float = 0.5) -> list[dict]:
    """Two tracks over the same area (e.g. found once with NDVI, once with NDRE) are one alert for the farmer."""
    out = []
    for a in sorted(alerts, key=lambda x: x["alert_day"]):
        for m in out:
            inter = (a["union_mask"] & m["union_mask"]).sum()
            if inter >= min_overlap * min(a["union_mask"].sum(), m["union_mask"].sum()):
                m["union_mask"] = m["union_mask"] | a["union_mask"]
                m["mask"] = m["mask"] | a["mask"]
                m["first_seen"] = min(m["first_seen"], a["first_seen"])
                m["last_seen"] = max(m["last_seen"], a["last_seen"])
                m["times_seen"] = max(m["times_seen"], a["times_seen"])
                m["area_ha"] = max(m["area_ha"], a["area_ha"])
                m["last_area_ha"] = max(m["last_area_ha"], a["last_area_ha"])
                break
        else:
            out.append(dict(a))
    return out


def write_review(r, kd, out: Path, a) -> None:
    """review.json: the automatic facts and readings, for the review step (app and Claude)."""
    fd, peak = r["fd"], kd["peak"]
    pos = lambda m: [round(float(v), 6) for v in lonlat(fd.grid, np.nonzero(m)[1].mean() + 0.5, np.nonzero(m)[0].mean() + 0.5)][::-1]  # noqa: E731
    d = dict(parcel=r["field"].id, place=a.place, season=a.season, history=a.history, crop_group=r["group"],
             area_ha=r["area_ha"], analysed_ha=r["watched_ha"], clear_dates=len(r["obs"]),
             peak=dict(day=str(peak.day), ndvi=round(peak.med["ndvi"], 3)),
             emergence=str(kd["emergence"] or ""), harvest=str(kd["harvest"] or ""),
             alerts=[dict(id=f"A{i:02d}", priority=x["priority"], reading=x["cause_text"], cause=x["cause"],
                          area_ha=x["area_ha"], last_area_ha=x["last_area_ha"], first_seen=str(x["first_seen"]),
                          alert_day=str(x["alert_day"]), last_seen=str(x["last_seen"]), images=x["times_seen"],
                          lat_lon=pos(x["mask"]), figure=f"fig/alert_{i:02d}.png") for i, x in enumerate(r["alerts"], 1)],
             weak_every_year=[dict(id=f"K{j:02d}", area_ha=k["area_ha"], lat_lon=pos(k["mask"]),
                                   strongly=bool(k["mean_hist_z"] <= -3)) for j, k in enumerate(r["known_zones"], 1)])
    out.mkdir(parents=True, exist_ok=True)
    (out / "review.json").write_text(json.dumps(d, indent=1), encoding="utf-8")


def interpret(a: dict, r: dict, peak) -> tuple[str, str]:
    """Priority and plain-language reading of an alert, from its timing and the parcel's history."""
    # a zone whose own NDVI curve peaks weeks apart from the parcel is another crop (strip fields inside one LPIS block)
    obs = r["obs"]
    zc = [float(np.nanmean(np.where(a["union_mask"] & o.valid, o.idx["ndvi"], np.nan))) if (a["union_mask"] & o.valid).any()
          else np.nan for o in obs]
    if np.isfinite(zc).sum() >= 5:
        zpk = obs[int(np.nanargmax(zc))].day
        if abs((zpk - peak.day).days) > 21:
            return "Info", (f"This area follows a different crop calendar (greenest on {zpk:%d %b}, the rest of the parcel on "
                            f"{peak.day:%d %b}): a separate strip with another crop inside the LPIS block, not a crop problem.")
    known = np.zeros_like(a["union_mask"])
    for k in r["known_zones"]:
        known |= k["mask"]
    share = (a["union_mask"] & known).sum() / max(a["union_mask"].sum(), 1)
    med = {o.day: o.med["ndvi"] for o in r["obs"]}
    late = a["first_seen"] >= peak.day + timedelta(days=14) and med.get(a["first_seen"], 1) < peak.med["ndvi"] - 0.02
    yrs = ", ".join(str(y) for y in r.get("history_years", []))
    if late and share >= 0.5:
        return "Low", (f"Appeared as the crop began to ripen, in an area that was also weaker in {yrs}: this part ripens "
                       "earlier every year. Most likely a permanent difference (lighter soil, or a separate field with "
                       "another variety or sowing date inside the LPIS block), not a new problem.")
    if late:
        return "Medium", ("Appeared as the crop began to ripen: this area dried down earlier than the rest. Typical causes "
                          "are lighter soil, drought stress or root disease. Check before harvest only if the yield loss matters.")
    if share >= 0.5:
        return "Medium", (f"An area that was also weaker in {yrs} got worse this season. Check whether something new "
                          "(disease, pests, water) adds to the usual soil difference.")
    return "High", a["cause_text"]


def stats(v: np.ndarray) -> dict:
    v = v[np.isfinite(v)]
    return dict(mean=float(v.mean()), sd=float(v.std()), min=float(v.min()), max=float(v.max()),
                p10=float(np.percentile(v, 10)), p90=float(np.percentile(v, 90)), cv=float(100 * v.std() / v.mean()), n=v.size)


# ---------------------------------------------------------------- figures

def _style_axes(ax):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])


def _scalebar_north(ax, grid, w, h, color="black"):
    m = 100 if w * grid.res < 1500 else 200
    px = m / grid.res
    x0, y0 = w * 0.04, h * 0.95
    ax.plot([x0, x0 + px], [y0, y0], color=color, lw=3, solid_capstyle="butt")
    ax.text(x0 + px / 2, y0 - h * 0.025, f"{m} m", color=color, ha="center", va="bottom", fontsize=7)
    xa, ya = w * 0.95, h * 0.06
    ax.annotate("", xy=(xa, ya), xytext=(xa, ya + h * 0.08), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5))
    ax.text(xa, ya - h * 0.005, "N", color=color, ha="center", va="bottom", fontsize=8, fontweight="bold")


def _outline(ax, mask, color, lw=1.4, ls="-"):
    ax.contour(mask.astype(float), levels=[0.5], colors=[color], linewidths=lw, linestyles=ls)


def _rgb(o):
    return np.clip(o.rgb.astype(float) * 1.6, 0, 255).astype(np.uint8) if o.rgb is not None else None


def fig_cover_strip(r, path, n=6):
    obs = [o for o in r["obs"] if o.med["ndvi"] > 0.15] or r["obs"]
    pick = [obs[int(round(i))] for i in np.linspace(0, len(obs) - 1, min(n, len(obs)))]
    fd = r["fd"]
    fig, axs = plt.subplots(1, len(pick), figsize=(8.27, 2.0), facecolor=NAVY)
    for ax, o in zip(np.atleast_1d(axs), pick):
        v = np.where(fd.full_mask, o.idx["ndvi"], np.nan)
        ax.set_facecolor(NAVY)
        ax.imshow(v, cmap="RdYlGn", vmin=0.1, vmax=0.9, interpolation="nearest")
        _outline(ax, fd.full_mask, "white", 0.8)
        _style_axes(ax)
        ax.set_title(o.day.strftime("%d %b"), color="white", fontsize=9, pad=4)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.04, wspace=0.08)
    fig.savefig(path, dpi=220, facecolor=NAVY); plt.close(fig)


def fig_parcel_map(r, o, path, annotations=None):
    fd = r["fd"]
    img = _rgb(o)
    h, w = fd.full_mask.shape
    fig, ax = plt.subplots(figsize=(6.4, 6.4 * h / w))
    ax.imshow(img, interpolation="bicubic")
    _outline(ax, fd.full_mask, "white", 1.8)
    for ann in annotations or []:
        _outline(ax, ann["mask"], ann["color"], 1.6)
        rr, cc = np.nonzero(ann["mask"])
        ax.text(cc.mean(), rr.min() - 1.2, ann["name"], color="white", fontsize=9, ha="center", va="bottom",
                bbox=dict(boxstyle="round,pad=0.2", fc="#222222", ec="none", alpha=.85))
    _scalebar_north(ax, fd.grid, w, h, "white")
    _style_axes(ax)
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(path, dpi=200); plt.close(fig)


def fig_index_map(r, o, key, path, vmin, vmax):
    fd = r["fd"]
    v = np.where(fd.full_mask, o.idx[key], np.nan)
    h, w = v.shape
    fig, ax = plt.subplots(figsize=(6.4, 6.4 * h / w), facecolor="#C8C8C8")
    ax.set_facecolor("#C8C8C8")
    ax.imshow(v, cmap="RdYlGn", vmin=vmin, vmax=vmax, interpolation="nearest")
    _outline(ax, fd.full_mask, "#333333", 1.0)
    _scalebar_north(ax, fd.grid, w, h, "black")
    _style_axes(ax)
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(path, dpi=200, facecolor="#C8C8C8"); plt.close(fig)


def fig_histogram(v, path, vmin, vmax, unit_label):
    v = v[np.isfinite(v)]
    fig, ax = plt.subplots(figsize=(3.4, 1.25))
    bins = np.linspace(vmin, vmax, 41)
    cnt, edges = np.histogram(np.clip(v, vmin, vmax), bins)
    cm = plt.get_cmap("RdYlGn")
    ax.bar(edges[:-1], cnt, width=np.diff(edges), align="edge", color=[cm((e - vmin) / (vmax - vmin)) for e in edges[:-1]])
    ax.axvline(v.mean(), color=NAVY, lw=1, ls="--")
    ax.set_xlim(vmin, vmax); ax.set_yticks([])
    ax.set_xticks(np.linspace(vmin, vmax, 5)); ax.tick_params(labelsize=6.5, length=2)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel(unit_label, fontsize=7)
    fig.tight_layout(pad=0.3)
    fig.savefig(path, dpi=220); plt.close(fig)


def fig_season(r, refs, path):
    obs = r["obs"]
    days = [o.day for o in obs]
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    # stage background
    for o, nxt in zip(obs, obs[1:] + [None]):
        d1 = nxt.day if nxt else o.day + timedelta(days=3)
        ax.axvspan(o.day, d1, color=STAGE_COL.get(o.stage, "white"), lw=0, zorder=0)
    same = [x for x in refs if x["group"] == r["group"]] or refs
    if same:
        allday = sorted({d for x in same for d in x["days"]})
        lo, md, hi = [], [], []
        for d in allday:
            vals = [v for x in same for dd, v in zip(x["days"], x["ndvi"]) if dd == d]
            if len(vals) >= 3:
                lo.append(np.percentile(vals, 25)); md.append(np.median(vals)); hi.append(np.percentile(vals, 75))
            else:
                lo.append(np.nan); md.append(np.nan); hi.append(np.nan)
        ax.fill_between(allday, lo, hi, color="#9AA3B5", alpha=.35, lw=0, label=f"Nearby parcels NDVI (25-75 %, n={len(same)})")
        ax.plot(allday, md, color="#7D869A", lw=1, ls="--")
    for k, c in (("ndvi", ACCENT), ("ndre", "#E08A1E"), ("ndmi", "#2F6DB5")):
        ax.plot(days, [o.med[k] for o in obs], "o-", ms=2.8, lw=1.4, color=c, label=f"{k.upper()} (parcel median)")
    for i, al in enumerate(r["alerts"], 1):
        ax.axvline(al["alert_day"], color="#C2185B", lw=1, ls=":")
        ax.text(al["alert_day"], 0.97, f"A{i:02d}", color="#C2185B", fontsize=7, ha="center", va="top",
                transform=ax.get_xaxis_transform())
    ax.set_ylim(-0.2, 1.0); ax.grid(axis="y", alpha=.3)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    import matplotlib.dates as mdates
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    fig.tight_layout(pad=0.4)
    fig.savefig(path, dpi=220); plt.close(fig)


def fig_zones(r, cls, path, known):
    fd = r["fd"]
    h, w = cls.shape
    show = np.where(fd.full_mask & (cls >= 0), cls, np.nan).astype(float)
    fig, ax = plt.subplots(figsize=(6.4, 6.4 * h / w), facecolor="#C8C8C8")
    ax.set_facecolor("#C8C8C8")
    ax.imshow(show, cmap=ListedColormap(ZONE_COL), norm=BoundaryNorm(np.arange(-0.5, 5.5), 5), interpolation="nearest")
    _outline(ax, fd.full_mask, "#333333", 1.0)
    for k in known:
        _outline(ax, k["mask"], "#1F4E9E", 1.3, "--")
    _scalebar_north(ax, fd.grid, w, h, "black")
    _style_axes(ax)
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(path, dpi=200, facecolor="#C8C8C8"); plt.close(fig)


def fig_alert(r, a, i, path):
    fd, obs = r["fd"], r["obs"]
    o = next(x for x in obs if x.day == a["alert_day"])
    rr, cc = np.nonzero(a["union_mask"] | a["mask"])
    pad = 12
    r0, r1 = max(rr.min() - pad, 0), min(rr.max() + pad + 1, fd.full_mask.shape[0])
    c0, c1 = max(cc.min() - pad, 0), min(cc.max() + pad + 1, fd.full_mask.shape[1])
    sl = (slice(r0, r1), slice(c0, c1))
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.5), gridspec_kw=dict(width_ratios=[1, 1, 1.5]))
    img = _rgb(o)
    if img is not None:
        ax[0].imshow(img[sl], interpolation="bicubic")
    _outline(ax[0], a["mask"][sl], "#FF2D95", 1.6); _outline(ax[0], fd.full_mask[sl], "white", 1.0)
    ax[0].set_title(f"True colour, {o.day:%d %b %Y}", fontsize=7.5)
    v = np.where(fd.full_mask, o.idx[a["primary"]], np.nan)[sl]
    im = ax[1].imshow(v, cmap="RdYlGn", vmin=np.nanpercentile(v, 2), vmax=np.nanpercentile(v, 98), interpolation="nearest")
    _outline(ax[1], a["mask"][sl], "black", 1.4)
    ax[1].set_title(f"{a['primary'].upper()} on the alert date", fontsize=7.5)
    cb = fig.colorbar(im, ax=ax[1], fraction=0.046, pad=0.02); cb.ax.tick_params(labelsize=6)
    for k in (0, 1):
        _style_axes(ax[k])
    days = [x.day for x in obs]
    zone = [float(np.nanmean(np.where(a["union_mask"] & x.valid, x.idx["ndvi"], np.nan)))
            if (a["union_mask"] & x.valid).any() else np.nan for x in obs]
    ax[2].plot(days, [x.med["ndvi"] for x in obs], "o-", ms=2.5, color=ACCENT, lw=1.2, label="Parcel median NDVI")
    ax[2].plot(days, zone, "o-", ms=2.5, color="#C2185B", lw=1.2, label=f"A{i:02d} zone mean NDVI")
    ax[2].axvline(a["alert_day"], color=GREY, ls="--", lw=0.8)
    ax[2].set_ylim(0, 1); ax[2].grid(alpha=.3); ax[2].legend(fontsize=6, frameon=False, loc="lower center")
    ax[2].tick_params(labelsize=6.5)
    import matplotlib.dates as mdates
    ax[2].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    for s in ("top", "right"):
        ax[2].spines[s].set_visible(False)
    fig.tight_layout(pad=0.4)
    fig.savefig(path, dpi=220); plt.close(fig)


# ---------------------------------------------------------------- PDF building blocks

def register_fonts():
    f = Path("C:/Windows/Fonts")
    pdfmetrics.registerFont(TTFont("Body", str(f / "segoeui.ttf")))
    pdfmetrics.registerFont(TTFont("Body-Bold", str(f / "segoeuib.ttf")))
    pdfmetrics.registerFont(TTFont("Body-Semi", str(f / "seguisb.ttf")))
    pdfmetrics.registerFont(TTFont("Body-Italic", str(f / "segoeuii.ttf")))
    pdfmetrics.registerFont(TTFont("Body-Light", str(f / "segoeuil.ttf")))
    from reportlab.pdfbase.pdfmetrics import registerFontFamily
    registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Italic", boldItalic="Body-Bold")


def styles():
    s = {}
    s["body"] = ParagraphStyle("body", fontName="Body", fontSize=9.2, leading=13.2, textColor="#22262E", alignment=TA_JUSTIFY,
                               spaceAfter=5)
    s["small"] = ParagraphStyle("small", parent=s["body"], fontSize=7.6, leading=10, textColor=GREY, alignment=0)
    s["caption"] = ParagraphStyle("caption", parent=s["body"], fontName="Body-Italic", fontSize=7.8, leading=10.4,
                                  textColor="#2B3550", alignment=TA_CENTER, spaceBefore=3, spaceAfter=8)
    s["h1"] = ParagraphStyle("h1", fontName="Body-Light", fontSize=20, leading=24, textColor=NAVY, spaceAfter=2)
    s["sub"] = ParagraphStyle("sub", fontName="Body", fontSize=10, leading=13, textColor=GREY, spaceAfter=12)
    s["h2"] = ParagraphStyle("h2", fontName="Body-Semi", fontSize=11, leading=14, textColor=NAVY, spaceBefore=8, spaceAfter=4)
    s["cell"] = ParagraphStyle("cell", fontName="Body", fontSize=7.8, leading=9.8, textColor="#22262E")
    s["cellb"] = ParagraphStyle("cellb", parent=s["cell"], fontName="Body-Semi", textColor=NAVY)
    s["bullet"] = ParagraphStyle("bullet", parent=s["body"], leftIndent=11, bulletIndent=0, spaceAfter=3, alignment=0)
    s["toc1"] = ParagraphStyle("toc1", fontName="Body", fontSize=10, leading=17, textColor=NAVY)
    return s


def grid_table(rows, widths, head=True, st=None, zebra=False, align_right_from=None, repeat=0):
    t = Table(rows, colWidths=widths, hAlign="LEFT", repeatRows=repeat)
    cmds = [("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor(LINE)),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6)]
    if head:
        cmds += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(TABLE_HEAD))]
    if zebra:
        for i in range(1 if head else 0, len(rows)):
            if i % 2 == 0:
                cmds.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#F8F9FB")))
    if align_right_from is not None:
        cmds.append(("ALIGN", (align_right_from, 0), (-1, -1), "RIGHT"))
    t.setStyle(TableStyle(cmds + (st or [])))
    return t


def kv_table(pairs, S, w1=40 * mm, w2=75 * mm):
    return grid_table([[Paragraph(k, S["cellb"]), Paragraph(v, S["cell"])] for k, v in pairs], [w1, w2], head=False)


def img(path, width, max_h=None):
    from PIL import Image as PImage
    with PImage.open(path) as im:
        w, h = im.size
    if max_h and width * h / w > max_h:
        width = max_h * w / h
    return Image(str(path), width=width, height=width * h / w)


class Doc(BaseDocTemplate):
    def __init__(self, path, meta, **kw):
        super().__init__(str(path), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=28 * mm,
                         bottomMargin=22 * mm, title=meta["title"], author="SIMERGO Labs", subject=meta["subject"], **kw)
        self.meta = meta
        fr = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="body")
        cover = Frame(0, 0, A4[0], A4[1], leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="cover")
        self.addPageTemplates([PageTemplate("cover", [cover], onPage=self.draw_cover),
                               PageTemplate("body", [fr], onPage=self.draw_page)])

    def afterFlowable(self, f):
        if isinstance(f, Paragraph) and f.style.name == "h1" and getattr(f, "_toc", True):
            self.notify("TOCEntry", (0, f.getPlainText(), self.page - 1))  # cover is not numbered

    def draw_cover(self, c, doc):
        m = self.meta
        W, H = A4
        c.saveState()
        c.setFillColor(colors.HexColor(NAVY)); c.rect(0, H - 78 * mm, W, 78 * mm, fill=1, stroke=0)
        c.drawImage(str(m["strip"]), 0, H - 66 * mm, width=W, height=W * m["strip_ratio"], mask="auto")
        c.setFillColor(colors.HexColor("#AEB6CC")); c.setFont("Body", 8)
        c.drawString(20 * mm, H - 73 * mm, f"Parcel NDVI through the {m['season_year']} season (Sentinel-2, 10 m)")
        lw = 92 * mm
        c.drawImage(str(m["logo"]), (W - lw) / 2, H - 112 * mm, width=lw, height=lw * m["logo_ratio"], mask="auto")
        c.setFillColor(colors.HexColor(NAVY)); c.setFont("Body-Bold", 25)
        c.drawCentredString(W / 2, H - 140 * mm, "Crop Health Report")
        c.setFont("Body", 13.5)
        c.drawCentredString(W / 2, H - 150 * mm, m["cover_line1"])
        c.setFont("Body-Semi", 13.5)
        c.drawCentredString(W / 2, H - 159 * mm, m["cover_line2"])
        c.setFillColor(colors.HexColor(GREY)); c.setFont("Body", 9.5)
        c.drawCentredString(W / 2, H - 172 * mm, "Satellite season watch  ·  vegetation indices  ·  management zones  ·  alerts")
        # test badge
        c.setStrokeColor(colors.HexColor("#C2185B")); c.setFillColor(colors.HexColor("#C2185B"))
        c.roundRect(W / 2 - 45 * mm, H - 190 * mm, 90 * mm, 9 * mm, 2 * mm, fill=0, stroke=1)
        c.setFont("Body-Semi", 8.5)
        c.drawCentredString(W / 2, H - 186.8 * mm, "TEST REPORT  ·  NOT FOR AGRONOMIC DECISIONS")
        # bottom-right triangle like the ONFARM cover
        c.setFillColor(colors.HexColor(NAVY))
        p = c.beginPath(); p.moveTo(W, 0); p.lineTo(W, 88 * mm); p.lineTo(W - 120 * mm, 0); p.close()
        c.drawPath(p, fill=1, stroke=0)
        c.setFillColor(colors.white); c.setFont("Body-Semi", 11)
        c.drawRightString(W - 14 * mm, 14 * mm, m["date_long"])
        c.setFillColor(colors.HexColor(NAVY)); c.setFont("Body", 9)
        c.drawString(20 * mm, 30 * mm, "Prepared by")
        c.setFont("Body-Semi", 10.5); c.drawString(20 * mm, 24 * mm, "SIMERGO Labs")
        c.setFont("Body", 8.5); c.setFillColor(colors.HexColor(GREY))
        c.drawString(20 * mm, 19 * mm, "Romania  ·  simitica@gmail.com")
        c.restoreState()

    def draw_page(self, c, doc):
        m = self.meta
        W, H = A4
        c.saveState()
        lw = 34 * mm
        c.drawImage(str(m["logo"]), W - 20 * mm - lw, H - 17 * mm, width=lw, height=lw * m["logo_ratio"], mask="auto")
        c.setFont("Body", 7.5); c.setFillColor(colors.HexColor(GREY))
        c.drawString(20 * mm, H - 13.5 * mm, m["header"])
        c.setStrokeColor(colors.HexColor(LINE)); c.setLineWidth(0.6)
        c.line(20 * mm, H - 19.5 * mm, W - 20 * mm, H - 19.5 * mm)
        c.line(20 * mm, 15 * mm, W - 20 * mm, 15 * mm)
        c.setFont("Body", 7)
        c.drawString(20 * mm, 10.5 * mm, m["footer"])
        c.drawString(20 * mm, 7 * mm, m["footer2"])
        c.setFont("Body-Semi", 8); c.setFillColor(colors.HexColor(NAVY))
        c.drawRightString(W - 20 * mm, 9 * mm, f"{doc.page - 1}")
        c.restoreState()


# ---------------------------------------------------------------- report

def build(a):
    D = run(a)
    r, refs, p = D["r"], D["refs"], D["p"]
    s0, s1 = D["season"]
    out = Path(a.out); fig = out / "fig"; fig.mkdir(parents=True, exist_ok=True)
    f = r["field"]; fd = r["fd"]
    hy = D["hy"]
    kd = key_dates(r)
    peak = kd["peak"]
    r["alerts"] = merge_alerts(r["alerts"])
    for al in r["alerts"]:
        al["priority"], al["cause_text"] = interpret(al, r, peak)
    write_review(r, kd, out, a)
    notes = json.loads(Path(a.notes).read_text(encoding="utf-8")) if a.notes else {}
    for aid, n in notes.get("alerts", {}).items():  # analyst review overrides the automatic reading
        al = r["alerts"][int(aid.lstrip("A")) - 1]
        al["priority"], al["cause_text"] = n.get("priority", al["priority"]), n.get("reading", al["cause_text"])
    sreport.write_all(D["results"], D["nb"], out, (s0, s1), f"{hy[0]}-{hy[1]}" if hy else "", p.flight_buffer_m, D["drops"])
    lon0, lat0, lon1, lat1 = f.lonlat_bounds
    ring = np.array(f.rings[0])
    clon, clat = float(ring[:-1, 0].mean()), float(ring[:-1, 1].mean())
    years = f"{hy[0]}-{s1.year}" if hy else f"{s1.year}"
    today = date.today()

    # zones + exports
    zmean, zdev, zcls, zfm, n_act, zedges = zone_layer(r)
    zone_rows = []
    for k in range(5):
        m = zcls == k
        n = int(m.sum())
        zone_rows.append(dict(k=k, ha=n * fd.grid.res ** 2 / 1e4, share=100 * n / max((zcls >= 0).sum(), 1),
                              mean=float(np.nanmean(zmean[m])) if n else np.nan, dev=float(np.nanmean(zdev[m])) if n else np.nan))
    zfeat = []
    names = ["Zone 1 - well below average", "Zone 2 - below average", "Zone 3 - average", "Zone 4 - above average",
             "Zone 5 - well above average"]
    for zr in zone_rows:
        for rg in sreport.mask_polygons(zcls == zr["k"], fd.grid):
            zfeat.append(dict(type="Feature", properties=dict(zone=zr["k"] + 1, name=names[zr["k"]], area_ha=round(zr["ha"], 2),
                                                              mean_ndvi=round(zr["mean"], 3), deviation_pct=round(zr["dev"], 1)),
                              geometry=dict(type="Polygon", coordinates=[rg])))
    (out / "zones.geojson").write_text(json.dumps(dict(type="FeatureCollection", features=zfeat)), encoding="utf-8")

    # figures
    fig_cover_strip(r, fig / "cover_strip.png")
    anns = [dict(mask=al["union_mask"], color="#FF2D95", name=f"A{i:02d}") for i, al in enumerate(r["alerts"], 1)]
    anns += [dict(mask=k["mask"], color="#4FC3F7", name=f"K{j:02d}") for j, k in enumerate(r["known_zones"], 1)]
    fig_parcel_map(r, peak, fig / "parcel.png")
    fig_parcel_map(r, peak, fig / "annotations.png", anns)
    fig_season(r, refs, fig / "season.png")
    fig_zones(r, zcls, fig / "zones.png", r["known_zones"])
    ranges = {}
    for k in ("ndvi", "ndre", "ndmi"):
        v = np.where(fd.full_mask & peak.valid, peak.idx[k], np.nan)
        lo, hi = np.nanpercentile(v, 2), np.nanpercentile(v, 98)
        lo, hi = float(np.floor(lo * 20) / 20), float(np.ceil(hi * 20) / 20)
        if hi - lo < 0.2:  # a saturated, uniform canopy must not look red: keep at least 0.2 of colour range
            mid = float(np.nanmedian(v))
            lo, hi = max(-1.0, mid - 0.1), min(1.0, mid + 0.1)
            lo, hi = (hi - 0.2, hi) if hi >= 1.0 else (lo, lo + 0.2) if lo <= -1.0 else (lo, hi)
            lo, hi = round(lo, 2), round(hi, 2)
        ranges[k] = (lo, hi, v)
        fig_index_map(r, peak, k, fig / f"{k}.png", lo, hi)
        fig_histogram(v, fig / f"{k}_hist.png", lo, hi, f"{k.upper()} value")
    for i, al in enumerate(r["alerts"], 1):
        fig_alert(r, al, i, fig / f"alert_{i:02d}.png")

    # ---------------- document
    register_fonts()
    S = styles()
    from PIL import Image as PImage
    with PImage.open(a.logo) as im:
        logo_ratio = im.size[1] / im.size[0]
    with PImage.open(fig / "cover_strip.png") as im:
        strip_ratio = im.size[1] / im.size[0]
    pid = f.props.get("source_id", f.id)
    meta = dict(title=f"Crop Health Report - LPIS parcel {pid} - season {s1.year}", subject="Sentinel-2 crop health report",
                strip=fig / "cover_strip.png", strip_ratio=strip_ratio, logo=Path(a.logo), logo_ratio=logo_ratio,
                cover_line1=f"LPIS parcel {pid}  ·  {a.place}", cover_line2=f"Season {s1.year}", season_year=s1.year,
                date_long=today.strftime("%d %B %Y"),
                header=f"Crop Health Report  ·  LPIS parcel {pid}  ·  Season {s1.year}",
                footer=f"SIMERGO Labs  ·  Romania  ·  simitica@gmail.com  ·  Generated on {today:%d.%m.%Y}",
                footer2=f"Contains modified Copernicus Sentinel data {years}. Parcel outline: LPIS Romania (MDRAP) via EuroCrops/fiboa, CC BY-SA 4.0.")
    doc = Doc(out / "report.pdf", meta)
    E = []
    W = doc.width

    def H1(title, sub):
        E.append(Paragraph(title, S["h1"])); E.append(Paragraph(sub, S["sub"]))

    def P(t, st="body"):
        E.append(Paragraph(t, S[st]))

    def bullets(items):
        for t in items:
            E.append(Paragraph(t, S["bullet"], bulletText="•"))

    fig_no = [0]

    def figure(path, width, caption, max_h=None):
        fig_no[0] += 1
        E.append(KeepTogether([img(path, width, max_h), Paragraph(f"<b>Figure {fig_no[0]}.</b> {caption}", S["caption"])]))

    # cover
    E += [NextPageTemplate("body"), PageBreak()]

    # contents
    toc = TableOfContents()
    toc.levelStyles = [S["toc1"]]
    toc.dotsMinLevel = 0
    t = Paragraph("Table of Contents", S["h1"]); t._toc = False
    E += [t, Spacer(1, 8), toc, Spacer(1, 16)]
    E.append(grid_table([[Paragraph("<b>About this report.</b> This is a <b>test report</b> produced by SIMERGO Labs to show the "
                                    "format and content of our crop health service. It uses only free Sentinel-2 satellite "
                                    "images of a public LPIS parcel; no drone flight, field visit or agronomist review was done. "
                                    + ("Alert readings were reviewed by a SIMERGO Labs analyst, with AI assistance, from the satellite data only. " if notes else "") +
                                    "The crop type is inferred from the satellite curve. Do not use it for agronomic decisions.",
                                    S["cell"])]], [W], head=False,
                        st=[("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FBF3F6")),
                            ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#C2185B")),
                            ("GRID", (0, 0), (-1, -1), 0, colors.white),
                            ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    E.append(PageBreak())

    # ---- executive summary
    H1("Executive Summary", f"LPIS parcel {pid}, {a.place}, season {s1.year}")
    alerts = r["alerts"]
    al_ha = sum(x["area_ha"] for x in alerts)
    urgent = [x for x in alerts if x["priority"] in ("High", "Medium")]
    ndre_cv = stats(ranges["ndre"][2])["cv"]
    same = [x for x in refs if x["group"] == r["group"]]
    ref_peaks = [max(x["ndvi"]) for x in same if x["ndvi"]]
    weak_share = sum(z["share"] for z in zone_rows[:2])
    yrs = ", ".join(str(y) for y in r.get("history_years", []))
    big_known = [k for k in r["known_zones"] if k["area_ha"] >= 0.1 * r["watched_ha"]]
    zsec_no = 7
    kname = ""
    if big_known:
        kbig = max(big_known, key=lambda x: x["area_ha"])
        kname = f"K{r['known_zones'].index(kbig) + 1:02d}"
    facts = [("Parcel", f"LPIS block {pid}"), ("Location", f"{a.place}<br/>{clat:.5f}° N, {clon:.5f}° E (WGS84)"),
             ("Area", f"{r['area_ha']:.1f} ha (analysed: {r['watched_ha']:.1f} ha, 15 m edge buffer)"),
             ("Crop type", CROP_TEXT.get(r["group"], r["group"])),
             ("Season analysed", f"{s0:%d %b} - {s1:%d %b %Y}"),
             ("Clear images", f"{len(r['obs'])} cloud-free Sentinel-2 dates"),
             ("Peak greenness", f"NDVI {peak.med['ndvi']:.2f} on {peak.day:%d %b %Y}"),
             ("Alerts", (f"{len(alerts)} zone(s), {al_ha:.1f} ha: " + ", ".join(f"A{i:02d} {x['priority'].lower()} priority"
                                                                        for i, x in enumerate(alerts, 1)))
              if alerts else "No confirmed alert zones")]
    E.append(kv_table(facts, S, 38 * mm, W - 38 * mm))
    E.append(Spacer(1, 8))
    E.append(Paragraph("Key findings", S["h2"]))
    kf = list(notes.get("findings", []))
    first = r["obs"][0]
    if r["group"] == "winter" and first.med["ndvi"] >= 0.3:
        kf.append(f"The crop was already green on the first clear image (<b>{first.day:%d %B}</b>, NDVI {first.med['ndvi']:.2f}), "
                  f"as expected for a winter crop, and reached its greenest point on <b>{peak.day:%d %B}</b> "
                  f"(median NDVI {peak.med['ndvi']:.2f}).")
    elif kd["emergence"]:
        kf.append(f"The crop became visible from space (NDVI above 0.3) around <b>{kd['emergence']:%d %B}</b> and reached its "
                  f"greenest point on <b>{peak.day:%d %B}</b> (median NDVI {peak.med['ndvi']:.2f}).")
    rip = next((o.day for o in r["obs"] if o.stage == "ripening"), None)
    if kd["harvest"]:
        kf.append((f"Ripening started around <b>{rip:%d %B}</b> and the" if rip else "The")
                  + f" canopy was gone (harvest or full dry-down) by <b>{kd['harvest']:%d %B}</b>.")
    if ref_peaks:
        d = peak.med["ndvi"] - float(np.median(ref_peaks))
        word = "above" if d > 0.03 else "below" if d < -0.03 else "in line with"
        kf.append(f"Compared with {len(ref_peaks)} nearby parcels with the same crop type, the peak greenness was "
                  f"<b>{word}</b> the local median ({'%+.2f' % d} NDVI).")
    kf.append(f"The crop was <b>{'very uniform' if ndre_cv < 5 else 'fairly uniform' if ndre_cv < 10 else 'uneven'}</b> at peak "
              f"(NDRE varied by {ndre_cv:.1f} %; NDVI is saturated at this density). About <b>{weak_share:.0f} %</b> of the area "
              f"({sum(z['ha'] for z in zone_rows[:2]):.1f} ha) stayed below the parcel average all season (zones 1-2).")
    if big_known and notes.get("known_text"):
        try:
            kf.append(notes["known_text"].format(area=kbig["area_ha"], name=kname, section=zsec_no + 1, years=yrs))
        except (KeyError, ValueError, IndexError):
            kf.append(notes["known_text"])
    elif big_known:
        kf.append(f"One area of <b>{kbig['area_ha']:.1f} ha</b> ({kname} in Section {zsec_no + 1}) behaves differently from the rest in "
                  f"every season ({yrs}). Such a sharp, straight-edged block usually means <b>a separate field inside the LPIS "
                  "block</b> (another variety, sowing date or farmer) rather than a crop problem.")
    if alerts:
        kf.append(f"<b>{len(alerts)} alert zone(s)</b> ({al_ha:.1f} ha) appeared between {min(x['first_seen'] for x in alerts):%d %B} "
                  f"and {max(x['alert_day'] for x in alerts):%d %B}"
                  + (", all at the start of ripening and in areas that ripen early every year: <b>low priority</b>."
                     if not urgent else f"; {len(urgent)} need a field check (see Section {zsec_no + 1})."))
    else:
        kf.append("No zone was flagged on two consecutive clear images, so <b>no drone check was triggered</b> this season.")
    bullets(kf)
    E.append(Paragraph("Recommended actions", S["h2"]))
    ra = []
    if urgent:
        ra.append("Fly the medium and high priority alert areas (exported in <i>flights.kml</i>, ready for DJI Pilot 2) with a "
                  "multispectral drone and take close-up photos for diagnosis; an agronomist confirms the cause.")
    elif alerts:
        ra.append("No drone check is needed this season: the alerts follow the parcel's usual early-ripening pattern.")
    if big_known:
        ra.append(f"Confirm with the farm whether the area marked {kname} is a separate field. If it is, split the outline so that "
                  "each field is compared only with itself; this makes future alerts sharper.")
    ra.append(f"Use the management-zone map (Section {zsec_no}, <i>zones.geojson</i>) to place soil samples in the weakest and "
              "strongest zones first: the difference between them explains most of the variation.")
    ra.append(f"For season {s1.year + 1}: start the watch at sowing so that emergence problems and early disease are seen "
              "within days, while they can still be treated.")
    bullets(notes.get("actions", ra))
    E.append(PageBreak())

    # ---- 1. method
    H1("1. Introduction and Method", "How the parcel was monitored")
    P("Satellite images let us look at every square metre of a field on every clear day, without walking it. "
      "The European Sentinel-2 satellites photograph Romania every 2-5 days in 13 wavelengths, including near-infrared "
      "and red-edge light that the eye cannot see. Healthy leaves reflect a lot of near-infrared light and absorb red "
      "light for photosynthesis, so simple ratios of these bands, called <i>vegetation indices</i>, show how green, "
      "dense and well-supplied the crop is (Rouse et al., 1974; Gitelson &amp; Merzlyak, 1994; Gao, 1996).")
    E.append(Spacer(1, 4))
    rows = [[Paragraph(h, S["cellb"]) for h in ("Index", "Formula (Sentinel-2 bands)", "Resolution", "What it shows")]]
    for k, (ab, name, form, res, what) in INDEX_INFO.items():
        rows.append([Paragraph(f"<b>{ab}</b><br/>{name}", S["cell"]), Paragraph(form, S["cell"]), Paragraph(res, S["cell"]),
                     Paragraph(what, S["cell"])])
    E.append(grid_table(rows, [38 * mm, 36 * mm, 26 * mm, W - 100 * mm]))
    E.append(Spacer(1, 8))
    P("Index values range from -1 to 1. Bare soil and residue give NDVI of about 0-0.3, a stressed or young crop 0.3-0.6 and "
      "a healthy, closed canopy above 0.6.")
    E.append(Paragraph("Processing steps", S["h2"]))
    bullets([
        "<b>Images:</b> all Sentinel-2 Level-2A (surface reflectance) scenes between "
        f"{s0:%d %B} and {s1:%d %B %Y}. Pixels with cloud, cloud shadow or haze (ESA scene classification, grown by 40 m) "
        f"are removed; a date is used only if at least {int(100 * p.min_valid_frac)} % of the parcel is clear.",
        f"<b>Parcel:</b> the official LPIS outline, shrunk by {p.buffer_m:.0f} m so that mixed edge pixels (roads, "
        "neighbouring crops) do not create false zones.",
        "<b>Crop stage:</b> read from the parcel's own NDVI curve (bare, growing, ripening, harvested). Zones are only "
        "searched while the crop is growing; uneven ripening is normal and is not reported.",
        f"<b>Zone tests:</b> a pixel is flagged when it is far below the rest of the parcel (robust z-score below "
        f"{p.z_thr:.0f} and at least {p.min_abs_gap:.2f} index units), or when it drops suddenly between two images. "
        "In dense canopies the test switches from NDVI to NDRE. Flags smaller than "
        f"{p.min_area_ha} ha are ignored.",
        "<b>Alerts:</b> a zone becomes an alert only when it is seen on two clear images (or one very large sudden "
        "drop), which removes most one-off artefacts.",
        "<b>History and neighbours:</b> earlier seasons with the same crop type show zones that are weak every year "
        f"({', '.join(str(y) for y in r.get('history_years', [])) or 'none available'}); nearby parcels show whether the "
        "whole field behaves differently from its area.",
    ])
    E.append(Paragraph("Limits", S["h2"]))
    P("A 10 m pixel sees the crop as a whole: it shows <i>where</i> and <i>when</i> something changes, not <i>what</i> it is. "
      "Diseases, pests, nutrient shortage and water stress can look alike from space. That is why every alert is followed "
      "by a drone visit with close-up photos and a diagnosis confirmed by an agronomist. Small problems (below about "
      "0.2 ha) and problems under cloud cover can be missed.")
    E.append(PageBreak())

    # ---- 2. parcel
    H1("2. Parcel and Data", "Location, outline and image coverage")
    figure(fig / "parcel.png", W * 0.78, max_h=128 * mm, caption=
           f"True-colour Sentinel-2 image of LPIS parcel {pid} on {peak.day:%d %B %Y}, the greenest clear date of the season. "
           "White line: official parcel outline.")
    left = kv_table([("Parcel ID", f"LPIS block {pid}"), ("County", a.place.split(",")[0]),
                     ("Centre", f"{clat:.6f}, {clon:.6f} (WGS84)"),
                     ("Extent", f"{lat0:.4f}-{lat1:.4f} N, {lon0:.4f}-{lon1:.4f} E"),
                     ("Area", f"{r['area_ha']:.1f} ha (outline), {r['watched_ha']:.1f} ha analysed"),
                     ("Land use (LPIS)", "Arable land")], S, 30 * mm, W / 2 - 34 * mm)
    right = kv_table([("Satellite", "Sentinel-2A/B/C, Level-2A"), ("Resolution", "10 m/px (20 m bands resampled)"),
                      ("Bands", "B4, B5, B8, B8A, B11, SCL, TCI"), ("Projection", f"UTM, EPSG:{fd.grid.epsg}"),
                      ("Clear dates", f"{len(r['obs'])} in season, {len(r.get('history_years', []))} past seasons"),
                      ("Data", "AWS Earth Search (Element 84)")], S, 26 * mm, W / 2 - 26 * mm)
    E.append(Paragraph("Layer details", S["h2"]))
    E.append(Table([[left, right]], colWidths=[W / 2 + 2 * mm, W / 2 - 2 * mm], style=[("VALIGN", (0, 0), (-1, -1), "TOP"),
                                                                                      ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    E.append(PageBreak())

    # ---- 3. season
    H1("3. Season Development", "Parcel median of each index on every clear date")
    figure(fig / "season.png", W,
           "Median NDVI, NDRE and NDMI of the parcel on each cloud-free date. Background: crop stage read from the curve "
           "(beige = bare soil, green = growing, yellow = ripening, grey = harvested). Grey band: middle half of nearby "
           "parcels with the same crop type." + (" Dotted lines: alert dates." if alerts else ""))
    stg_counts = {s: sum(o.stage == s for o in r["obs"]) for s in ("bare", "active", "ripening", "harvested")}
    P(f"The parcel was clear of cloud on <b>{len(r['obs'])}</b> dates: {stg_counts['bare']} with bare soil or young crop, "
      f"{stg_counts['active']} while the crop was growing, {stg_counts['ripening']} during ripening and "
      f"{stg_counts['harvested']} after harvest. "
      + (f"Emergence (NDVI above 0.3) was seen around {kd['emergence']:%d %B}; " if kd["emergence"] else "")
      + f"the peak came on {peak.day:%d %B} with a median NDVI of {peak.med['ndvi']:.2f}, NDRE of {peak.med['ndre']:.2f} "
        f"and NDMI of {peak.med['ndmi']:.2f}. The full list of dates is in Appendix A.")
    if r.get("notes"):
        P("<b>Note:</b> " + r["notes"][0], "small")
    E.append(PageBreak())

    # ---- index pages (Pix4D layer style)
    sec = 4
    for k in ("ndvi", "ndre", "ndmi"):
        ab, name, form, res, what = INDEX_INFO[k]
        lo, hi, v = ranges[k]
        st = stats(v)
        H1(f"{sec}. {ab}", f"{name}  ·  {peak.day:%d %B %Y}")
        sec += 1
        figure(fig / f"{k}.png", W * 0.72, max_h=118 * mm, caption=f"{ab} of the parcel on {peak.day:%d %B %Y} (10 m pixels). Red = lower, green = higher "
                                            f"than the rest of the parcel. {what}")
        details = kv_table([("Acquisition", f"{peak.day:%d.%m.%Y}, Sentinel-2 L2A"), ("Centre", f"{clat:.6f}, {clon:.6f}"),
                            ("Area", f"~{r['area_ha']:.1f} ha"), ("GSD", "10 m/px"), ("Formula", form),
                            ("Clear pixels", f"{100 * peak.valid_frac:.0f} % of the parcel")], S, 24 * mm, 56 * mm)
        stat_rows = [[Paragraph(x, S["cell"]), Paragraph(y, S["cell"])] for x, y in (
            ("Mean index", f"{st['mean']:.3f}"), ("Index SD", f"{st['sd']:.3f}"), ("Min / max", f"{st['min']:.3f} / {st['max']:.3f}"),
            ("10th / 90th percentile", f"{st['p10']:.3f} / {st['p90']:.3f}"), ("Coefficient of variation", f"{st['cv']:.1f} %"),
            ("Colour range", f"{lo:.2f} to {hi:.2f}"))]
        stat_t = Table(stat_rows, colWidths=[38 * mm, 30 * mm], style=[("FONT", (0, 0), (-1, -1), "Body", 7.8),
                                                                     ("TOPPADDING", (0, 0), (-1, -1), 1.5),
                                                                     ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)])
        rightcol = [Paragraph("Histogram and legend", S["h2"]), img(fig / f"{k}_hist.png", 72 * mm),
                    Paragraph("Statistics", S["h2"]), stat_t]
        E.append(Table([[[Paragraph("Layer details", S["h2"]), details], rightcol]], colWidths=[W * 0.5, W * 0.5],
                       style=[("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
        E.append(PageBreak())

    # ---- zones (Pix4D prescription style)
    zsec = sec
    H1(f"{zsec}. Management Zones", f"Average NDVI over {n_act} growing-season dates, as deviation from the parcel mean")
    figure(fig / "zones.png", W * 0.66, max_h=112 * mm, caption=
           "Management zones from the season-average NDVI. Zones that stay below or above average over the whole season "
           "usually reflect soil, water or establishment differences."
           + (" Blue dashed line: zones that were also weak in earlier seasons." if r["known_zones"] else ""))
    base = a.n_rate
    rate_of = [base * 0.8, base * 0.9, base, base * 1.1, base * 1.2] if a.strategy == "potential" else \
        [base * 1.2, base * 1.1, base, base * 0.9, base * 0.8]
    rows = [[Paragraph(h, S["cellb"]) for h in ("Zone", "Area [ha]", "Coverage [%]", "Mean NDVI", "Deviation [%]",
                                                 "Example N rate [kg/ha]", "Amount [kg N]")]]
    tot_amt = 0.0
    zst = []
    for i, zr in enumerate(zone_rows, 1):
        amt = zr["ha"] * rate_of[zr["k"]]
        tot_amt += amt
        rows.append(["", f"{zr['ha']:.2f}", f"{zr['share']:.1f}", "-" if np.isnan(zr["mean"]) else f"{zr['mean']:.3f}",
                     "-" if np.isnan(zr["dev"]) else f"{zr['dev']:+.1f}", f"{rate_of[zr['k']]:.0f}", f"{amt:,.0f}"])
        zst.append(("BACKGROUND", (0, i), (0, i), colors.HexColor(ZONE_COL[zr["k"]])))
    tha = sum(z["ha"] for z in zone_rows)
    rows.append([Paragraph("<b>Total</b>", S["cell"]), f"{tha:.2f}", "100.0", f"{zfm:.3f}", "-", f"{tot_amt / tha:.0f}",
                 f"{tot_amt:,.0f}"])
    E.append(Paragraph("Zone table", S["h2"]))
    E.append(grid_table(rows, [16 * mm, 20 * mm, 22 * mm, 21 * mm, 22 * mm, 34 * mm, W - 135 * mm],
                        st=zst + [("FONT", (0, 1), (-1, -1), "Body", 7.8), ("ALIGN", (1, 0), (-1, -1), "RIGHT")]))
    E.append(Spacer(1, 6))
    P(f"Zone limits: deviation of {zedges[0]:+.1f} %, {zedges[1]:+.1f} %, {zedges[2]:+.1f} % and {zedges[3]:+.1f} % from the "
      "parcel mean (0.5 and 1.5 standard deviations). Cell size 10 m. "
      f"<b>The nitrogen rates are an illustration only</b> ({'more N where the crop does best' if a.strategy == 'potential' else 'more N where the crop is weaker'}, "
      f"base {base:.0f} kg N/ha); the agronomist sets the real rates after soil sampling. The zones are exported as "
      "<i>zones.geojson</i> for farm software and variable-rate spreaders.", "small")
    E.append(PageBreak())

    # ---- alerts / annotations
    asec = zsec + 1
    H1(f"{asec}. Alerts and Annotations", f"{len(alerts)} alert zone(s), {len(r['known_zones'])} zone(s) weak every year")
    figure(fig / "annotations.png", W * 0.66, max_h=95 * mm, caption=
           "Annotations on the greenest clear date. Magenta: alert zones (A). Light blue: zones that were weak in earlier "
           "seasons too (K). All area annotations: "
           f"{sum(x['area_ha'] for x in alerts) + sum(k['area_ha'] for k in r['known_zones']):.2f} ha.")
    tr4326 = lambda m: lonlat(fd.grid, np.nonzero(m)[1].mean() + 0.5, np.nonzero(m)[0].mean() + 0.5)  # noqa: E731
    rows = [[Paragraph(h, S["cellb"]) for h in ("Name", "Priority", "Position (WGS84)", "Area", "Seen", "Description", "Colour")]]
    for i, al in enumerate(alerts, 1):
        x, y = tr4326(al["mask"])
        rows.append([f"A{i:02d}", al["priority"], f"{y:.6f}, {x:.6f}", f"{al['area_ha']:.2f} ha",
                     Paragraph(f"{al['first_seen']:%d.%m} - {al['last_seen']:%d.%m}<br/>{al['times_seen']} images", S["cell"]),
                     Paragraph(al["cause_text"], S["cell"]), "Magenta"])
    for j, kz in enumerate(r["known_zones"], 1):
        x, y = tr4326(kz["mask"])
        rows.append([f"K{j:02d}", "Info", f"{y:.6f}, {x:.6f}", f"{kz['area_ha']:.2f} ha", "past seasons",
                     Paragraph(("Strongly" if kz["mean_hist_z"] <= -3 else "Somewhat") + f" below the parcel average in {yrs} too: "
                               "soil, slope, drainage or a separate field.", S["cell"]),
                     "Light blue"])
    if len(rows) == 1:
        rows.append(["-", "-", "-", "-", "-", Paragraph("No alerts this season.", S["cell"]), "-"])
    E.append(grid_table(rows, [12 * mm, 15 * mm, 32 * mm, 16 * mm, 20 * mm, W - 113 * mm, 18 * mm], repeat=1,
                        st=[("FONT", (0, 1), (-1, -1), "Body", 7.6)]))
    E.append(PageBreak())
    for i, al in enumerate(alerts, 1):
        x, y = tr4326(al["mask"])
        block = [Paragraph(f"Alert A{i:02d}", S["h2"]),
                 kv_table([("Location", f"{y:.6f}, {x:.6f} (WGS84)"), ("Area", f"{al['area_ha']} ha on the alert date, "
                                                                              f"{al['last_area_ha']} ha when last seen"),
                           ("Dates", f"first seen {al['first_seen']:%d %b}, alerted {al['alert_day']:%d %b}, last seen "
                                     f"{al['last_seen']:%d %b} ({al['times_seen']} images)"),
                           ("Priority", al["priority"]), ("Reading", al["cause_text"]),
                           ("Next step", "No field visit needed this season; keep watching next season." if al["priority"] in ("Low", "Info")
                            else "Drone check: area exported in flights.kml (zone + 20 m), close-ups, agronomist confirms.")], S, 26 * mm, W - 26 * mm),
                 Spacer(1, 4), img(fig / f"alert_{i:02d}.png", W),
                 Paragraph(f"<b>Figure {fig_no[0] + i}.</b> Alert A{i:02d}: true colour and {al['primary'].upper()} on "
                           f"{al['alert_day']:%d %B} (zone outlined), and the zone's NDVI against the parcel median.", S["caption"]),
                 Spacer(1, 8)]
        E.append(KeepTogether(block))
    fig_no[0] += len(alerts)
    if alerts:
        E.append(PageBreak())

    # ---- next steps
    H1(f"{asec + 1}. Recommendations and Next Steps", "What we would do next on this parcel")
    steps = []
    if big_known:
        steps.append(("Check the field structure", f"Ask the farm whether {kname} is a separate field (another variety, sowing date "
                      "or user). If so, monitor it with its own outline from next season."))
    if urgent:
        steps.append(("Drone check of the alert zones", f"{len(urgent)} area(s), {sum(x['area_ha'] for x in urgent):.1f} ha. A DJI Mavic 3M maps the zones "
                      "in multispectral, then flies back at 3-5 m for close-up photos of each weak spot. Our classifier and a "
                      "second AI model suggest the cause; a licensed agronomist confirms it before any treatment."))
    steps.append(("Soil sampling by zone", "Take composite soil samples in the weakest and strongest zones (and in any weak-every-year zone). "
                  "If soil explains the difference, the zones can drive variable-rate fertiliser and seeding."))
    steps.append(("Watch from sowing", f"For {s1.year + 1}, the satellite watch runs from sowing with an alert within 1-2 days "
                  "of each clear image, so problems are seen while they can still be treated."))
    steps.append(("Exports for your tools", "zones.geojson and alerts.geojson (farm software, GIS), flights.kml (DJI Pilot 2), "
                  "timeline.csv (all index values per date)."))
    steps = [tuple(x) for x in notes["steps"]] + steps[-1:] if "steps" in notes else steps
    rows = [[Paragraph(h, S["cellb"]) for h in ("#", "Action", "Details")]]
    rows += [[str(i), Paragraph(f"<b>{a_}</b>", S["cell"]), Paragraph(b_, S["cell"])] for i, (a_, b_) in enumerate(steps, 1)]
    E.append(grid_table(rows, [8 * mm, 42 * mm, W - 50 * mm]))
    E.append(Spacer(1, 10))
    E.append(Paragraph("Delivered files", S["h2"]))
    files = [("report.pdf", "This report"), ("zones.geojson", "Management zones with area, mean NDVI and deviation"),
             ("alerts.geojson", "Alert zones, flight areas and weak-every-year zones"),
             ("flights.kml", "Drone flight areas for DJI Pilot 2 (Route > Import KML)"),
             ("timeline.csv", "Parcel median NDVI, NDRE, NDMI and crop stage per clear date")]
    E.append(grid_table([[Paragraph(h, S["cellb"]) for h in ("File", "Content")]] +
                        [[Paragraph(f"<i>{x}</i>", S["cell"]), Paragraph(y, S["cell"])] for x, y in files], [40 * mm, W - 40 * mm]))
    E.append(PageBreak())

    # ---- appendix A: dates
    H1("Appendix A. Clear Dates", "Every cloud-free Sentinel-2 image used in the season")
    rows = [[Paragraph(h, S["cellb"]) for h in ("Date", "Stage", "Clear [%]", "NDVI", "NDRE", "NDMI", "Zones flagged")]]
    for row in r["timeline"]:
        rows.append([row["date"], row["stage"], f"{row['clear_pct']:.0f}", f"{row['median_ndvi']:.3f}",
                     f"{row['median_ndre']:.3f}", f"{row['median_ndmi']:.3f}", str(row["zones"]) if row["test"] else "-"])
    E.append(grid_table(rows, [26 * mm, 24 * mm, 20 * mm, 20 * mm, 20 * mm, 20 * mm, W - 130 * mm], zebra=True, repeat=1,
                        st=[("FONT", (0, 1), (-1, -1), "Body", 7.6), ("ALIGN", (2, 1), (-1, -1), "RIGHT"),
                            ("TOPPADDING", (0, 1), (-1, -1), 2), ("BOTTOMPADDING", (0, 1), (-1, -1), 2)]))
    E.append(PageBreak())

    # ---- appendix B: references
    H1("Appendix B. References and Data", "Sources, licences and disclaimer")
    refs_txt = [
        "Gao, B.-C. (1996). NDWI - A normalized difference water index for remote sensing of vegetation liquid water from "
        "space. <i>Remote Sensing of Environment</i>, 58(3), 257-266.",
        "Gitelson, A., &amp; Merzlyak, M. N. (1994). Spectral reflectance changes associated with autumn senescence of "
        "<i>Aesculus hippocastanum</i> L. and <i>Acer platanoides</i> L. leaves. <i>Journal of Plant Physiology</i>, 143(3), 286-292.",
        "Rouse, J. W., Haas, R. H., Schell, J. A., &amp; Deering, D. W. (1974). Monitoring vegetation systems in the Great "
        "Plains with ERTS. <i>Third ERTS Symposium</i>, NASA SP-351, 309-317.",
        "Schneider, M., Schelte, T., Schmitz, F., &amp; Körner, M. (2023). EuroCrops: The largest harmonized open crop "
        "dataset across the European Union. <i>Scientific Data</i>, 10, 612.",
        "European Space Agency. Sentinel-2 User Handbook and Level-2A Product Specification.",
    ]
    for t in refs_txt:
        E.append(Paragraph(t, ParagraphStyle("ref", parent=S["body"], leftIndent=12, firstLineIndent=-12, alignment=0)))
    E.append(Paragraph("Data and licences", S["h2"]))
    bullets([f"Contains modified Copernicus Sentinel data {years}, processed by SIMERGO Labs. Accessed through AWS Earth "
             "Search (Element 84), collection sentinel-2-c1-l2a.",
             "Parcel outline: Romanian LPIS, Ministry of Regional Development and Public Administration (spatial.mdrap.ro), "
             "via EuroCrops / fiboa (source.coop/fiboa/data/ec_ro). Licence CC BY-SA 4.0.",
             "Maps are north-up in UTM; scale bars are approximate."])
    E.append(Paragraph("Disclaimer", S["h2"]))
    P("This report is a test produced to demonstrate the SIMERGO Labs service. It is based on satellite data only, with no "
      "field verification, and the crop type is inferred. Vegetation indices show differences in crop cover and vigour, not "
      "their cause. Any treatment decision must be based on a field inspection and the advice of a licensed agronomist. "
      "SIMERGO Labs accepts no liability for decisions taken on the basis of this test report.")

    doc.multiBuild(E)
    print(f"written {out / 'report.pdf'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fields", required=True, help="GeoJSON with the one parcel to report")
    ap.add_argument("--reference", default="", help="nearby parcels (fetched too), used for comparison only")
    ap.add_argument("--season", required=True)
    ap.add_argument("--history", default="")
    ap.add_argument("--weather", action="store_true")
    ap.add_argument("--place", default="Romania", help='e.g. "Călărași County, Romania"')
    ap.add_argument("--n-rate", type=float, default=60.0, help="base example nitrogen rate for the zone table, kg N/ha")
    ap.add_argument("--strategy", choices=("potential", "compensate"), default="potential")
    ap.add_argument("--notes", default="", help="analyst review JSON: findings, known_text, alerts{A01:{priority,reading}}, "
                                                "actions, steps")
    ap.add_argument("--logo", default="logo/logo_email.png")
    ap.add_argument("--cache", default=str(DEFAULT_CACHE))
    ap.add_argument("--out", required=True)
    build(ap.parse_args())


if __name__ == "__main__":
    main()
