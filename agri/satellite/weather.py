"""Optional storm check from the free Open-Meteo archive (no key).

Only a rounded location (0.05 deg, about 5 km) is sent, never field outlines or names.
"""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import requests

URL = "https://archive-api.open-meteo.com/v1/archive"
HAIL_CODES = {96, 99}  # thunderstorm with hail


def daily(lat: float, lon: float, start: date, end: date, cache: Path) -> dict[str, dict]:
    lat, lon = round(lat / 0.05) * 0.05, round(lon / 0.05) * 0.05
    path = cache / f"meteo_{lat:.2f}_{lon:.2f}_{start}_{end}.json"
    if path.exists():
        data = json.loads(path.read_text())
    else:
        r = requests.get(URL, params=dict(latitude=f"{lat:.2f}", longitude=f"{lon:.2f}", start_date=str(start),
                                          end_date=str(end), timezone="Europe/Bucharest",
                                          daily="precipitation_sum,wind_gusts_10m_max,weather_code"), timeout=60)
        r.raise_for_status()
        data = r.json()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
    d = data["daily"]
    return {t: dict(rain=p, gust=g, code=c) for t, p, g, c in
            zip(d["time"], d["precipitation_sum"], d["wind_gusts_10m_max"], d["weather_code"])}


def storm_between(days: dict[str, dict], d0: date, d1: date, rain_mm: float = 25.0, gust_kmh: float = 60.0) -> dict | None:
    """Strongest storm sign between two image dates (exclusive of d0), or None."""
    hits = []
    t = d0 + timedelta(days=1)
    while t <= d1:
        w = days.get(str(t))
        if w:
            parts = []
            if w["code"] in HAIL_CODES:
                parts.append("thunderstorm with hail")
            if (w["rain"] or 0) >= rain_mm:
                parts.append(f"{w['rain']:.0f} mm rain")
            if (w["gust"] or 0) >= gust_kmh:
                parts.append(f"gusts {w['gust']:.0f} km/h")
            if parts:
                hits.append(f"{t:%d %b}: " + ", ".join(parts))
        t += timedelta(days=1)
    return {"text": "; ".join(hits) + " (model data, check locally)"} if hits else None
