"""Crop stage from the field's own median NDVI curve (no crop calendar needed).

bare        before the season peak and median NDVI < active_min (soil / emergence): no pixel alerts
active      growing or at peak: alerts allowed
ripening    after the peak and > ripening_drop below it: uneven ripening is normal, no pixel alerts
harvested   after the peak the median fell below 0.35 and lost > 0.25 from the peak: no alerts (whole field drops)
"""
from __future__ import annotations

from datetime import date

import numpy as np


def smooth(values: list[float]) -> np.ndarray:
    """Running median of 3: removes single bad (hazy) dates without shifting the curve."""
    v = np.asarray(values, float)
    if v.size < 3:
        return v
    pad = np.concatenate([[v[0]], v, [v[-1]]])
    return np.median(np.stack([pad[:-2], pad[1:-1], pad[2:]]), axis=0)


def stages(days: list[date], medians: list[float], active_min: float = 0.3, ripening_drop: float = 0.10) -> list[str]:
    if not days:
        return []
    s = smooth(medians)
    ipk = int(np.argmax(s))
    peak = s[ipk]
    out = []
    harvested = False
    for i, v in enumerate(s):
        raw = medians[i]
        if i > ipk and (v < 0.35 and peak - v > 0.25 or raw < 0.3 and peak - raw > 0.35):
            harvested = True
        if harvested:
            out.append("harvested")
        elif i > ipk and peak - v > ripening_drop:
            out.append("ripening")
        elif v < active_min and i <= ipk:
            out.append("bare")
        elif v < active_min:
            out.append("senescent")
        else:
            out.append("active")
    return out


def crop_group(days: list[date], medians: list[float]) -> str:
    """'winter' (wheat/barley/rapeseed: already green in March-mid April), 'summer' (maize/sunflower/soy: bare until
    May, peak from June) or 'unknown'."""
    if len(days) < 4:
        return "unknown"
    s = smooth(medians)
    ipk = int(np.argmax(s))
    if s[ipk] < 0.45:
        return "unknown"
    early = [v for d, v in zip(days, s) if (d.month, d.day) <= (4, 15)]
    if early:
        e = float(np.median(early))
        if e >= 0.4:
            return "winter"
        if e < 0.35 and days[ipk].month >= 6:
            return "summer"
        return "unknown"
    return "winter" if days[ipk].month <= 5 else "summer"
