"""Search Sentinel-2 L2A scenes on AWS Earth Search (free, no account).

Collection `sentinel-2-c1-l2a` = ESA Collection-1 reprocessing: surface reflectance, cloud-optimised GeoTIFFs,
scale/offset stored per band in `raster:bands` (DN * 0.0001 - 0.1), so the 2022 baseline-04.00 offset change is
already harmonised.

Copernicus Sentinel data are free for commercial use; outputs must credit
"Contains modified Copernicus Sentinel data [year]".
"""
from __future__ import annotations

import time

import requests

EARTH_SEARCH = "https://earth-search.aws.element84.com/v1/search"
COLLECTION = "sentinel-2-c1-l2a"
# older Earth Search collection; fills gaps in Collection-1 (2022 is almost empty there). Its items also carry
# per-band scale/offset in raster:bands (offset -0.1 from processing baseline 04.00, 0 before), so reading is identical.
FALLBACK = "sentinel-2-l2a"


def search(bbox: tuple[float, float, float, float], start: str, end: str, max_cloud: float = 80.0,
           months: set[int] | None = None, collection: str = COLLECTION, timeout: float = 60.0) -> list[dict]:
    """All scenes touching `bbox` (lon/lat) between `start` and `end` (YYYY-MM-DD), oldest first.

    `max_cloud` filters on the whole-tile cloud cover; the real check is done per field with the SCL layer.
    `months` keeps only scenes taken in those calendar months.
    """
    body = {
        "collections": [collection],
        "bbox": list(bbox),
        "datetime": f"{start}T00:00:00Z/{end}T23:59:59Z",
        "query": {"eo:cloud_cover": {"lte": max_cloud}},
        "limit": 200,
    }
    items, url, method = [], EARTH_SEARCH, "POST"
    while url:
        for attempt in range(4):
            try:
                r = (requests.post(url, json=body, timeout=timeout) if method == "POST"
                     else requests.get(url, timeout=timeout))
                r.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
        page = r.json()
        items.extend(page.get("features", []))
        nxt = next((l for l in page.get("links", []) if l.get("rel") == "next"), None)
        if not nxt:
            break
        url, method = nxt["href"], nxt.get("method", "GET")
        if method == "POST":
            body = nxt.get("body", body)
    if months:
        items = [i for i in items if int(i["properties"]["datetime"][5:7]) in months]
    items.sort(key=lambda i: i["properties"]["datetime"])
    return items


def band_scale_offset(item: dict, asset: str) -> tuple[float, float]:
    rb = (item["assets"][asset].get("raster:bands") or [{}])[0]
    return float(rb.get("scale", 1e-4)), float(rb.get("offset", 0.0))
