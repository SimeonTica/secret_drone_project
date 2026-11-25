"""Download the field windows of each Sentinel-2 scene once and cache them as small .npz files.

One read per band covers all fields (they share one UTM grid); each field's crop is then saved to
    <cache>/<field_id>/<item_id>.npz
Scenes that don't cover a field (other tile / orbit edge) are remembered as empty so they are not re-read.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .fields import Field, Grid, grid_for, rasterize
from .stac import FALLBACK, band_scale_offset, search

# our name -> Earth Search asset key; reflectance bands are uint16 DN, scl is the ESA scene classification
BANDS = {"red": "red", "nir": "nir", "re1": "rededge1", "nir08": "nir08", "swir16": "swir16", "scl": "scl"}
GDAL_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                GDAL_HTTP_MULTIRANGE="YES", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
                GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2", VSI_CACHE="TRUE")
DEFAULT_CACHE = Path("data/agri/s2cache")


def _read(href: str, grid: Grid, nearest: bool) -> np.ndarray:
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    with rasterio.Env(**GDAL_ENV), rasterio.open(href) as src, WarpedVRT(
            src, crs=f"EPSG:{grid.epsg}", transform=grid.transform, width=grid.width, height=grid.height,
            resampling=Resampling.nearest if nearest else Resampling.bilinear, src_nodata=0, nodata=0) as vrt:
        return vrt.read()


def field_windows(fields: list[Field], grid: Grid, margin_px: int = 3) -> dict[str, tuple[int, int, int, int]]:
    """(col0, row0, width, height) of each field inside the shared grid."""
    out = {}
    for f in fields:
        m = rasterize(f, grid)
        if not m.any():
            raise ValueError(f"field {f.id} has no pixels on the grid")
        rows, cols = np.nonzero(m)
        c0, r0 = max(cols.min() - margin_px, 0), max(rows.min() - margin_px, 0)
        c1, r1 = min(cols.max() + margin_px + 1, grid.width), min(rows.max() + margin_px + 1, grid.height)
        out[f.id] = (int(c0), int(r0), int(c1 - c0), int(r1 - r0))
    return out


def scene_key(item: dict) -> tuple:
    p = item["properties"]
    tile = p.get("grid:code") or f"MGRS-{p.get('mgrs:utm_zone')}{p.get('mgrs:latitude_band')}{p.get('mgrs:grid_square')}"
    return p.get("platform"), p["datetime"][:10], tile


def merge_collections(main: list[dict], fallback: list[dict]) -> list[dict]:
    """Collection-1 scenes plus fallback scenes for the same tile/day/satellite that Collection-1 lacks (e.g. 2022)."""
    have = {scene_key(i) for i in main}
    out = main + [i for i in fallback if scene_key(i) not in have]
    out.sort(key=lambda i: i["properties"]["datetime"])
    return out


def fetch(fields: list[Field], start: str, end: str, cache: Path = DEFAULT_CACHE, max_cloud: float = 80.0,
          months: set[int] | None = None, workers: int = 6, log=print) -> int:
    """Cache every scene in [start, end] for all fields. Returns the number of newly read scenes."""
    grid = grid_for(fields)
    if grid.width * grid.height > 4000 * 4000:
        raise ValueError("fields are spread too far apart for one read window; split the fields file by area")
    wins = field_windows(fields, grid)
    lon0 = min(f.lonlat_bounds[0] for f in fields); lat0 = min(f.lonlat_bounds[1] for f in fields)
    lon1 = max(f.lonlat_bounds[2] for f in fields); lat1 = max(f.lonlat_bounds[3] for f in fields)
    bbox = (lon0, lat0, lon1, lat1)
    items = merge_collections(search(bbox, start, end, max_cloud=max_cloud, months=months),
                              search(bbox, start, end, max_cloud=max_cloud, months=months, collection=FALLBACK))
    todo = [it for it in items if not all((cache / f.id / f"{it['id']}.npz").exists() for f in fields)]
    log(f"{len(items)} scenes found, {len(todo)} not cached yet")

    def one(it: dict) -> str:
        arrays = {}
        for name, asset in BANDS.items():
            arrays[name] = _read(it["assets"][asset]["href"], grid, nearest=(name == "scl"))[0]
        # 8-bit true colour for the report pictures (one read, 3 bands)
        arrays["rgb"] = np.moveaxis(_read(it["assets"]["visual"]["href"], grid, nearest=False), 0, -1)
        meta_base = dict(item=it["id"], datetime=it["properties"]["datetime"],
                         tile_cloud=it["properties"].get("eo:cloud_cover"), platform=it["properties"].get("platform"),
                         scale_offset={n: band_scale_offset(it, a) for n, a in BANDS.items() if n != "scl"})
        n_ok = 0
        for f in fields:
            c0, r0, w, h = wins[f.id]
            sub = {k: v[r0:r0 + h, c0:c0 + w] for k, v in arrays.items()}
            path = cache / f.id / f"{it['id']}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            meta = dict(meta_base, grid=grid.sub(c0, r0, w, h).to_dict())
            tmp = path.with_name(path.stem + ".part.npz")  # write then rename: no half files in the cache
            if not (sub["red"] > 0).any():  # scene doesn't cover this field
                np.savez_compressed(tmp, empty=np.array(True), meta=np.array(json.dumps(meta)))
            else:
                n_ok += 1
                np.savez_compressed(tmp, meta=np.array(json.dumps(meta)), **sub)
            os.replace(tmp, path)
        return f"{it['id']}: {n_ok}/{len(fields)} fields covered"

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for msg in ex.map(one, todo):
            done += 1
            log(f"[{done}/{len(todo)}] {msg}")
    return done


def load_cached(field_id: str, cache: Path = DEFAULT_CACHE, start: str | None = None, end: str | None = None) -> list[dict]:
    """Cached scenes of one field (empty ones skipped), oldest first. Each: dict(meta=..., <band>=array)."""
    out = []
    folder = cache / field_id
    if not folder.exists():
        return out
    for p in sorted(folder.glob("*.npz")):
        if p.name.endswith(".part.npz"):
            continue
        try:
            with np.load(p) as z:
                if "empty" in z.files:
                    continue
                meta = json.loads(str(z["meta"]))
                day = meta["datetime"][:10]
                if (start and day < start) or (end and day > end):
                    continue
                rec = {k: z[k] for k in z.files if k != "meta"}
        except (OSError, ValueError, EOFError) as e:  # half-written file (fetch still running) or corrupt
            print(f"skipping unreadable cache file {p.name}: {e}")
            continue
        rec["meta"] = meta
        out.append(rec)
    out.sort(key=lambda r: r["meta"]["datetime"])
    return out

