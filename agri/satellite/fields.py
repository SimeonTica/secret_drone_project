"""Field outlines (GeoJSON, WGS84) -> a 10 m pixel grid in UTM and boolean masks."""
from __future__ import annotations

import json
from dataclasses import dataclass, field as dc_field
from pathlib import Path

import cv2
import numpy as np
from pyproj import Transformer


@dataclass
class Field:
    id: str
    name: str
    crop: str
    rings: list[list[tuple[float, float]]]  # polygon rings in lon/lat; first = outer, rest = holes
    props: dict = dc_field(default_factory=dict)

    @property
    def lonlat_bounds(self) -> tuple[float, float, float, float]:
        pts = np.array(self.rings[0])
        return float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())


@dataclass
class Grid:
    """North-up pixel grid. (x0, y0) is the top-left corner in metres of `epsg`."""
    epsg: int
    x0: float
    y0: float
    width: int
    height: int
    res: float = 10.0

    @property
    def transform(self):
        from affine import Affine
        return Affine(self.res, 0.0, self.x0, 0.0, -self.res, self.y0)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return self.x0, self.y0 - self.height * self.res, self.x0 + self.width * self.res, self.y0

    def to_pixel(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map coordinates -> fractional (col, row); pixel centres sit at .5."""
        return (np.asarray(x) - self.x0) / self.res, (self.y0 - np.asarray(y)) / self.res

    def to_map(self, col: np.ndarray, row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.x0 + np.asarray(col) * self.res, self.y0 - np.asarray(row) * self.res

    def sub(self, col0: int, row0: int, width: int, height: int) -> "Grid":
        x, y = self.to_map(col0, row0)
        return Grid(self.epsg, float(x), float(y), width, height, self.res)

    def to_dict(self) -> dict:
        return dict(epsg=self.epsg, x0=self.x0, y0=self.y0, width=self.width, height=self.height, res=self.res)

    @staticmethod
    def from_dict(d: dict) -> "Grid":
        return Grid(int(d["epsg"]), float(d["x0"]), float(d["y0"]), int(d["width"]), int(d["height"]), float(d["res"]))


def load_fields(path: str | Path) -> list[Field]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    feats = data["features"] if data.get("type") == "FeatureCollection" else [data]
    out = []
    for i, f in enumerate(feats):
        geom, props = f["geometry"], f.get("properties") or {}
        if geom["type"] == "Polygon":
            rings = geom["coordinates"]
        elif geom["type"] == "MultiPolygon" and len(geom["coordinates"]) == 1:
            rings = geom["coordinates"][0]
        else:
            raise ValueError(f"feature {i}: only Polygon (or single-part MultiPolygon) is supported, got {geom['type']}")
        fid = str(props.get("id", f.get("id", f"field{i + 1}")))
        out.append(Field(fid, str(props.get("name", fid)), str(props.get("crop", "unknown")),
                         [[(float(x), float(y)) for x, y, *_ in r] for r in rings], props))
    ids = [f.id for f in out]
    if len(set(ids)) != len(ids):
        raise ValueError("field ids must be unique")
    return out


def utm_epsg(lon: float, lat: float) -> int:
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


def grid_for(fields: list[Field], res: float = 10.0, margin_m: float = 40.0, epsg: int | None = None) -> Grid:
    """Smallest res-aligned grid covering all fields (plus a margin)."""
    lon0 = min(f.lonlat_bounds[0] for f in fields); lat0 = min(f.lonlat_bounds[1] for f in fields)
    lon1 = max(f.lonlat_bounds[2] for f in fields); lat1 = max(f.lonlat_bounds[3] for f in fields)
    epsg = epsg or utm_epsg((lon0 + lon1) / 2, (lat0 + lat1) / 2)
    tr = Transformer.from_crs(4326, epsg, always_xy=True)
    xs, ys = [], []
    for f in fields:
        x, y = tr.transform(*np.array(f.rings[0]).T)
        xs.append(x); ys.append(y)
    xs, ys = np.concatenate(xs), np.concatenate(ys)
    x0 = np.floor((xs.min() - margin_m) / res) * res
    y0 = np.ceil((ys.max() + margin_m) / res) * res
    x1 = np.ceil((xs.max() + margin_m) / res) * res
    y1 = np.floor((ys.min() - margin_m) / res) * res
    return Grid(epsg, float(x0), float(y0), int(round((x1 - x0) / res)), int(round((y0 - y1) / res)), res)


def rasterize(field: Field, grid: Grid) -> np.ndarray:
    """Boolean mask of pixels whose centre is inside the field (holes removed)."""
    tr = Transformer.from_crs(4326, grid.epsg, always_xy=True)
    mask = np.zeros((grid.height, grid.width), np.uint8)
    for k, ring in enumerate(field.rings):
        x, y = tr.transform(*np.array(ring).T)
        col, row = grid.to_pixel(x, y)
        # cv2 fills pixel (c, r) when its integer centre is inside; our centres are at +0.5
        pts = np.round(np.stack([col - 0.5, row - 0.5], 1) * 16).astype(np.int32)
        cv2.fillPoly(mask, [pts], 0 if k else 1, lineType=cv2.LINE_8, shift=4)
    return mask.astype(bool)


def inner(mask: np.ndarray, buffer_m: float, res: float = 10.0) -> np.ndarray:
    """Shrink a field mask inward so edge pixels (road, hedge, neighbour's crop) are dropped."""
    px = int(round(buffer_m / res))
    if px <= 0:
        return mask.copy()
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.erode(mask.astype(np.uint8), k, borderValue=0).astype(bool)


def area_ha(mask: np.ndarray, res: float = 10.0) -> float:
    return float(mask.sum()) * res * res / 10_000.0
