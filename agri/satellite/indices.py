"""Reflectance, cloud mask and vegetation indices.

NDVI = (NIR - Red) / (NIR + Red)            B8, B4   10 m  how much green plant
NDRE = (NIR08 - RedEdge1) / (NIR08 + RE1)   B8A, B5  20 m  chlorophyll / nitrogen; does not saturate like NDVI
NDMI = (NIR - SWIR16) / (NIR + SWIR16)      B8, B11  20 m  water in the leaves
"""
from __future__ import annotations

import cv2
import numpy as np

INDEX_BANDS = {"ndvi": ("nir", "red"), "ndre": ("nir08", "re1"), "ndmi": ("nir", "swir16")}

# ESA scene classification: 4 vegetation, 5 not vegetated (bare soil). Everything else is unusable for us:
# 0 nodata, 1 saturated, 2 dark/topographic shadow, 3 cloud shadow, 6 water, 7 unclassified,
# 8/9 cloud medium/high probability, 10 thin cirrus, 11 snow.
SCL_CLEAR = (4, 5)
CLOUDY = (3, 8, 9, 10)  # cloud shadow, cloud medium/high, cirrus


def reflectance(dn: np.ndarray, scale: float = 1e-4, offset: float = -0.1) -> np.ndarray:
    r = dn.astype(np.float32) * scale + offset
    r[dn == 0] = np.nan
    return r


def norm_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    s = a + b
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (a - b) / s
    out[~np.isfinite(out) | (np.abs(s) < 1e-4)] = np.nan
    return np.clip(out, -1, 1)


def clear_mask(scl: np.ndarray, dilate_px: int = 4) -> np.ndarray:
    """True where the pixel is clear; clouds/shadows grown by `dilate_px` because their edges are missed."""
    bad = ~np.isin(scl, SCL_CLEAR)
    if dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
        # only grow real clouds/shadows/snow, not the "nodata" border or bare-soil/water classes
        cloudy = np.isin(scl, CLOUDY + (11,)).astype(np.uint8)
        bad |= cv2.dilate(cloudy, k).astype(bool)
    return ~bad


def cloud_nearby(scl: np.ndarray) -> bool:
    """Any cloud or cloud shadow in the field window: thin haze around it is often missed, so such a scene
    may not raise a single-image alert."""
    return bool(np.isin(scl, CLOUDY).any())


def compute(rec: dict) -> dict[str, np.ndarray]:
    """rec = one cached scene (bands + meta) -> {'ndvi','ndre','ndmi'} float32 arrays (NaN where invalid)."""
    so = rec["meta"]["scale_offset"]
    refl = {b: reflectance(rec[b], *so[b]) for b in ("red", "nir", "re1", "nir08", "swir16")}
    return {name: norm_diff(refl[a], refl[b]) for name, (a, b) in INDEX_BANDS.items()}
