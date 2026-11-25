"""The anomaly tests. Pure numpy, no I/O, so they can be unit-tested on synthetic fields.

A  worse than its own field   robust z = (x - median) / (1.4826 * MAD) < z_thr
B  sudden drop                change since the last clear image minus the field's median change
C  new this year              z minus the pixel's average z in past seasons (soil zones that are always weak drop out)
D  field worse than neighbours  done in monitor.py on field medians
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage


@dataclass
class Params:
    z_thr: float = -2.0            # A: pixel this many robust SDs below the field median
    z_new_thr: float = -1.5        # C: and this much worse than its usual position (when history exists)
    min_abs_gap: float = 0.05      # A: and at least this far below the median in index units (ignores tiny spreads)
    drop_abs: float = -0.08        # B: change vs field change, index units
    drop_z: float = -2.5           # B: and robust z of that change
    drop_own: float = -0.05        # B: and the pixel itself must really go down (slower growth is not a drop)
    drop_confirm_abs: float = -0.25  # B: drops this large are alerted from a single image (else wait for 2nd)
    max_gap_days: int = 20         # B: only compare with an image at most this old
    min_area_ha: float = 0.2       # smallest zone worth a drone visit (20 pixels at 10 m)
    open_px: int = 1               # morphological opening radius to remove speckle
    min_valid_frac: float = 0.7    # skip a date if less than this share of the field is clear
    mad_floor: float = 0.02        # robust SD never below this (uniform fields would explode z)
    active_min: float = 0.3        # field median NDVI below this = bare / emergence: no pixel alerts
    ndre_switch: float = 0.75      # field median NDVI above this = canopy saturated: test NDRE instead
    hist_min_obs: int = 3          # history z needs at least this many past observations per pixel
    track_overlap: float = 0.3     # a zone continues an earlier one if this share of it overlaps
    max_zone_share: float = 0.25   # a "zone" bigger than this share of the field = two crops / wrong outline, not an alert
    ripening_drop: float = 0.10    # after the peak, once the field median fell this much: ripening, no pixel alerts
    buffer_m: float = 15.0         # inner buffer of the field outline (mixed edge pixels)
    flight_buffer_m: float = 20.0  # flight polygon = zone grown by this much
    res: float = 10.0

    @property
    def min_px(self) -> int:
        return max(1, int(np.ceil(self.min_area_ha * 10_000 / (self.res * self.res))))


def robust_z(x: np.ndarray, mask: np.ndarray, mad_floor: float = 0.02) -> tuple[np.ndarray, float, float]:
    """Robust z-score inside `mask`; NaN elsewhere. Returns (z, median, robust_sd)."""
    v = x[mask & np.isfinite(x)]
    z = np.full(x.shape, np.nan, np.float32)
    if v.size < 10:
        return z, float("nan"), float("nan")
    med = float(np.median(v))
    sd = max(1.4826 * float(np.median(np.abs(v - med))), mad_floor)
    sel = mask & np.isfinite(x)
    z[sel] = (x[sel] - med) / sd
    return z, med, sd


def spatial_flag(x: np.ndarray, mask: np.ndarray, p: Params, z_hist: np.ndarray | None = None):
    """Test A (+C when history is given). Returns (flag, z, z_new, median)."""
    z, med, sd = robust_z(x, mask, p.mad_floor)
    flag = (z < p.z_thr) & ((x - med) < -p.min_abs_gap)
    z_new = None
    if z_hist is not None:
        z_new = z - np.nan_to_num(z_hist, nan=0.0)
        has_hist = np.isfinite(z_hist)
        # where we know the pixel's history, it must also be clearly worse than usual
        flag &= ~has_hist | (z_new < p.z_new_thr)
    return flag & mask, z, z_new, med


def drop_flag(x: np.ndarray, x_prev: np.ndarray, mask: np.ndarray, p: Params):
    """Test B. Returns (flag, rel_change, big) where big = drops large enough to alert at once."""
    both = mask & np.isfinite(x) & np.isfinite(x_prev)
    d = x - x_prev
    if both.sum() < 10:
        nan = np.full(x.shape, np.nan, np.float32)
        return np.zeros(x.shape, bool), nan, np.zeros(x.shape, bool)
    rel = (d - np.median(d[both])).astype(np.float32)
    rel[~both] = np.nan
    zrel, _, _ = robust_z(rel, both, p.mad_floor)
    flag = both & (rel < p.drop_abs) & (zrel < p.drop_z) & (d < p.drop_own)
    return flag, rel, flag & (rel < p.drop_confirm_abs)


def clean(flag: np.ndarray, open_px: int) -> np.ndarray:
    if open_px <= 0:
        return flag
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * open_px + 1, 2 * open_px + 1))
    return cv2.morphologyEx(flag.astype(np.uint8), cv2.MORPH_OPEN, k).astype(bool)


@dataclass
class Patch:
    mask: np.ndarray
    n_px: int
    area_ha: float
    centroid_rc: tuple[float, float]
    elongation: float              # sqrt of eigenvalue ratio: 1 = round blob, >5 = stripe
    stats: dict = field(default_factory=dict)


def elongation(rows: np.ndarray, cols: np.ndarray) -> float:
    if rows.size < 3:
        return 1.0
    c = np.cov(np.stack([rows, cols]).astype(float))
    ev = np.sort(np.linalg.eigvalsh(c))
    return float(np.sqrt(max(ev[1], 1e-9) / max(ev[0], 0.0833)))  # 1/12 = variance of a 1-pixel-wide line


def patches(flag: np.ndarray, p: Params, layers: dict[str, np.ndarray] | None = None) -> list[Patch]:
    """Connected zones (8-neighbour) of at least min_area_ha, with mean values of `layers` inside each."""
    lab, n = ndimage.label(clean(flag, p.open_px), structure=np.ones((3, 3), int))
    out = []
    for i in range(1, n + 1):
        m = lab == i
        k = int(m.sum())
        if k < p.min_px:
            continue
        rows, cols = np.nonzero(m)
        stats = {}
        for name, arr in (layers or {}).items():
            if arr is None:
                continue
            v = arr[m]
            v = v[np.isfinite(v)]
            stats[name] = float(v.mean()) if v.size else float("nan")
        out.append(Patch(m, k, k * p.res * p.res / 10_000, (float(rows.mean()), float(cols.mean())),
                         elongation(rows, cols), stats))
    out.sort(key=lambda q: -q.n_px)
    return out


def history_z(stack: list[np.ndarray], min_obs: int) -> np.ndarray | None:
    """Average z per pixel over past observations; NaN where fewer than `min_obs`."""
    if not stack:
        return None
    a = np.stack(stack).astype(np.float32)
    ok = np.isfinite(a)
    n = ok.sum(0)
    m = np.where(ok, a, 0).sum(0) / np.maximum(n, 1)
    m[n < min_obs] = np.nan
    return m.astype(np.float32)


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Share of `a` covered by `b`."""
    na = int(a.sum())
    return float((a & b).sum()) / na if na else 0.0
