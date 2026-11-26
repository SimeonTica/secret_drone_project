"""Shared helpers for the solar PV data: Vietnam UAVPV paths/labels, temperature rendering, hot-spot score, registration."""
import collections
import csv
import glob
import os
import pathlib
import re

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
PV = ROOT / "data" / "pv"
VN = PV / "vn_uavpv" / "raw"
W, H = 640, 512
VN_CLASSES = ["SingleHotSpot", "MultiHotSpot", "Bypass", "ModuleOpenCircuit"]


# ---------------------------------------------------------------- Vietnam UAVPV
def vn_index():
    """(flight_id, image stem) -> npz path, for all 9,839 thermal frames."""
    idx = {}
    with open(VN / "derived/thermal_temperature_celsius/temperature_index.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            idx[(r["flight_id"], r["image_id"])] = VN / "derived/thermal_temperature_celsius" / r["rel_path"]
    return idx


def vn_temp(npz_path) -> np.ndarray:
    return np.load(npz_path)["temp_c"].astype(np.float32)


def vn_labels():
    """(flight_id, stem) -> list of (class_id, 4x2 pixel corners) for the 3,000 labelled frames."""
    out = {}
    for p in glob.glob(str(VN / "farm_0*/annotations/thermal_anomaly_obb/labels_yolo_obb/*/*.txt")):
        fl = os.path.basename(os.path.dirname(p)); stem = os.path.basename(p)[:-4]
        bx = []
        for line in open(p, encoding="utf-8"):
            v = line.split()
            if len(v) == 9:
                bx.append((int(v[0]), np.array(list(map(float, v[1:]))).reshape(4, 2) * [W, H]))
        out[(fl, stem)] = bx
    return out


def vn_reviewed():
    """(flight_id, stem) -> status ('positive' / 'reviewed_negative')."""
    out = {}
    for f in glob.glob(str(VN / "farm_0*/annotations/thermal_anomaly_obb/frames_reviewed.csv")):
        for r in csv.DictReader(open(f, encoding="utf-8")):
            out[(r["flight_id"], r["thermal_file"][:-4])] = r["status"]
    return out


def vn_frame_split():
    """(flight_id, stem) -> split row of metadata/splits/frame_label_split.csv."""
    out = {}
    for r in csv.DictReader(open(VN / "metadata/splits/frame_label_split.csv", encoding="utf-8")):
        out[(r["flight_id"], r["thermal_file"][:-4])] = r
    return out


def seq_no(stem: str) -> int:
    return int(re.findall(r"(\d{4})_T$", stem)[0])


# ---------------------------------------------------------------- temperature helpers
def _mode(v: np.ndarray) -> float:
    lo, hi = np.percentile(v, [2, 98])
    h, e = np.histogram(v, bins=np.arange(lo, hi + 0.25, 0.25))
    return float(e[np.argmax(h)] + 0.125)


def panel_temp(t: np.ndarray, sd_max=0.25) -> float:
    """Typical panel temperature of a frame = histogram mode of the SMOOTH pixels (5x5 spread < sd_max degC).

    Panel cells are smooth, vegetation/ground is textured. The plain histogram mode picked the ground in frames
    where ground covers most of the view (e.g. Vietnam BIM2 DJI_0161: 52.9 instead of 45.4 degC)."""
    mu = cv2.blur(t, (5, 5)); sd = np.sqrt(np.maximum(cv2.blur(t * t, (5, 5)) - mu * mu, 0))
    m = sd < sd_max
    return _mode(t[m]) if m.mean() > 0.05 else _mode(t)


def panel_ref(t: np.ndarray, block=32, sd_max=0.4, reach=1) -> np.ndarray:
    """LOCAL panel temperature map (same shape as t). Panels in one frame differ by several degC (tables, sun angle,
    gradients), so one value per frame was > 3 degC off for 8-10 % of labelled spots; this map for ~2-3 %.
    Per 32 px block: median of its smooth pixels (5x5 spread < sd_max); then the median over the 3x3 neighbouring
    blocks (~96 px), upsampled. Blocks without smooth pixels (vegetation, gaps) take their neighbours' value."""
    h, w = t.shape
    mu = cv2.blur(t, (5, 5)); sd = np.sqrt(np.maximum(cv2.blur(t * t, (5, 5)) - mu * mu, 0)); sm = sd < sd_max
    gh, gw = (h + block - 1) // block, (w + block - 1) // block
    g = np.full((gh, gw), np.nan, np.float32)
    for i in range(gh):
        for j in range(gw):
            v = t[i * block:(i + 1) * block, j * block:(j + 1) * block][sm[i * block:(i + 1) * block, j * block:(j + 1) * block]]
            if v.size >= block * block * 0.15:
                g[i, j] = np.median(v)
    r = np.full_like(g, np.nan)
    for i in range(gh):
        for j in range(gw):
            nb = g[max(i - reach, 0):i + reach + 1, max(j - reach, 0):j + reach + 1]; nb = nb[~np.isnan(nb)]
            if nb.size:
                r[i, j] = np.median(nb)
    r[np.isnan(r)] = panel_temp(t)
    return cv2.resize(r, (w, h), interpolation=cv2.INTER_LINEAR)


def delta_t(t: np.ndarray) -> np.ndarray:
    return t - panel_temp(t)


def render_dt(t: np.ndarray, lo=-3.0, hi=9.0, scale=1) -> np.ndarray:
    """BGR inferno image of dT (relative to the panel temperature), fixed range so frames are comparable."""
    d = delta_t(t)
    u = np.clip((d - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
    im = cv2.applyColorMap(u, cv2.COLORMAP_INFERNO)
    if scale != 1:
        im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    return im


def hotspot_map(t: np.ndarray):
    """Per-pixel excess temperature over the local (41 px) median, restricted to panel-like areas.

    Returns (excess dT map, panel mask). Ground/vegetation between rows is usually much warmer than
    the panels, so pixels whose neighbourhood median is far from the panel temperature are masked out."""
    tp = panel_temp(t)
    q = np.clip((t - tp + 10) * 10, 0, 255).astype(np.uint8)          # 0.1 degC steps, panel temp = 100
    med = cv2.medianBlur(q, 41).astype(np.float32) / 10 - 10 + tp
    sm = cv2.blur(t, (3, 3))
    # panel mask: pixels near the panel temperature, closed (so hot spots inside a panel stay in) and
    # eroded (so the hot ground at row edges is excluded)
    # Panels are smooth, vegetation/ground is textured over large areas. A hot spot is only locally textured, so
    # use the SHARE of textured pixels in a 41 px window (high for vegetation, low for a panel with one hot spot).
    mu = cv2.blur(t, (7, 7)); sd = np.sqrt(np.maximum(cv2.blur(t * t, (7, 7)) - mu * mu, 0))
    textured = cv2.blur((sd > 0.8).astype(np.float32), (41, 41))
    cool_ground = cv2.blur((t < tp - 4).astype(np.float32), (21, 21))      # shadows / gaps between rows
    mask = (textured < 0.25) & (cool_ground < 0.3) & (np.abs(med - tp) < 3.0)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)).astype(bool)
    return (sm - med) * mask, mask


def hot_spots(t: np.ndarray, min_dt=4.0, max_area=400, ring=(14, 26), ring_sd_max=1.6, ring_off_max=2.0):
    """Small hot blobs ON PANELS: (sm - local median) >= min_dt, area <= max_area px, and a ring around the blob
    that looks like panel (median within ring_off_max of the LOCAL panel temperature, low spread). Vegetation and ground
    blobs have warm, textured surroundings and are rejected. Returns [(x, y, dT, area)]."""
    tp = panel_temp(t); ref = panel_ref(t)
    q = np.clip((t - tp + 10) * 10, 0, 255).astype(np.uint8)
    med = cv2.medianBlur(q, 41).astype(np.float32) / 10 - 10 + tp
    ex = cv2.blur(t, (3, 3)) - med
    n, lab, st, cen = cv2.connectedComponentsWithStats((ex >= min_dt).astype(np.uint8))
    yy, xx = np.mgrid[0:t.shape[0], 0:t.shape[1]]
    out = []
    for j in range(1, n):
        if st[j, 4] > max_area:
            continue
        x, y = cen[j]
        r0 = ring[0] + max(st[j, 2], st[j, 3]) / 2; r1 = r0 + (ring[1] - ring[0])
        x0, x1 = int(max(x - r1, 0)), int(min(x + r1 + 1, t.shape[1])); y0, y1 = int(max(y - r1, 0)), int(min(y + r1 + 1, t.shape[0]))
        d = np.hypot(xx[y0:y1, x0:x1] - x, yy[y0:y1, x0:x1] - y)
        rv = t[y0:y1, x0:x1][(d >= r0) & (d <= r1)]
        if rv.size < 50:
            continue
        p25, p50, p75 = np.percentile(rv, [25, 50, 75])
        if abs(p50 - ref[int(y), int(x)]) <= ring_off_max and (p75 - p25) / 1.35 <= ring_sd_max:
            out.append((float(x), float(y), float(ex[lab == j].max()), int(st[j, 4])))
    return out


def hot_score(t: np.ndarray) -> float:
    ex, mask = hotspot_map(t)
    m = ex[8:-8, 8:-8]
    return float(m.max()) if m.size else 0.0


# ---------------------------------------------------------------- registration of consecutive frames
_orb = cv2.ORB_create(3000)
_bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)


def register(ta: np.ndarray, tb: np.ndarray):
    """2x3 similarity transform mapping pixel coords of frame a to frame b (ORB + RANSAC), or None."""
    def u8(t):
        d = np.clip(t - np.median(t), -10, 10)
        return np.clip((d + 4) / 12 * 255, 0, 255).astype(np.uint8)
    ka, da = _orb.detectAndCompute(u8(ta), None); kb, db = _orb.detectAndCompute(u8(tb), None)
    if da is None or db is None:
        return None
    ms = _bf.match(da, db)
    if len(ms) < 15:
        return None
    pa = np.float32([ka[m.queryIdx].pt for m in ms]); pb = np.float32([kb[m.trainIdx].pt for m in ms])
    M, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=3)
    if M is None or inl.sum() < 25:
        return None
    return M


def local_dt(t: np.ndarray, x: float, y: float, r=12, g=30) -> float:
    x, y = int(x), int(y)
    w = t[max(y - r, 0):y + r, max(x - r, 0):x + r]; gg = t[max(y - g, 0):y + g, max(x - g, 0):x + g]
    return float(np.percentile(w, 99) - np.median(gg)) if w.size and gg.size else 0.0
