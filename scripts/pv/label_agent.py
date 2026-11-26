"""Model-assisted labelling of unlabelled solar PV thermal frames by a Claude Code agent (.claude/agents/pv-labeler.md).

Pipeline (all local):
    python scripts/pv/label_agent.py pool        # pick unlabelled frames (+ a calibration set), decode, render
    python scripts/pv/label_agent.py predict     # run the current detector on them (GPU)
    python scripts/pv/label_agent.py sheets      # candidates + one review sheet PNG per frame + batches
    python scripts/pv/label_agent.py next        # (agent) next pending batch: frames + their candidate lists
    python scripts/pv/label_agent.py record --frame F --json '{...}'   # (agent) store one decision
    python scripts/pv/label_agent.py status      # progress
    python scripts/pv/label_agent.py calib       # agent vs human labels on the calibration frames
    python scripts/pv/label_agent.py apply       # decisions -> data/pv/clean/pool/train.json (for export_coco.py)

Pool (training only; frames that could leak into val/test are excluded):
    Vietnam: unlabelled frames with no val/test/crop/buffer frame within +-6 in the same flight, every 2nd one
    India:   Plot_17 (the training plant) unlabelled radiometric frames, every 3rd (Plots 16 + 18 = unseen test)
    Brazil:  train sessions;  Colombia (Alfaro): every 3rd frame
Calibration: 100 Vietnam val + 50 India test frames WITH human labels, labelled blind by the agent to measure its
accuracy. Their decisions never go into training.

Candidates per frame: M* = detector boxes (score >= 0.15, overlapping ones merged), C* = physics candidates the
model did not report (small hot spots >= 2 degC above the local panel level, warm smooth strips/modules >= 2 degC).
The agent keeps / re-classes / rejects them and may add a missed fault at a point; the box is then snapped to the
hot area around that point.
"""
import argparse
import glob
import hashlib
import json
import os
import pathlib
import random
import sys
import zipfile

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pv_common import PV, hot_spots, panel_ref, panel_temp, seq_no, vn_frame_split, vn_index, vn_labels  # noqa: E402

POOL = PV / os.environ.get("PV_POOL_DIR", "pool")            # pool_calib = calibration-only test pool
CLASSES = ["hotspot", "bypass", "module"]
CHOICES = CLASSES + ["other", "unsure", "reject"]
MODEL = {"cfg": "detection/configs/deim/deim_dfine_s_pv_5e.yml", "ckpt": "outputs/deim_dfine_s_pv_5e/checkpoint0004.pth"}
BATCH = 20
FREE = "_free" in POOL.name                            # free mode: no detector, no hint boxes; the agent finds every fault
if FREE:
    BATCH = 10                                       # small batches keep each agent's context (and usage) small
RUN = os.environ.get("PV_LABEL_RUN", "main")       # separate decisions per labelling run (e.g. opus / sonnet test)
DECISIONS = POOL / f"decisions_{RUN}.jsonl"


def rel(p):
    return os.path.relpath(p, PV).replace(os.sep, "/")


def fid(*parts):
    return "pool|" + "|".join(parts)


def safe(name):
    return name.split("|", 1)[-1].replace("/", "_").replace("|", "_").replace(" ", "_")[-70:] + "_" + hashlib.md5(name.encode()).hexdigest()[:6]


# ---------------------------------------------------------------- 1. pool
def cmd_pool(a):
    from export_coco import local_median, render
    from flir_rjpeg import decode
    random.seed(0)
    TEMPS, IMGS = PV / "pool" / "temps", PV / "pool" / "images"     # shared by all pools (decode / render once)
    TEMPS.mkdir(parents=True, exist_ok=True); IMGS.mkdir(parents=True, exist_ok=True); POOL.mkdir(parents=True, exist_ok=True)
    every = POOL.name == "pool_all"                                  # pool_all: every eligible frame, no subsampling
    frames = []
    calib_only = POOL.name == "pool_calib"
    # Vietnam
    idx, labs, sp = vn_index(), vn_labels(), vn_frame_split()
    seq = {}
    for (f, s), r in sp.items():
        seq.setdefault(f, {})[seq_no(s)] = r["split"]
    per_flight = {}
    for (f, s) in sorted(idx):
        if (f, s) in labs:
            continue
        n = seq_no(s)
        if any(seq.get(f, {}).get(m) in ("val", "test", "crop", "buffer") for m in range(n - 6, n + 7)):
            continue
        per_flight.setdefault(f, []).append((n, s))
    for f, lst in ({} if calib_only else per_flight).items():
        for k, (n, s) in enumerate(sorted(lst)):
            if every or k % 2 == 0:
                frames.append({"id": fid("vn", f, s), "src": "vn", "temp": rel(idx[(f, s)]), "role": "train"})
    # India Plot_17
    zp = PV / "india_hf" / "Plot_17_50MW.zip"
    z = zipfile.ZipFile(zp); inf = [i for i in z.infolist() if not i.is_dir()]
    js = {os.path.splitext(i.filename)[0] for i in inf if i.filename.lower().endswith(".json")}
    jpgs = sorted(i.filename for i in inf if i.filename.lower().endswith(".jpg") and i.file_size > 0 and os.path.splitext(i.filename)[0] not in js)
    for k, m in enumerate([] if calib_only else jpgs):
        if every or k % 3 == 0:
            frames.append({"id": fid("india", m), "src": "india", "zip": rel(zp), "member": m, "role": "train"})
    # Brazil train sessions, Colombia every 3rd
    for it in ([] if calib_only else json.load(open(PV / "clean/brazil/train.json", encoding="utf-8"))):
        frames.append({"id": fid("brazil", it["id"].split("|")[-1]), "src": "brazil", "temp": it["temp"], "role": "train"})
    for k, it in enumerate([] if calib_only else json.load(open(PV / "clean/alfaro/frames.json", encoding="utf-8"))):
        if every or k % 3 == 0:
            frames.append({"id": fid("alfaro", it["file"]), "src": "alfaro", "file": it["file"], "role": "train"})
    # calibration frames (human labels known)
    full = lambda it: not it.get("window") or it["window"] == [0, 0, 640, 512]
    vv = random.sample([it for it in json.load(open(PV / "clean/vn/val.json", encoding="utf-8")) if full(it)], 100)
    it_ = random.sample(json.load(open(PV / "clean/india/test.json", encoding="utf-8")), 50)
    for it in ([] if every else vv + it_):
        if it.get("window") and it["window"] != [0, 0, 640, 512]:
            continue
        frames.append({"id": "calib|" + it["id"], "src": it["dataset"], "temp": it["temp"], "role": "calib",
                       "truth": [{"cls": b["cls"], "poly": b["poly"]} for b in it["boxes"]],
                       "truth_ignore": [g["poly"] for g in it.get("ignore", [])]})
    # decode + render
    out = []
    for k, fr in enumerate(frames):
        name = safe(fr["id"])
        if "temp" not in fr:
            tp_ = TEMPS / f"{name}.npz"
            if not tp_.exists():
                try:
                    raw = z.read(fr["member"]) if fr["src"] == "india" else open(PV / fr["file"], "rb").read()
                    t, _ = decode(raw)
                except Exception as e:
                    print("  skip (decode failed):", fr["id"], e); continue
                np.savez_compressed(tp_, temp_c=t.astype(np.float16))
            fr["temp"] = rel(tp_)
        img = IMGS / f"{name}.png"
        if not img.exists():
            t = np.load(PV / fr["temp"])["temp_c"].astype(np.float32)
            tp, ref = panel_temp(t), panel_ref(t)
            cv2.imwrite(str(img), render(t, tp, local_median(t, tp), ref)[:, :, ::-1])
        fr["image"] = rel(img)
        out.append(fr)
        if k % 500 == 0:
            print(f"  {k}/{len(frames)}", flush=True)
    json.dump(out, open(POOL / "frames.json", "w", encoding="utf-8"), indent=0)
    from collections import Counter
    print("pool:", dict(Counter((f["role"], f["src"]) for f in out)))


# ---------------------------------------------------------------- 2. predict
def cmd_predict(a):
    frames = json.load(open(POOL / "frames.json", encoding="utf-8"))
    ims = []
    for k, fr in enumerate(frames):
        im = cv2.imread(str(PV / fr["image"]))
        ims.append({"id": k + 1, "file_name": fr["image"], "width": im.shape[1], "height": im.shape[0], "item_id": fr["id"]})
    json.dump({"images": ims, "annotations": [], "categories": [{"id": i + 1, "name": c} for i, c in enumerate(CLASSES)]},
              open(PV / f"{POOL.name}_coco.json", "w", encoding="utf-8"))
    from eval_pv import predict
    root = HERE.parents[1]
    predict(root / a.cfg, root / a.ckpt, PV, [f"{POOL.name}_coco"], POOL / "pred", device="cuda", batch=8, min_score=0.1)


# ---------------------------------------------------------------- 3. candidates + sheets
def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0


def _near(a, b, pad=4):
    return not (a[2] + pad < b[0] or b[2] + pad < a[0] or a[3] + pad < b[1] or b[3] + pad < a[1])


def local_dt(t, ref, box):
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(max(x1, x0 + 1), t.shape[1]), min(max(y1, y0 + 1), t.shape[0])
    return float(cv2.blur(t, (3, 3))[y0:y1, x0:x1].max() - np.median(ref[y0:y1, x0:x1]))   # hottest 3x3 spot


def on_panels(t, ref, box, pad=6):
    """Candidate surrounded by panel, not by hot ground: ring median within 1.5 degC of the local panel level,
    and not touching the frame border."""
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    H, W = t.shape
    if x0 <= 2 or y0 <= 2 or x1 >= W - 2 or y1 >= H - 2:
        return False
    X0, Y0, X1, Y1 = max(x0 - pad, 0), max(y0 - pad, 0), min(x1 + pad, W), min(y1 + pad, H)
    ring = np.ones((Y1 - Y0, X1 - X0), bool); ring[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = False
    return abs(float(np.median((t - ref)[Y0:Y1, X0:X1][ring]))) <= 1.5


def warm_regions(t, ref, min_dt=2.0):
    sm = cv2.blur(t, (5, 5)); sd = np.sqrt(np.maximum(cv2.blur(t * t, (5, 5)) - sm * sm, 0))
    m = ((sm - ref) >= min_dt) & (sd < 0.6)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    return [[float(st[j, 0]), float(st[j, 1]), float(st[j, 0] + st[j, 2]), float(st[j, 1] + st[j, 3])]
            for j in range(1, n) if 150 <= st[j, 4] <= 8000]


def candidates(t, dets):
    ref = panel_ref(t)
    M = []
    for d in sorted(dets, key=lambda d: -d["score"]):
        if d["score"] < 0.15:
            continue
        b = [d["bbox"][0], d["bbox"][1], d["bbox"][0] + d["bbox"][2], d["bbox"][1] + d["bbox"][3]]
        if any(_iou(b, m["box"]) > 0.5 for m in M):
            continue
        M.append({"id": f"M{len(M) + 1}", "box": [round(v, 1) for v in b], "model_class": CLASSES[d["category_id"] - 1],
                  "score": round(d["score"], 2)})
    C = []
    for x, y, dd, area in hot_spots(t, min_dt=2.0):
        r = max(5, int(np.sqrt(area)) + 3)
        C.append([x - r, y - r, x + r, y + r])
    C += warm_regions(t, ref)
    keep = []
    for b in C:
        if any(_near(b, m["box"]) for m in M) or any(_iou(b, k) > 0.3 for k in keep) or not on_panels(t, ref, b):
            continue
        keep.append(b)
    keep = sorted(keep, key=lambda b: -local_dt(t, ref, b))[:12]
    for k, b in enumerate(keep):
        C_ = {"id": f"C{k + 1}", "box": [round(v, 1) for v in b]}
        M.append(C_)
    for c in M:
        c["dT"] = round(local_dt(t, ref, c["box"]), 1)
        c["size_px"] = [int(c["box"][2] - c["box"][0]), int(c["box"][3] - c["box"][1])]
    return M


def sheet(t, cands, path):
    ref = panel_ref(t)
    d = t - ref
    u = np.clip((d + 3) / 12 * 255, 0, 255).astype(np.uint8)
    vis = cv2.applyColorMap(u, cv2.COLORMAP_INFERNO)
    S = 1.5
    big = cv2.resize(vis, None, fx=S, fy=S, interpolation=cv2.INTER_NEAREST)
    for g in range(64, max(t.shape), 64):                       # grid in ORIGINAL pixels, for "add" points
        if g < t.shape[1]:
            cv2.line(big, (int(g * S), 0), (int(g * S), big.shape[0]), (90, 90, 90), 1)
            cv2.putText(big, str(g), (int(g * S) + 2, big.shape[0] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1)
        if g < t.shape[0]:
            cv2.line(big, (0, int(g * S)), (big.shape[1], int(g * S)), (90, 90, 90), 1)
            cv2.putText(big, str(g), (2, int(g * S) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1)
    for c in cands:
        x0, y0, x1, y1 = [int(v * S) for v in c["box"]]
        col = (0, 255, 0) if c["id"][0] == "M" else (255, 255, 0)
        cv2.rectangle(big, (x0 - 2, y0 - 2), (x1 + 2, y1 + 2), col, 1)
        cv2.putText(big, c["id"], (x0, max(y0 - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(big, c["id"], (x0, max(y0 - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
    # zoom tiles: 4x crops around each candidate
    T = 170; cols = 4
    tiles = []
    for c in cands[:24]:
        cx, cy = (c["box"][0] + c["box"][2]) / 2, (c["box"][1] + c["box"][3]) / 2
        r = max(20, int(max(c["size_px"]) * 0.8) + 8)
        x0, y0 = int(np.clip(cx - r, 0, t.shape[1] - 2 * r)), int(np.clip(cy - r, 0, t.shape[0] - 2 * r))
        cd = d[max(y0, 0):y0 + 2 * r, max(x0, 0):x0 + 2 * r]       # zoom: own contrast -1..+5 degC, faint spots visible
        crop = cv2.applyColorMap(np.clip((cd + 1) / 6 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        z = cv2.resize(crop, (T, T), interpolation=cv2.INTER_NEAREST)
        f = T / (2 * r)
        bx = [int((c["box"][0] - x0) * f), int((c["box"][1] - y0) * f), int((c["box"][2] - x0) * f), int((c["box"][3] - y0) * f)]
        col = (0, 255, 0) if c["id"][0] == "M" else (255, 255, 0)
        cv2.rectangle(z, (bx[0] - 2, bx[1] - 2), (bx[2] + 2, bx[3] + 2), col, 1)
        lab = f"{c['id']} {c['dT']:+.1f}C"
        cv2.rectangle(z, (0, 0), (T, 16), (0, 0, 0), -1)
        cv2.putText(z, lab, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1)
        tiles.append(z)
    H = big.shape[0]
    rows = max(1, (len(tiles) + cols - 1) // cols)
    side = np.zeros((max(H, rows * T), cols * T, 3), np.uint8)
    for k, z in enumerate(tiles):
        side[(k // cols) * T:(k // cols + 1) * T, (k % cols) * T:(k % cols + 1) * T] = z
    canvas = np.zeros((max(H, side.shape[0]), big.shape[1] + 8 + side.shape[1], 3), np.uint8)
    canvas[:H, :big.shape[1]] = big
    canvas[:side.shape[0], big.shape[1] + 8:] = side
    cv2.imwrite(str(path), canvas)


def standout_spots(t, ref, n=12):
    """Pure measurement, no detector: compact warm blobs (difference of a 3 px and a 13 px Gaussian blur) on panel
    pixels. Ground / vegetation (rough or far from the local panel level) are excluded."""
    g1 = cv2.GaussianBlur(t, (0, 0), 1.0); g2 = cv2.GaussianBlur(t, (0, 0), 5.0)
    dog = g1 - g2
    s5 = cv2.blur(t, (5, 5)); sd = np.sqrt(np.maximum(cv2.blur(t * t, (5, 5)) - s5 * s5, 0))
    panel = ((np.abs(s5 - ref) <= 2.5) & (sd < 0.6)).astype(np.float32)
    share = cv2.blur(panel, (21, 21))
    m = (dog == cv2.dilate(dog, np.ones((11, 11), np.uint8))) & (dog >= 0.35) & (share >= 0.45) & (np.abs(s5 - ref) <= 6)
    m[:4, :] = m[-4:, :] = False; m[:, :4] = m[:, -4:] = False
    ys, xs = np.nonzero(m)
    out = sorted(zip(dog[ys, xs], xs, ys), reverse=True)[:n]
    return [(int(x), int(y), float(e), float(g1[y, x] - ref[y, x])) for e, x, y in out]


def sheet_free(t, path):
    """No boxes. Left: high contrast (-1..+4 degC over the local panel level) at 1.5x with a grid in ORIGINAL pixels.
    Right: normal range (-3..+9 degC) at 0.75x for context."""
    d = t - panel_ref(t)
    S = 1.5
    hc = cv2.applyColorMap(np.clip((d + 1) / 5 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    big = cv2.resize(hc, None, fx=S, fy=S, interpolation=cv2.INTER_NEAREST)
    for g in range(64, max(t.shape), 64):
        if g < t.shape[1]:
            cv2.line(big, (int(g * S), 0), (int(g * S), big.shape[0]), (110, 110, 110), 1)
            cv2.putText(big, str(g), (int(g * S) + 2, big.shape[0] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 0), 1)
        if g < t.shape[0]:
            cv2.line(big, (0, int(g * S)), (big.shape[1], int(g * S)), (110, 110, 110), 1)
            cv2.putText(big, str(g), (2, int(g * S) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 0), 1)
    nr = cv2.applyColorMap(np.clip((d + 3) / 12 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    small = cv2.resize(nr, None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA)
    canvas = np.zeros((big.shape[0], big.shape[1] + 8 + small.shape[1], 3), np.uint8)
    canvas[:, :big.shape[1]] = big
    canvas[:small.shape[0], big.shape[1] + 8:] = small
    # bottom: 4x zoom tiles of the 12 spots that stand out most (measurement only), 6 per row, 160 px each
    ref = t - d
    T = 160
    tiles = []
    for k, (x, y, e, dv) in enumerate(standout_spots(t, ref)):
        r = 20
        x0, y0 = int(np.clip(x - r, 0, t.shape[1] - 2 * r)), int(np.clip(y - r, 0, t.shape[0] - 2 * r))
        z = cv2.resize(hc[y0:y0 + 2 * r, x0:x0 + 2 * r], (T, T), interpolation=cv2.INTER_NEAREST)
        cx, cy = int((x - x0) * T / (2 * r)), int((y - y0) * T / (2 * r))
        cv2.circle(z, (cx, cy), 14, (0, 255, 0), 1)
        cv2.rectangle(z, (0, 0), (T, 15), (0, 0, 0), -1)
        cv2.putText(z, f"S{k + 1} ({x},{y}) +{e:.1f}", (2, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 0), 1)
        tiles.append(z)
    rows = (len(tiles) + 5) // 6
    if rows:
        strip = np.zeros((rows * T, 6 * T, 3), np.uint8)
        for k, z in enumerate(tiles):
            strip[(k // 6) * T:(k // 6 + 1) * T, (k % 6) * T:(k % 6 + 1) * T] = z
        W = max(canvas.shape[1], strip.shape[1])
        full = np.zeros((canvas.shape[0] + 6 + strip.shape[0], W, 3), np.uint8)
        full[:canvas.shape[0], :canvas.shape[1]] = canvas
        full[canvas.shape[0] + 6:, :strip.shape[1]] = strip
        canvas = full
    y = small.shape[0] + 24
    for line in ["LEFT: high contrast", "black -1C ... yellow +4C", "vs local panel level", "",
                 "RIGHT (this): normal range", "black -3C ... yellow +9C", "",
                 "BOTTOM: 4x zooms of the spots that", "stand out most from their surroundings",
                 "(x,y) original px, +C above surroundings", "(a measurement, not a verdict)"]:
        cv2.putText(canvas, line, (big.shape[1] + 16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1); y += 22
    cv2.imwrite(str(path), canvas)


def cmd_zoom(a):
    """4x zoom of a region with a fine grid (original pixels, every 16 px) and the hottest points printed."""
    frames = {f["id"]: f for f in json.load(open(POOL / "frames.json", encoding="utf-8"))}
    if a.frame not in frames:
        raise SystemExit(f"ERROR unknown frame {a.frame}")
    t = np.load(PV / frames[a.frame]["temp"])["temp_c"].astype(np.float32)
    ref = panel_ref(t)
    raw = t - ref                                   # sharp image
    d = cv2.blur(t, (3, 3)) - ref                   # smoothed, for the peak list
    H, W = t.shape
    cx, cy = a.xy; r = a.r
    x0, y0 = int(np.clip(cx - r, 0, max(W - 2 * r, 0))), int(np.clip(cy - r, 0, max(H - 2 * r, 0)))
    x1, y1 = min(x0 + 2 * r, W), min(y0 + 2 * r, H)
    sub = d[y0:y1, x0:x1]
    z = cv2.applyColorMap(np.clip((raw[y0:y1, x0:x1] + 1) / 5 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    f = 480 / max(x1 - x0, y1 - y0)
    z = cv2.resize(z, (int((x1 - x0) * f), int((y1 - y0) * f)), interpolation=cv2.INTER_NEAREST)
    for g in range((x0 // 16 + 1) * 16, x1, 16):
        cv2.line(z, (int((g - x0) * f), 0), (int((g - x0) * f), z.shape[0]), (110, 110, 110), 1)
        cv2.putText(z, str(g), (int((g - x0) * f) + 2, z.shape[0] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)
    for g in range((y0 // 16 + 1) * 16, y1, 16):
        cv2.line(z, (0, int((g - y0) * f)), (z.shape[1], int((g - y0) * f)), (110, 110, 110), 1)
        cv2.putText(z, str(g), (2, int((g - y0) * f) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)
    (POOL / "zooms").mkdir(exist_ok=True)
    out = POOL / "zooms" / f"{safe(a.frame)}_{cx}_{cy}_{r}.png"
    cv2.imwrite(str(out), z)
    # local maxima >= 0.3 degC above the local panel level
    m = (sub == cv2.dilate(sub, np.ones((7, 7), np.uint8))) & (sub >= 0.3)
    ys, xs = np.nonzero(m)
    pk = sorted(zip(sub[ys, xs], xs + x0, ys + y0), reverse=True)[:8]
    print(f"ZOOM {out}")
    print(f"region x {x0}-{x1}, y {y0}-{y1} (original px); colours: black -1C ... yellow +4C vs local panel level")
    print("hottest points (x, y, dT): " + ", ".join(f"({x}, {y}, {v:+.1f})" for v, x, y in pk))


def cmd_sheets(a):
    frames = json.load(open(POOL / "frames.json", encoding="utf-8"))
    preds = [] if FREE else json.load(open(POOL / "pred" / f"{POOL.name}_coco.json", encoding="utf-8"))
    by = {}
    for p in preds:
        by.setdefault(p["image_id"], []).append(p)
    (POOL / "sheets").mkdir(exist_ok=True); (POOL / "batches").mkdir(exist_ok=True)
    order = [k for k, f in enumerate(frames) if f["role"] == "calib"] + [k for k, f in enumerate(frames) if f["role"] != "calib"]
    cand_all = {}
    for n, k in enumerate(order):
        fr = frames[k]
        t = np.load(PV / fr["temp"])["temp_c"].astype(np.float32)
        sp = POOL / "sheets" / f"{safe(fr['id'])}.png"
        if FREE:
            cands = []
            sheet_free(t, sp)
        else:
            cands = candidates(t, by.get(k + 1, []))
            sheet(t, cands, sp)
        cand_all[fr["id"]] = {"sheet": str(sp), "candidates": cands, "role": fr["role"], "src": fr["src"]}
        if n % 500 == 0:
            print(f"  {n}/{len(order)}", flush=True)
    json.dump(cand_all, open(POOL / "candidates.json", "w", encoding="utf-8"))
    ids = [frames[k]["id"] for k in order]
    for b in range(0, len(ids), BATCH):
        json.dump(ids[b:b + BATCH], open(POOL / "batches" / f"batch_{b // BATCH:04d}.json", "w"))
    print(f"{len(ids)} sheets, {(len(ids) + BATCH - 1) // BATCH} batches of {BATCH} (calibration batches first)")


# ---------------------------------------------------------------- 4. agent interface
def _decisions():
    out = {}
    p = DECISIONS
    if p.exists():
        for line in open(p, encoding="utf-8"):
            if line.strip():
                r = json.loads(line); out[r["frame"]] = r
    return out


def cmd_next(a):
    """Print the next batch with pending frames (or a given one): frame ids, sheet paths and candidate lists."""
    cands = json.load(open(POOL / "candidates.json", encoding="utf-8"))
    done = _decisions()
    claimed_dir = POOL / f"claimed_{RUN}"; claimed_dir.mkdir(exist_ok=True)
    for bp in sorted((POOL / "batches").glob("batch_*.json")):
        if a.batch and bp.stem != a.batch:
            continue
        ids = [i for i in json.load(open(bp)) if i not in done]
        if not ids:
            continue
        if not a.batch:
            claim = claimed_dir / bp.name
            if claim.exists():
                continue                                          # another agent works on it
            claim.write_text("claimed")
        print(f"BATCH {bp.stem}: {len(ids)} frames to label")
        for i in ids:
            c = cands[i]
            print(json.dumps({"frame": i, "sheet": c["sheet"], "candidates": [
                {k: v for k, v in x.items() if k in ("id", "model_class", "score", "dT", "size_px", "box")} for x in c["candidates"]]}))
        return
    print("NO PENDING BATCHES")


def cmd_record(a):
    cands = json.load(open(POOL / "candidates.json", encoding="utf-8"))
    if a.frame not in cands:
        raise SystemExit(f"ERROR unknown frame {a.frame}")
    d = json.loads(a.json)
    ids = {c["id"]: c for c in cands[a.frame]["candidates"]}
    errs = []
    if d.get("frame_ok") is False:
        dec = {"frame": a.frame, "skip": True, "reason": d.get("reason", "")}
    else:
        lab = d.get("labels", {})
        for k, v in lab.items():
            if k not in ids:
                errs.append(f"unknown candidate {k}")
            if v not in CHOICES:
                errs.append(f"{k}: '{v}' is not one of {CHOICES}")
        miss = [k for k in ids if k not in lab]
        if miss:
            errs.append(f"no decision for {miss} (every candidate needs one)")
        adds = d.get("add", [])
        for x in adds:
            okxy = isinstance(x.get("xy"), list) and len(x["xy"]) == 2
            okbox = isinstance(x.get("box"), list) and len(x["box"]) == 4 and x["box"][2] > x["box"][0] and x["box"][3] > x["box"][1]
            if not ((okxy or okbox) and x.get("cls") in CLASSES + ["other", "unsure"]):
                errs.append(f"bad add {x}: needs xy [x, y] or box [x0, y0, x1, y1] in ORIGINAL frame pixels (640x512) and cls")
        if errs:
            raise SystemExit("ERROR " + "; ".join(errs))
        model_ok = all(lab[k] == ids[k].get("model_class") for k in ids if k.startswith("M")) and \
            all(lab[k] == "reject" for k in ids if k.startswith("C")) and not adds
        verdict = ("no_fault" if not adds else "agent_labelled") if FREE else ("model_correct" if model_ok else "corrected")
        dec = {"frame": a.frame, "skip": False, "labels": lab, "add": adds, "verdict": verdict,
               "note": d.get("note", "")}
    with open(DECISIONS, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(dec) + "\n")
    print("OK", dec.get("verdict", "skipped"))


def cmd_status(a):
    cands = json.load(open(POOL / "candidates.json", encoding="utf-8"))
    done = _decisions()
    from collections import Counter
    tot = Counter(c["role"] for c in cands.values())
    dn = Counter(cands[f]["role"] for f in done if f in cands)
    ver = Counter(("skip" if d["skip"] else d["verdict"]) for d in done.values())
    print(f"labelled {len(done)}/{len(cands)}  by role {dict(dn)} of {dict(tot)}  verdicts {dict(ver)}")


# ---------------------------------------------------------------- 5. boxes from decisions, calibration, apply
def snap(t, x, y, cls):
    """Box around the hot area at (x, y): pixels within 50 % of the local peak excess, connected to the point."""
    ref = panel_ref(t); d = cv2.blur(t, (3, 3)) - ref
    R = {"hotspot": 20, "bypass": 70, "module": 110}.get(cls, 30)
    x, y = int(np.clip(x, 0, t.shape[1] - 1)), int(np.clip(y, 0, t.shape[0] - 1))
    x0, y0, x1, y1 = max(x - R, 0), max(y - R, 0), min(x + R + 1, t.shape[1]), min(y + R + 1, t.shape[0])
    win = d[y0:y1, x0:x1]
    sy, sx = max(y - y0 - 6, 0), max(x - x0 - 6, 0)
    sub = win[sy:y - y0 + 7, sx:x - x0 + 7]                    # peak within 6 px of the given point
    py, px = np.unravel_index(np.argmax(sub), sub.shape)
    py += sy; px += sx
    peak = win[py, px]
    if peak < 0.3:
        r = 8 if cls == "hotspot" else 20
        return [x - r, y - r, x + r, y + r]
    m = (win >= 0.5 * peak).astype(np.uint8)
    n, lab = cv2.connectedComponents(m)
    ys, xs = np.nonzero(lab == lab[py, px])
    return [float(x0 + xs.min() - 1), float(y0 + ys.min() - 1), float(x0 + xs.max() + 2), float(y0 + ys.max() + 2)]


def frame_boxes(fr, cand, dec, t):
    boxes, ignore = [], []
    ids = {c["id"]: c for c in cand["candidates"]}
    for k, v in dec["labels"].items():
        b = ids[k]["box"]
        if v in CLASSES:
            boxes.append((CLASSES.index(v), b))
        elif v in ("other", "unsure"):
            ignore.append((v, b))
    for x in dec.get("add", []):
        b = [float(v) for v in x["box"]] if x.get("box") else snap(t, x["xy"][0], x["xy"][1], x["cls"])
        if x["cls"] in CLASSES:
            boxes.append((CLASSES.index(x["cls"]), b))
        else:
            ignore.append((x["cls"], b))
    return boxes, ignore


def poly(b):
    return [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]


def cmd_calib(a):
    from eval_pv import hit
    frames = {f["id"]: f for f in json.load(open(POOL / "frames.json", encoding="utf-8"))}
    cands = json.load(open(POOL / "candidates.json", encoding="utf-8"))
    done = _decisions()
    tp = fn = fp = cls_ok = n = model_tp = model_fp = 0
    for fid_, dec in done.items():
        fr = frames.get(fid_)
        if not fr or fr["role"] != "calib" or dec["skip"]:
            continue
        n += 1
        t = np.load(PV / fr["temp"])["temp_c"].astype(np.float32)
        boxes, ign = frame_boxes(fr, cands[fid_], dec, t)
        india = fr["src"] == "india"
        truth = [(b["cls"], np.array(b["poly"])) for b in fr["truth"]]
        truth = [(c, [p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()]) for c, p in truth]
        tign = [[np.array(p)[:, 0].min(), np.array(p)[:, 1].min(), np.array(p)[:, 0].max(), np.array(p)[:, 1].max()] for p in fr["truth_ignore"]]
        agent = [(c, b) for c, b in boxes if not (india and c != 0)]
        for c, g in truth:
            m = [ac for ac, ab in agent if hit(np.array(ab), np.array(g))]
            if m:
                tp += 1; cls_ok += (c in m)
            else:
                fn += 1
        for c, b in agent:
            if not any(hit(np.array(b), np.array(g)) for _, g in truth) and not any(hit(np.array(b), np.array(g)) for g in tign):
                fp += 1
        # the model alone at score >= 0.5 for comparison
        mod = [c for c in cands[fid_]["candidates"] if c["id"].startswith("M") and c["score"] >= 0.5 and not (india and c["model_class"] != "hotspot")]
        for c, g in truth:
            model_tp += any(hit(np.array(m["box"]), np.array(g)) for m in mod)
        model_fp += sum(1 for m in mod if not any(hit(np.array(m["box"]), np.array(g)) for _, g in truth))
    nt = tp + fn
    print(f"run '{RUN}': calibration frames labelled: {n}")
    if n:
        print(f"AGENT  found {tp}/{nt} human-labelled faults ({tp / max(nt, 1):.0%}), right class {cls_ok}/{tp}, "
              f"extra boxes not in the human labels {fp} ({fp / n:.2f}/frame)")
        print(f"MODEL  (score >= 0.5) found {model_tp}/{nt} ({model_tp / max(nt, 1):.0%}), extra boxes {model_fp} ({model_fp / n:.2f}/frame)")
        print("Extra boxes are not all wrong: the human labels miss faults too (Vietnam ~10 %). Check a few by eye.")


def cmd_apply(a):
    frames = {f["id"]: f for f in json.load(open(POOL / "frames.json", encoding="utf-8"))}
    cands = json.load(open(POOL / "candidates.json", encoding="utf-8"))
    done = _decisions()
    items = []
    from collections import Counter
    st = Counter()
    for fid_, dec in done.items():
        fr = frames.get(fid_)
        if not fr or fr["role"] != "train":
            continue
        if dec["skip"]:
            st["skipped"] += 1; continue
        t = np.load(PV / fr["temp"])["temp_c"].astype(np.float32)
        boxes, ign = frame_boxes(fr, cands[fid_], dec, t)
        items.append({"dataset": "pool", "id": fid_, "src": fr["src"], "temp": fr["temp"], "window": [0, 0, t.shape[1], t.shape[0]],
                      "boxes": [{"cls": c, "cls_orig": "agent", "poly": poly(b), "dt": None} for c, b in boxes],
                      "ignore": [{"poly": poly(b), "reason": f"agent_{r}"} for r, b in ign],
                      "negative": not boxes, "flags": ["agent_labelled", dec["verdict"]]})
        st[dec["verdict"]] += 1; st["boxes"] += len(boxes)
        for c, _ in boxes:
            st[CLASSES[c]] += 1
    out = PV / "clean" / "pool"; out.mkdir(parents=True, exist_ok=True)
    json.dump(items, open(out / "train.json", "w", encoding="utf-8"))
    print(f"{len(items)} agent-labelled training frames -> {out / 'train.json'}  {dict(st)}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pool")
    p = sub.add_parser("predict"); p.add_argument("--cfg", default=MODEL["cfg"]); p.add_argument("--ckpt", default=MODEL["ckpt"])
    sub.add_parser("sheets")
    n = sub.add_parser("next"); n.add_argument("--batch", default="")
    r = sub.add_parser("record"); r.add_argument("--frame", required=True); r.add_argument("--json", required=True)
    z = sub.add_parser("zoom"); z.add_argument("--frame", required=True); z.add_argument("--xy", type=int, nargs=2, required=True)
    z.add_argument("--r", type=int, default=48, help="half size of the region in original px (default 48 -> 96x96)")
    sub.add_parser("status"); sub.add_parser("calib"); sub.add_parser("apply")
    a = ap.parse_args()
    globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
