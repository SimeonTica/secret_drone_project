"""Symptom transfer for every class: put the symptoms of the public close-up photos onto top-down canopy tiles of the
same crop, so the classifier sees each disease at drone scale (generalises transfer_lesions.py, which did maize NLB only).

How one paste works:
1. Source (a public train photo of the class): leaf mask = green pixels, closed, holes filled (spots inside a leaf
   become leaf; soil and paper stay out). The symptom map is how much each leaf pixel differs from that leaf's healthy
   green, in LAB (D = pixel - median of the green leaf pixels). A patch of D is cut around a symptomatic pixel: across
   the whole local leaf width, and 1.5-3x that along the leaf for grass crops (rotated so the leaf runs horizontally).
2. Target (a healthy top-down tile of the same crop): pick a leaf pixel, scale the patch so the source leaf width
   matches the target leaf width there (so lesion size relative to the leaf is kept, no mm/px table needed), turn it
   along the target leaf (grass crops) or at random (broadleaf crops), and ADD D to the target in LAB, clipped to the
   target leaf. Light and colour come from the target leaf, the symptom pattern from the source.
3. Healthy control: the same paste with patches from healthy photos of the same crop (their D is just veins and
   texture), labelled healthy, so "something was pasted" carries no class information.

Backgrounds per crop: maize = drone tiles (data/agri/nlb_tiles/bg, ~0.9 mm/px, 336 px); soybean = every other
MH-SoyaHealthVision UAV healthy photo (those leave the near-domain test: split "neardomain_used_as_bg"); wheat and barley = Global Wheat
Head Dataset 2021 top-down plots when present (data/agri/drone_public/gwhd_2021); otherwise (and also for wheat) the
crop's own public healthy train photos that show mostly plant (leaf share >= 0.35), random square crop -> 336 px.
  shortcut: barley uses wheat canopy and the non-maize crops use near-canopy phone photos; swap in our own flights.

Usage: python scripts/agri/transfer_symptoms.py [--per-class 300] [--classes maize__common_rust,...] [--preview DIR]
Fill tiles: disease classes with fewer than --min-train train photos get the gap filled with their symptoms pasted onto
the crop's other healthy train photos (leaf level, same domain as the real photos): new leaves, not more copies.

Output: data/agri/symptom_dataset/train/<class>/{gen,fill}_*.jpg and manifest_gen.csv (= manifest.csv + those tiles).
"""
import argparse
import collections
import csv
import glob
import math
import os
import random
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from transfer_lesions import leaf_angle  # noqa: E402

DS = "data/agri/symptom_dataset"
NLB_BG = "data/agri/nlb_tiles"
GWHD = "data/agri/drone_public/gwhd_2021"
TILE = 336
GRASS = {"maize", "wheat", "barley"}
# whole-leaf discolouration, not spots: pasted as long stripes along the leaf, coloured like the sick part of a source
# leaf picked by this key on LAB (N, Mg: pale yellow; P: purple-red)
DIFFUSE = {"maize__nitrogen_deficiency": "pale", "maize__magnesium_deficiency": "pale", "maize__phosphorus_deficiency": "red"}
THIN = {"maize__magnesium_deficiency", "maize__phosphorus_deficiency"}  # fine streaks between the veins, not broad bands
RED_OK = {"maize__phosphorus_deficiency", "grape__esca"}  # esca on red varieties: maroon between the veins
SPOTS = ("rust", "spot", "eyespot", "powdery", "black_rot", "septoria")  # class-name parts: diseases seen as spots  # real symptom colour is purple-red: skip the never-red / never-blue rules
CANOPY = {"soybean"}  # only crops whose backgrounds are real top-down canopy of small leaflets get the leaflet recolour
BG_FROM = {"barley": "wheat"}  # crops whose own healthy photos are not canopy (barley: single leaves on blue paper)


def leaf_mask(im):
    """-> (leaf bool, green bool): green pixels closed and hole-filled, so symptoms inside a leaf count as leaf"""
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    h, s, v = [c.astype(np.int16) for c in cv2.split(hsv)]
    green = (h >= 25) & (h <= 95) & (s > 40) & (v > 35)
    m = cv2.morphologyEx(green.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    pad = np.pad(1 - m, 1, constant_values=1)
    reach = np.zeros((pad.shape[0] + 2, pad.shape[1] + 2), np.uint8)
    cv2.floodFill(pad, reach, (0, 0), 2)
    holes = pad[1:-1, 1:-1] == 1  # not leaf and not reachable from outside
    return (m > 0) | holes, green


def lab_f(im):
    return cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)


def read_small(path, max_side=1024):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        return None
    s = max_side / max(im.shape[:2])
    return cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im


def cut(arr, cx, cy, ang, length, width):
    """rotated rectangle of arr centred (cx, cy), long side along ang (deg) -> horizontal (h=width, w=length)"""
    M = cv2.getRotationMatrix2D((float(cx), float(cy)), float(ang), 1.0)
    M[:, 2] += length / 2 - cx, width / 2 - cy
    return cv2.warpAffine(arr, M, (int(length), int(width)), flags=cv2.INTER_LINEAR, borderValue=0)


def source_patches(path, grass, diseased, rng, k=3, dark_ok=True, light_ok=False):
    im = read_small(path)
    if im is None:
        return []
    leaf, green = leaf_mask(im)
    if leaf.mean() < 0.05 or (green & leaf).sum() < 500:
        return []
    lab = lab_f(im)
    gl = (green & leaf).astype(np.float32)
    base = np.median(lab[gl > 0], 0)
    # local healthy colour (green pixels only, blurred): shading and light gradients are not symptoms
    den = cv2.GaussianBlur(gl, (0, 0), 25)
    local = cv2.GaussianBlur(lab * gl[..., None], (0, 0), 25) / np.maximum(den, 1e-3)[..., None]
    local[den < 0.02] = base
    D = lab - local
    Draw = D.copy()
    score = np.sqrt(D[..., 1] ** 2 + D[..., 2] ** 2 + (0.3 * D[..., 0]) ** 2)
    # weight 0 = healthy texture, 1 = clear symptom; nothing bluer (paper, sky) or greener than the leaf, except clearly
    # darker pixels: brown / black necrosis loses yellow too (without this, alternaria kept only its yellow halos)
    # (light_ok: white powder is lighter and less yellow than the leaf, the same filter would drop it)
    keep = (D[..., 2] > -8) | ((D[..., 0] < -15) & dark_ok) | ((D[..., 0] > 15) & light_ok)
    wgt = np.clip((score - 10) / 12, 0, 1) * leaf * keep * (D[..., 1] > -8)
    D = D * wgt[..., None]
    score = wgt * 40  # so the "> 18" tests below mean weight > 0.45
    sick = score > 18
    dt = cv2.distanceTransform(np.pad(leaf.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    pool = np.argwhere((sick if diseased else leaf) & (dt > 12))
    if len(pool) == 0:
        return []
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    out = []
    for _ in range(10 * k):
        y, x = (int(v) for v in pool[rng.randrange(len(pool))])
        w = 2 * float(dt[y, x])
        ang = leaf_angle(gray, y, x, r=int(min(60, w)))[0] if grass else 0.0
        length = w * (rng.uniform(1.5, 3.0) if grass else 1.0)
        m = cut(leaf.astype(np.float32), x, y, ang, length, w)
        if m.size == 0 or m.mean() < 0.6:
            continue
        s = cut((score > 18).astype(np.float32) * leaf, x, y, ang, length, w)
        if diseased and s.mean() < 0.04:  # patch has to actually hold symptoms
            continue
        ph, pw = m.shape
        fade = np.outer(np.clip(np.minimum(np.arange(ph), ph - 1 - np.arange(ph)) / (0.3 * ph), 0, 1),
                        np.clip(np.minimum(np.arange(pw), pw - 1 - np.arange(pw)) / (0.3 * pw), 0, 1)).astype(np.float32)
        sc = cut(Draw, x, y, ang, length, w)[s > 0.5]
        # typical symptom colour shift, used to recolour whole leaflets / areas: the chlorotic (not dark) part, or every
        # big recoloured area turns brown; the dark necrosis stays in the textured patch D
        light = sc[sc[:, 0] > -15] if len(sc) and not light_ok else sc
        Dm = (light if len(light) else sc).mean(0) if diseased and len(sc) else np.zeros(3, np.float32)
        Dp, mp, wp = cut(D, x, y, ang, length, w), m * fade, w
        r = 160 / max(Dp.shape[:2])
        if r < 1:  # keep the bank small in memory; the paste shrinks far below this anyway
            Dp = cv2.resize(Dp, None, fx=r, fy=r, interpolation=cv2.INTER_AREA)
            mp = cv2.resize(mp, (Dp.shape[1], Dp.shape[0]), interpolation=cv2.INTER_AREA)
            wp = w * r
        out.append({"D": Dp.astype(np.float16), "mask": mp.astype(np.float16), "w": wp, "base_L": float(base[0]), "Dm": Dm})
        if len(out) >= k:
            break
    return out


def paste_canopy(lab, tgreen, cy, cx, tw, p, rng):
    """broadleaf canopy seen from above (small leaflets): a symptom shows as a whole leaflet changing colour, so recolour
    a leaflet-sized blob of green pixels with the source's symptom colour shift plus a little of its texture"""
    a, b = max(3, int(tw * rng.uniform(0.5, 0.8))), max(2, int(tw * rng.uniform(0.3, 0.5)))
    blob = np.zeros((TILE, TILE), np.float32)
    cv2.ellipse(blob, (cx, cy), (a, b), rng.uniform(0, 180), 0, 360, 1.0, -1)
    blob = cv2.GaussianBlur(blob * tgreen, (0, 0), 1.0)
    on = blob > 0.3
    if on.sum() < 15:
        return False
    y0, x0 = max(0, cy - a), max(0, cx - a)
    y1, x1 = min(TILE, cy + a + 1), min(TILE, cx + a + 1)
    tex = cv2.resize(p["D"].astype(np.float32), (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    tex -= tex.reshape(-1, 3).mean(0)
    shift = p["Dm"] * rng.uniform(0.8, 1.3)
    lab[y0:y1, x0:x1] += blob[y0:y1, x0:x1, None] * (shift + 0.5 * tex)
    return True


def paste(lab, tleaf, tdt, tgray, p, grass, rng, tgreen=None, maxw=0.5):
    """add one symptom patch to the LAB tile in place; True if pasted"""
    ys, xs = np.nonzero(tdt > 4)
    if len(ys) < 200:
        return False
    i = rng.randrange(len(ys))
    cy, cx = int(ys[i]), int(xs[i])
    if grass:
        ang, coh = leaf_angle(tgray, cy, cx)
        if coh < 0.4:  # broad leaf with one direction: the crop, not a weed
            return False
    else:
        ang = rng.uniform(0, 360)
    tw = min(2 * float(tdt[cy, cx]), maxw * TILE)
    if not grass and tw < 70 and tgreen is not None:  # many small leaflets: canopy view
        return paste_canopy(lab, tgreen, cy, cx, max(tw, 20.0), p, rng)
    s = tw / p["w"] * rng.uniform(0.8, 1.25)
    h, w = p["D"].shape[:2]
    nh, nw = int(round(h * s)), int(round(w * s))
    if min(nh, nw) < 6 or max(nh, nw) > 0.9 * TILE:
        return False
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    D = cv2.resize(p["D"].astype(np.float32), (nw, nh), interpolation=interp)
    m = cv2.resize(p["mask"].astype(np.float32), (nw, nh), interpolation=interp)
    side = int(math.hypot(nh, nw)) + 2
    M = cv2.getRotationMatrix2D((nw / 2, nh / 2), -ang, 1.0)
    M[:, 2] += (side - nw) / 2, (side - nh) / 2
    D = cv2.warpAffine(D, M, (side, side))
    m = cv2.warpAffine(m, M, (side, side))
    y0, x0 = cy - side // 2, cx - side // 2
    ya, xa, yb, xb = max(0, y0), max(0, x0), min(TILE, y0 + side), min(TILE, x0 + side)
    D, m = D[ya - y0:yb - y0, xa - x0:xb - x0], m[ya - y0:yb - y0, xa - x0:xb - x0]
    m = cv2.GaussianBlur(m * tleaf[ya:yb, xa:xb], (0, 0), rng.uniform(1.0, 2.0))  # stays on the target leaf, soft edge
    D = cv2.GaussianBlur(D, (0, 0), rng.uniform(0.3, 1.0))
    region = lab[ya:yb, xa:xb]
    on = m > 0.3
    if on.sum() < 20:
        return False
    D[..., 0] *= float(region[..., 0][on].mean()) / max(20.0, p["base_L"])  # shade: smaller lightness change
    region += rng.uniform(0.7, 1.0) * m[..., None] * D
    return True


def paste_region(lab, tleaf, p, rng):
    """diseased area seen from above: an irregular patch of leaf (smooth random field, not a disc) takes the source's
    mean symptom colour shift plus a little of its texture; healthy sources have Dm = 0, so only texture moves"""
    noise = np.random.default_rng(rng.randrange(1 << 30)).standard_normal((TILE, TILE)).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (0, 0), rng.uniform(12, 35))
    noise /= noise.std() + 1e-6
    blob = cv2.GaussianBlur(np.clip((noise - rng.uniform(0.6, 1.5)) * 1.5, 0, 1) * tleaf, (0, 0), 1.2)
    if blob.sum() < 300:
        return False
    tex = cv2.resize(p["D"].astype(np.float32), (TILE, TILE), interpolation=cv2.INTER_LINEAR)
    tex -= tex.reshape(-1, 3).mean(0)
    lab += blob[..., None] * (p["Dm"] * rng.uniform(0.7, 1.2) + 0.3 * tex)
    return True


def soy_uav_bg_half():
    """every other soybean UAV healthy photo (sorted): backgrounds; the rest stays in the near-domain test"""
    import build_symptom_dataset as B
    pat = [k for k, v in B.NEARDOMAIN.items() if v == "soybean__healthy"][0]
    return sorted(f for d in glob.glob(os.path.join(B.SRC, pat)) if os.path.isdir(d) for f in B.images_in(d))[::2]


def background_files(crop, healthy_train):
    """paths of healthy canopy images for this crop (maize: ready 336 px drone tiles)"""
    crop = BG_FROM.get(crop, crop)
    if crop == "soybean":  # phone photos are ~5x too close; the UAV canopy is the right scale (user 2026-11-27)
        return soy_uav_bg_half()
    if crop == "maize":
        return [f"{NLB_BG}/{r['file']}" for r in csv.DictReader(open(f"{NLB_BG}/index.csv")) if r["split"] == "bg"]
    photos = list(healthy_train.get(f"{crop}__healthy", []))
    if crop == "wheat":
        photos += glob.glob(f"{GWHD}/**/*.png", recursive=True) + glob.glob(f"{GWHD}/**/*.jpg", recursive=True)
    keep = []
    for f in photos:
        im = read_small(f, 512)
        if im is not None and leaf_mask(im)[0].mean() >= 0.6:  # canopy, not one leaf on paper
            keep.append(f)
    return keep


def paper(tile):
    """True if >15 % of the tile is bright and colourless (white paper, board)"""
    lab = lab_f(tile)
    return ((lab[..., 0] > 200) & (np.abs(lab[..., 1:] - 128).max(2) < 10)).mean() > 0.15


def load_bg(path, rng):
    if path.startswith(NLB_BG):
        return cv2.imread(path)
    im = read_small(path, 2048)
    if im is None:
        return None
    side = int(min(im.shape[:2]) * rng.uniform(0.5, 1.0))
    y, x = rng.randint(0, im.shape[0] - side), rng.randint(0, im.shape[1] - side)
    return cv2.resize(im[y:y + side, x:x + side], (TILE, TILE), interpolation=cv2.INTER_AREA)


def make_tile(tile, bank, grass, rng, diseased=True, canopy=False, spots=False, red_ok=False):
    if tile is None:
        return None
    leaf, green = leaf_mask(tile)
    # leaf width: grass leaves from the filled leaf mask; broadleaf from green pixels (in a canopy the filled mask is
    # one blob, the gaps between leaflets only show in the green mask)
    wmask = leaf if grass else cv2.morphologyEx(green.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    dt = cv2.distanceTransform(np.pad(wmask.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
    lab = lab_f(tile)
    # pastes stay on plant: the hole-filled leaf mask also covers soil seen between leaves
    tleaf = (leaf & (cv2.dilate(green.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)).astype(np.float32)
    # real diseased photos show symptoms over much of the leaf, so many pastes; the healthy control gets the same
    # procedure (its patches carry no symptom colour) so the amount of pasting says nothing about the label
    want, done = (rng.randint(6, 15) if grass else rng.randint(10, 40)), 0
    for _ in range(0 if spots else rng.randint(1, 3)):  # spot diseases show spots, not large discoloured areas
        paste_region(lab, tleaf, rng.choice(bank), rng)
    for _ in range(200):
        if done >= want:
            break
        # spots: a close-up leaf fills the tile, scaling a source leaf's spots to its width made them blotches
        done += paste(lab, tleaf, dt, gray, rng.choice(bank), grass, rng, green.astype(np.float32) if canopy else None,
                      0.25 if spots else 0.5)
    if not done:
        return None
    return finish(lab, tile, diseased, red_ok=red_ok)


def finish(lab, tile, diseased, min_de=10, min_share=0.04, red_ok=False):
    """colour sanity + visibility gate -> BGR tile or None"""
    orig = lab_f(tile)
    lab = never_red_blue(lab, orig, red_ok)
    if diseased:  # the label must be visible: enough pixels changed by more than a just-noticeable colour step
        dE = np.sqrt(((lab - orig) ** 2).sum(2))
        if (dE > min_de).sum() < min_share * TILE * TILE:
            return None
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def never_red_blue(lab, orig, red_ok=False):
    # plant symptoms are yellow / brown / tan / white / black, never red-magenta: keep a* <= b* where a paste made it so
    a, b = lab[..., 1] - 128, lab[..., 2] - 128
    if not red_ok:  # P, esca: purple / maroon is the real symptom colour
        lab[..., 1] = np.where(a > np.maximum(b, orig[..., 1] - 128), 128 + np.maximum(b, orig[..., 1] - 128), lab[..., 1])
    # ... and never blue: dark necrosis lowers b* as well, which on a green leaf would overshoot into blue
    floor = np.minimum(orig[..., 2], 133)
    lab[..., 2] = np.maximum(lab[..., 2], floor)
    # ... and dead tissue is brown: where a paste darkened a pixel a lot, warm it instead of leaving it dark green
    drop = np.clip(orig[..., 0] - lab[..., 0] - 15, 0, None)
    lab[..., 1] = np.where(drop > 0, np.maximum(lab[..., 1], 128 + np.minimum(10, 0.3 * drop)), lab[..., 1])
    lab[..., 2] = np.where(drop > 0, np.maximum(lab[..., 2], 128 + np.minimum(20, 0.5 * drop)), lab[..., 2])
    return lab


def leaf_lab(path, top=None):
    """median leaf colour; top=True: of the yellowest quarter of the leaf (a deficient leaf is still green in parts,
    the whole-leaf median dilutes the symptom)"""
    im = read_small(path, 512)
    if im is None:
        return None
    leaf = leaf_mask(im)[0]
    lab = lab_f(im)
    if top == "red":  # purple-red tissue is not green, so the green-based leaf mask misses it
        leaf = leaf | ((lab[..., 1] > 138) & (lab[..., 0] > 40))
    if leaf.mean() <= 0.05:
        return None
    px = lab[leaf]
    if not top:
        return np.median(px, 0)
    # pale: light and yellow (N, Mg tissue is cream-yellow, not lemon); red: most purple-red (P)
    key = px[:, 0] + px[:, 2] if top == "pale" else px[:, 1] - px[:, 2]  # red: purple-red, not orange-brown
    return np.median(px[key >= np.percentile(key, 75 if top == "pale" else 90)], 0)


def diffuse_shifts(src, healthy, rng, key="pale"):
    """per source photo: (lightness change vs the crop's healthy leaves, a*, b* of its sick part). A leaf yellow all
    over has no healthy part of its own to compare with, so the local-difference patches see almost nothing."""
    ref = np.median([v for v in map(leaf_lab, rng.sample(healthy, min(len(healthy), 60))) if v is not None], 0)
    out = [(v[0] - ref[0], v[1:], v[0]) for v in (leaf_lab(p, top=key) for p in rng.sample(src, min(len(src), 250)))
           if v is not None]
    # only leaves whose sick part is really purple-red (a* well above b*), not brick / soil brown
    return [o for o in out if o[1][0] > 140 and o[1][0] - o[1][1] > 12] if key == "red" else out


def stripes(ang, thin, rng, thr, sharp):
    """smooth noise stretched along direction ang (deg, image coords), thresholded: long stripes along a leaf; thin =
    vein streaks (P) instead of broad bands (N, Mg)"""
    side = int(TILE * 1.5)
    noise = np.random.default_rng(rng.randrange(1 << 30)).standard_normal((side, side)).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (0, 0), sigmaX=rng.uniform(90, 160), sigmaY=rng.uniform(1.5, 3.5) if thin else rng.uniform(14, 28))
    noise = cv2.warpAffine(noise, cv2.getRotationMatrix2D((side / 2, side / 2), -ang, 1.0), (side, side))
    o = (side - TILE) // 2
    noise = noise[o:o + TILE, o:o + TILE]
    noise /= noise.std() + 1e-6
    return np.clip((noise - thr) * sharp, 0, 1)  # sharp edges for thin streaks: a half blend of purple into green is teal


def make_diffuse(tile, shifts, rng, red_ok=False, thin=False):
    """yellowing along the leaf: smooth noise stretched along the main leaf direction over 50-90 % of the leaf, shifted
    by one source photo's whole-leaf colour difference"""
    if tile is None:
        return None
    leaf, green = leaf_mask(tile)
    tleaf = (leaf & (cv2.dilate(green.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)).astype(np.uint8)
    # only the big main leaves: background weeds / grass are small fragments and must not yellow with them
    n, lbl, st, _ = cv2.connectedComponentsWithStats(cv2.erode(tleaf, np.ones((5, 5), np.uint8)))
    big = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 0.08 * TILE * TILE]
    if not big:
        return None
    g = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    # P: 20-40 % in sharp streaks (a half blend of purple into green is teal); Mg: most of the leaf in streaks;
    # N: 50-90 % of the leaf in broad bands
    sharp, sm, thr = ((3.0, 0.7, rng.uniform(-0.2, 0.8)) if red_ok else (3.0, 1.0, rng.uniform(-0.8, 0.2)) if thin
                      else (1.2, 2, rng.uniform(-1.3, -0.2)))
    blob = np.zeros((TILE, TILE), np.float32)
    for i in big:  # each main leaf gets stripes along its own direction (crossing leaves differ)
        m = cv2.dilate((lbl == i).astype(np.uint8), np.ones((5, 5), np.uint8)) & tleaf
        ang = 0.5 * math.degrees(math.atan2(2 * (gx * gy)[m > 0].sum(), (gx * gx - gy * gy)[m > 0].sum())) + 90
        blob = np.maximum(blob, stripes(ang, thin, rng, thr, sharp) * m)
    if thin:  # streaks gather in parts of the leaf (P: margins, tip), not an even pinstripe over all of it
        side = np.random.default_rng(rng.randrange(1 << 30)).standard_normal((TILE, TILE)).astype(np.float32)
        side = cv2.GaussianBlur(side, (0, 0), rng.uniform(30, 60))
        blob *= np.clip((side / (side.std() + 1e-6) + rng.uniform(0.0, 0.8)) * 1.5, 0, 1)
    blob = cv2.GaussianBlur(blob, (0, 0), sm)
    lab = lab_f(tile)
    dL, ab, Ls = rng.choice(shifts)
    k = blob * rng.uniform(0.7, 1.0) * np.clip((lab[..., 0] - 50) / 70, 0, 1)  # weaker in shade: no olive-mustard
    # blend towards the real sick colour instead of adding a shift: a bright leaf + shift overshoots into neon yellow
    # red: purple tissue is darker than the leaf, so take its lightness too (a lightness shift only gave salmon pink)
    # (shifted by the median, not set to it: the leaf's own texture must stay under the streaks)
    lab[..., 0] += k * (Ls - np.median(lab[..., 0][tleaf > 0])) if red_ok else k * dL
    lab[..., 1:] += k[..., None] * (ab - lab[..., 1:])
    return finish(lab, tile, True, min_de=15, min_share=0.10, red_ok=red_ok)  # a whole-leaf symptom must be plainly visible


def gen_class(job):
    """worker: build the patch bank of one class, then write its drone-scale tiles (on canopy backgrounds) and its
    fill tiles (on other healthy leaf photos of the crop) -> manifest rows"""
    cls, src, plan, preview = job  # plan: [(prefix, backgrounds, count, canopy)]
    rng = random.Random(cls)
    crop, grass = cls.split("__")[0], cls.split("__")[0] in GRASS
    diffuse = cls in DIFFUSE
    bank = []
    if diffuse:
        bank = diffuse_shifts(src, next((b for pre, b, _, _ in plan if pre == "fill"), []), rng, DIFFUSE[cls])
    else:
        for p in rng.sample(src, min(len(src), 250)):
            # mildews are pale (chlorosis, white powder): dark spots in their photos are other damage, not the label
            bank += source_patches(p, grass, not cls.endswith("__healthy"), rng, dark_ok="mildew" not in cls,
                                   light_ok="powdery" in cls or cls in RED_OK)
    d = f"{DS}/train/{cls}"
    for f in glob.glob(f"{d}/gen_*.jpg") + glob.glob(f"{d}/fill_*.jpg"):
        os.remove(f)
    rows = []
    for prefix, bgs, n, canopy in plan:
        if not bank or not bgs or not n:
            continue
        got = 0
        for _ in range(n * 15):
            if got >= n:
                break
            bg = load_bg(rng.choice(bgs), rng)
            if bg is not None and paper(bg):  # leaf on paper / white board: not a field look
                continue
            tile = make_diffuse(bg, bank, rng, cls in RED_OK, cls in THIN) if diffuse else make_tile(
                bg, bank, grass, rng, not cls.endswith("__healthy"), canopy, any(t in cls for t in SPOTS), cls in RED_OK)
            if tile is None:
                continue
            name = f"train/{cls}/{prefix}_{got:05d}.jpg"
            cv2.imwrite(f"{DS}/{name}", tile, [cv2.IMWRITE_JPEG_QUALITY, 92])
            rows.append({"file": name, "split": "train", "class": cls, "source_set": f"{prefix}_{crop}",
                         "source_file": "", "copy_no": "0"})
            got += 1
        print(f"{cls}: {prefix} {got}/{n} tiles ({len(bank)} patches from {len(src)} photos, {len(bgs)} backgrounds)", flush=True)
    if preview and rows:
        os.makedirs(preview, exist_ok=True)
        for prefix in {r["source_set"].split("_")[0] for r in rows}:
            ims = [cv2.imread(f"{DS}/{r['file']}") for r in rows if r["source_set"].startswith(prefix)][:12]
            ims += [np.zeros((TILE, TILE, 3), np.uint8)] * (12 - len(ims))
            cv2.imwrite(f"{preview}/{cls}_{prefix}.jpg", np.vstack([np.hstack(ims[:6]), np.hstack(ims[6:])]))
    return cls, rows


def main(a):
    import multiprocessing
    import build_symptom_dataset as B
    assert os.path.exists(f"{DS}/manifest_synth.csv"), "run scripts/agri/transfer_lesions.py first (maize NLB tiles)"
    rows = list(csv.DictReader(open(f"{DS}/manifest.csv")))
    classes = [r["class"] for r in csv.DictReader(open(f"{DS}/classes.csv"))]
    held = {r["source_file"].replace(os.sep, "/") for r in rows if r["split"] in ("val", "test")}
    items, _ = B.collect()
    train_src = collections.defaultdict(set)  # public train photos (originals), never a val / test source
    for p, c, _ in items:
        if os.path.relpath(p, B.SRC).replace(os.sep, "/") not in held:
            train_src[c].add(p)
    train_src = {c: sorted(v) for c, v in train_src.items()}
    n_train = collections.Counter(r["class"] for r in rows if r["split"] == "train")
    todo = a.classes.split(",") if a.classes else classes
    drone_crops = set(a.drone_crops.split(","))
    bgs = {}
    for crop in sorted({c.split("__")[0] for c in todo} & drone_crops):
        bgs[crop] = background_files(crop, train_src)
        print(f"{crop}: {len(bgs[crop])} canopy background sources", flush=True)
    jobs = []
    for c in todo:
        crop = c.split("__")[0]
        plan = []
        if crop in drone_crops:
            plan.append(("gen", bgs[crop], a.per_class, crop in CANOPY))
        # new leaves instead of more copies of the same ones (barley: its tiles are pasted already, barley_field_tiles.py)
        if not c.endswith("__healthy") and n_train[c] < a.min_train and crop != "barley":
            plan.append(("fill", train_src.get(f"{crop}__healthy", []), a.min_train - n_train[c], False))
        if plan:
            jobs.append((c, train_src.get(c, []), plan, a.preview))
    with multiprocessing.Pool(a.workers) as pool:
        gen = dict(pool.imap_unordered(gen_class, jobs))
    if a.classes and os.path.exists(f"{DS}/manifest_gen.csv"):  # partial run: other classes keep their earlier tiles
        for r in csv.DictReader(open(f"{DS}/manifest_gen.csv")):
            if r["class"] not in todo and r["source_set"].split("_")[0] in ("gen", "fill"):
                gen.setdefault(r["class"], []).append(r)
    # every real photo and copy stays; generated tiles come on top
    out = [r for r in rows if r["split"] == "train"] + [r for c in classes for r in gen.get(c, [])]
    # maize NLB drone-scale tiles from transfer_lesions.py (real drone NLB recall 0.13 -> 0.80): on top as well;
    # run it after build_symptom_dataset.py and before this script
    nlb = f"{DS}/manifest_synth.csv"  # checked at the start: fail before an hour of tile generation, not after
    out += [r for r in csv.DictReader(open(nlb)) if r["source_set"] == "synthetic_nlb_transfer"]
    # soybean UAV healthy photos used as backgrounds leave the near-domain test (split renamed, never scored)
    bg_soy = {os.path.relpath(f, B.SRC).replace(os.sep, "/") for f in soy_uav_bg_half()} if "soybean" in drone_crops else set()
    for r in rows:
        if r["split"] != "train":
            if r["split"] == "neardomain_soy_uav" and r["source_file"].replace(os.sep, "/") in bg_soy:
                r = {**r, "split": "neardomain_used_as_bg"}
            out.append(r)
    with open(f"{DS}/manifest_gen.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(out)
    n = collections.Counter(r["class"] for r in out if r["split"] == "train")
    print(f"manifest_gen.csv: {sum(n.values())} train rows, {sum(len(v) for v in gen.values())} generated; "
          f"per class min {min(n.values())} ({min(n, key=n.get)}), max {max(n.values())}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--per-class", type=int, default=300, help="drone-scale tiles per class of --drone-crops")
    p.add_argument("--drone-crops", default="soybean,grape,wheat,potato",
                   help="crops whose drone-scale tiles looked right (2026-11-28 check); maize / sunflower did not; barley: barley_field_tiles.py")
    p.add_argument("--min-train", type=int, default=1500, help="disease classes below this get fill tiles up to it")
    p.add_argument("--classes", default="", help="comma list; default all classes (manifest_gen.csv always lists all)")
    p.add_argument("--preview", default="")
    p.add_argument("--workers", type=int, default=4, help="each worker holds one class's patch bank (~0.3 GB)")
    main(p.parse_args())
