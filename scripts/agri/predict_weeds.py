"""Run the weed segmenter on an RGB orthomosaic: weed mask + overview and zoom previews.

The orthomosaic is coarsened to --gsd (default 1.6 cm, what the model is meant for) block by block; each band is
divided by its own 99th percentile over the field, as in training.
Usage:
  python scripts/agri/predict_weeds.py outputs/weeds_unet/epoch_000.pth field_rgb.tif outputs/weeds_pred/field
Writes weed_mask.png (0 / 1 / 255 = outside the field), overview.jpg, zoom_*.jpg and summary.json.
"""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np
import rasterio
import torch
from rasterio.windows import Window

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_weeds import UNet, predict  # noqa: E402


def gsd_m(r):
    a = abs(r.transform.a)
    return a * 111320 * math.cos(math.radians((r.bounds.top + r.bounds.bottom) / 2)) if r.crs and r.crs.is_geographic else a


def main(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(pretrained=False).to(dev)
    model.load_state_dict(torch.load(a.ckpt, map_location=dev, weights_only=False)["model"])
    model.eval()
    os.makedirs(a.out, exist_ok=True)
    with rasterio.open(a.ortho) as r:
        g0 = gsd_m(r)
        f = g0 / a.gsd
        assert f <= 1.0001, f"orthomosaic is {g0 * 100:.1f} cm, coarser than --gsd {a.gsd * 100:.1f} cm"
        # per-band p99 over the field from a decimated read (zeros = outside the field)
        ov = r.read([1, 2, 3], out_shape=(3, r.height // 16, r.width // 16)).astype(np.float32)
        valid = ov.max(0) > 0
        p99 = np.array([np.percentile(b[valid], 99) for b in ov], np.float32)[:, None, None]
        H, W = round(r.height * f), round(r.width * f)
        mask = np.full((H, W), 255, np.uint8)
        rgb_small = np.zeros((H, W, 3), np.uint8)
        step = a.block  # output px per block
        src = int(math.ceil(step / f))
        for y in range(0, H, step):
            for x in range(0, W, step):
                win = Window(int(x / f), int(y / f), min(src, r.width - int(x / f)), min(src, r.height - int(y / f)))
                blk = r.read([1, 2, 3], window=win).astype(np.float32)
                h, w = min(step, H - y), min(step, W - x)
                inside = cv2.resize((blk.max(0) > 0).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > 0.99
                rgb = np.stack([cv2.resize(b, (w, h), interpolation=cv2.INTER_AREA) for b in blk]) / p99
                pred = predict(model, rgb, dev)
                pred[~inside] = 255
                mask[y:y + h, x:x + w] = pred
                rgb_small[y:y + h, x:x + w] = (np.clip(rgb, 0, 1) * 255).astype(np.uint8).transpose(1, 2, 0)
    cv2.imwrite(os.path.join(a.out, "weed_mask.png"), mask)
    inside = mask != 255
    weed_share = float((mask == 1).sum() / max(inside.sum(), 1))
    vis = rgb_small[..., ::-1].copy()
    vis[mask == 1] = (0, 0, 255)
    s = 2000 / max(H, W)
    cv2.imwrite(os.path.join(a.out, "overview.jpg"), cv2.resize(vis, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA))
    # zooms: the most and least weedy 600 px windows inside the field, plus a random one; raw left, prediction right
    z, rng, cands = 600, np.random.default_rng(0), []
    for _ in range(300):
        y, x = rng.integers(0, max(1, H - z)), rng.integers(0, max(1, W - z))
        m = mask[y:y + z, x:x + z]
        if (m != 255).mean() > 0.99:
            cands.append(((m == 1).mean(), y, x))
    cands.sort()
    for name, (share, y, x) in zip(("least_weed", "random", "most_weed"), [cands[0], cands[len(cands) // 2], cands[-1]] if cands else []):
        raw = rgb_small[y:y + z, x:x + z, ::-1]
        cv2.imwrite(os.path.join(a.out, f"zoom_{name}.jpg"), np.hstack([raw, vis[y:y + z, x:x + z]]))
    summary = dict(ortho=a.ortho, ckpt=a.ckpt, source_gsd_cm=round(g0 * 100, 2), gsd_cm=a.gsd * 100,
                   size_px=[H, W], weed_share=round(weed_share, 4))
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("ortho")
    p.add_argument("out")
    p.add_argument("--gsd", type=float, default=0.016)
    p.add_argument("--block", type=int, default=1024)
    main(p.parse_args())
