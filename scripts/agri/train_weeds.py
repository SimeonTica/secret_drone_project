"""Train the weed segmenter on data/agri/weed_set: RGB U-Net with an ImageNet ResNet-34 encoder.

- Plant-label sources only: UPM marks weed zones, not plants, so it stays a test set for the zone map.
- Sources are drawn evenly (CamelinaWeed alone holds 89 % of the weed pixels); one draw = one crop, so equal area.
- Half the crops are centred on a weed pixel (weeds are ~4 % of pixels), half are random so clean crop and soil
  still teach the model not to raise false alarms.
- Random flight height: each crop is coarsened to a random GSD between 1 and 3 cm (W.resample).
- Runs all --epochs (no early stop) and saves every epoch. The best-on-val epoch (val = weed IoU averaged
  over sources and over 1 / 1.6 / 3 cm, whole images) is the pick; every epoch is scored on test (reported only)
  against "all vegetation is weed" (ExG + Otsu), per source and GSD -> results.json.

Usage (on the pod, from the repo root):
  python scripts/agri/train_weeds.py data/agri/weed_set outputs/weeds_unet
"""
import argparse
import csv
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

sys.path.insert(0, ".")
from agri.drone import weeds as W  # noqa: E402

PLANT_SOURCES = ("weedsgalore", "camelina", "usu_corn", "ewis1")
EVAL_GSDS = (0.01, 0.016, 0.03)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]


def load(root, r):
    """RGB (3, H, W) float16, each band already divided by its own 99th percentile; label uint8."""
    z = np.load(os.path.join(root, r["path"].replace("\\", "/")))  # index.csv may come from Windows
    return np.nan_to_num(z["bands"][:3]), z["label"]


def coarsen(rgb, lab, gsd, target):
    s = W.resample(W.Sample("", "", "", rgb.astype(np.float32), lab, gsd), target)
    return s.bands, s.label


def norm(rgb):
    return (rgb - MEAN) / STD


class Crops(torch.utils.data.Dataset):
    def __init__(self, root, rows, size=256, gsd_range=(0.01, 0.03), weed_crops=0.5):
        self.rows, self.size, self.gsd_range, self.weed_crops = rows, size, gsd_range, weed_crops
        self.data = [load(root, r) for r in rows]  # whole set in RAM (~3 GB as float16)
        rng = np.random.default_rng(0)
        self.weed_px = []  # up to 2000 weed pixels per image to centre crops on
        for _, lab in self.data:
            yx = np.argwhere(lab == 1)
            self.weed_px.append(yx[rng.choice(len(yx), min(len(yx), 2000), replace=False)] if len(yx) else yx)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        rgb, lab = self.data[i]
        gsd = float(self.rows[i]["gsd_m"])
        lo, hi = self.gsd_range
        target = max(gsd, float(np.exp(np.random.uniform(np.log(lo), np.log(hi)))))
        c = int(self.size * target / gsd)  # source window that becomes size px at the target GSD
        h, w = lab.shape
        if len(self.weed_px[i]) and np.random.rand() < self.weed_crops:
            py, px = self.weed_px[i][np.random.randint(len(self.weed_px[i]))]
            y, x = (int(np.clip(v - c // 2 + np.random.randint(-c // 4, c // 4 + 1), 0, max(0, n - c)))
                    for v, n in ((py, h), (px, w)))  # weed near the centre, not always dead centre
        else:
            y, x = np.random.randint(0, max(1, h - c + 1)), np.random.randint(0, max(1, w - c + 1))
        rgb, lab = coarsen(rgb[:, y:y + c, x:x + c], lab[y:y + c, x:x + c], gsd, target)
        k = np.random.randint(4)
        rgb, lab = np.rot90(rgb, k, (1, 2)), np.rot90(lab, k)
        if np.random.rand() < 0.5:
            rgb, lab = rgb[:, :, ::-1], lab[:, ::-1]
        rgb = rgb * np.random.uniform(0.8, 1.2) + np.random.uniform(-0.05, 0.05)  # light / exposure
        out = np.zeros((3, self.size, self.size), np.float32)
        lab_out = np.full((self.size, self.size), W.IGNORE, np.uint8)  # padding is ignored
        hh, ww = lab.shape[:2]
        out[:, :hh, :ww], lab_out[:hh, :ww] = norm(rgb.astype(np.float32)), lab
        return torch.from_numpy(out), torch.from_numpy(lab_out.astype(np.int64))


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    """ResNet-34 encoder, U-Net decoder up to full resolution (weeds are a few px at 1.6-3 cm)."""

    def __init__(self, pretrained=True):
        super().__init__()
        r = torchvision.models.resnet34(weights="IMAGENET1K_V1" if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)  # /2, 64 ch
        self.pool = r.maxpool
        self.enc = nn.ModuleList([r.layer1, r.layer2, r.layer3, r.layer4])  # /4 64, /8 128, /16 256, /32 512
        self.dec = nn.ModuleList([block(512 + 256, 256), block(256 + 128, 128), block(128 + 64, 64), block(64 + 64, 64)])
        self.head = nn.Sequential(block(64, 32), nn.Conv2d(32, 2, 1))

    def forward(self, x):
        skips = [self.stem(x)]
        f = self.pool(skips[0])
        for e in self.enc:
            f = e(f)
            skips.append(f)
        d = skips.pop()
        for blk, s in zip(self.dec, reversed(skips)):
            d = blk(torch.cat([F.interpolate(d, size=s.shape[-2:], mode="bilinear", align_corners=False), s], 1))
        return self.head(F.interpolate(d, size=x.shape[-2:], mode="bilinear", align_corners=False))


def loss_fn(logits, y, weed_weight):
    ce = F.cross_entropy(logits, y, weight=torch.tensor([1.0, weed_weight], device=y.device), ignore_index=W.IGNORE)
    valid = (y != W.IGNORE).float()
    p = logits.float().softmax(1)[:, 1] * valid
    t = (y == 1).float() * valid
    dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
    return ce + dice


@torch.no_grad()
def predict(model, rgb, dev):
    x = torch.from_numpy(norm(rgb.astype(np.float32)))[None].to(dev)
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        return model(x).argmax(1)[0].cpu().numpy().astype(np.uint8)


def iou(t):
    tp, fp, fn = t
    return float(tp / max(tp + fp + fn, 1))


def weed_counts(pred, lab):
    """Per weed plant (8-connected blob): [weeds, weeds touched by a prediction, predicted blobs, blobs touching a weed]."""
    ok = lab != W.IGNORE
    gt, p = (lab == 1) & ok, (pred == 1) & ok
    ng, gl = cv2.connectedComponents(gt.astype(np.uint8), connectivity=8)
    npb, pl = cv2.connectedComponents(p.astype(np.uint8), connectivity=8)
    return np.array([ng - 1, len(np.unique(gl[p & gt])), npb - 1, len(np.unique(pl[p & gt]))])


def evaluate(model, root, rows, dev, baseline=False):
    """Per (method, source, gsd), pooled: weed IoU, pixel precision / recall, per-weed recall / precision.
    'score' = mean model IoU over all (source, gsd) (val selection metric)."""
    model.eval()
    tot = {}
    for r in rows:
        rgb0, lab0 = load(root, r)
        for g in EVAL_GSDS:
            rgb, lab = coarsen(rgb0, lab0, float(r["gsd_m"]), g)
            keys = [("model", r["source"], g)]
            preds = [predict(model, rgb, dev)]
            if baseline:
                bgr = (np.clip(rgb[::-1].transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8)
                keys.append(("all_vegetation", r["source"], g))
                preds.append(W.green(bgr))
            for k, p in zip(keys, preds):
                tot[k] = tot.get(k, 0) + np.concatenate([W.scores(p, lab), weed_counts(p, lab)])
    res = {}
    for (m, s, g), t in sorted(tot.items()):
        tp, fp, fn, n_w, w_hit, n_p, p_hit = (float(v) for v in t)
        k = f"{m}/{s}/{g * 100:.1f}cm"
        res[k] = round(iou(t[:3]), 4)
        res[k + "/precision"] = round(tp / max(tp + fp, 1), 4)
        res[k + "/recall"] = round(tp / max(tp + fn, 1), 4)
        res[k + "/weed_recall"] = round(w_hit / max(n_w, 1), 4)
        res[k + "/weed_precision"] = round(p_hit / max(n_p, 1), 4)
    res["score"] = round(float(np.mean([iou(t[:3]) for (m, _, _), t in tot.items() if m == "model"])), 4)
    return res


def main(a):
    torch.manual_seed(0)
    np.random.seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = [r for r in csv.DictReader(open(os.path.join(a.data, "index.csv"))) if r["source"] in PLANT_SOURCES]
    split = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    if a.limit:  # smoke test only
        split = {s: v[:a.limit] for s, v in split.items()}
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "train.log"), "a")
    say = lambda m: (print(m, flush=True), log.write(m + "\n"), log.flush())
    say(f"{time.strftime('%F %T')} {dev} " + " ".join(f"{s}={len(v)}" for s, v in split.items()) + f" args={vars(a)}")

    ds = Crops(a.data, split["train"], a.size, weed_crops=a.weed_crops)
    n_src = {s: sum(r["source"] == s for r in split["train"]) for s in PLANT_SOURCES}
    weights = [1.0 / n_src[r["source"]] for r in split["train"]]  # every source drawn equally often
    sampler = torch.utils.data.WeightedRandomSampler(weights, a.steps_per_epoch * a.batch, replacement=True)
    dl = torch.utils.data.DataLoader(ds, a.batch, sampler=sampler, num_workers=a.workers, drop_last=True,
                                     persistent_workers=a.workers > 0,
                                     worker_init_fn=lambda i: np.random.seed(torch.initial_seed() % 2**32))
    model = UNet(pretrained=not a.no_pretrained).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.05)

    best, best_ep, history = -1.0, -1, []
    for ep in range(a.epochs):
        model.train()
        t0, losses = time.time(), []
        for x, y in dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                loss = loss_fn(model(x), y, a.weed_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
            if len(losses) % 1000 == 0:
                say(f"  step {len(losses)}/{len(dl)} loss {np.mean(losses[-1000:]):.4f} {len(losses) / (time.time() - t0):.1f} it/s")
        val = evaluate(model, a.data, split["val"], dev)
        torch.save({"model": model.state_dict(), "epoch": ep, "val": val}, os.path.join(a.out, f"epoch_{ep:03d}.pth"))
        history.append({"epoch": ep, "loss": float(np.mean(losses)), **val})
        say(f"epoch {ep} loss {np.mean(losses):.4f} val score {val['score']:.4f} ({time.time() - t0:.0f} s)")
        if val["score"] > best:
            best, best_ep = val["score"], ep

    # every epoch on test (reported, never used to pick); the pick is the best-on-val epoch
    tests = {}
    for ep in range(len(history)):
        ck = torch.load(os.path.join(a.out, f"epoch_{ep:03d}.pth"), map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        tests[ep] = evaluate(model, a.data, split["test"], dev, baseline=ep == 0)
        say(f"test epoch {ep}: score {tests[ep]['score']:.4f}" + ("  <- best on val" if ep == best_ep else ""))
    baseline = {k: v for k, v in tests[0].items() if k.startswith("all_vegetation")}
    per_epoch = {ep: {k: v for k, v in t.items() if not k.startswith("all_vegetation")} for ep, t in tests.items()}
    json.dump({"best_epoch": best_ep, "val": history[best_ep], "test": per_epoch[best_ep], "baseline": baseline,
               "test_per_epoch": per_epoch, "history": history},
              open(os.path.join(a.out, "results.json"), "w"), indent=1)
    say(f"best epoch {best_ep} (val {best:.4f}); test, model vs all-vegetation baseline:")
    for k, v in per_epoch[best_ep].items():
        say(f"  {k}: {v}" + (f"   baseline {baseline[k.replace('model', 'all_vegetation', 1)]}" if k != "score" else ""))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data")
    p.add_argument("out")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--steps-per-epoch", type=int, default=20000)  # x batch 16 = 320k crops per epoch
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weed-weight", type=float, default=3.0)  # lower than usual: weed crops are oversampled
    p.add_argument("--weed-crops", type=float, default=0.5, help="share of crops centred on a weed")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="smoke test: use only N samples per split")
    p.add_argument("--no-pretrained", action="store_true")
    main(p.parse_args())
