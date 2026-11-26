"""Stage-2 fault-type classifier on single-module crops (Raptor Maps InfraredSolarModules + sUAS).

    python scripts/pv/fault_cls.py train [--epochs 40]
    python scripts/pv/fault_cls.py test

The detector finds the faulty module; this names the cause from the module crop.
Both sources are 8-bit crops normalised per image (no temperatures), so every crop -- ours too -- is min/max
normalised and resized to H x W (portrait). Raptor Maps data: MIT, Copyright (c) 2020 Raptor Maps, Inc.
"""
import argparse
import json
import pathlib
import sys
from collections import Counter

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pv_common import PV  # noqa: E402

H, W = 64, 40
OUT = pathlib.Path("outputs/fault_cls")
CLASSES = ["normal", "cell", "multi_cell", "diode", "multi_diode", "offline_module",
           "cracking", "soiling", "shadowing", "vegetation"]
MAP = {  # source class -> unified class (None = left out)
    "No-Anomaly": "normal", "Normal": "normal",
    "Cell": "cell", "Hot-Spot": "cell",
    "Cell-Multi": "multi_cell", "Hot-Spot-Multi": "multi_cell", "Multi-Cell": "multi_cell",
    "Diode": "diode", "Open-Circuit Substring": "diode",
    "Diode-Multi": "multi_diode",
    "Offline-Module": "offline_module", "Open-Circuit": "offline_module",
    "Cracking": "cracking", "Soiling": "soiling", "Shadowing": "shadowing", "Vegetation": "vegetation",
    "Short-Circuit": None, "Short-Circuit Substring": None, "Open-Circuit Multi-Substring": None,
}


def norm_crop(img):
    """Any single-module crop (8-bit or degC float) -> float32 H x W in [0, 1], portrait."""
    img = img.astype(np.float32)
    if img.shape[1] > img.shape[0]:
        img = np.ascontiguousarray(img.T)
    lo, hi = np.percentile(img, 1), np.percentile(img, 99.5)
    img = np.clip((img - lo) / (hi - lo + 1e-6), 0, 1)
    return cv2.resize(img, (W, H), interpolation=cv2.INTER_LINEAR)


def module_crop(t, L, k, box=None, pad=1):
    """Upright crop of module k from a degC frame: min-area rectangle around the module pixels (plus the
    detection / label box, so hot spots on the module edge stay inside), rotated so its sides are axis-aligned."""
    ys, xs = np.nonzero(L == k)
    pts = np.column_stack([xs, ys]).astype(np.float32)
    if box is not None:
        x, y, w, h = box
        pts = np.vstack([pts, np.float32([[x, y], [x + w, y], [x, y + h], [x + w, y + h]])])
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(pts)
    if ang > 45:
        ang -= 90; rw, rh = rh, rw
    elif ang < -45:
        ang += 90; rw, rh = rh, rw
    M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    r = cv2.warpAffine(t, M, (t.shape[1], t.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    x0, y0 = int(round(cx - rw / 2)) - pad, int(round(cy - rh / 2)) - pad
    x1, y1 = int(round(cx + rw / 2)) + pad, int(round(cy + rh / 2)) + pad
    return r[max(y0, 0):y1, max(x0, 0):x1]


def load(split):
    X, y, src = [], [], []
    for s in ("raptor", "suas"):
        for it in json.load(open(PV / "clean" / s / f"{split}.json", encoding="utf-8")):
            c = MAP[it["cls"]]
            if c is None:
                continue
            X.append(norm_crop(cv2.imread(str(PV / it["file"]), cv2.IMREAD_GRAYSCALE)))
            y.append(CLASSES.index(c)); src.append(s)
    return np.stack(X), np.array(y), np.array(src)


def augment(x):
    """x: B x 1 x H x W on GPU."""
    B = x.shape[0]
    flip = torch.rand(B, device=x.device)
    x = torch.where((flip < 0.5)[:, None, None, None], x.flip(3), x)
    x = torch.where((torch.rand(B, device=x.device) < 0.5)[:, None, None, None], x.flip(2), x)
    ang = (torch.rand(B, device=x.device) - 0.5) * 0.35                     # +-10 deg (sUAS modules are tilted)
    sc = 1 + (torch.rand(B, device=x.device) - 0.5) * 0.2
    tx, ty = (torch.rand(2, B, device=x.device) - 0.5) * 0.12
    th = torch.stack([torch.stack([torch.cos(ang) * sc, -torch.sin(ang) * sc, tx], 1),
                      torch.stack([torch.sin(ang) * sc, torch.cos(ang) * sc, ty], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), padding_mode="border", align_corners=False)
    g = torch.exp((torch.rand(B, 1, 1, 1, device=x.device) - 0.5) * 0.8)    # gamma
    x = x.clamp(0, 1) ** g
    x = x * (1 + (torch.rand(B, 1, 1, 1, device=x.device) - 0.5) * 0.3) + (torch.rand(B, 1, 1, 1, device=x.device) - 0.5) * 0.2
    blur = torch.rand(B, device=x.device) < 0.3
    if blur.any():
        k = torch.tensor([1., 2., 1.], device=x.device); k = (k[:, None] * k[None]) / 16
        x[blur] = F.conv2d(F.pad(x[blur], (1, 1, 1, 1), mode="replicate"), k[None, None])
    return x + torch.randn_like(x) * 0.03 * torch.rand(B, 1, 1, 1, device=x.device)


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Net(nn.Module):
    def __init__(self, n=len(CLASSES)):
        super().__init__()
        self.f = nn.Sequential(block(1, 32), nn.MaxPool2d(2), block(32, 64), nn.MaxPool2d(2),
                               block(64, 128), nn.MaxPool2d(2), block(128, 256))
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, n))

    def forward(self, x):
        f = self.f(x)
        return self.head(torch.cat([F.adaptive_avg_pool2d(f, 1).flatten(1), F.adaptive_max_pool2d(f, 1).flatten(1)], 1))


def predict(model, X, dev, tta=True):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), 1024):
            x = torch.from_numpy(X[i:i + 1024])[:, None].to(dev)
            p = model(x).softmax(1)
            if tta:
                p = (p + model(x.flip(3)).softmax(1) + model(x.flip(2)).softmax(1)) / 3
            out.append(p.cpu())
    return torch.cat(out).numpy()


def report(p, y, src, name):
    pred = p.argmax(1)
    lines = [f"== {name}: accuracy {np.mean(pred == y):.1%}  (raptor {np.mean(pred[src == 'raptor'] == y[src == 'raptor']):.1%}, "
             f"suas {np.mean(pred[src == 'suas'] == y[src == 'suas']):.1%})",
             f"   fault vs normal: faults called normal {np.mean(pred[y > 0] == 0):.1%}, normals called fault {np.mean(pred[y == 0] > 0):.1%}",
             f"   {'class':15s} {'n':>5s} {'recall':>7s} {'precision':>9s}  most confused with"]
    f1s = []
    for k, c in enumerate(CLASSES):
        m = y == k
        if not m.any():
            continue
        rec = np.mean(pred[m] == k); prec = np.mean(y[pred == k] == k) if (pred == k).any() else 0
        f1s.append(2 * rec * prec / (rec + prec + 1e-9))
        conf = Counter(CLASSES[j] for j in pred[m] if j != k).most_common(2)
        lines.append(f"   {c:15s} {m.sum():5d} {rec:7.1%} {prec:9.1%}  {', '.join(f'{a} {b}' for a, b in conf)}")
    lines.insert(1, f"   macro F1 {np.mean(f1s):.3f}")
    print("\n".join(lines))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "test"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=256)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0); np.random.seed(0)
    if a.mode == "train":
        Xtr, ytr, _ = load("train"); Xva, yva, sva = load("val")
        print("train", Counter(CLASSES[i] for i in ytr))
        cnt = np.bincount(ytr, minlength=len(CLASSES)).astype(np.float64)
        w_sample = (1 / np.sqrt(cnt))[ytr]                                   # sqrt-balanced sampling
        model = Net().to(dev)
        opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=5e-4)
        steps = a.epochs * (len(ytr) // a.bs)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.15)
        Xg, yg = torch.from_numpy(Xtr)[:, None].to(dev), torch.from_numpy(ytr).to(dev)
        ws = torch.from_numpy(w_sample)
        best = -1
        for ep in range(a.epochs):
            model.train()
            idx = torch.multinomial(ws, len(ytr), replacement=True).to(dev)
            for i in range(0, len(idx) - a.bs + 1, a.bs):
                b = idx[i:i + a.bs]
                loss = F.cross_entropy(model(augment(Xg[b])), yg[b], label_smoothing=0.05)
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            p = predict(model, Xva, dev, tta=False); pred = p.argmax(1)
            f1 = np.mean([2 * np.mean(pred[yva == k] == k) * np.mean(yva[pred == k] == k) /
                          (np.mean(pred[yva == k] == k) + np.mean(yva[pred == k] == k) + 1e-9) if (pred == k).any() else 0
                          for k in range(len(CLASSES))])
            print(f"epoch {ep:2d} loss {loss.item():.3f} val acc {np.mean(pred == yva):.3f} macroF1 {f1:.3f}", flush=True)
            torch.save(model.state_dict(), OUT / f"ep{ep:02d}.pt")
            if f1 > best:
                best = f1; torch.save(model.state_dict(), OUT / "best.pt")
        model.load_state_dict(torch.load(OUT / "best.pt"))
        open(OUT / "val_report.txt", "w").write(report(predict(model, Xva, dev), yva, sva, "val (best epoch)"))
    else:
        Xte, yte, ste = load("test")
        model = Net().to(dev); model.load_state_dict(torch.load(OUT / "best.pt"))
        open(OUT / "test_report.txt", "w").write(report(predict(model, Xte, dev), yte, ste, "test"))


if __name__ == "__main__":
    main()
