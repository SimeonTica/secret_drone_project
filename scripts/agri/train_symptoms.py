"""Train the disease / pest-damage classifier on data/agri/symptom_dataset (scripts/agri/build_symptom_dataset.py).

Two models, same data and augmentation, run one after the other:
  convnext: ConvNeXt-Tiny (ImageNet-22k), whole network fine-tuned.
  dinov2:   DINOv2 ViT-S/14 (LVD-142M), backbone frozen, only a linear head trained.
- Runs all --epochs (no early stop) and saves every epoch; the pick is made afterwards from results.json.
- Drone look: every training photo is shrunk to a random 48-224 px and scaled back up, blurred, JPEG-compressed;
  plus random crop, flips, 90 deg turns, colour changes.
  shortcut: the shrink is random, not per-source mm/px (sources do not state it); upgrade once our own flights give it.
- The crop is known in the field, so every prediction is restricted to that crop's classes.
- Scores per epoch (mean of per-class recall, so big classes cannot hide weak ones): val, val_drone (photos shrunk to
  64 px first, i.e. roughly drone tile detail), test, test_drone, and neardomain_soy_uav (soybean UAV photos from a
  source never trained on: the honest number) -> results.json; per-class recall too.

Usage (on the pod, from the repo root):
  python scripts/agri/train_symptoms.py data/agri/symptom_dataset outputs/symptoms [--models convnext,dinov2] [--epochs 6]
"""
import argparse
import csv
import json
import math
import os
import random
import time

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn

MODELS = {"convnext": "convnext_tiny.fb_in22k_ft_in1k", "dinov2": "vit_small_patch14_dinov2.lvd142m"}
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
EVAL = [("val", "val", None), ("val_drone", "val", 64), ("test", "test", None), ("test_drone", "test", 64),
        ("neardomain_soy_uav", "neardomain_soy_uav", None)]


def read_rgb(path):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    assert im is not None, f"unreadable: {path}"
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def drone_look(im, size, rng):
    """random crop + shrink to a random coarse size and back + blur + JPEG: what a 3-5 m tile looks like"""
    h, w = im.shape[:2]
    s = math.sqrt(rng.uniform(0.35, 1.0))  # crop side as a share of the photo
    ch, cw = max(16, int(h * s)), max(16, int(w * s))
    y, x = rng.randint(0, h - ch), rng.randint(0, w - cw)
    im = im[y:y + ch, x:x + cw]
    low = rng.randint(48, size)
    im = cv2.resize(im, (low, low), interpolation=cv2.INTER_AREA)
    if rng.random() < 0.3:
        im = cv2.GaussianBlur(im, (3, 3), rng.uniform(0.3, 1.2))
    if rng.random() < 0.5:
        im = cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(40, 95)])[1], cv2.IMREAD_UNCHANGED)
    im = cv2.resize(im, (size, size), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.5:
        im = im[:, ::-1]
    im = np.rot90(im, rng.randint(0, 3))
    im = im.astype(np.float32) * rng.uniform(0.8, 1.2) + rng.uniform(-20, 20)  # brightness / contrast
    sat = rng.uniform(0.8, 1.2)
    im = im.mean(2, keepdims=True) * (1 - sat) + im * sat
    return np.clip(im, 0, 255)


def plain(im, size, low=None):
    """eval: centre square, optionally through a low-res bottleneck first"""
    h, w = im.shape[:2]
    m = min(h, w)
    im = im[(h - m) // 2:(h - m) // 2 + m, (w - m) // 2:(w - m) // 2 + m]
    if low:
        im = cv2.resize(im, (low, low), interpolation=cv2.INTER_AREA)
    return cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA if not low else cv2.INTER_LINEAR).astype(np.float32)


class Photos(torch.utils.data.Dataset):
    def __init__(self, root, rows, classes, size, train, low=None):
        self.root, self.rows, self.size, self.train, self.low = root, rows, size, train, low
        self.idx = {c: i for i, c in enumerate(classes)}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        im = read_rgb(os.path.join(self.root, r["file"]))
        im = drone_look(im, self.size, random.Random()) if self.train else plain(im, self.size, self.low)
        x = torch.from_numpy(((im / 255.0 - MEAN) / STD).transpose(2, 0, 1).copy())
        return x, self.idx[r["class"]]


def build(name, n_classes):
    m = timm.create_model(MODELS[name], pretrained=True, num_classes=n_classes, **({"img_size": 224} if name == "dinov2" else {}))
    if name == "dinov2":  # frozen backbone, linear head only
        for p_name, p in m.named_parameters():
            p.requires_grad = p_name.startswith("head")
    return m


def crop_mask(classes):
    """[n, n] bool: row = true class, True where that column's class belongs to the same crop"""
    crops = [c.split("__")[0] for c in classes]
    return torch.tensor([[a == b for b in crops] for a in crops])


@torch.no_grad()
def evaluate(model, loader, classes, dev):
    model.eval()
    mask = crop_mask(classes).to(dev)
    hit, tot = torch.zeros(len(classes)), torch.zeros(len(classes))
    for x, y in loader:
        x, y = x.to(dev, non_blocking=True), y.to(dev)
        with torch.autocast("cuda", torch.bfloat16, enabled=dev == "cuda"):
            logits = model(x).float()
        pred = logits.masked_fill(~mask[y], -1e9).argmax(1)  # crop known: other crops' classes are not allowed
        for t, p in zip(y.cpu(), pred.cpu()):
            tot[t] += 1
            hit[t] += float(t == p)
    seen = tot > 0
    recall = {classes[i]: round(float(hit[i] / tot[i]), 4) for i in range(len(classes)) if seen[i]}
    return {"mean_recall": round(float((hit[seen] / tot[seen]).mean()), 4), "n": int(tot.sum()), "per_class": recall}


def train_one(name, a, rows, classes, dev, say):
    out = os.path.join(a.out, name)
    os.makedirs(out, exist_ok=True)
    loader = lambda rs, train, low=None: torch.utils.data.DataLoader(
        Photos(a.data, rs, classes, a.size, train, low), batch_size=a.batch, shuffle=train, drop_last=train,
        num_workers=a.workers, pin_memory=True, persistent_workers=False)
    train_dl = loader(rows["train"], True)
    evals = {k: loader(rows[split], False, low) for k, split, low in EVAL if rows.get(split)}
    model = build(name, len(classes)).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    lr = a.lr if a.lr else (1e-4 if name == "convnext" else 1e-3)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.05)
    total = a.epochs * len(train_dl)
    warm = len(train_dl)  # 1 epoch warm-up, then cosine to 0
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    results = []
    say(f"{name}: {MODELS[name]}, {sum(p.numel() for p in params) / 1e6:.1f} M trainable, lr {lr}, "
        f"{len(rows['train'])} train photos, {len(train_dl)} steps/epoch")
    for ep in range(a.epochs):
        model.train()
        if name == "dinov2":
            model.eval()  # frozen backbone: keep it in eval mode (no dropout / stochastic depth)
        t0, run = time.time(), 0.0
        for step, (x, y) in enumerate(train_dl):
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", torch.bfloat16, enabled=dev == "cuda"):
                loss = loss_fn(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run += loss.item()
            if (step + 1) % 100 == 0:
                say(f"  {name} ep {ep} step {step + 1}/{len(train_dl)} loss {run / 100:.3f}")
                run = 0.0
        scores = {k: evaluate(model, dl, classes, dev) for k, dl in evals.items()}
        results.append({"epoch": ep, **scores})
        torch.save({"model": model.state_dict(), "epoch": ep, "classes": classes, "arch": MODELS[name]},
                   os.path.join(out, f"epoch_{ep:03d}.pth"))
        with open(os.path.join(out, "results.json"), "w") as f:
            json.dump(results, f, indent=1)
        say(f"{name} epoch {ep} ({(time.time() - t0) / 60:.1f} min): " +
            ", ".join(f"{k} {v['mean_recall']:.3f}" for k, v in scores.items()))
    return results


def main(a):
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "train.log"), "a")
    say = lambda m: (print(m, flush=True), log.write(m + "\n"), log.flush())
    classes = [r["class"] for r in csv.DictReader(open(os.path.join(a.data, "classes.csv")))]
    rows = {}
    for r in csv.DictReader(open(os.path.join(a.data, a.manifest))):
        rows.setdefault(r["split"], []).append(r)
    if a.limit:  # smoke test
        rng = random.Random(0)
        rows = {k: rng.sample(v, min(a.limit, len(v))) for k, v in rows.items()}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    say(f"{len(classes)} classes, device {dev}, " + ", ".join(f"{k} {len(v)}" for k, v in rows.items()))
    for name in a.models.split(","):
        train_one(name, a, rows, classes, dev, say)
    say("all models done")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data")
    p.add_argument("out")
    p.add_argument("--models", default="convnext,dinov2")
    p.add_argument("--manifest", default="manifest.csv", help="manifest_synth.csv = with transferred NLB lesions (transfer_lesions.py)")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--lr", type=float, default=0, help="0 = 1e-4 for convnext, 1e-3 for the dinov2 head")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="smoke test: N photos per split")
    main(p.parse_args())
