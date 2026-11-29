"""How many labelled images does a new site need? Fine-tune the weed model on N labelled images of one flight,
score it on another flight of the same site (the client case: label a few images, run on the rest of the field).

Default: CamelinaWeed Chalkidiki, unseen in training: fine-tune on N images of the 3 m flight, test on the 5 m flight.
N = 0 is the model as trained. Small N are repeated with different random picks (--seeds).
Each fine-tuned model is saved; results.json is rewritten after every run.

Usage (from the repo root):
  python scripts/agri/fewshot_weeds.py outputs/weeds_unet/epoch_000.pth data/agri/weed_set outputs/weeds_fewshot
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_weeds as T  # noqa: E402

SITE = "Winter 2025-2026/Chalkidiki/Phantom Flight at "


def finetune(model, data, rows, a, dev, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    ds = T.Crops(data, rows, a.size, weed_crops=a.weed_crops)
    dl = torch.utils.data.DataLoader(ds, a.batch, sampler=torch.utils.data.RandomSampler(ds, True, a.steps * a.batch),
                                     num_workers=a.workers, drop_last=True,
                                     worker_init_fn=lambda i: np.random.seed(torch.initial_seed() % 2**32))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    model.train()
    for x, y in dl:
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            loss = T.loss_fn(model(x), y, a.weed_weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()


def main(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = list(csv.DictReader(open(os.path.join(a.data, "index.csv"))))
    pool = [r for r in rows if r["group"] == a.train_group]
    test = [r for r in rows if r["group"] == a.test_group]
    assert pool and test, f"no rows for {a.train_group!r} or {a.test_group!r}"
    os.makedirs(a.out, exist_ok=True)
    say = lambda m: (print(m, flush=True), open(os.path.join(a.out, "train.log"), "a").write(m + "\n"))
    say(f"{time.strftime('%F %T')} {dev} pool={len(pool)} test={len(test)} args={vars(a)}")
    results = []
    for n in sorted({min(int(s), len(pool)) for s in a.shots.split(",")}):
        for seed in range(a.seeds if 0 < n < len(pool) else 1):
            t0 = time.time()
            model = T.UNet(pretrained=False).to(dev)
            model.load_state_dict(torch.load(a.ckpt, map_location=dev, weights_only=False)["model"])
            pick = sorted(np.random.default_rng(seed).choice(len(pool), n, replace=False).tolist())
            if n:
                finetune(model, a.data, [pool[i] for i in pick], a, dev, seed)
                torch.save({"model": model.state_dict(), "shots": n, "seed": seed, "pick": [pool[i]["id"] for i in pick]},
                           os.path.join(a.out, f"shots{n:03d}_seed{seed}.pth"))
            res = T.evaluate(model, a.data, test, dev, baseline=not results)
            results.append({"shots": n, "seed": seed, "pick": [pool[i]["id"] for i in pick], **res})
            json.dump(results, open(os.path.join(a.out, "results.json"), "w"), indent=1)
            k = f"model/{test[0]['source']}/1.6cm"
            say(f"shots {n} seed {seed}: IoU {res[k]:.3f}  P {res[k + '/precision']:.2f}  R {res[k + '/recall']:.2f}  "
                f"weeds found {res[k + '/weed_recall']:.2f}  spots right {res[k + '/weed_precision']:.2f}  "
                f"(1.6 cm, {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("data")
    p.add_argument("out")
    p.add_argument("--train-group", default=SITE + "3 m Altitude")
    p.add_argument("--test-group", default=SITE + "5 m Altitude")
    p.add_argument("--shots", default="0,5,20,43")
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weed-weight", type=float, default=3.0)
    p.add_argument("--weed-crops", type=float, default=0.5)
    p.add_argument("--workers", type=int, default=8)
    main(p.parse_args())
