"""Build the weed training set: every sample checked, resampled to >= 1 cm GSD, saved as npz + index.csv.
Usage: python scripts/agri/build_weed_set.py data/agri/drone_public data/agri/weed_set
"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, ".")
from agri.drone import weeds as W  # noqa: E402

MIN_GSD = 0.01  # finest our Mavic 3M flights get; training can coarsen further


def upm_split(s):
    """Block split: neighbouring patch ids are neighbouring ground, so never a random split."""
    sub, pid = s.id.split("/")
    if sub == "cebada_v1":
        return "train"
    if sub == "cebada_v2_C2":
        return "test"  # other field: transfer check
    i = int(pid.split("_")[1])
    return "train" if i < 70 else "val" if i < 85 else "test"


SOURCES = {
    "weedsgalore": (lambda p: W.load_weedsgalore(os.path.join(p, "weedsgalore/x/weedsgalore-dataset")), None),
    "upm": (lambda p: W.load_upm(os.path.join(p, "weeds_barley_rapeseed_es")), upm_split),
    "camelina": (lambda p: W.load_camelina(os.path.join(p, "camelina_weed_gr/CamelinaWeed")), None),
    # CoFly-WeedDB dropped: its polygons spill into the cotton rows (checked by eye), see docs/agri/Drone_Training_Data.md
    "usu_corn": (lambda p: W.load_usu_corn(os.path.join(p, "usu_corn_weed_us/x/USU-Corn-WeedDB")), None),
    "ewis1": (lambda p: W.load_ewis1(os.path.join(p, "ewis1_maize_sorghum_de/EWIS1 Maize, Sorghum & Weed Dataset/x")), None),
}
if len(sys.argv) > 3:  # optional: rebuild only these sources, keep the others' rows
    SOURCES = {k: v for k, v in SOURCES.items() if k in sys.argv[3].split(",")}

if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    rows, rejected = [], []
    idx = os.path.join(out, "index.csv")
    if len(sys.argv) > 3 and os.path.exists(idx):
        rows = [r for r in csv.DictReader(open(idx)) if r["source"] not in SOURCES]
        rej = os.path.join(out, "rejected.csv")
        rejected = [tuple(r) for r in list(csv.reader(open(rej)))[1:] if r[0] not in SOURCES]
    for name, (load, split_fn) in SOURCES.items():
        for s in load(src):
            if split_fn:
                s.split = split_fn(s)
                s.group = f"{s.group}/{s.split}"  # one block = one group
            s = W.resample(s, max(s.gsd_m, MIN_GSD))
            problems = W.check(s)
            if problems:
                rejected.append((name, s.id, "; ".join(problems)))
                continue
            path = os.path.join(out, name, s.id.replace("/", "__") + ".npz")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with np.errstate(all="ignore"):  # all-NaN missing bands stay NaN
                p99 = np.nanpercentile(s.bands.reshape(len(W.BANDS), -1), 99, axis=1)[:, None, None]
            # per-band scale: sets mix reflectance, DN and raw counts (UPM v2 counts overflow float16)
            np.savez_compressed(path, bands=(s.bands / np.where(p99 > 0, p99, 1)).astype(np.float16), label=s.label)
            lab = s.label
            rows.append(dict(source=name, id=s.id, group=s.group, split=s.split, gsd_m=round(s.gsd_m, 4),
                             h=lab.shape[0], w=lab.shape[1], weed=round(float((lab == 1).mean()), 4),
                             ignore=round(float((lab == W.IGNORE).mean()), 4), path=os.path.relpath(path, out).replace(os.sep, "/")))
        print(name, sum(r["source"] == name for r in rows), "kept,", sum(r[0] == name for r in rejected), "rejected", flush=True)
    with open(os.path.join(out, "index.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out, "rejected.csv"), "w", newline="") as f:
        csv.writer(f).writerows([("source", "id", "problems"), *rejected])
    # leakage guard: a group never spans two splits
    by_group = {}
    for r in rows:
        by_group.setdefault((r["source"], r["group"]), set()).add(r["split"])
    leaks = [g for g, sp in by_group.items() if len(sp) > 1]
    assert not leaks, f"groups in several splits: {leaks[:5]}"
