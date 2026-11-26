"""Score the weed row rule on WeedsGalore (maize) at several GSDs: settings picked on val, reported on test.
Usage: python scripts/agri/eval_weed_rule.py data/agri/drone_public/weedsgalore/x/weedsgalore-dataset
"""
import itertools
import sys

import numpy as np

sys.path.insert(0, ".")
from agri.drone import weeds as W  # noqa: E402


def iou_pr(t):
    tp, fp, fn = t
    return tp / max(tp + fp + fn, 1), tp / max(tp + fp, 1), tp / max(tp + fn, 1)


samples = [s for s in W.load_weedsgalore(sys.argv[1]) if s.split in ("val", "test")]
bad = [(s.id, W.check(s)) for s in samples if W.check(s)]
print(f"{len(samples)} val/test tiles, {len(bad)} failing checks {bad[:3]}")
grid = list(itertools.product((0.04, 0.07, 0.10), (0.3, 0.4, 0.5)))
print("GSD   | rule test IoU / prec / rec | all-vegetation-is-weed IoU | best (halfwidth m, frac)")
for gsd in (0.0025, 0.01, 0.016, 0.03):
    rs = [W.resample(s, gsd) for s in samples]
    def total(split, hw, fr):
        return sum(W.scores(W.row_rule(r.bands, gsd, hw, fr), r.label) for r in rs if r.split == split)
    hw, fr = max(grid, key=lambda g: iou_pr(total("val", *g))[0])
    rule = iou_pr(total("test", hw, fr))
    veg = iou_pr(sum(W.scores(W.row_rule(r.bands, gsd, 0, 2.0), r.label) for r in rs if r.split == "test"))  # frac > 1: no row
    print(f"{gsd*100:4.2f}cm | {rule[0]:.2f} / {rule[1]:.2f} / {rule[2]:.2f} | {veg[0]:.2f} | ({hw}, {fr})")
