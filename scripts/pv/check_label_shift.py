"""Are some Vietnam flights' labels shifted against the thermal image?

    python scripts/pv/check_label_shift.py  -> data/pv/audit/label_shift.json + printed table per flight

Per box a heat score = how much warmer the box is than the local panel level:
  hotspot: the hottest pixel inside the box (t - local median), bypass / module: the mean inside the box.
The score is computed for the box at its labelled place and moved by dx, dy in -48..48 px (step 4).
Per flight: the mean score over all boxes for every offset. A flight whose best offset is not (0, 0) and clearly
beats (0, 0) has shifted labels. Per box: share of boxes whose own best offset is far away and much warmer.
"""
import json, pathlib, sys
from collections import defaultdict
import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from export_coco import local_median  # noqa: E402
from pv_common import PV, panel_temp  # noqa: E402

SH = list(range(-48, 49, 4))


def main():
    per_flight = defaultdict(lambda: {"sum": np.zeros((len(SH), len(SH))), "n": 0, "frames": 0, "far": 0, "split": set()})
    for split in ("train", "val", "test"):
        for it in json.load(open(PV / "clean" / "vn" / f"{split}.json", encoding="utf-8")):
            if not it["boxes"]:
                continue
            t = np.load(PV / it["temp"])["temp_c"].astype(np.float32)
            tp = panel_temp(t); E = np.clip(t - local_median(t, tp), 0, None)
            H, W = t.shape
            f = per_flight[it["flight"]]; f["frames"] += 1; f["split"].add(split)
            for b in it["boxes"]:
                xs = [p[0] for p in b["poly"]]; ys = [p[1] for p in b["poly"]]
                x0, y0, x1, y1 = max(min(xs), 0), max(min(ys), 0), min(max(xs), W), min(max(ys), H)
                w, h = int(round(x1 - x0)), int(round(y1 - y0))
                if w < 2 or h < 2:
                    continue
                M = maximum_filter(E, size=(h, w)) if b["cls"] == 0 else uniform_filter(E, size=(h, w))
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                S = np.zeros((len(SH), len(SH)))
                for i, dy in enumerate(SH):
                    for j, dx in enumerate(SH):
                        yy, xx = int(np.clip(cy + dy, 0, H - 1)), int(np.clip(cx + dx, 0, W - 1))
                        S[i, j] = M[yy, xx]
                f["sum"] += S; f["n"] += 1
                i0 = SH.index(0); bi, bj = np.unravel_index(S.argmax(), S.shape)
                if (abs(SH[bi]) >= 16 or abs(SH[bj]) >= 16) and S[bi, bj] > 2 * S[i0, i0] + 0.5:
                    f["far"] += 1
    out = []
    i0 = SH.index(0)
    for fl, f in sorted(per_flight.items()):
        m = f["sum"] / max(f["n"], 1); bi, bj = np.unravel_index(m.argmax(), m.shape)
        out.append({"flight": fl, "splits": sorted(f["split"]), "frames": f["frames"], "boxes": f["n"],
                    "score_at_label": round(float(m[i0, i0]), 2), "best_dx": SH[bj], "best_dy": SH[bi],
                    "score_at_best": round(float(m[bi, bj]), 2), "boxes_far_warmer": round(f["far"] / max(f["n"], 1), 2)})
    (PV / "audit").mkdir(exist_ok=True)
    json.dump(out, open(PV / "audit" / "label_shift.json", "w"), indent=1)
    print(f"{'flight':32s} {'splits':16s} {'frames':>6s} {'boxes':>5s}  heat@label  best offset  heat@best  boxes far-warmer")
    for r in out:
        flag = "  <-- SHIFTED?" if (r["best_dx"], r["best_dy"]) != (0, 0) and r["score_at_best"] > 1.3 * r["score_at_label"] + 0.2 else ""
        print(f"{r['flight']:32s} {','.join(r['splits']):16s} {r['frames']:6d} {r['boxes']:5d}  {r['score_at_label']:9.2f}  "
              f"({r['best_dx']:+3d},{r['best_dy']:+3d})  {r['score_at_best']:9.2f}  {r['boxes_far_warmer']:8.0%}{flag}")


if __name__ == "__main__":
    main()
