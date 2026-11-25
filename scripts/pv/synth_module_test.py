"""10 held-out frames (never trained on) with ONE synthetic whole-module fault each, +0.5 .. +10 degC, then the detector.

    python scripts/pv/synth_module_test.py [--ckpt outputs/deim_dfine_s_pv_r/checkpoint0001.pth]
      -> data/pv/coco/synth_module_test.json + images/synth_module_test/, predictions in outputs/.../pred_synth_module/
"""
import argparse, json, random, sys, pathlib
import cv2, numpy as np
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from export_coco import CATS, OUT, bbox, local_median, poly_mask, render  # noqa: E402
from pv_common import PV, panel_ref, panel_temp  # noqa: E402
from synth_faults import modules, make_fault  # noqa: E402
from eval_pv import predict, _xyxy, hit  # noqa: E402

AMPS = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="outputs/deim_dfine_s_pv_r/checkpoint0001.pth")
    ap.add_argument("--cfg", default="detection/configs/deim/deim_dfine_s_pv_r.yml")
    a = ap.parse_args()
    rng = random.Random(3)
    pools = {m: [it for it in json.load(open(PV / "clean" / m, encoding="utf-8"))
                 if (not it.get("window") or it["window"] == [0, 0, 640, 512]) and len(it["boxes"]) <= 1]
             for m in ("vn/test.json", "india/test.json", "brazil/test.json")}
    plan = ["vn/test.json"] * 4 + ["india/test.json"] * 3 + ["brazil/test.json"] * 3
    rng.shuffle(plan)
    name = "synth_module_test"; img_dir = OUT / "images" / name; img_dir.mkdir(parents=True, exist_ok=True)
    images, anns, used = [], [], set()
    for amp, m in zip(AMPS, plan):
        for _ in range(200):
            it = rng.choice(pools[m])
            if it["id"] in used:
                continue
            t = np.load(PV / it["temp"])["temp_c"].astype(np.float32); ref = panel_ref(t)
            taken = [b["poly"] for b in it["boxes"]] + [g["poly"] for g in it.get("ignore", [])]
            busy = poly_mask(taken, t.shape, grow=4) if taken else np.zeros(t.shape, bool)
            mods = [md for md in modules(t, ref) if not busy[md["bb"][1]:md["bb"][1] + md["bb"][3], md["bb"][0]:md["bb"][0] + md["bb"][2]][md["mask"]].any()]
            mods = [md for md in mods if 60 < md["rect"][0][0] < 580 and 60 < md["rect"][0][1] < 450]   # not at the edge
            if len(mods) >= 6:
                break
        used.add(it["id"])
        mod = rng.choice(mods)
        prof, _ = make_fault("module", mod, rng)
        x, y, bw, bh = mod["bb"]
        t[y:y + bh, x:x + bw] += amp * prof
        pts = cv2.boxPoints(mod["rect"])
        box = [float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())]
        tp = panel_temp(t); ref = panel_ref(t); med = local_median(t, tp)
        fn = f"m{len(images):02d}_{amp:g}C_{m.split('/')[0]}.png"
        cv2.imwrite(str(img_dir / fn), render(t, tp, med, ref)[:, :, ::-1])
        iid = len(images) + 1
        images.append({"id": iid, "file_name": f"images/{name}/{fn}", "width": t.shape[1], "height": t.shape[0],
                       "item_id": it["id"], "amp": amp, "src": m.split("/")[0]})
        bb = bbox([[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]], t.shape[1], t.shape[0])
        anns.append({"id": len(anns) + 1, "image_id": iid, "category_id": 3, "bbox": bb, "area": bb[2] * bb[3], "iscrowd": 0})
    json.dump({"images": images, "annotations": anns, "categories": CATS}, open(OUT / f"{name}.json", "w"))
    pred_dir = pathlib.Path(a.ckpt).parent / "pred_synth_module"
    predict(a.cfg, a.ckpt, OUT, [name], pred_dir, device="cuda", batch=4, min_score=0.05)
    P = json.load(open(pred_dir / f"{name}.json"))
    print(f"\n{'frame':28s} {'+degC':>5s}  best score on the module by class (hot / bypass / MODULE)   module found >= 0.3 / 0.4 / 0.5")
    for im, g in zip(images, anns):
        best = {1: 0.0, 2: 0.0, 3: 0.0}
        for p in P:
            if p["image_id"] == im["id"] and hit(_xyxy(p["bbox"]), _xyxy(g["bbox"])):
                best[p["category_id"]] = max(best[p["category_id"]], p["score"])
        f = lambda th: "yes" if best[3] >= th else ("other cls" if max(best[1], best[2]) >= th else "no")
        print(f"{im['file_name'].split('/')[-1]:28s} {im['amp']:5.1f}   {best[1]:.2f} / {best[2]:.2f} / {best[3]:.2f}"
              f"{'':24s}{f(0.3)} / {f(0.4)} / {f(0.5)}")


if __name__ == "__main__":
    main()
