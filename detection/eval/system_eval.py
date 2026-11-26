"""Whole alert system on the test sets, on this machine (laptop GPU): first look, software
re-look (zoom-in) and the cross-camera check, with recall, precision and accuracy per stage.

Stages (thresholds are NOT re-tuned on these results; fixed beforehand from the v4 study):
  first   a box alerts if its score >= the per-set threshold at 0.5 false alarms per frame
  relook  + every box from 0.05 up to that threshold is re-scored on a crop where it is 48 px
          (detection.eval.relook); it alerts if the re-look score >= 0.4
  xcam    + on the 4 paired WiSARD flights (visible + thermal at the same moment), a VISIBLE
          alert needs the thermal camera to agree (spot scored >= 0.2 in the thermal frame,
          detection.eval.cross_camera); thermal alerts never need the visible camera. Visible
          spots outside the thermal view are kept ("unchecked kept") or dropped (both reported).

Metrics per test set and stage:
  box recall      labelled people matched by an alert (IoU >= 0.3, one-to-one) / all people
  precision       alerts on a person / all alerts (a second box on the same person is false)
  false alarms    false alerts per frame
  person recall   people found at least once while in view in >= 3 evaluated frames
                  (video sets: WiSARD visible / thermal, SARD, NOMAD); paired flights: by EITHER camera
  frame level     a frame is positive if it has a labelled person, predicted positive if it has
                  an alert: accuracy, precision, recall (most test frames contain people, so
                  frame accuracy mostly measures recall; the counts are printed)
  "Accuracy" in the usual sense needs true negatives, which object detection does not have per
  box; the frame-level numbers are the closest meaningful version.

    python -m detection.eval.system_eval run --config <cfg> --checkpoint <ckpt> --out <dir>
    python -m detection.eval.system_eval report --out <dir>
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from detection.eval.cross_camera import IR_LABELS, VIS_LABELS, mapping
from detection.eval.paired import PAIRS, boxes_by_frame, hits_per_track, link_cameras
from detection.eval.per_person import link_tracks, per_person
from detection.eval.relook import load
from detection.eval.temporal import folder, operating_point

SETS = ["wisard_every8", "heridal", "nomad_v2", "wisard_ir_every8", "airesq", "airesq_bench", "sard", "kios"]
MAIN = SETS[:6]
LISTS = "data/test_lists_modal/test_{}.json"
PERSON_LABELS = {"wisard_every8": "data/splits_v3/test.json", "wisard_ir_every8": "data/splits_ir/test_ir.json",
                 "sard": "data/splits_v3/test.json", "nomad_v2": "data/splits_v3/test_nomad.json"}
T2, AGREE, LO = 0.4, 0.2, 0.05


def _py(*args, log):
    cmd = [sys.executable, *args]
    print(">", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise SystemExit(f"failed: {' '.join(cmd)} (see log)")


def run(config: str, checkpoint: str, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "run.log", "a", encoding="utf-8") as log:
        t0 = time.time()
        for s in SETS:                                                    # 1. first look, full frames
            d = out / f"eval_{s}"
            if not (d / "frames.json").exists():
                _py("-m", "detection.eval.evaluate", "--config", config, "--checkpoint", checkpoint,
                    "--data", LISTS.format(s), "--image-dir", "data/raw", "--out", str(d), log=log)
            print(f"{s}: evaluated ({time.time() - t0:.0f} s)", flush=True)
        if not (out / "relook.json").exists():                            # 2. software re-look
            cands = []
            for s in SETS:
                _py("-m", "detection.eval.relook", "build", str(out / f"eval_{s}"), "--labels", LISTS.format(s),
                    "--name", s, "--lo", str(LO), "--out", str(out / f"c_{s}.json"), log=log)
                cands += json.loads((out / f"c_{s}.json").read_text(encoding="utf-8"))
            (out / "relook_cands.json").write_text(json.dumps(cands), encoding="utf-8")
            print(f"re-look: {len(cands)} candidates", flush=True)
            _py("-m", "detection.eval.relook", "crops", "--cands", str(out / "relook_cands.json"), "--config", config,
                "--checkpoint", checkpoint, "--targets", "48", "--out", str(out / "relook.json"), log=log)
            print(f"re-look done ({time.time() - t0:.0f} s)", flush=True)
        if not (out / "xcam.json").exists():                              # 3. cross-camera check
            _py("-m", "detection.eval.cross_camera", "build", str(out / "eval_wisard_every8"),
                str(out / "eval_wisard_ir_every8"), "--out", str(out), "--no-tar", log=log)
            _py("-m", "detection.eval.relook", "crops", "--cands", str(out / "xcam_cands.json"), "--config", config,
                "--checkpoint", checkpoint, "--targets", "48", "--out", str(out / "xcam.json"), log=log)
            print(f"cross-camera done ({time.time() - t0:.0f} s)", flush=True)
    report(out)


def _stage_frames(frames, name, thr, stage, relook, xcam, cam, keep_unchecked):
    """frames with scores rewritten: alerting boxes get 1 + score, the rest score * 1e-3."""
    paired = {f for p in PAIRS for f in p}
    out = []
    for k, f in enumerate(frames):
        g = dict(f)
        sc = []
        for i, s in enumerate(f["scores"]):
            ok = s >= thr
            if not ok and stage in ("relook", "xcam") and s >= LO:
                r = relook.get(f"{name}:{k}:{i}")
                ok = r is not None and r[-1] >= T2
            if ok and stage == "xcam" and cam == "v" and folder(f["file_name"]) in paired:
                a = xcam.get(f"v:{k}:{i}")
                ok = (a[-1] >= AGREE) if a is not None else keep_unchecked
            sc.append(1.0 + s if ok else s * 1e-3)
        g["scores"] = sc
        out.append(g)
    operating_point(out, 0.5)                      # re-match: det_tp / gt_score follow the new scores
    return out


def _metrics(fr, labels_pp):
    alerts = tp = people = found = 0
    F = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    for f in fr:
        a = [s >= 1.0 for s in f["scores"]]
        alerts += sum(a)
        tp += sum(1 for x, t in zip(a, f["det_tp"]) if x and t)
        people += len(f["gt"])
        found += sum(1 for g in f["gt_score"] if g is not None and g >= 1.0)
        pos, pred = len(f["gt"]) > 0, any(a)
        F["tp" if pos and pred else "fn" if pos else "fp" if pred else "tn"] += 1
    n = len(fr)
    m = {"frames": n, "people": people, "alerts": alerts,
         "box_recall": found / max(people, 1), "precision": tp / max(alerts, 1),
         "false_alarms_per_frame": (alerts - tp) / max(n, 1),
         "frame_accuracy": (F["tp"] + F["tn"]) / max(n, 1),
         "frame_precision": F["tp"] / max(F["tp"] + F["fp"], 1),
         "frame_recall": F["tp"] / max(F["tp"] + F["fn"], 1), "frame_counts": F}
    if labels_pp is not None:
        pp = per_person(fr, labels_pp, 1.0, ks=(1,), min_frames=3)
        m["person_recall"], m["persons"] = pp["k1"]["recall"], pp["people"]
    return m


def report(out: Path) -> dict:
    relook = json.loads((out / "relook.json").read_text(encoding="utf-8"))
    xcam = json.loads((out / "xcam.json").read_text(encoding="utf-8"))
    pp_labels = {s: json.loads(Path(p).read_text(encoding="utf-8")) for s, p in PERSON_LABELS.items()}
    stages = [("first", True), ("relook", True), ("xcam", True), ("xcam", False)]
    res, staged = {}, {}
    for s in SETS:
        frames, thr = load(str(out / f"eval_{s}"), 0.5)
        cam = "t" if "ir" in s or "airesq" in s else "v"
        for stage, keep in stages:
            key = stage if stage != "xcam" else ("xcam_kept" if keep else "xcam_dropped")
            fr = _stage_frames(frames, s, thr, stage, relook, xcam, cam, keep)
            res.setdefault(s, {})[key] = _metrics(fr, pp_labels.get(s))
            res[s]["threshold"] = thr
            if s in ("wisard_every8", "wisard_ir_every8"):
                staged[(s, key)] = fr

    # paired flights: per person, found by EITHER camera
    lv = json.loads(Path(VIS_LABELS).read_text(encoding="utf-8"))
    lt = json.loads(Path(IR_LABELS).read_text(encoding="utf-8"))
    M, off = mapping(lv, lt)
    pb = [(boxes_by_frame(lv, v), boxes_by_frame(lt, t)) for v, t in PAIRS]
    vtr, ttr = link_tracks(lv["images"], lv["annotations"]), link_tracks(lt["images"], lt["annotations"])
    persons = [p for vb, tb in pb for p in link_cameras(vb, tb, vtr, ttr, M, off)]
    vf, tf = {v for v, _ in PAIRS}, {t for _, t in PAIRS}
    res["paired_either_camera"] = {}
    for key in ("first", "relook", "xcam_kept", "xcam_dropped"):
        sv, hv = hits_per_track(staged[("wisard_every8", key)], lv, 1.0, vf)
        st, ht = hits_per_track(staged[("wisard_ir_every8", key)], lt, 1.0, tf)
        n = dict(people=0, either=0, vis=0, ir=0)
        for p in persons:
            if sum(sv[x] for c, x in p if c == "v") + sum(st[x] for c, x in p if c == "t") < 3:
                continue
            a, b = any(hv[x] for c, x in p if c == "v"), any(ht[x] for c, x in p if c == "t")
            n["people"] += 1
            n["vis"] += a
            n["ir"] += b
            n["either"] += a or b
        res["paired_either_camera"][key] = {k: (v / max(n["people"], 1) if k != "people" else v) for k, v in n.items()}
    (out / "system_eval.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    _print(res)
    return res


def _print(res):
    keys = ["first", "relook", "xcam_kept", "xcam_dropped"]
    print("\nper set: box recall / precision / false alarms per frame / person recall | frame acc / prec / rec")
    for s in SETS:
        print(f"{s}  (threshold {res[s]['threshold']:.3f}, {res[s]['first']['frames']} frames, "
              f"{res[s]['first']['people']} people, frames without people: "
              f"{res[s]['first']['frame_counts']['tn'] + res[s]['first']['frame_counts']['fp']})")
        for k in keys:
            m = res[s][k]
            pr = f"{m['person_recall']:.3f}" if "person_recall" in m else "  -  "
            print(f"   {k:13s} {m['box_recall']:.3f} / {m['precision']:.3f} / {m['false_alarms_per_frame']:.2f} / {pr} | "
                  f"{m['frame_accuracy']:.3f} / {m['frame_precision']:.3f} / {m['frame_recall']:.3f}")
    print("\nmean of the 6 main sets (box recall / precision / false alarms per frame):")
    for k in keys:
        r = sum(res[s][k]["box_recall"] for s in MAIN) / len(MAIN)
        p = sum(res[s][k]["precision"] for s in MAIN) / len(MAIN)
        fa = sum(res[s][k]["false_alarms_per_frame"] for s in MAIN) / len(MAIN)
        print(f"   {k:13s} {r:.3f} / {p:.3f} / {fa:.2f}")
    print("\npaired WiSARD flights, per person found by EITHER camera:")
    for k, v in res["paired_either_camera"].items():
        print(f"   {k:13s} {v['either']:.3f}  (visible {v['vis']:.3f}, thermal {v['ir']:.3f}, {v['people']} people)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["run", "report"])
    p.add_argument("--config")
    p.add_argument("--checkpoint")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if a.cmd == "run":
        run(a.config, a.checkpoint, Path(a.out))
    else:
        report(Path(a.out))


if __name__ == "__main__":
    main()
