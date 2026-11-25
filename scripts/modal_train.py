"""Train DEIM on Modal (modal.com): serverless GPUs, Starter plan = $30 free credit per month.

Everything lives in one Modal Volume ("drone-train"):
    /tiles_all.tar                     the training tiles as ONE tar (125k small files upload and
                                       read badly one by one; each run unpacks it to local SSD)
    /tiles_extra/<name>.tar            later additions (new datasets, new json lists), unpacked
                                       on top of tiles_all.tar in name order
    /outputs/<run>/...                 checkpoints and logs, same layout as outputs/ locally
                                       (starting weights are uploaded here too, so INIT paths
                                       are the same as on the PC / RunPod)

One-time setup (PowerShell, conda env "drone"):
    pip install modal
    modal setup                                         # opens the browser, logs you in

Commands (from the repo root):
    # 1. upload tiles (~22 GB, packs data/tiles_all into a tar first; needs ~23 GB free disk)
    modal run scripts/modal_train.py::upload_tiles
    # 2. upload starting weights (any local .pth, keeps its path under outputs/)
    modal run scripts/modal_train.py::upload_weights --path outputs/deim_dfine_s_all_gpu/best_stg1.pth
    # 3. train (--detach: keeps running when you close the terminal)
    modal run --detach scripts/modal_train.py::train --cfg detection/configs/deim/deim_dfine_s_all_gpu_lowlr.yml --init outputs/deim_dfine_s_all_gpu/best_stg1.pth
    # 4. progress: last log lines + val AP per epoch
    modal run scripts/modal_train.py::status --run deim_dfine_s_all_lowlr
    # 5. download best/last checkpoints and logs into outputs/<run>/
    modal run scripts/modal_train.py::download --run deim_dfine_s_all_lowlr
    # add new tiles / json lists without re-uploading tiles_all.tar (paths relative to data/)
    modal run scripts/modal_train.py::upload_extra --name heridal --paths "tiles_all/images/train_heridal,tiles_all/train_v2.json"
    # full-frame test scoring on Modal (the laptop only waits): upload the test frames once,
    # then score a checkpoint of a run on every test list (results -> --out/eval_<set>/<name>/)
    modal run scripts/modal_train.py::upload_tests --lists "<dir>/test_heridal.json,<dir>/test_airesq.json"
    modal run scripts/modal_train.py::score --run deim_dfine_s_v4_16e --ckpt checkpoint0000.pth --name v4_e00 --out <dir>
    # list what is in the volume
    modal volume ls drone-train /outputs

Stopping a run: the Modal dashboard (Apps → drone-train → Stop), or `modal app stop drone-train`.
Billing stops with the container; the Volume itself is free up to a generous size.

Crash or preemption: the function is retried (up to 2 times) and resumes from last.pth in the
Volume. Checkpoints are committed to the Volume every 10 min and at the end.

Cost: GPU + CPU + RAM are billed per second. Set GPU below; L40S (48 GB) is the cheapest card
that is clearly faster than a T4. Check prices at modal.com/pricing before a long run.
"""
from __future__ import annotations

import pathlib
import subprocess
import sys
import threading
import time

import modal

GPU = "L40S"          # "A100-40GB", "H100", ... (see modal.com/pricing)
# CPU and RAM are billed per core / GB, so keep them small. The configs ask for 12 DataLoader
# workers (RunPod had 48 cores); here the worker count is overridden to fit the cores.
# On RunPod the step took 0.38 s with only 0.05 s waiting for data, so a few workers suffice
# (the low-LR config has no MixUp / zoom-out, which makes loading cheaper). If train.log shows
# "data:" well above ~0.1 s per step, the GPU is waiting: raise CPUS and WORKERS together.
CPUS = 6.0
WORKERS = 5           # train DataLoader workers (one core left for the main process)
VAL_WORKERS = 4
MEMORY_MB = 24 * 1024
TIMEOUT_H = 24        # Modal's maximum per function call

REPO = pathlib.Path(__file__).resolve().parent.parent
REMOTE_REPO = "/root/proj"
VOL_PATH = "/vol"
TILES_TAR = "tiles_all.tar"
EXTRA_DIR = "tiles_extra"
TESTS_TAR = "tests.tar"   # full test frames + test lists for score_remote (upload_tests)
PACK_DIR = "packs"        # self-contained datasets (upload_pack), e.g. packs/pv_coco.tar -> data/pv_coco

app = modal.App("drone-train")
vol = modal.Volume.from_name("drone-train", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0", "tar")
    # torch 2.8 / torchvision 0.23 (cu128 wheels): needs patches/deim_torchvision_0.21.patch,
    # which is already applied in the local third_party/DEIM that is copied in below.
    .pip_install("torch==2.8.0", "torchvision==0.23.0")
    .pip_install_from_requirements(str(REPO / "third_party/DEIM/requirements.txt"))
    .pip_install("opencv-python-headless")          # full-frame scoring (score_remote)
    # code only: no data/, outputs/, weights/ (those come from the Volume)
    .add_local_dir(REPO / "detection", f"{REMOTE_REPO}/detection", ignore=["**/__pycache__"])
    .add_local_dir(REPO / "patches", f"{REMOTE_REPO}/patches")
    .add_local_file(REPO / "scripts/pv/eval_pv.py", f"{REMOTE_REPO}/scripts/pv/eval_pv.py")   # PV scoring
    .add_local_dir(REPO / "third_party/DEIM", f"{REMOTE_REPO}/third_party/DEIM",
                   ignore=["**/__pycache__", ".git", "outputs", "output"])
    .add_local_dir(REPO / "third_party/RT-DETR-main/D-FINE/weight/hgnetv2",
                   f"{REMOTE_REPO}/third_party/RT-DETR-main/D-FINE/weight/hgnetv2")
)


def _output_dir(cfg: str) -> str:
    """output_dir as written in the config file (each of our configs sets it)."""
    for line in (pathlib.Path(REMOTE_REPO) / cfg).read_text(encoding="utf-8").splitlines():
        if line.startswith("output_dir:"):
            return line.split(":", 1)[1].split("#")[0].strip().removeprefix("./")
    raise ValueError(f"{cfg} sets no output_dir")


def _unpack_tiles(vol_root: pathlib.Path) -> pathlib.Path:
    """Unpack tiles_all.tar + tiles_extra/*.tar from the Volume to the container's local SSD
    (fast random reads); returns the folder that holds tiles_all/."""
    tiles = pathlib.Path("/tmp/data")
    if not (tiles / "tiles_all" / "train_all.json").exists():
        t0 = time.time()
        print("unpacking tiles ...", flush=True)
        tiles.mkdir(parents=True, exist_ok=True)
        subprocess.run(["tar", "-xf", str(vol_root / TILES_TAR), "-C", str(tiles)], check=True)
        print(f"unpacked in {time.time() - t0:.0f} s", flush=True)
    extra_dir = vol_root / EXTRA_DIR
    for pack in sorted(extra_dir.glob("*.tar")) if extra_dir.is_dir() else []:
        done = tiles / f".unpacked_{pack.stem}"
        if not done.exists():
            print(f"unpacking {pack.name} ...", flush=True)
            subprocess.run(["tar", "-xf", str(pack), "-C", str(tiles)], check=True)
            done.touch()
    return tiles


@app.function(image=image, gpu=GPU, cpu=CPUS, memory=MEMORY_MB, volumes={VOL_PATH: vol},
              # local disk: Modal's default (512 GiB, also its minimum) easily holds the 22 GB of tiles
              timeout=TIMEOUT_H * 3600,
              retries=modal.Retries(max_retries=2, initial_delay=30.0))
def train_remote(cfg: str, init: str, extra: list[str] | None = None, pack: str = "") -> str:
    import resource
    import shutil

    repo = pathlib.Path(REMOTE_REPO)
    vol_root = pathlib.Path(VOL_PATH)
    # DataLoader workers pass tensors through file descriptors; 1024 is too few.
    resource.setrlimit(resource.RLIMIT_NOFILE, (65536, 65536))

    (repo / "data").mkdir(exist_ok=True)
    if pack:            # own dataset (e.g. solar PV): only this tar, not the 22 GB of person tiles
        dst = _unpack_pack(vol_root, pack)
        link = repo / "data" / pack
        if not link.exists():
            link.symlink_to(dst)
    else:
        tiles = _unpack_tiles(vol_root)
        link = repo / "data" / "tiles_all"
        if not link.exists():
            link.symlink_to(tiles / "tiles_all")
    # starting weights uploaded with upload_weights --path weights/<file> keep their local path
    if (vol_root / "weights").is_dir() and not (repo / "weights").exists():
        (repo / "weights").symlink_to(vol_root / "weights")
    # Outputs straight into the Volume, so checkpoints survive the container.
    (vol_root / "outputs").mkdir(exist_ok=True)
    if (repo / "outputs").is_symlink() or (repo / "outputs").exists():
        shutil.rmtree(repo / "outputs", ignore_errors=True)
    (repo / "outputs").symlink_to(vol_root / "outputs")

    out = repo / _output_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    last = out / "last.pth"
    start = ["-r", str(last)] if last.exists() else ["-t", init]
    cmd = [sys.executable, "third_party/DEIM/train.py", "-c", cfg, "--use-amp", "--seed", "0",
           *start, "-u", f"train_dataloader.num_workers={WORKERS}",
           f"val_dataloader.num_workers={VAL_WORKERS}", *(extra or [])]
    print("running:", " ".join(cmd), flush=True)

    # Commit the Volume every 10 min so status/download see fresh checkpoints and logs.
    done = threading.Event()

    def committer():
        while not done.wait(600):
            try:
                vol.commit()
            except Exception as e:          # never kill the training for a failed commit
                print("volume commit failed:", e, flush=True)

    threading.Thread(target=committer, daemon=True).start()
    with open(out / "train.log", "a", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1, env={**__import__("os").environ,
                                                            "PYTHONUNBUFFERED": "1",
                                                            # torch's CPU thread pool: match the
                                                            # cores, no oversubscription
                                                            "OMP_NUM_THREADS": str(int(CPUS))})
        for line in proc.stdout:            # to the Modal log (dashboard / terminal) and the file
            print(line, end="", flush=True)
            log.write(line)
        code = proc.wait()
    done.set()
    vol.commit()
    if code != 0:
        raise RuntimeError(f"training exited with code {code}; see {out}/train.log")  # → retry
    return f"finished: {out}"


@app.function(image=image, volumes={VOL_PATH: vol}, timeout=600)
def status_remote(run: str, lines: int = 15) -> str:
    import json
    vol.reload()
    out = pathlib.Path(VOL_PATH) / "outputs" / run
    if not out.exists():
        return f"no run {run} in the volume (yet)"
    rep = []
    log = out / "train.log"
    if log.exists():
        tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]
        rep += ["--- train.log (last lines)"] + [t[:220] for t in tail]
    stats = out / "log.txt"
    if stats.exists():
        rep.append("--- val per epoch: epoch  AP  AP50  AP_small")
        for d in map(json.loads, stats.read_text().splitlines()):
            b = d["test_coco_eval_bbox"]
            rep.append(f"{d['epoch']:5d}  {b[0]:.3f}  {b[1]:.3f}  {b[3]:.3f}")
    rep.append("--- files: " + " ".join(sorted(p.name for p in out.iterdir())))
    return "\n".join(rep)


@app.function(image=image, gpu=GPU, cpu=8.0, memory=32 * 1024, volumes={VOL_PATH: vol}, timeout=3600)
def score_remote(run: str, ckpt: str, cfg: str, sets: list[str], extra: list[str] | None = None,
                 frames: bool = False) -> dict:
    """Full-frame evaluation (detection.eval.evaluate) of /outputs/<run>/<ckpt> on each test list,
    all lists in parallel on one GPU. Returns {set: summary dict}, or with `frames`
    {set: {"summary": ..., "frames": frames.json text}} (per-frame boxes for eval.report)."""
    import json
    vol.reload()
    raw = pathlib.Path("/tmp/tests")
    if not (raw / ".unpacked").exists():
        raw.mkdir(parents=True, exist_ok=True)
        subprocess.run(["tar", "-xf", str(pathlib.Path(VOL_PATH) / TESTS_TAR), "-C", str(raw)], check=True)
        (raw / ".unpacked").touch()
    ck = pathlib.Path(VOL_PATH) / "outputs" / run / ckpt
    if not ck.exists():
        raise FileNotFoundError(ck)
    procs = {}
    for name in sets:
        out = pathlib.Path("/tmp/eval") / name
        # cleaned lists (upload_lists) win over the copies packed in tests.tar
        override = pathlib.Path(VOL_PATH) / "test_lists" / f"test_{name}.json"
        data = override if override.exists() else raw / "lists" / f"test_{name}.json"
        cmd = [sys.executable, "-m", "detection.eval.evaluate", "--config", cfg, "--checkpoint", str(ck),
               "--data", str(data), "--image-dir", str(raw / "raw"),
               "--out", str(out), *(extra or [])]
        procs[name] = (subprocess.Popen(cmd, cwd=REMOTE_REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True), out)
    result = {}
    for name, (proc, out) in procs.items():
        log = proc.communicate()[0]
        if proc.returncode != 0:
            raise RuntimeError(f"{name} failed:" + chr(10) + log[-3000:])
        summary = json.loads((out / "summary.json").read_text())
        result[name] = {"summary": summary, "frames": (out / "frames.json").read_text()} if frames else summary
    return result


@app.function(image=image, gpu=GPU, cpu=8.0, memory=32 * 1024, volumes={VOL_PATH: vol}, timeout=3 * 3600)
def check_tiles_remote(run: str, ckpt: str, cfg: str, min_score: float = 0.2, batch: int = 64) -> str:
    """Run a checkpoint on every training/val tile in /checks/check_tiles.json and keep the
    detections >= min_score that overlap no label box (IoU < 0.3): candidate missing labels.
    Writes /checks/<run>_<ckpt>_unlabelled.json (also returned) — {tile: [[x1,y1,x2,y2,score],...]}."""
    import json
    from concurrent.futures import ThreadPoolExecutor

    import cv2
    import numpy as np

    vol.reload()
    vol_root = pathlib.Path(VOL_PATH)
    tiles_root = _unpack_tiles(vol_root) / "tiles_all"
    sys.path.insert(0, REMOTE_REPO)
    from detection.eval.evaluate import iou_matrix
    from detection.models.dfine import DFineDetector

    items = json.loads((vol_root / "checks" / "check_tiles.json").read_text())
    names = sorted(items)
    det = DFineDetector(str(pathlib.Path(REMOTE_REPO) / cfg), str(vol_root / "outputs" / run / ckpt))

    def load(name):
        im = cv2.imread(str(tiles_root / name))
        if im is None:
            return None
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        if im.shape[:2] != (640, 640):                      # all tiles should be 640; pad just in case
            pad = np.zeros((640, 640, 3), np.uint8)
            pad[:min(640, im.shape[0]), :min(640, im.shape[1])] = im[:640, :640]
            im = pad
        return im

    out, missing, t0 = {}, [], time.time()
    with ThreadPoolExecutor(8) as pool:
        for start in range(0, len(names), batch):
            chunk = names[start:start + batch]
            ims = list(pool.map(load, chunk))
            ok = [(n, im) for n, im in zip(chunk, ims) if im is not None]
            missing += [n for n, im in zip(chunk, ims) if im is None]
            if not ok:
                continue
            for (n, _), d in zip(ok, det.predict(np.stack([im for _, im in ok]))):
                keep = d.scores >= min_score
                boxes, scores = d.boxes[keep], d.scores[keep]
                if not len(boxes):
                    continue
                gt = np.array([[x, y, x + w, y + h] for x, y, w, h in items[n]["boxes"]], np.float32).reshape(-1, 4)
                if len(gt):
                    free = iou_matrix(boxes, gt).max(axis=1) < 0.3
                    boxes, scores = boxes[free], scores[free]
                if len(boxes):
                    out[n] = [[*map(lambda v: round(float(v), 1), b), round(float(s), 3)] for b, s in zip(boxes, scores)]
            if (start // batch) % 200 == 0:
                print(f"{start + len(chunk)}/{len(names)} tiles, {time.time() - t0:.0f} s, {len(out)} with unlabelled boxes", flush=True)
    res = json.dumps({"min_score": min_score, "tiles": len(names), "missing_files": missing, "detections": out})
    dest = vol_root / "checks" / f"{run}_{pathlib.Path(ckpt).stem}_unlabelled.json"
    dest.write_text(res)
    vol.commit()
    return res


@app.local_entrypoint()
def check_tiles(list_path: str = "data/tiles_all/check_tiles.json", run: str = "deim_dfine_s_v4_16e",
                ckpt: str = "checkpoint0004.pth", cfg: str = "detection/configs/deim/deim_dfine_s_v4_16e.yml",
                out: str = "outputs/check_tiles_unlabelled.json", min_score: float = 0.2):
    """Look for people the labels miss: upload the tile list (tile -> label boxes), run the
    checkpoint on every tile on Modal, save detections that match no label to `out`."""
    with vol.batch_upload(force=True) as b:
        b.put_file(list_path, "/checks/check_tiles.json")
    res = check_tiles_remote.remote(run, ckpt, cfg, min_score)
    pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(out).write_text(res)
    print(f"saved {out}")


@app.function(image=image, gpu=GPU, cpu=8.0, memory=32 * 1024, volumes={VOL_PATH: vol}, timeout=2 * 3600)
def relook_remote(run: str, ckpt: str, cfg: str, targets: list[int], batch: int = 64,
                  cands_name: str = "relook_cands.json", image_tar: str = "") -> str:
    """Software re-look (detection.eval.relook): for every candidate in /checks/relook_cands.json
    ({id, file_name, box, f}), cut a 640 crop centred on the box, scaled so the box is `target` px
    (at least the first-look scale f), run the detector, keep the best score at IoU >= 0.3 with the
    box. Returns {id: [score per target]}. A target of 0 = the first-look scale f only.
    Cross-camera check (detection.eval.cross_camera): `image_tar` (in /checks/) holds the other
    camera's frames; a candidate with a "gate" (px in its frame) matches by centre distance
    instead of IoU, since the camera-to-camera map is only accurate to ~10 px."""
    import json
    from collections import defaultdict
    from concurrent.futures import ThreadPoolExecutor

    import cv2
    import numpy as np

    vol.reload()
    raw = pathlib.Path("/tmp/tests")
    if not (raw / ".unpacked").exists():
        raw.mkdir(parents=True, exist_ok=True)
        subprocess.run(["tar", "-xf", str(pathlib.Path(VOL_PATH) / TESTS_TAR), "-C", str(raw)], check=True)
        (raw / ".unpacked").touch()
    sys.path.insert(0, REMOTE_REPO)
    from detection.eval.evaluate import iou_matrix
    from detection.models.dfine import DFineDetector

    if image_tar:
        root = pathlib.Path("/tmp/xcam")
        root.mkdir(parents=True, exist_ok=True)
        subprocess.run(["tar", "-xf", str(pathlib.Path(VOL_PATH) / "checks" / image_tar), "-C", str(root)], check=True)
    else:
        root = raw / "raw"
    cands = json.loads((pathlib.Path(VOL_PATH) / "checks" / cands_name).read_text())
    det = DFineDetector(str(pathlib.Path(REMOTE_REPO) / cfg), str(pathlib.Path(VOL_PATH) / "outputs" / run / ckpt))
    by_file = defaultdict(list)
    for c in cands:
        by_file[c["file_name"]].append(c)

    def crops(fn):
        im = cv2.imread(str(root / fn))
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        out = []
        for c in by_file[fn]:
            x1, y1, x2, y2 = c["box"]
            cx, cy, size = (x1 + x2) / 2, (y1 + y2) / 2, max(((x2 - x1) * (y2 - y1)) ** 0.5, 1.0)
            for t in targets:
                r = min(max(t / size, c["f"]), 12.0)
                M = np.float32([[r, 0, 320 - r * cx], [0, r, 320 - r * cy]])
                crop = cv2.warpAffine(im, M, (640, 640), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
                box = np.float32([[(x1 - cx) * r + 320, (y1 - cy) * r + 320, (x2 - cx) * r + 320, (y2 - cy) * r + 320]])
                out.append((c["id"], t, crop, box, c.get("gate", 0) * r))
        return out

    res, t0, done = defaultdict(lambda: [0.0] * len(targets)), time.time(), 0
    files = sorted(by_file)
    pending = []

    def flush(items):
        for (cid, t, _, box, gate), d in zip(items, det.predict(np.stack([x[2] for x in items]))):
            s = 0.0
            if len(d.boxes):
                if gate:
                    c = np.stack([(d.boxes[:, 0] + d.boxes[:, 2]) / 2, (d.boxes[:, 1] + d.boxes[:, 3]) / 2], 1)
                    ok = np.hypot(c[:, 0] - 320, c[:, 1] - 320) <= gate
                else:
                    ok = iou_matrix(box, d.boxes)[0] >= 0.3
                if ok.any():
                    s = float(d.scores[ok].max())
            res[cid][targets.index(t)] = round(s, 4)

    with ThreadPoolExecutor(8) as pool:
        for items in pool.map(crops, files):
            pending += items
            while len(pending) >= batch:
                flush(pending[:batch])
                done += batch
                pending = pending[batch:]
                if (done // batch) % 200 == 0:
                    print(f"{done} crops, {time.time() - t0:.0f} s", flush=True)
        if pending:
            flush(pending)
    return json.dumps(dict(res))


@app.local_entrypoint()
def relook(cands: str, out: str, run: str = "deim_dfine_s_v4_16e", ckpt: str = "checkpoint0004.pth",
           cfg: str = "detection/configs/deim/deim_dfine_s_v4_16e.yml", targets: str = "32,48",
           images: str = ""):
    """Software re-look of weak candidates (detection.eval.relook build -> this -> analyse).
    --images <tar>: frames of the other camera (detection.eval.cross_camera)."""
    name = "xcam_cands.json" if images else "relook_cands.json"
    with vol.batch_upload(force=True) as b:
        b.put_file(cands, f"/checks/{name}")
        if images:
            b.put_file(images, "/checks/xcam.tar")
    res = relook_remote.remote(run, ckpt, cfg, [int(t) for t in targets.split(",")],
                               cands_name=name, image_tar="xcam.tar" if images else "")
    pathlib.Path(out).write_text(res)
    print(f"saved {out}")


@app.local_entrypoint()
def upload_lists(lists: str):
    """Upload corrected test lists (comma separated, named test_<set>.json) to /test_lists/;
    score uses them instead of the copies in tests.tar. Their frames must already be in tests.tar
    (a list that only DROPS frames, like the WiSARD cleanup, needs no new upload of frames)."""
    with vol.batch_upload(force=True) as batch:
        for p in (x.strip() for x in lists.split(",") if x.strip()):
            batch.put_file(p, f"/test_lists/{pathlib.Path(p).name}")
            print(f"uploaded {p} -> /test_lists/{pathlib.Path(p).name}")


@app.function(image=image, volumes={VOL_PATH: vol}, timeout=1200)
def get_lists_remote() -> dict:
    """The test lists Modal scores on: lists/ inside tests.tar, overridden by /test_lists/."""
    vol.reload()
    tmp = pathlib.Path("/tmp/lists_only")
    tmp.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "-xf", str(pathlib.Path(VOL_PATH) / TESTS_TAR), "-C", str(tmp), "lists"], check=True)
    out = {p.name: p.read_text() for p in (tmp / "lists").glob("*.json")}
    over = pathlib.Path(VOL_PATH) / "test_lists"
    if over.is_dir():
        out.update({p.name: p.read_text() for p in over.glob("*.json")})
    return out


@app.local_entrypoint()
def get_lists(out: str = "data/test_lists_modal"):
    """Download the exact test lists Modal scores on (for scoring on the laptop instead)."""
    d = pathlib.Path(out)
    d.mkdir(parents=True, exist_ok=True)
    for name, text in get_lists_remote.remote().items():
        (d / name).write_text(text, encoding="utf-8")
        print("saved", d / name)


@app.local_entrypoint()
def upload_tests(lists: str):
    """Pack the full frames of some test lists (comma separated COCO files whose file_name is
    relative to data/raw) plus the lists themselves, upload as /tests.tar (replaces it)."""
    import json
    import tempfile
    paths = [pathlib.Path(p.strip()) for p in lists.split(",") if p.strip()]
    files = sorted({img["file_name"] for p in paths for img in json.loads(p.read_text(encoding="utf-8"))["images"]})
    missing = [f for f in files if not (REPO / "data" / "raw" / f).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} frames not on disk, e.g. {missing[:3]}")
    tmp = pathlib.Path(tempfile.mkdtemp())
    (tmp / "lists").mkdir()
    for p in paths:
        (tmp / "lists" / p.name).write_bytes(p.read_bytes())
    filelist = tmp / "files.txt"
    filelist.write_text(chr(10).join(f"raw/{f}" for f in files), encoding="utf-8")
    tar_p = REPO / "data" / TESTS_TAR
    subprocess.run(["tar", "-cf", str(tar_p), "-C", str(tmp), "lists"], check=True)
    subprocess.run(["tar", "-rf", str(tar_p), "-C", str(REPO / "data"), "-T", str(filelist)], check=True)
    print(f"uploading {len(files)} frames, {tar_p.stat().st_size / 1e9:.2f} GB to volume drone-train:/{TESTS_TAR} ...")
    with vol.batch_upload(force=True) as batch:
        batch.put_file(str(tar_p), f"/{TESTS_TAR}")
    tar_p.unlink()
    print("done")


@app.local_entrypoint()
def score(run: str, ckpt: str, name: str, out: str,
          cfg: str = "detection/configs/deim/deim_dfine_s_v4_16e.yml",
          sets: str = "wisard_every8,heridal,nomad_v2,wisard_ir_every8,airesq,airesq_bench,sard,kios",
          extra: str = "", frames: bool = False):
    """Score /outputs/<run>/<ckpt> on Modal; write <out>/eval_<set>/<name>/summary.json locally.
    extra: more evaluate options, e.g. "--tile-src 320" (2x upscaled tiles).
    frames: also write frames.json (every detection, for eval.report / looking at misses)."""
    import json
    result = score_remote.remote(run, ckpt, cfg, [x.strip() for x in sets.split(",") if x.strip()], extra.split(), frames)
    for set_, summary in result.items():
        d = pathlib.Path(out) / f"eval_{set_}" / name
        d.mkdir(parents=True, exist_ok=True)
        if frames:
            (d / "frames.json").write_text(summary["frames"])
            summary = summary["summary"]
        (d / "summary.json").write_text(json.dumps(summary, indent=2))
        pt = next(o for o in summary["operating_points"] if o["fa_per_frame_max"] == 0.5)
        print(f"{set_:18s} recall@0.5FA {pt['recall']:.3f}")


@app.local_entrypoint()
def upload_tiles(src: str = "data/tiles_all"):
    """Pack data/tiles_all (train_all.json, val*.json, images/) into one tar and upload it."""
    src_p = REPO / src
    tar_p = REPO / "data" / TILES_TAR
    if not tar_p.exists():
        print(f"packing {src_p} → {tar_p} (once; delete the tar afterwards if disk is short) ...")
        members = ["tiles_all/train_all.json", "tiles_all/val.json", "tiles_all/images/train",
                   "tiles_all/images/train_ir", "tiles_all/images/val"]
        members += [f"tiles_all/{p.name}" for p in src_p.glob("val_*.json")]
        subprocess.run(["tar", "-cf", str(tar_p), "-C", str(src_p.parent), *members], check=True)
    print(f"uploading {tar_p.stat().st_size / 1e9:.1f} GB to volume drone-train:/{TILES_TAR} ...")
    t0 = time.time()
    with vol.batch_upload(force=True) as batch:
        batch.put_file(str(tar_p), f"/{TILES_TAR}")
    print(f"done in {(time.time() - t0) / 60:.1f} min")


@app.local_entrypoint()
def upload_extra(name: str, paths: str):
    """Pack some paths under data/ (comma separated) into tiles_extra/<name>.tar and upload it.

    Unpacked on top of tiles_all.tar at the start of every run; re-using a name replaces it.
    """
    members = [p.strip().replace("\\", "/") for p in paths.split(",") if p.strip()]
    missing = [m for m in members if not (REPO / "data" / m).exists()]
    if missing:
        raise SystemExit(f"not found under data/: {missing}")
    tar_p = REPO / "data" / f"extra_{name}.tar"
    subprocess.run(["tar", "-cf", str(tar_p), "-C", str(REPO / "data"), *members], check=True)
    print(f"uploading {tar_p.stat().st_size / 1e9:.2f} GB to volume drone-train:/{EXTRA_DIR}/{name}.tar ...")
    t0 = time.time()
    with vol.batch_upload(force=True) as batch:
        batch.put_file(str(tar_p), f"/{EXTRA_DIR}/{name}.tar")
    tar_p.unlink()
    print(f"done in {(time.time() - t0) / 60:.1f} min")


def _unpack_pack(vol_root: pathlib.Path, pack: str) -> pathlib.Path:
    dst = pathlib.Path("/tmp/data") / pack
    if not (dst / ".unpacked").exists():
        dst.mkdir(parents=True, exist_ok=True)
        subprocess.run(["tar", "-xf", str(vol_root / PACK_DIR / f"{pack}.tar"), "-C", str(dst)], check=True)
        (dst / ".unpacked").touch()
    return dst


@app.function(image=image, gpu=GPU, cpu=4.0, memory=16 * 1024, volumes={VOL_PATH: vol}, timeout=3600)
def pv_predict_remote(run: str, ckpt: str, cfg: str, sets: list[str], pack: str) -> dict:
    """Detections of one checkpoint on PV COCO sets (scripts/pv/eval_pv.py predict); returns {set: [dets]}."""
    import json
    import os
    vol_root = pathlib.Path(VOL_PATH)
    data = _unpack_pack(vol_root, pack)
    out = pathlib.Path("/tmp/pred")
    os.chdir(REMOTE_REPO)
    subprocess.run([sys.executable, "scripts/pv/eval_pv.py", "predict", "--cfg", cfg,
                    "--ckpt", str(vol_root / "outputs" / run / ckpt), "--coco", str(data),
                    "--sets", ",".join(sets), "--out", str(out)], check=True)
    return {s: json.loads((out / f"{s}.json").read_text()) for s in sets}


@app.local_entrypoint()
def pv_score(run: str = "deim_dfine_s_pv", ckpt: str = "last.pth",
             cfg: str = "detection/configs/deim/deim_dfine_s_pv.yml",
             sets: str = "vn_val,vn_test,india_test", pack: str = "pv_coco", name: str = ""):
    """Score a PV checkpoint: detections on Modal, metrics locally -> outputs/<run>/pred_<name>/metrics.json.
    The local data/pv/coco must be the export that was uploaded as the pack (same image ids)."""
    import json
    set_list = [x.strip() for x in sets.split(",") if x.strip()]
    res = pv_predict_remote.remote(run, ckpt, cfg, set_list, pack)
    out = REPO / "outputs" / run / f"pred_{name or pathlib.Path(ckpt).stem}"
    out.mkdir(parents=True, exist_ok=True)
    for s, dets in res.items():
        (out / f"{s}.json").write_text(json.dumps(dets))
    subprocess.run([sys.executable, str(REPO / "scripts/pv/eval_pv.py"), "metrics", "--coco",
                    str(REPO / "data/pv/coco"), "--pred", str(out), "--sets", ",".join(set_list)], check=True)


@app.local_entrypoint()
def upload_pack(src: str, name: str):
    """Pack a dataset folder (its contents: *.json + images/) into packs/<name>.tar; a run with --pack <name>
    unpacks it to data/<name>. Re-using a name replaces it. Example: --src data/pv/coco --name pv_coco"""
    src_p = REPO / src
    if not src_p.is_dir():
        raise SystemExit(f"not a folder: {src_p}")
    tar_p = REPO / "data" / f"pack_{name}.tar"
    members = [p.name for p in src_p.iterdir() if p.name != "preview"]
    subprocess.run(["tar", "-cf", str(tar_p), "-C", str(src_p), *members], check=True)
    print(f"uploading {tar_p.stat().st_size / 1e9:.2f} GB to volume drone-train:/{PACK_DIR}/{name}.tar ...")
    t0 = time.time()
    with vol.batch_upload(force=True) as batch:
        batch.put_file(str(tar_p), f"/{PACK_DIR}/{name}.tar")
    tar_p.unlink()
    print(f"done in {(time.time() - t0) / 60:.1f} min")


@app.local_entrypoint()
def upload_weights(path: str):
    """Upload a local checkpoint, keeping its path (outputs/... → /outputs/... in the volume)."""
    p = pathlib.Path(path)
    rel = p.as_posix() if not p.is_absolute() else p.relative_to(REPO).as_posix()
    with vol.batch_upload(force=True) as batch:
        batch.put_file(str(REPO / rel), f"/{rel}")
    print(f"uploaded {rel}")


@app.local_entrypoint()
def train(cfg: str = "detection/configs/deim/deim_dfine_s_all_gpu_lowlr.yml",
          init: str = "outputs/deim_dfine_s_all_gpu/best_stg1.pth", pack: str = ""):
    """Start a training and return at once (always use `modal run --detach ...`).

    spawn() hands the job to Modal and the local process exits within seconds. With .remote()
    the local process waited for hours, and when it was killed (low memory on the PC) Modal
    received a cancellation and stopped the run despite --detach.
    """
    call = train_remote.spawn(cfg, init, None, pack)
    run = next((ln.split(":", 1)[1].split("#")[0].strip().rstrip("/").split("/")[-1]
                for ln in (REPO / cfg).read_text(encoding="utf-8").splitlines() if ln.startswith("output_dir:")), "?")
    print(f"started: {call.object_id}  (progress: modal run scripts/modal_train.py::status --run {run})")


@app.local_entrypoint()
def status(run: str = "deim_dfine_s_all_lowlr", lines: int = 15):
    print(status_remote.remote(run, lines))


@app.local_entrypoint()
def download(run: str = "deim_dfine_s_all_lowlr", all_checkpoints: bool = False):
    """Download best_stg*.pth, last.pth and logs of a run into outputs/<run>/."""
    dest = REPO / "outputs" / run
    dest.mkdir(parents=True, exist_ok=True)
    for entry in vol.listdir(f"/outputs/{run}"):
        name = pathlib.PurePosixPath(entry.path).name
        keep = name.startswith("best_") or name in ("last.pth", "log.txt", "train.log") \
            or (all_checkpoints and name.endswith(".pth"))
        if not keep or entry.type != modal.volume.FileEntryType.FILE:
            continue
        with open(dest / name, "wb") as f:
            vol.read_file_into_fileobj(f"/outputs/{run}/{name}", f)
        print(f"downloaded {name} ({(dest / name).stat().st_size / 1e6:.0f} MB)")
