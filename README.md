# Search-and-Delivery Drone for Rescue and Humanitarian Aid

A long-range drone that finds people in harsh terrain and gets help to them, even when GPS and radio links fail.

**Status (Nov 2026):** early stage. Two founders in Romania (ML + aerospace engineering). Currently building the **person detection module** (milestone D0: research and environment setup). Repository holds planning, research and technical design documents; code will follow in `detection/`.

> ⚠️ **Private repository.** Contains business plans, financials, leads and outreach. Keep it private.

## Mission
Help people, never end lives. We work with **rescue services, civil protection and humanitarian NGOs, not armies**. Rules we commit to: [`docs/vision/Red_Lines.md`](docs/vision/Red_Lines.md) (draft, pending both founders' sign-off).

## What the drone does
- **Finds people:** thermal + visual cameras with onboard AI spot a person under trees, in snow, at night.
- **Searches on its own:** autonomous area search beyond line of sight; keeps searching when the link drops and reports back on reconnect.
- **Navigates without GPS:** cameras + IMU (visual-inertial odometry) plus satellite/terrain map matching.
- **Delivers help:** drops a radio, thermal blanket, first-aid kit or medicine next to the person.
- **Later:** cold-rated own airframe, radio relay, phone/avalanche-beacon detection, conflict-zone humanitarian use (only through humanitarian organisations).

## Roadmap (phases)
| Phase | What | When |
|---|---|---|
| 0 | GPS-free navigation module (also sold to civilian BVLOS operators for early revenue) | now → ~month 9 |
| 1 | Autonomous search payload (Jetson + cameras + software) on an existing PX4 drone; pilot with Salvamont | ~months 3–12 |
| 2 | Precise delivery, night/snow localization, EASA approvals, disaster response | ~year 2 |
| 3 | Own airframe, radio relay, phone/beacon detection | year 2–3+ |
| 4 | Conflict-zone humanitarian use with NGOs | year 3+ |

Details: [`docs/vision/Product_Vision.md`](docs/vision/Product_Vision.md).

## Documents (`docs/`)

```
docs/
├── vision/       product vision, red lines
├── detection/    person detection module (current work)
├── navigation/   GPS-free navigation and simulation
├── market/       market, competitors, use cases
├── outreach/     leads and outreach messages
└── finance/      5-year financial plan
```

**Vision and principles** (`docs/vision/`)
- [`Product_Vision.md`](docs/vision/Product_Vision.md): product, features, phases, open questions
- [`Red_Lines.md`](docs/vision/Red_Lines.md): who we sell to, what the product never does, data, contracts (draft)

**Person detection, current work** (`docs/detection/`)
- [`Person_Detection_Plan.md`](docs/detection/Person_Detection_Plan.md): requirements, milestones D0–D9, metrics, technology decisions table
- [`Person_Detection_Technical.md`](docs/detection/Person_Detection_Technical.md): architecture guide: features/queries/attention, D-FINE / DEIM / RF-DETR, tiling, geolocation, confirmation, thermal, pipelines, code structure

**GPS-free navigation** (`docs/navigation/`)
- [`Localization_Algorithm.md`](docs/navigation/Localization_Algorithm.md): retrieval + probabilistic reranking + alignment; rescue-terrain extensions
- [`Implementation_Roadmap.md`](docs/navigation/Implementation_Roadmap.md): milestones M0–M8 (offline on real datasets first)
- [`Simulation_and_Model_Plan.md`](docs/navigation/Simulation_and_Model_Plan.md): software stack, drift experiments, model options
- [`Laptop_Simulation_Setup.md`](docs/navigation/Laptop_Simulation_Setup.md): WSL2 + Gazebo + PX4 SITL on the laptop
- [`How_Drones_Fail_Without_GPS.md`](docs/navigation/How_Drones_Fail_Without_GPS.md): failure modes under jamming/spoofing

**Market** (`docs/market/`)
- [`Rescue_Humanitarian_Market.md`](docs/market/Rescue_Humanitarian_Market.md): use cases, competition, how we make money
- [`Competitor_Research.md`](docs/market/Competitor_Research.md): GPS-denied navigation competitors
- [`Civilian_Use_Cases.md`](docs/market/Civilian_Use_Cases.md): Phase 0 navigation-module market

**Outreach** (`docs/outreach/`)
- [`Rescue_Humanitarian_Leads.md`](docs/outreach/Rescue_Humanitarian_Leads.md): rescue services, NGOs, partners; discovery questions
- [`Civilian_Leads.md`](docs/outreach/Civilian_Leads.md): Phase 0 navigation-module leads
- [`LinkedIn_Outreach_Messages.md`](docs/outreach/LinkedIn_Outreach_Messages.md): early outreach (defence contacts dropped)

**Finance** (`docs/finance/`)
- [`Financial_Plan_5Y.md`](docs/finance/Financial_Plan_5Y.md): 5-year costs/revenue/funding, scenarios, valuation, yearly actuals table

## Code layout
```
detection/        # person detection module (see docs/detection/Person_Detection_Technical.md, section 11)
├── models/       #   Detector interface + model adapters (D-FINE/DEIM first)
├── pipeline/     #   tiling, merging, detect_frame, geolocation, confirmation
├── data/         #   dataset conversion, split by flight, offline tiling
├── eval/         #   full-frame metrics and visual reports
├── deploy/       #   ONNX / TensorRT export
├── configs/      #   experiment YAMLs, DEIM configs (configs/deim/), tracked split manifest
└── tracking.py   #   local MLflow helper
tests/            # pytest
third_party/      # official model repos (not committed; see Setup)
localization/     # GPS-free navigation (planned; see docs/navigation/Implementation_Roadmap.md)
```

## Setup
```powershell
conda create -n drone python=3.11 -y
conda activate drone
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
git clone https://github.com/ShihuaHuang95/DEIM.git third_party/DEIM
git -C third_party/DEIM checkout 09d35d5            # the commit our patches are made for
git -C third_party/DEIM apply ../../patches/deim_torchvision_0.21.patch   # see patches/ below
git -C third_party/DEIM apply ../../patches/deim_small_safe_zoomout.patch  # after the one above
pip install -r third_party/DEIM/requirements.txt -r detection/requirements.txt
pip install "transformers<5"   # transformers 5.x needs torch>=2.6; we stay on 2.5.1 for DEIM
pytest
```

**Windows notes for DEIM:**
- DEIM's code assumes `torch.distributed` is initialised, even on one GPU (it's done by its `train.py`/`torchrun`). When building a model in your own script, start a one-process group first: `torch.distributed.init_process_group('gloo', init_method='tcp://127.0.0.1:29511', rank=0, world_size=1)`.
- PyTorch on Windows is built without libuv: set `$env:USE_LIBUV="0"` before anything that starts a process group.
- On first build, DEIM downloads the ImageNet-pretrained HGNetV2 backbone (e.g. `PPHGNetV2_B0_stage1.pth`) into `third_party/RT-DETR-main/D-FINE/weight/hgnetv2/` (set by `local_model_dir` in `third_party/DEIM/configs/base/dfine_hgnetv2.yml`, relative to the DEIM folder). That folder only holds cached weights; the model code is in `third_party/DEIM/`.

## Datasets
Images and labels are **not in git** (size and licences). Download each dataset into `data/raw/<name>/`, then rebuild everything with the commands below; the split is identical on every machine because `detection/configs/split_manifest.json` (tracked) fixes which group goes to which split.

| Dataset | Licence | Download | Expected layout |
|---|---|---|---|
| KIOS Small Object Aerial Person Detection | CC BY 4.0 | [Zenodo 7740081](https://zenodo.org/records/7740081): `Images.zip`, `Annotations.zip`, `labels.txt` | `data/raw/kios/Images/{Train,Valid,Test}/`, `data/raw/kios/Annotations/VOC/...` |
| SARD (+ Corr) | CC BY 4.0 | IEEE DataPort (subscription), or ask the authors (Univ. of Rijeka) | `data/raw/sard/SARD/gss<N>.{jpg,xml}` + CSVs, `data/raw/sard/Corr/{train_corr,fog,frost,snow,motion_blur}/` + `train_labels.csv`, `val_labels.csv` |
| WiSARD (visible + thermal) | MIT (confirming it covers the data) | Google Drive (see the WiSARD paper) | `data/raw/wisard/<yymmdd>_<Location>_<Camera>_<VIS\|IR>[_n]/` with YOLO `.txt` next to each image |
| HERIDAL (Aalto VOC version) | CC BY 3.0 | [Zenodo 5662351](https://zenodo.org/records/5662351): `heridal_keras_retinanet_voc.zip` (8.3 GB) | `data/raw/heridal/{Annotations,JPEGImages}/<train\|test>_<LOC>_<NNNN>.{xml,jpg}` |
| NOMAD (thinned) | CC BY 4.0 | Google Drive ([GitHub](https://github.com/ArtRuss/NOMAD)): `annotations/` folder plus a thinned set of frames (7 evenly spaced frames per actor × altitude, 1 at 10 m; ~2,900 frames), downloaded by hand | `data/raw/nomad/annotations/*.json`, `data/raw/nomad/images/<Actor>/<Actor>_a<alt>/*.jpg` |
| AIResQ (thermal) | CC BY 4.0 on Zenodo, but "research only" in its terms (ask before commercial use) | [Zenodo 19677785](https://zenodo.org/records/19677785) (7.0 GB) + benchmark [17405074](https://zenodo.org/records/17405074) (1.6 GB); the zips are ZIP64: extract with Python's `zipfile` or 7-Zip (old `unzip` fails) | `data/raw/airesq/AIResQ/{images,labels}/`, `labels.json`, `metadata.json`; `data/raw/airesq_bench/Benchmark/{images,labels}/` |

```powershell
# 1. raw dataset -> one COCO file per dataset (fixes KIOS's broken file names and image sizes)
python -m detection.data.convert kios                      # -> data/coco/kios.json
python -m detection.data.convert sard                      # -> data/coco/sard.json (+ sard_corr.json: corrupted copies)

# 2. train / val / test by group (flight / video), never by frame
python -m detection.data.split data/coco/kios.json --out data/splits
#    add more datasets as extra arguments; existing groups keep their split.
#    --reset re-splits everything and CHANGES THE TEST SET.

# 3. full frames -> 640x640 training tiles (train and val only; test stays full frames)
python -m detection.data.tile data/splits/train.json data/splits/val.json --image-dir data/raw --out data/tiles
```
Result for KIOS: 16,902 train tiles and 2,056 val tiles (3.4 GB) in `data/tiles/`, 639 full test frames in `data/splits/test.json`.

**Adding HERIDAL and NOMAD (2026-11-08)** without touching the existing tiles: split everything into `data/splits_v2` (the old datasets keep their groups, so their tiles stay valid), cut out the new dataset, tile only that, merge the lists.
```powershell
python -m detection.data.convert heridal                   # 1,647 photos, 3,229 people (37 images without XML skipped)
python -m detection.data.convert nomad                     # only frames on disk
python -m detection.data.split data/coco/kios.json data/coco/wisard_visible.json data/coco/sard.json data/coco/heridal.json data/coco/nomad.json --out data/splits_v2
# per new dataset: <split>_heridal.json / <split>_nomad.json = data/splits_v2/<split>.json filtered on "dataset", then
python -m detection.data.tile data/splits_v2/train_heridal.json data/splits_v2/val_heridal.json --image-dir data/raw --out data/tiles_all
python -m detection.data.merge data/tiles_all/train.json data/tiles_all/train_heridal.json --out data/tiles_all/train_v2.json
python -m detection.data.merge data/tiles_all/train_v2.json data/tiles_all/train_nomad.json --out data/tiles_all/train_v3.json
# training mix: tiles per dataset per epoch (repeat small sets, subsample big ones), KIOS crowd scenes out
python -m detection.data.balance data/tiles_all/train_v3.json --out data/tiles_all/train_nature_v3.json --per-dataset wisard=60000 sard=25000 kios=8000 heridal=14678 nomad=9189 --exclude-groups people_0049 people_0050 people_0085 --seed 0
```
**Thermal (2026-11-08).** The drone carries a thermal camera, so thermal is trained and tested again.
```powershell
python -m detection.data.convert airesq          # 9,788 images, 17,550 people, 17 Alpine locations (season / weather / snow per image)
python -m detection.data.convert airesq_bench    # 1,988 frames from real SAR operations: TEST ONLY, never split
python -m detection.data.split data/coco/kios.json data/coco/wisard_visible.json data/coco/sard.json data/coco/heridal.json data/coco/nomad.json data/coco/airesq.json --out data/splits_v3
# filter data/splits_v3/<split>.json on dataset == "airesq" -> <split>_airesq.json, then
python -m detection.data.tile data/splits_v3/train_airesq.json data/splits_v3/val_airesq.json data/splits_ir/train_ir.json --image-dir data/raw --out data/tiles_all
```
- AIResQ split chosen by hand (like SARD), so test has snow and summer: test Holzgau (snow), Wertachtal (summer), Hochgrat (autumn); val Immenstadt, Scheidegg (snow); 12 locations train.
- **Thermal frames are upscaled to 2048 px wide** (`tiler.THERMAL_WIDTH`), in training tiles, in evaluation and on the drone (`detect_frame(..., modality="thermal")`). Thermal cameras are ~640 px wide, so people are ~10 px (AIResQ benchmark median 9.9 px); AIResQ's own images are 640-px thermal upscaled ~3.2× (checked: shrinking them to 640 and back changes 0.4 grey levels). Done with smaller source tiles resized to 640 (a 640-px frame: 200-px tiles, ~12 per frame), so training and inference tiles are pixel-identical. `--thermal-width 0` switches it off.
- **Visible frames with small people are upscaled** (`tiler.SMALL_PERSON_TARGET`, 2026-11-09): when the expected person size in a frame is below 28 px, the frame is upscaled so a typical person reaches 28 px, at most 2× (smaller source tiles, as for thermal). The model misses most visible people under 20 px, and those are almost all in frames where everyone is small (high altitude); a uniform 2× for every frame hurt the big people. On the drone the expected size comes from altitude and camera (`scale.person_px_from_altitude`, passed as `detect_frame(..., person_px=...)`); for datasets from the labels (`scale.person_px_from_labels`: median person size in the frame, empty frames take their folder's median). Training tiles for those frames, swapped into the v4 lists as `train_mix_v5` / `val_main_v5`:
  ```powershell
  python -m detection.data.tile data/splits_v3/train.json data/splits_v3/val.json --out data/tiles_all --small-target 28 --only-small --name-suffix _small
  ```
  Score with the same rule: `python -m detection.eval.evaluate ... --small-target 28` (off by default, so old numbers stay comparable).

**Validation lists:** `val_main.json` = WiSARD val + a random ⅛ of the KIOS val tiles (KIOS's single crowd scene would otherwise be 47 % of val people); `val_main_v2` adds HERIDAL val, `val_main_v3` adds NOMAD val. Checkpoints are chosen on these; models are judged on full-frame test sets.

**SARD notes:** 1,981 labelled frames (6,532 people, each with a pose: standing / lying / walking / sitting / running / not_defined, and a `truncated` flag for partly hidden people); `gss806` and `gss1128` have no labels and are skipped. Groups are 4 scenes of the same site, from the frame number: `quarry` (1–283), `meadow_pond` (288–1107), `forest_road` (1108–1336), `hillside` (1337–2104). With only 4 groups the automatic split left 34 lying people in test, so the manifest was set by hand: `hillside` → test (2,875 people, 614 lying, tall-grass camouflage), the other three → train, no SARD in val. Split command for all visible data: `python -m detection.data.split data/coco/kios.json data/coco/wisard_visible.json data/coco/sard.json --out data/splits`. `sard_corr.json` holds the Corr images (fog, frost, snow, motion blur, and `train_corr` = mixed); each is matched to its clean frame by its boxes and takes that frame's group, so it always lands in the same split. Pass `sard_corr.json` to the split only if you want corrupted images in training; Corr's snow is simulated, not real snowy terrain.

## Training (DEIM-D-FINE-S)
1. Download the COCO-pretrained checkpoint `deim_dfine_hgnetv2_s_coco_120e.pth` (DEIM README, "S" row, [ckpt link](https://drive.google.com/file/d/1tB8gVJNrfb6dhFvoHJECKOF5VpkthhfC/view?usp=drive_link)) into `weights/` (git-ignored by extension).
2. From the repo root:
```powershell
$env:USE_LIBUV="0"
# smoke test: 2 epochs (~2 h)
python third_party/DEIM/train.py -c detection/configs/deim/deim_dfine_s_kios.yml --use-amp --seed 0 -t weights/deim_dfine_hgnetv2_s_coco_120e.pth -u epoches=2
# main run: 32 epochs (~32 h on an RTX 3050 Laptop, ~1 h per epoch)
python third_party/DEIM/train.py -c detection/configs/deim/deim_dfine_s_kios_32e.yml --use-amp --seed 0 -t weights/deim_dfine_hgnetv2_s_coco_120e.pth
# resume after an interruption
python third_party/DEIM/train.py -c detection/configs/deim/deim_dfine_s_kios_32e.yml --use-amp --seed 0 -r outputs/deim_dfine_s_kios_32e/last.pth
```
**All datasets, one shared visible + thermal model** (`deim_dfine_s_all.yml`, fine-tunes the KIOS model):
```powershell
# visible: KIOS + WiSARD VIS + SARD -> data/splits, tiled into data/tiles_all (train.json, val.json)
python -m detection.data.split data/coco/kios.json data/coco/wisard_visible.json data/coco/sard.json --out data/splits
python -m detection.data.tile data/splits/train.json data/splits/val.json --image-dir data/raw --out data/tiles_all
# thermal: same group assignments; a manifest COPY because a split run only keeps the groups it was given
Copy-Item detection/configs/split_manifest.json $env:TEMP/manifest_ir.json
python -m detection.data.split data/coco/wisard_thermal.json --out data/splits_ir --manifest $env:TEMP/manifest_ir.json
Rename-Item data/splits_ir/train.json train_ir.json; Rename-Item data/splits_ir/val.json val_ir.json; Rename-Item data/splits_ir/test.json test_ir.json
python -m detection.data.tile data/splits_ir/train_ir.json --image-dir data/raw --out data/tiles_all
python -m detection.data.merge data/tiles_all/train.json data/tiles_all/train_ir.json --out data/tiles_all/train_all.json
# train (laptop: ~6.5 h per epoch, 16 epochs; rented RTX 5090 / H100: deim_dfine_s_all_gpu.yml, batch 32, 48 epochs)
python third_party/DEIM/train.py -c detection/configs/deim/deim_dfine_s_all.yml --use-amp --seed 0 -t outputs/deim_dfine_s_kios_32e/best_stg1.pth
```
Result: 104,019 training tiles (87,685 visible + 16,334 thermal, 22 GB), 21,581 val tiles (visible only: WiSARD's val location SkookumCreek has no thermal flight). Thermal frames (640×512) are one tile each, padded like at inference.

### Training on a rented GPU (RunPod)
```powershell
# on the PC: code, DEIM, weights and tiles to the pod (6 parallel SSH streams; run again to resume)
powershell -ExecutionPolicy Bypass -File .\scripts\copy_to_pod.ps1 -PodHost <ip> -Port <port>
```
```bash
# on the pod: installs, trains, resumes from last.pth after a crash/hang (3x), then stops the pod
cd /workspace/Drone_Secret_Project && tmux new -s train 'bash scripts/pod_train.sh'
tail -f outputs/deim_dfine_s_all_gpu/train.log
```
- Pod: RunPod PyTorch template, PyTorch ≥ 2.7 with CUDA ≥ 12.8 (an RTX 5090 needs `sm_120` in `torch.cuda.get_arch_list()`), "SSH terminal access" on (the copy needs the direct IP + port). `/workspace` survives stopping the pod, not terminating it.
- RTX 5090, batch 32: ~0.37 s/step, ~23 min per epoch with val, ~19 h for 48 epochs.
- Pitfalls the script handles: PEP 668 blocks pip on RunPod images (`PIP_BREAK_SYSTEM_PACKAGES=1`); `mlflow` cannot replace Debian's `blinker` (`--ignore-installed blinker`, our requirements are optional for training); the 1024 open-file limit breaks the DataLoader (`received 0 items of ancdata`, so `ulimit -n 65536`).

### Training on Modal (serverless GPU)
`scripts/modal_train.py` (details in its docstring). Tiles live in the Modal Volume `drone-train` as `tiles_all.tar` plus small packs in `tiles_extra/`, unpacked on top in name order, so new data never means re-uploading 22 GB.
```powershell
modal run scripts/modal_train.py::upload_extra --name nomad --paths "tiles_all/images/train_nomad,tiles_all/images/val_nomad,tiles_all/train_nature_v3.json,tiles_all/val_main_v3.json"
modal run scripts/modal_train.py::upload_weights --path outputs/deim_dfine_s_all_gpu/best_stg1.pth
modal run --detach scripts/modal_train.py::train --cfg detection/configs/deim/deim_dfine_s_v3_test.yml --init outputs/deim_dfine_s_all_gpu/best_stg1.pth
modal run scripts/modal_train.py::status --run deim_dfine_s_v3_test
modal run scripts/modal_train.py::download --run deim_dfine_s_v3_test
```
- `train` hands the job to Modal (`spawn`) and returns at once. With the old blocking call, killing the local process (low memory on the PC) cancelled the run despite `--detach`.
- L40S: ~0.5 s/step at batch 32, ~28 min per 2-epoch-test epoch (~3,400–3,650 steps). A crashed or preempted run resumes from `last.pth` in the Volume.
- In Git Bash set `MSYS_NO_PATHCONV=1`, otherwise `/outputs` turns into a Windows path.

### Short tests (2 epochs, same start, warm-up and LR; differ only in the data)
| Config | Training data | Purpose / result |
|---|---|---|
| `deim_dfine_s_vis_test.yml` | visible only | thermal tiles not the cause (0.202 vs 0.203) |
| `deim_dfine_s_bal_test.yml` | ⅓ KIOS / WiSARD / SARD | worse everywhere |
| `deim_dfine_s_nature_test.yml` | WiSARD 60k, SARD 25k, KIOS 8k (no crowds) | ≈ start |
| `deim_dfine_s_heridal_test.yml` | nature + HERIDAL 2× | WiSARD test 0.494 → 0.526, HERIDAL test 0.78 → 0.86 |
| `deim_dfine_s_v3_test.yml` | nature + HERIDAL 2× + NOMAD 3× | **best**: WiSARD 0.542, NOMAD 0.43; findings in `docs/detection/Person_Detection_Plan.md` |

`scripts/pod_test.sh` runs such a test on a RunPod pod, scores each checkpoint on every val part and stops the pod.

### `patches/`: our changes to DEIM
`third_party/` is not in git, so changes to DEIM are kept as patch files (made against DEIM commit `09d35d5`) and applied after cloning (`pod_train.sh` applies them itself):
- `deim_small_safe_zoomout.patch` (apply second): registers `SmallSafeZoomOut` from `detection/augment.py` so configs can use it. Zoom-out only on tiles whose smallest person is ≥ 24 px (factor ≤ 1.6, so nobody ends below ~15 px), border in the tile's mean colour.
- `deim_torchvision_0.21.patch`: torchvision ≥ 0.21 calls `transform` / `make_params` instead of `_transform` / `_get_params`, so DEIM's own transforms (`PadToSize`, `ConvertBoxes`, `ConvertPILImage`) crashed with `NotImplementedError` in the DataLoader. The patch aliases the old names; it works on old and new torchvision. Needed on an RTX 5090, whose cu128 builds start at torchvision 0.21.

Checkpoints and logs go to `outputs/<config name>/` (git-ignored); `best_stg1.pth` / `best_stg2.pth` are the best checkpoints on val. The config explains each change from DEIM's defaults: 1 class (`num_classes: 2` because the person id is 1), no Mosaic and limited zoom-out (both would shrink 12-px people), batch 4 for a 4 GB GPU with the learning rate scaled down. `deim_dfine_s_kios.yml` keeps DEIM's 72-epoch schedule (~3 days locally); `_32e` is the same setup with a shorter schedule.

The AP printed after each epoch is measured on **val tiles** (a sanity check). Judge models with the full-frame evaluation below.

## Evaluation (full frames, real pipeline)
Runs `detect_frame` (tile → model → merge) on every full test frame, exactly as on the drone, and matches detections to people (IoU ≥ 0.3, because 2–3 px of error on a 12-px person is still a useful detection).
```powershell
$env:USE_LIBUV="0"
python -m detection.eval.evaluate --config detection/configs/deim/deim_dfine_s_kios_32e.yml --checkpoint outputs/deim_dfine_s_kios_32e/best_stg2.pth --out outputs/eval/kios_32e --mlflow kios_32e
#   --limit 20                 quick check on the first 20 frames
#   --merge greedy             old tile merging, to compare with the default edge_aware
python -m detection.eval.report outputs/eval/kios_32e --image-dir data/raw
#   --fa 1.0                   show another operating point (default 0.5 false alarms per frame)
```
- **Main number: recall at a fixed false-alarm rate** (0.1 / 0.5 / 1 / 2 false alarms per frame) and the score threshold that gives it; false alarms per km² follow once datasets carry altitude.
- Also: recall by person size and by group, AP@0.3 and AP@0.5, seconds per frame.
- `report.html` (next to `summary.json`) shows crops of misses (smallest first, with any sub-threshold detection nearby), false alarms (most confident first), a sample of hits and the worst full frames.
- **Tile merging:** boxes touching an inner tile edge may be cut-off people. With `edge_aware` (default) the complete box from the neighbouring tile wins over a higher-scoring cut box and takes the group's best score; `greedy` keeps the highest score only.

**Per-person recall over a search** (`detection.eval.per_person`, 2026-11-09): the rescue team gets the signal when a person is detected in *any* frame while in view, so this is the number to push towards 100 %. People are linked into tracks across the labelled video frames (no dataset has person ids; camera cuts split a person into several tracks, so it errs on the strict side); a person is found if detected at the per-frame threshold in ≥ 1 (or ≥ 2) of the evaluated frames. Needs `frames.json` (Modal: `score ... --frames`):
```powershell
python -m detection.eval.per_person <eval dir> --labels data/splits_v3/test.json      # WiSARD, SARD
python -m detection.eval.per_person <eval dir> --labels data/splits_v3/test_nomad.json
python -m detection.eval.per_person <eval dir> --labels data/splits_ir/test_ir.json   # WiSARD IR
```
v4 epoch 4, 0.5 false alarms per frame, people in view in ≥ 3 evaluated frames (every 8th frame), found ≥ 1×:

| set | per frame | per person | 10-20 px people (per person) |
|---|---|---|---|
| SARD | 0.873 | 0.983 | 7/8 |
| NOMAD (~7 frames per person) | 0.373 | 0.862 | 5/6 |
| WiSARD visible | 0.575 | 0.723 | 2/15 |
| WiSARD thermal | 0.637 | 0.812 | 37/47 |

Visible 10-20 px people are missed in every frame, not in some (crops: many are not recognisable by eye either); thermal finds most of them. HERIDAL and AIResQ are single photos: no tracks.

**Experiment tracking (local MLflow, no server):** runs go to `mlflow.db` and `mlartifacts/` (git-ignored). Log runs with `detection.tracking.run(...)`; browse them with
```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts
```
and open http://127.0.0.1:5000.

## Principles for contributors
- Every model, library and dataset must allow **commercial use** (check licences, including model weights).
- Never jam GPS for real tests: ignore GPS in software and use it as ground truth.
- Follow EU dual-use export rules (Reg. 2021/821).
- Privacy by design: detect "a person", never identify who.
