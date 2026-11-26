# Person Detection Plan

Written 2026-10-30. First module of the autonomous search drone (`Product_Vision.md`, Phase 1). Comes before the localization roadmap (`Implementation_Roadmap.md`), which is postponed, not dropped.

**How it works technically** (features, queries, attention, D-FINE / DEIM / RF-DETR, tiling, pipelines, code structure): see `Person_Detection_Technical.md`.

**Technology choices (models, libraries, datasets, cameras) are left open on purpose:** the user is researching them. This plan defines *what* the module must do, the milestones, and how to measure success. Fill in the "Chosen" fields as decisions are made.

## What the module must do
Spot people from a drone, in mountain/forest terrain, by day and by night, and report "possible person here" with an image crop, a confidence and ground coordinates. A rescuer confirms; the drone never decides alone.

## Requirements
| Requirement | Target (first guess, refine with Salvamont) |
|---|---|
| **Runs onboard** | On the Jetson, no link needed (search must continue when the link drops). |
| **Small targets** | A person seen from 60–120 m altitude: often only ~10–30 pixels tall. |
| **Hard conditions** | Under sparse trees, in snow, lying down, partly covered, at night (thermal). |
| **Recall first** | Missing a person is worse than a false alarm. Target: ≥90% of people found in test areas. |
| **Few false alarms** | Few enough that one operator can review them: target ≤ a few per km² searched. |
| **Speed** | Fast enough to cover the search area at mission speed with no gaps (frames per second derived from altitude, speed and camera footprint). |
| **Aligned cameras (visible checked by thermal)** | Every visible detection must be checkable in thermal: the thermal camera sees the same ground as the visible one at the same moment (same gimbal, boresighted, synchronised frames, calibrated pixel map), and the **thermal footprint covers the whole visible footprint**: either matching fields of view, or the visible image is cropped to the thermal footprint for detection, or strips are spaced by the thermal swath. A visible candidate only alerts or triggers a descent with thermal agreement. Not the other way round: thermal detections never need the visible camera (canopy, night, tiny people), it only ranks them. Added 2026-11-10 from the cross-camera check below. |
| **Geolocation** | Detection → ground coordinates, error ≤ ~10–20 m (good enough to send a team or a drop). |
| **Evidence** | Every alert comes with image crop(s), confidence, time and position, so the rescuer can judge it. |
| **Privacy** | Detects "a person", never identifies who. Only alerts are kept; other footage can be discarded (`Red_Lines.md`). |
| **Licences** | Every model, library and dataset must allow commercial use (or we buy a licence). Check before building on it. |

## Milestones

| # | Milestone | Output | Time |
|---|---|---|---|
| D0 | Research + environment | Technology choices written down (below); Python + GPU environment; `detection/` folder; git repo | 1 week |
| D1 | Data | Chosen datasets downloaded, licences checked, unified format, train/val/test split **by location** (not random frames) | 3–5 days |
| D2 | Evaluation harness | Script computing the metrics below on any model's output; visual report of hits/misses/false alarms | 2–3 days |
| D3 | Visual baseline | First detector on visible images; numbers on the test split | 1 week |
| D4 | Small-object improvements | Techniques for tiny people (e.g. higher resolution, tiling, training tweaks); compare with D3 | 1–2 weeks |
| D5 | Thermal | Detector on thermal images; then combined visual + thermal; compare all three | 1–2 weeks |
| D6 | Geolocation | Pixel → ground coordinates from drone position, attitude, camera model and terrain elevation; error measured on data with ground truth | 1 week |
| D7 | Search simulation | Replay flights or synthetic search grids: % of people found per km² vs false alarms; **time per km² and searcher-hours saved vs a ground team, 1 vs several drones per operator** (the selling point, `docs/market/Rescue_Humanitarian_Market.md` finding 5); alert review UI mock-up | 1 week |
| D8 | Edge | Optimised model on the Jetson (or laptop estimate); speed and power at full resolution | 1 week |
| D7b | Re-look of uncertain candidates | Queue of weak tracks, ranked; software re-look first, then descend/zoom; replayed on NOMAD altitude series, then simulated in D7 search grids (see "Re-look of uncertain candidates" below) | 1–2 weeks |
| D9 | Field test | Real flight with a volunteer "missing person" (with Salvamont if possible); compare with a human watching the video | when hardware exists |

**First demo: end of D4** (~4–5 weeks): "on real drone footage of mountain/forest terrain, finds X% of people with Y false alarms per km²". Good enough to show Salvamont and use in grant applications.

## To do (added 2026-11-10)

Software tricks (re-look of the same pixels, thermal check of visible) add only ~2–7 points of per-person recall; ~16 of 87 people on the paired WiSARD flights are still missed. Closing the gap needs real new pixels:

- [ ] **Physical re-look (D7b).** The drone visits queued candidates and descends or zooms until the expected person size is ≥ 30 px, then re-scores.
  - [ ] Queue logic: candidate floor 0.05; ranked by software re-look score, thermal ↔ visible agreement, frames seen and area priority; nearby candidates grouped into one visit; time budget per strip; dismissed spots remembered by ground position (needs D6 geolocation).
  - [ ] Replay on NOMAD's altitude series (same actors at 10–90 m): recall gained vs number of descents.
  - [ ] Simulate in the D7 search grids: candidates per km², flight time and battery per re-look, recall gained per minute of re-look.
  - [ ] Hardware: optical zoom on the gimbal (re-look without descending), aligned visible + thermal cameras (requirement above).
  - [ ] Field test with a volunteer (D9): first look vs re-look.
- [ ] **Own training data.** Flights with our own camera pair, altitudes and terrain (Romanian mountain / forest, snow, night).
  - [ ] Flight plan: volunteers standing, sitting, lying, under sparse trees, in shade, in snow, pairs close together; several altitudes per spot (like NOMAD), both cameras synchronised.
  - [ ] Labelling: every person in every kept frame (unlabelled people taught the model background, see the WiSARD clean-up), both cameras; keep the hard negatives (tarps, backpacks, stumps, warm rocks).
  - [ ] Split by location; keep a test set the model never trains on.
  - [ ] Short fine-tune of the best checkpoint on it, then the same full-frame and per-person evaluation.
  - [ ] Also feeds the candidate verifier (person / not on candidate crops) and the D8 Jetson timing.

## Re-look of uncertain candidates (added 2026-11-10)

How it could work:
1. Search the grid at normal altitude.
2. Put weak or uncertain tracks (score about 0.1–0.5) into a queue, ranked by score, frames seen and thermal agreement.
3. After each search strip, or when the queue holds enough candidates, visit them: descend or zoom in until the expected person size is ≥ 30 px, then re-score.
4. Above the threshold: alert the operator. Still low: dismiss the candidate and remember it (no second visit).

Evidence from the miss review (v4 epoch 4, `detection.eval.misses`, 2026-11-10; 46 missed people on WiSARD visible / thermal, SARD, NOMAD at 0.5 false alarms per frame, in view ≥ 3 frames):
- 35 of the 46 had a box in the right place, only below the threshold: the model saw them, it wasn't sure.
- NOMAD flies the same actors at 10–90 m: every one of the 9 people missed at 50–90 m (18–36 px) was found by the same model at a lower altitude.
- The catch is the queue size. Untreated, every weak false box is a candidate: at score ≥ 0.1, about 0.85 (visible) to 1.95 (thermal) false objects per processed frame, far too many to fly to. So the ranking has to cut most of them before the drone moves:
  - **software re-look first** (free): re-run the candidate's crop upscaled to ~30 px, and check the other camera (thermal blob ↔ visible shape);
  - track evidence: seen in several frames, stable position;
  - only what is still uncertain costs flight time (descent / zoom), with a time budget per strip.
- It will not help people hidden under canopy (seen in WiSARD VIS_0405 and NOMAD Actor005: missed at every altitude); those need thermal or a lower search altitude over forest.

**Software re-look measured (2026-11-10, `detection.eval.relook`, Modal ~10 min L40S).** Every box from score 0.05 up to the alert threshold was cut out of the same frame, scaled so the box is 48 px, and re-scored; it alerts if the re-look score is ≥ 0.4. Per-person recall (in view ≥ 3 frames), v4 epoch 4:

| Test set | First look, 0.5 FA/frame | First look, 2 FA/frame | With software re-look | Re-look crops per frame |
|---|---|---|---|---|
| WiSARD visible | 0.772 | 0.851 | **0.851 at 0.65 FA** (0.861 at 0.83 with ≥ 0.3) | 6 |
| WiSARD thermal | 0.875 | 0.917 | **0.917 at 1.1 FA** | 25 |
| SARD | 0.983 | 0.983 | **0.992 at 0.59 FA** | 3 |
| NOMAD | 0.862 | 0.908 | **0.923 at 1.2 FA** | 59 |

- Same recall as the first look at about half to a third of the false alarms, or +1 to +8 points at the same load. Useful, but no jump to ~100 %: the pixels are the same. The physical re-look (descend / zoom, real detail) is still the step that should close most of the rest.
- A 0.1 floor instead of 0.05 cuts the crops by 2-3x but loses most of the visible gain (the missed visible people scored 0.05-0.1).
- The re-look threshold was chosen on the test sets themselves and the sets are small (1 person = 1 point on WiSARD), so the gains are optimistic by a point or two.
- Compute: 3-59 extra 640 crops per frame on top of 8-66 tiles; affordable on the Jetson only with the 0.05 floor for visible and a cap per frame (D8).

**Cross-camera check measured (2026-11-10, `detection.eval.cross_camera`, 4 paired WiSARD flights, v4 epoch 4).** Each candidate's spot is mapped into the other camera's frame of the same moment and scored there (spot scaled to 48 px); it passes if the other camera scores it ≥ 0.2. Box counts (one object appears in many frames, so these are not independent):

| Candidates | Real-person boxes kept | False boxes kept | Notes |
|---|---|---|---|
| Visible alerts, checked in thermal | 97 % | 29 % | Thermal removes ~70 % of visible false alerts |
| Visible descent queue, checked in thermal | 85 % (7 of 8 first-look-missed people stay) | 50 % | 39 of 71 false queue boxes were outside the thermal view (only 1 real one) |
| Thermal alerts, checked in visible | 79 % | 20 % | Visible can't confirm people under canopy or tiny ones |
| Thermal descent queue, checked in visible | 39 % (1 of 2 missed people stays) | 9 % | Loses most real people: not a filter |

- **Asymmetric rule:** a visible candidate needs thermal agreement; a thermal candidate is never dropped for lack of visible agreement, but agreement moves it to the front of the queue. Thermal-queue precision is 22 %; with visible agreement 52 %, without 14 %.
- **Visible candidates outside the thermal view are mostly false** (frame edges): hence the **aligned cameras** requirement above. On WiSARD's DJI Enterprise the thermal camera covers only the middle ~2/3 of the visible frame (map scale ~1.95), which is why those visible candidates could not be checked.
- **Whole chain, per person, either camera** (4 paired flights, 87 people, in view ≥ 3 frames; these flights are harder than the full test sets): first look only 0.770 (false alarms per frame: visible 0.25, thermal 0.59) → + software re-look 0.839 (0.40 / 1.36) → + visible needs thermal agreement **0.816 (0.22 / 1.36)**; without the thermal re-look, so thermal false alarms stay at the first-look level, **0.793 (0.22 / 0.59)**. The thermal check is a false-alarm filter, not a recall booster: it halves the visible false alarms for ~2 points of recall. Lowering the visible threshold under the thermal check adds no people (those are already found by thermal).
- The thermal queue is the big load (380 false vs 105 real boxes here); the cross-camera check only ranks it, so a verifier model trained on candidate crops is the next filter to try.

**Whole system with v6 fresh epoch 3 (2026-11-11, `detection.eval.system_eval`, laptop).** Same fixed thresholds (re-look ≥ 0.4 at 48 px, floor 0.05, thermal agreement ≥ 0.2), all 8 test sets:

| Stage | Box recall, mean of 6 | Precision | False alarms / frame | Per person: visible / thermal / NOMAD / SARD | Paired flights, either camera |
|---|---|---|---|---|---|
| First look | 0.664 | 0.656 | 0.50 | 0.802 / 0.854 / 0.892 / 0.992 | 0.782 |
| + software re-look | **0.746** | 0.484 | 1.35 | 0.832 / **0.917** / **0.954** / 0.992 | **0.851** |
| + visible needs thermal agreement | 0.744 | 0.488 | 1.33 | 0.802 / 0.917 / 0.954 / 0.992 | 0.816 |

- Largest gains on the small-person sets: per frame NOMAD 0.39 → 0.56, AIResQ bench 0.44 → 0.62, KIOS crowds 0.10 → 0.50. They cost the most false alarms (1.4–2.2 per frame; KIOS 4.05, inflated by unlabelled crowd members).
- The thermal check cuts visible false alarms 0.61 → 0.53 per frame on WiSARD but drops ~3 points of paired per-person recall (people outside the thermal view or faint in it). **Use thermal agreement to rank the queue, not to drop candidates**, until the cameras are aligned.
- Frame level (a frame with people is flagged): accuracy 0.91 visible / 0.92 thermal; NOMAD 0.59 → 0.85, AIResQ bench 0.68 → 0.78. Most test frames contain people, so this mostly measures recall.
- These are same-pixel numbers: a lower bound for the physical re-look.

To measure: candidates per km², flight time per re-look, recall gained per minute of re-look; replay on NOMAD (altitude series) and in the D7 search simulation.

## Status (updated 2026-11-05)

| # | State | Done | Open |
|---|---|---|---|
| D0 | ✅ done | Conda env (PyTorch 2.5.1, CUDA 12.4), DEIM cloned, `detection/` skeleton, local MLflow, private GitHub repo | – |
| D1 | 🟡 KIOS done | KIOS: converter (`data/convert.py`), split by group with tracked manifest (`data/split.py`, `configs/split_manifest.json`), 640 training tiles (`data/tile.py`) | **WiSARD:** browser download (Drive quota blocked the script); licence question emailed to afsl@uw.edu. **SARD:** received free from the authors (Univ. Rijeka); converter done (`ConvertSard`: 4 scene groups, poses, Corr matched to clean frames). Re-split + re-tile with all datasets |
| D2 | 🟡 built | Full-frame evaluation (`eval/evaluate.py`), visual report (`eval/report.py`), DEIM adapter (`models/dfine.py`), tests | First run on a real checkpoint |
| D3 | 🟡 training | DEIM-D-FINE-S fine-tuned from COCO on KIOS tiles. Smoke test (2 epochs): val-tile AP50 0.40, AR50 0.71, AP 0.10 (all people "small"). 32-epoch run started 2026-11-05 (~32 h) | Full-frame numbers on KIOS test |
| D4 | 🟡 started | Tiling for training and inference; edge-aware tile merging (`pipeline/merge.py`) | Compare edge-aware vs greedy merging, overlap, upscaled tiles on full frames |

### Status update 2026-11-08
| # | State | Done | Open |
|---|---|---|---|
| D1 | 🟡 5 visible datasets | KIOS, WiSARD (visible + thermal), SARD, **HERIDAL** (`ConvertHeridal`), **NOMAD** (`ConvertNomad`, thinned: 7 frames per actor × altitude); all split by location (`split_manifest.json`: old datasets unchanged); `data/balance.py` builds training mixes (per-dataset tile counts, scenes can be left out) | 2026-11-08 later: AIResQ converted, NOMAD at 7 frames per sequence, thermal back in (see README) |
| D2 | ✅ used | Full-frame evaluation on 5 test sets (KIOS, WiSARD every 8th frame, SARD, HERIDAL, NOMAD) | False alarms per km² (needs altitude per frame) |
| D3/D4 | 🟡 2-epoch tests | Seven short tests from the same start checkpoint (see findings) | Long run with HERIDAL + NOMAD |

**Findings (2026-11-08), full frames, recall at ≤ 0.5 false alarms per frame unless stated:**
1. **Tile-val AP was misleading.** KIOS val is one dense crowd scene (`people_0008`, 47 % of all val people, median 11 px), so overall val AP fell in every run although the model got better on nature scenes. Checkpoints are now chosen on `val_main*.json` (KIOS cut to 10 % of val people).
2. **Thermal tiles were not the cause** of the drop (visible-only 0.202 vs 0.203 with thermal, tile val).
3. **The model can learn small people; it does not transfer them to new places.** On WiSARD *training* frames: 93–99 % recall for 10–40 px people; on the WiSARD *test* locations: 6–21 %. Model size is not the limit (good news for the Jetson); scene variety is.
4. **Re-mixing the same data does nothing** (all data, visible only, low LR, ⅓ each, nature mix: WiSARD 0.49–0.51). **New locations do:**

| WiSARD test (unseen by all) | ≤ 0.1 FA | ≤ 0.5 FA | 20–40 px | ≥ 40 px |
|---|---|---|---|---|
| Start (`deim_dfine_s_all_gpu/best_stg1`) | 0.229 | 0.494 | 0.206 | 0.645 |
| + HERIDAL (`deim_dfine_s_heridal_test`) | 0.342 | 0.526 | 0.186 | 0.702 |
| + HERIDAL + NOMAD (`deim_dfine_s_v3_test`) | **0.375** | **0.542** | **0.221** | **0.711** |

   HERIDAL test: 0.78 → 0.86; NOMAD test (Forest, Farm): 0.38 → 0.43, 20–40 px 0.23 → 0.29. With more varied data the 2nd epoch was better than the 1st for the first time (before: every run peaked after epoch 0).
5. **Below ~20 px nothing helps** (0/33 on NOMAD test, ~5 % on WiSARD); at that size people are often not recognisable even for a human. **Pixels per person come mostly from the camera**: at ~50 m a 1080p video camera gives ~15 px per person, a 5.4K / 20 MP camera ~45 px. Upscaling tiles 1.5× at inference: WiSARD 20–40 px 0.21 → 0.29, but 2.3× the tiles. See `Person_Detection_Technical.md` §7.
6. Open: SARD test dropped with HERIDAL (0.846 → 0.781, one hillside scene); watch it in the long run.

**KIOS data quirks found (handled in `ConvertKios`):** the VOC `<filename>` tags (and the dataset's own COCO files) repeat one file name for every image → names come from the XML file names; the `ppl*` groups (397 images) are really 2530×1424 or 3840×2160 although their XML says 1920×1080 → boxes scaled to the real size (checked visually). KIOS's own train/valid/test split mixes every video into every split → re-split by group (12 groups: 9 train, 1 val, 2 test).

### Status update 2026-11-11
| # | State | Done | Open |
|---|---|---|---|
| D3/D4 | 🟢 v6 | Cleaned lists (unlabelled WiSARD frames and 1,652 tiles with unlabelled people dropped); `deim_dfine_s_v6_fresh` from COCO, 7 epochs on a rented RTX 4090. **Best: epoch 3**, full frames at 0.5 FA: mean of 6 sets 0.664 (v4 e4: 0.638), per person visible 0.802 / thermal 0.854 / SARD 0.992 / NOMAD 0.892 (v4: 0.772 / 0.875 / 0.983 / 0.862) | Thermal per person still 2 people below v4; own data |
| D7b | 🟡 measured offline | Whole-system evaluation (first look + software re-look + thermal check) on all test sets, see "Re-look of uncertain candidates" | Physical re-look replay (NOMAD), D7 simulation |

**Findings (2026-11-11):**
1. **Fresh from COCO beat the fine-tune** of v4 e4 on the same cleaned data (0.664 vs 0.622 mean): the earlier checkpoints had learned unlabelled people as background.
2. **The end of the schedule hurt:** e2–e4 tie at 0.664; the low-LR e5 and the no-aug e6 fall to 0.657 / 0.653 (SARD 0.93 → 0.86) while the training loss keeps falling. Next runs: ~4 epochs, or keep augmentation to the end, and score every epoch on full frames (tile-val AP does not pick the best epoch).
3. **Software re-look on v6 e3:** per person thermal 0.917, NOMAD 0.954, visible 0.832, at ~1.35 false alarms per frame.

**Training cost on the laptop (RTX 3050 Laptop, 4 GB):** ~0.84 s per batch of 4 tiles → ~1 h per epoch on KIOS (16,902 tiles), ~3 min evaluation. With WiSARD + SARD the dataset grows 5–10× → plan a rented GPU for full runs.

## Metrics
- **Recall** (share of people found): overall and per condition (forest/open/snow, standing/lying, day/night, altitude).
- **False alarms per km² searched** (more useful to rescuers than precision alone).
- **Recall at a fixed false-alarm rate:** the main number to compare models.
- **Standard detection metrics** (e.g. AP for small objects) for comparing with published work.
- **Time to first detection** in search simulations.
- **Geolocation error** (metres).
- **Speed** (frames per second) and **power** on the target hardware.

## Things to watch
- **Split by location:** frames from the same flight are almost identical; a random split overstates results.
- **Dataset bias:** many datasets are summer, daytime, standing people, open ground. Rescue cases are lying down, forest, snow, night. Track per-condition recall and collect missing cases.
- **Romanian terrain:** test on Carpathian-like scenes (spruce forest, rock, snow); plan our own data collection with Salvamont later.
- **Thermal confusions:** animals, warm rocks, vehicles. Expect false alarms; the review step handles them.
- **Disk:** ~158 GB free (2026-11-05); WiSARD needs ~81 GB (archive + unpacked), KIOS tiles 3.4 GB. Check sizes before downloading. 2026-11-08: ~60 GB free after deleting `tiles_all.tar` (in the Modal Volume) and the HERIDAL zip.
- **Pick checkpoints on the right val set:** overall tile-val AP is dominated by the KIOS crowd scene; use `val_main*.json` and judge with full-frame recall on the test locations.
- **Google Drive downloads** (NOMAD, WiSARD) get throttled after a few hundred files; a signed-in cookie export (`~/.cache/gdown/cookies.txt`) lifts it. Delete the file afterwards: it works like a login.
- **Laptop limits:** RTX 3050 Laptop 4 GB → small models, batch 4, mixed precision; ~1 h per KIOS epoch.

## Technology decisions
Updated 2026-11-05. Details and reasoning: `Person_Detection_Technical.md` (sections 5–6).

| Decision | Options found | Chosen | Licence OK? |
|---|---|---|---|
| Datasets (visible) | WiSARD (visible part), SARD (+ Corr), KIOS Small Object Aerial, HERIDAL, NOMAD; rejected/held: ForestPersons (ground-level, NC), VTSaR (no licence), Roboflow aerial-person (origin unverified), VisDrone (city, probably NC), TinyPerson (licence unclear) | **WiSARD + SARD + KIOS + HERIDAL + NOMAD** (2026-11-08) | ✅ WiSARD MIT (confirm it covers the data: emailed afsl@uw.edu 2026-11-05), SARD CC BY 4.0 (IEEE DataPort subscription; link requested from the authors; Kaggle/Roboflow copies are augmented/resized → not for testing), KIOS CC BY 4.0 |
| Datasets (thermal / visible + thermal) | WiSARD (thermal-only + synced pairs), AIResQ, ForestPersonsIR (NC), POP (CC BY-NC-ND), VTSaR (no licence), HIT-UAV (to check) | **WiSARD + AIResQ** (D5; the drone will carry a thermal camera, decided 2026-11-08) | ✅ WiSARD MIT (confirm); ⚠️ AIResQ CC BY 4.0 but "research only" in its terms: ask the authors |
| Detection model | DEIM-D-FINE-S, RF-DETR-S/M, DEIMv2; reference: plain D-FINE-S; rejected: Ultralytics YOLO (AGPL), RF-DETR non-Apache sizes | **Start with DEIM-D-FINE-S**; then compare RF-DETR-S/M and DEIMv2 | ✅ DEIM/D-FINE Apache-2.0; RF-DETR N/S/M/L Apache-2.0; DEIMv2 + DINOv3 weights: **check** |
| Small-object technique | Tiling (SAHI-style or own), upscaled tiles, training on tiles, temporal confirmation | **Tiling (own code, SAHI as reference)** + confirmation | ✅ SAHI MIT |
| Training framework | PyTorch + official model repos (DEIM, `rfdetr`, DEIMv2), wrapped by our own `detection/` pipeline code; MMDetection/Detectron2 not used | **PyTorch + official DEIM repo** | ✅ PyTorch BSD; DEIM Apache-2.0 |
| Experiment tracking | MLflow (local) or W&B | **MLflow (local, SQLite)**: `detection/tracking.py`; evaluation logs with `--mlflow` | ✅ Apache-2.0 |
| Edge runtime (Jetson) | ONNX → TensorRT FP16 (INT8 later) | **TensorRT** | ✅ |
| Labelling (own data) | Own detector pre-labels → SAM 2.1 (or SAM 3) refine + track → human review in CVAT / Label Studio; optional GPS trackers | | ✅ SAM 2 Apache-2.0, CVAT MIT, Label Studio Apache-2.0; SAM 3: check |
| Thermal camera (later) | | **Yes, the drone will have one** (model open) | |
| Visual camera (later) | | | |

### Datasets in detail
| Dataset | Content | Terrain | Licence / access | Role |
|---|---|---|---|---|
| **WiSARD** (Univ. of Washington, IROS 2022) | 26,862 visible + 29,989 thermal labelled images; 15,453 time-synced visible+thermal pairs (not necessarily pixel-aligned) | ✅ Wilderness: forest, mountains, snow, fog, dawn, dusk, night (Washington State) | MIT text on the site, written for "software": **email afsl@uw.edu to confirm it covers images + labels commercially**. Google Drive: full 40.5 GB (needs disk space), sample 972 MB | Main visible + thermal training; **main test set** (split by flight). Check overlap between visual-only and pair sets |
| **SARD** (Univ. of Rijeka, IEEE Access 2021) | 1,981 frames from ~35 min of video; actors as injured/exhausted people; pose classes (standing, walking, running, sitting, lying, not defined); Corr extension with simulated fog/snow/ice/blur | ⚠️ Partly natural: gravel roads, quarries, grass, forest shade (Croatia) | CC BY 4.0; download needs an IEEE DataPort subscription (or ask the authors). ~4.4 GB | Stage 2 training + test set (**split by video sequence**); recall by pose; Corr as stress test |
| **KIOS Small Object Aerial Person** (Univ. of Cyprus, 2023) | 3,136 images, 61,708 people (~20 per image); YOLO/COCO/VOC labels | ❌ Campus + civil defence exercises (Cyprus) | CC BY 4.0, open (Zenodo). 3.7 GB | Stage 1 small-object training; separate small-object test only. Check for split leakage. In mixes capped at ≤ 30 % of boxes, crowd scenes `people_0049/0050/0085` left out |
| **HERIDAL** (Univ. of Split; Aalto VOC version) | 1,647 still photos (4000×3000, not video), 3,229 people (median 60 px), 561 empty photos; 17 locations in the file names | ✅ Croatian / Bosnian karst, scrub, forest | CC BY 3.0 ([Zenodo 5662351](https://zenodo.org/records/5662351), 8.3 GB) | Training (12 locations), val (MED, BRS, CAB), test (GOR, BRK). New places: big gain on unseen locations |
| **NOMAD** (WACV 2024) | 42,825 frames from 5.4K video, 100 actors at 10/30/50/70/90 m, walking → hiding → lying, visibility label per box; we use a thinned subset (3 frames per sequence, 1,300 photos) | ✅ Forest, lake, quarry, farm, golf course, school campus | CC BY 4.0 ([GitHub](https://github.com/ArtRuss/NOMAD), Google Drive; anonymous downloads throttled after ~200 files) | Small and partly hidden people (median 36 px in tiles). Train: School, Lake, GolfCourse, Quarry, Field; val: Paintball; test: Forest, Farm |
| **AIResQ** (2026) | 9,788 thermal images up to 2048×1536, 17,550 people, full year, several terrains; + benchmark: 1,988 images (640×512) from real SAR operations | ✅ Mixed terrain, all seasons | Zenodo says CC BY 4.0 ([19677785](https://zenodo.org/records/19677785), [17405074](https://zenodo.org/records/17405074)), but the terms say "civilian and non-military **research** purposes only": **ask the authors (Büttner et al.) before commercial use** | Thermal training + thermal test |
| ForestPersons (ETRI, ICLR 2026) | 96,482 images, people under canopy, ground / low-altitude view | Forest | CC BY-NC-SA 4.0, **models trained on it are non-commercial too** | ❌ Not used (licence); ask ETRI for a commercial licence if needed |

Gaps: Carpathian terrain, seasons, people under canopy / in snow, our own camera → **own data with Salvamont** (D9 onward). Do a leave-one-dataset-out test to estimate generalisation.

### Models in detail
| Model | Role | Key points |
|---|---|---|
| **DEIM-D-FINE-S** | **Start here** (main pick) | D-FINE architecture (HGNetv2 CNN, stride-8 features, edge-distribution boxes) trained with DEIM (Dense O2O + MAL: fast training, suits sparse data). Tiles 640. |
| **RF-DETR-S / M** | Challenger | DINOv2 ViT backbone, best expected transfer with little data; ~14 px patches ≈ person size (test small-person recall; consider upscaled tiles); tiles 616/672 (multiple of 56). |
| **DEIMv2** | Challenger (edge-friendly) | DEIM with DINOv3 backbones + very small variants; **check code and DINOv3 weight licences** before use. |

Selection: same tiled data and split; pick best **recall at ≤5 FA/km²** that meets Jetson speed (≥20 tiles/s); tie → simpler to deploy.

## Links to other work
- **Autonomy:** detection is what lets the drone keep searching without a link (`Product_Vision.md`).
- **Localization:** geolocation (D6) needs the drone's position; later it comes from the GPS-free stack (`Localization_Algorithm.md`).
- **Market:** Salvamont already has AI detection on DJI drones (`Rescue_Humanitarian_Market.md`); ours must be better on small/hidden people, at night, and onboard. Ask Salvamont what their current AI misses.
