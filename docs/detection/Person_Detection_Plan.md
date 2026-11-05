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
| D7 | Search simulation | Replay flights or synthetic search grids: % of people found per km² vs false alarms; alert review UI mock-up | 1 week |
| D8 | Edge | Optimised model on the Jetson (or laptop estimate); speed and power at full resolution | 1 week |
| D9 | Field test | Real flight with a volunteer "missing person" (with Salvamont if possible); compare with a human watching the video | when hardware exists |

**First demo: end of D4** (~4–5 weeks): "on real drone footage of mountain/forest terrain, finds X% of people with Y false alarms per km²". Good enough to show Salvamont and use in grant applications.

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
- **Disk:** ~38 GB free; check dataset sizes before downloading.
- **Laptop limits:** RTX 3050 Ti 4 GB → small models, small batches, mixed precision.

## Technology decisions (to fill in)
| Decision | Options found | Chosen | Licence OK? |
|---|---|---|---|
| Datasets (visible) | | | |
| Datasets (thermal / visible + thermal) | | | |
| Detection model | | | |
| Small-object technique | | | |
| Training framework | | | |
| Experiment tracking | | | |
| Edge runtime (Jetson) | | | |
| Thermal camera (later) | | | |
| Visual camera (later) | | | |

## Links to other work
- **Autonomy:** detection is what lets the drone keep searching without a link (`Product_Vision.md`).
- **Localization:** geolocation (D6) needs the drone's position; later it comes from the GPS-free stack (`Localization_Algorithm.md`).
- **Market:** Salvamont already has AI detection on DJI drones (`Rescue_Humanitarian_Market.md`); ours must be better on small/hidden people, at night, and onboard. Ask Salvamont what their current AI misses.
