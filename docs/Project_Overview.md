# Project Overview: Autonomous Thermal Search Platform

Status as of 29 Nov 2026. This file gives context to a Claude project. Details live in the repository (`docs/`, `scripts/`, `detection/`, `agri/`).

## 1. Who and what
- **Team:** two founders in Romania. One does ML, the other aerospace engineering. Very early stage, no company yet.
- **One line:** a drone that searches an area by itself with thermal and visible cameras and flags what doesn't belong (a missing person, a failing solar panel, a sick crop), even when GPS fails.
- **Mission:** help people, never end lives. We sell to no armies, defence ministries or military contractors, not even "just the nav module". There is no facial recognition, and there are no weapon payloads. The red lines are in `docs/vision/Red_Lines.md` (draft; both founders must sign).
- **Strategy, reframed 12 Nov 2026:** one core platform, several customers. Rescue brings almost no cash for years. The main business becomes whichever vertical pays, renews and refers, reviewed every 6 months.
- **Licence principle:** every dataset and model must allow commercial use. Exceptions are recorded per dataset.

## 2. Verticals and their state

| Vertical | Role | State |
|---|---|---|
| Solar-park thermography | Cash now (Phase 0) | Detector done on public data; waiting for our own flights |
| Farming: crop health / disease diagnosis | Second cash line, 2027 season | Satellite prototype, weed model, symptom classifier + Claude second voter |
| Crop insurers, vineyards | To validate in 2027 | Research only |
| District heating leaks, site security | Winter work / add-on | Research only |
| Mountain rescue (Salvamont), civil protection | The mission, years 2–3 | Person detector trained; GPS-free navigation designed |
| Humanitarian aid (ICRC, Red Cross, MSF, UN) | Year 3+ | Only under the red lines |

**Phases:**

| Phase | Timing | What |
|---|---|---|
| 0 | Now → ~month 6 | Service with an off-the-shelf DJI drone plus our AI and reports. |
| 1 | ~Months 3–12 | Own payload (Jetson, cameras, software) on an existing PX4 drone; solar parks as the test site, then a Salvamont pilot. |
| 2 | ~Year 2 | Sell or license the payload; EASA BVLOS approval. |
| 3 | Year 2–3+ | Own airframe, radio relay, phone/beacon detection. |
| 4 | Year 3+ | Conflict-zone humanitarian use, only with NGOs. |

## 3. Business and company
- **Company:** a Romanian SRL, opened after the first client says yes, or by January 2027 at the latest. That leaves time for AACR operator registration, insurance, the A2 certificate and the MApN permit before the free solar pilot in March–April 2027.
  - Start-Up Nation is ruled out. Don't suggest it.
  - Facts to confirm with an accountant: minimum capital 500 lei; micro-company tax 1 % under €100k turnover (needs ≥1 employee); dividends taxed 16 %.
- **Solar offer (to DroneFlight Romania, 18 Nov 2026):**
  - White-label: the operator flies and owns the client; we deliver the AI analysis and a report with their logo.
  - The first 1–2 parks are a free pilot. After that, 30–60 €/MW analysed at launch; the market charges 150–400 €/MW for a full inspection.
  - Condition: we may train on every analysed image (anonymised, never published).
  - Delivery within 3 working days (not yet confirmed).
  - Deck: https://claude.ai/artifact/4juGmuoyj6YtNVXdkf2JcN
- **Solar outreach:** 22 discovery emails sent 12–14 Nov 2026, tracked in `docs/outreach/Solar_Leads.md`. Earlier price idea: €600–1,000 flat for parks ≤2 MW.
- **Every report must pin each solar fault to a panel ID** (block → row → column), not only a GPS point. This is the biggest gap against Raptor Maps and Sitemark.
- **Farming offer:**
  - Tier 1, satellite watch: ≈1 €/ha.
  - Tier 2, satellite + drone (main product): 3–6 €/ha per season, up to 3 drone visits; pilots quoted at 20–30 RON/ha.
  - Tier 3, drone only, for vineyards and high-value crops: 15–30 €/ha per scan.
  - Example, 2000 ha farm: 6,000–12,000 € a season; costs ~2,000–3,800 €, mostly pilot field days.
  - Pilot farms are planned for spring 2027. They clash with the solar/vineyard summer season.
- **Finance:** 5-year plan in `docs/finance/Financial_Plan_5Y.md` (year 1 = Nov 2026 – Oct 2027, "prove it cheaply"). Training credits are very limited: ask before spending GPU money.

## 4. Technical modules

### 4.1 Person detector (rescue)
- **Model:** D-FINE-S / DEIM detector on tiles of the full frame, visible + thermal. It must fit a Jetson onboard.
- **Training data:** WiSARD, SARD, HERIDAL, NOMAD, KIOS, AIResQ.
  - ForestPersons is non-commercial: we asked ETRI for a licence, no reply yet.
  - AIResQ says "civilian research only": ask the authors before commercial use.
- **Best checkpoint:** v6_fresh epoch 3 (COCO start, cleaned lists, 7 epochs).
  - Per frame (mean of 6 test sets): 0.664 recall at 0.5 false alarms per frame.
  - With the re-look step, per person found: visible 0.83, thermal 0.92, SARD 0.99, NOMAD 0.95.
- **System ideas that work:**
  - one alert per tracked object;
  - re-look: crop each uncertain candidate, rescale, score it again;
  - cross-camera rule: a visible alert needs thermal agreement; thermal alerts are only ranked by visible.
  - Using either camera finds ~0.77–0.85 of people on paired flights.
- **Weak spot:** visible people of 10–20 px. Most aren't recognisable by eye either.
- **Next:** our own labelled flights with both cameras, then a short fine-tune. Thermal needs a 640 px input (256 px is too small).
- **Navigation:** GPS-free navigation (visual-inertial odometry + satellite/terrain map matching) is designed in `docs/navigation/` but not built.
- **Data:** all local rescue data was deleted on 25 Nov 2026. Tiles stay on the Modal volume `drone-train`.

### 4.2 Solar PV fault detector
- **Model:** DEIM D-FINE-S on 3 temperature-difference channels. Final model: `deim_dfine_s_pv_r`, epoch 2 (checkpoint0001).
- **Training data:** Vietnam UAVPV + India plot 17, plus pseudo-labels, synthetic faults and hard-case weighting.
- **Results** (faulty panels found, after a review by eye):

  | Test set | Found | Precision |
  |---|---|---|
  | Vietnam test | 95 % | ~92 % |
  | India, unseen plants | 92 % at threshold 0.4 (98 % at 0.3) | ~97 % |

- **Whole-module faults:** can't be validated, because there are no real examples.
- **Stage-2 fault-type classifier:** 85 % on our own crops after fine-tuning. It never predicts cause classes (soiling, shading…) on our look.
- **Labelling with Claude agents:**
  - Opus is usable; Sonnet rejects real faults; Haiku isn't usable.
  - Many parallel Opus agents burned a lot of usage: ask before large agent runs.
- **Public PV data** was deleted on 25 Nov 2026: "the model is the best it's gonna be with that data". The next gain needs our own flights.

### 4.3 Farming
- **Drone:** DJI Mavic 3M (RGB + multispectral G/R/RE/NIR, no thermal).
- **A drone visit = 2 missions:**
  1. Multispectral mapping → anomaly map on a laptop in the field.
  2. A script turns the anomalies into a waypoint KMZ for DJI Pilot 2. After a battery swap the drone descends to ~3–5 m and takes an RGB close-up of each spot.
- **Diagnosis chain:** classifier + Claude second voter → agronomist confirms → labels → retrain. The chain is planned, not yet built end to end.
- **Satellite watch** (`agri/satellite/`, `scripts/agri/sat_watch.py`):
  - Sentinel-2 NDVI/NDRE/NDMI with within-field z-scores, sudden-drop tests and comparison with neighbouring fields. No ML.
  - Raises ~1 alert per 16–18 ha per season, which is still noisy. A hail test (Kansas 2023) cut false alarms to ~1 per 800 ha with the neighbour test.
  - Needs real APIA parcels and ground truth.
- **Weeds:**
  - Row crops (maize, sunflower) use a row rule.
  - Dense crops use a U-Net ResNet-34 model; epoch 0 is the best. Weed IoU on maize is 0.59–0.69; it fails on an unseen camelina site (0.07). Treat it as a maize-only helper for now.
- **Symptom classifier** (`scripts/agri/train_symptoms.py`):
  - ConvNeXt-Tiny with 41 crop__problem classes over maize, wheat, barley, soybean, sunflower, potato and grape. The crop is known, so the softmax runs over that crop's classes only.
  - Trained on public field close-ups (no lab photos, ≥1,500 images per class). Disease lesions are pasted onto real drone/field tiles to close the field gap (`transfer_lesions.py`, `transfer_symptoms.py`).
  - Recommended checkpoint: `outputs/symptoms_gen2/convnext/epoch_004.pth`.
  - Maize NLB on real drone tiles: blight 0.90 / healthy 0.85 (before lesion transfer: 0.13 / 0.22).
  - Independent field test sets from other sources (`scripts/agri/eval_public.py`, never trained on): mean recall ~0.77–0.78.
  - Weak classes: soybean septoria brown spot (~0.05), soybean bacterial blight (~0.2), wheat powdery mildew (~0.65).
  - Two training sources have non-commercial licences: MiPlo-B barley (CC BY-NC-SA) and the MSWDD wheat set, which is test only. Get permission, or replace them with our own flights, before selling.
- **Claude as second voter** (`scripts/agri/claude_vote.py`), 210 test photos:

  | | Share |
  |---|---|
  | Classifier alone right | 0.71 |
  | Claude alone right | 0.86 |
  | They agree | 67 % of photos |
  | Right when they agree | 0.96 |
  | Sent to a person | 33 % |

  - Estimated cost: 1–3 cents per photo, ~20–200 € per farm-season, under 1 % of revenue. Worth it.
  - In production, Claude gets full context: crop, growth stage, location, weather, farmer notes, previous diagnosis.

## 5. How we work (standing rules)
- **Where training runs:** on RunPod, never locally. Modal was used for the rescue detector. The local PC is a laptop-class RTX 3050 Ti; it runs light evals only, one at a time, and never while checkpoints download.
- **No early stopping:** run every planned epoch and keep every checkpoint. Pick the model afterwards on full-frame / per-person / field test scores, never on the trainer's own "best" checkpoint. Keep runs short (5–6 epochs for fine-tunes).
- **RunPod disks:** the container disk is wiped when the pod stops. Download and checksum every checkpoint before stopping, and ask before stopping a run.
- **Don't dismiss the user's training ideas on theory.** When a test is cheap, run it. Example: a fresh run from COCO beat the fine-tune chain after one epoch.
- **Git:** main branch `master`, work branch `thermal-and-new-datasets`. Commit or push only when asked.
- **Disk:** C: is often nearly full. Check free space before downloads; deletions need the user's OK.
- **Code style:** smallest complete change. State what was skipped or unchecked, and the risks.
- **No emails:** don't draft them unless asked.

## 6. Open items / next steps
1. Build the farming drone-visit chain: anomaly map → KMZ → close-ups → classifier + Claude → report.
2. First own flights: a solar pilot park (spring 2027), a winter wheat test flight, pilot farms for spring 2027. Find an agronomist partner.
3. Licences: ForestPersons (ETRI) and AIResQ authors (pending); MiPlo-B before selling a barley model; dataset docs to update for the new agri sources.
4. Solar: panel row/column numbering step; false-alarm review on real flights.
5. Rescue: own labelled flights with both cameras, then a short fine-tune; Jetson export; GPS-free navigation (milestones M0–M8).
6. Company: founders' agreement (shares, vesting, IP transfer), SRL by January 2027, A1/A3 + A2 certificates, accountant quote.
