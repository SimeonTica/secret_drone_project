# Localization Algorithm: Hybrid Retrieval + Reranking

Written 2026-10-14. Builds on `Simulation_and_Model_Plan.md` (section 3: model options).

## The idea
An ML model proposes a set of candidate positions (top-N matches against satellite map tiles). An algorithm then reranks them using what we already know about the flight: where VIO says the drone should be, how far each candidate is from the planned route, and whether it agrees with recent fixes. The best surviving candidate is refined to a precise position and sent to the autopilot.

**Verdict:** the hybrid structure is right and is how serious systems work. Two changes are recommended:
1. **Use an image-embedding retrieval model, not a VLM** (see "Why not a VLM").
2. **Make the reranking probabilistic** (score = combined likelihood with uncertainty), not a set of hand-tuned rules, and keep the route prior weak.

## Is this new?
**The concept is not new.** "Retrieve candidates → rerank/filter with motion → align precisely" is the standard architecture in research:
- **FoundLoc:** VIO + visual place recognition with a foundation model (DINOv2-style) against satellite imagery, downward camera.
- **NaviLoc (Drones, 2026):** treats retrieval as a noisy measurement, uses VIO as a motion prior, fuses them over the whole trajectory and rejects outliers.
- **Map retrieval + alignment (IEEE TIM, 2024):** retrieval for start-up without a prior, registration for sequential tracking, relocalization on drift.
- **Particle filter + visual odometry (arXiv 1910.12121):** converts image similarity into particle weights against an orthophoto map.
- **SWA-PF (2025):** semantic-weighted particle filter for UAV localization.
- Industry (Vermeer, UAV Navigation, Honeywell, Vydar) very likely does something similar, but doesn't publish details.

**That's fine.** Customers buy a system that works reliably, not a new idea. Where we can actually be better:
- **Calibrated uncertainty:** knowing *how wrong* each fix might be. Identified as an open gap in 2026 (no packaged solution exists). It's what makes fusion with the autopilot safe.
- **Spoofing detection:** comparing GPS against the visual fix (see `How_Drones_Fail_Without_GPS.md`).
- **Robustness on hard terrain:** repetitive farmland, forests, seasons, snow; Romanian/eastern-European imagery.
- **Runs on a cheap Jetson** and plugs into PX4/ArduPilot with no custom integration.
- **A maintained product:** the only open-source PX4 project (GISNav) has stalled.

## Why not a VLM
A vision-language model (VLM) connects images with text. For this problem:
- **Language adds nothing.** We need "which map tile, and where exactly in it", not a description.
- **Too heavy for the Jetson.** Even small VLMs are 1–3B+ parameters; the retrieval model we need is ~22M (DINOv2 ViT-S).
- **Weak at precise geometry.** A 2026 benchmark (LinkS²Bench) asks whether VLMs handle drone↔satellite spatial reasoning; current research on VLMs here is about text-guided search, not metre-level positioning.
- **No natural top-N.** An embedding model gives a similarity score for every tile, so top-N and scores come for free.

**Use instead:** DINOv2 ViT-S/14 + SALAD (or BoQ) head, fine-tuned on drone↔satellite pairs. It's a "vision foundation model", which is probably the property you wanted from a VLM: strong pretrained understanding of images, without the language part.

## Pipeline

```
 camera frame ─► 1. Preprocess ─► 2. Candidates ─► 3. Rerank ─► 4. Align ─► 5. Check ─► EKF2 (PX4)
                 (north-up,       (retrieval,       (likelihood   (XFeat +    (gate,
                  scale by         top-N in the      per           LighterGlue  covariance,
                  altitude)        search window)    candidate)    + PnP)       spoof check)
        ▲                                                                         │
        └──────────────── VIO predicted position + uncertainty ◄──────────────────┘
```

### 1. Preprocess
- Rotate the image to north using IMU/compass heading.
- Scale it to the map's metres-per-pixel using barometric altitude (or a rangefinder).
- Result: the model only has to handle appearance changes, not rotation and scale.

### 2. Generate candidates
- Satellite map cut into overlapping tiles; tile embeddings **precomputed** on the ground and stored on the Jetson's NVMe.
- **Search window:** only tiles within the VIO-predicted position ± k·σ (σ = VIO uncertainty, growing with distance flown). Small window = fast and fewer wrong matches.
- If lost (start-up, long gap, everything rejected): widen the window step by step, up to the whole mission area.
- Output: top-N tiles (N ≈ 10–50) with similarity scores.

### 3. Rerank (your idea, made probabilistic)
For each candidate *i*, combine evidence as log-likelihoods:

```
score_i =  w_app   · appearance_similarity_i                     (retrieval score)
         + w_geo   · log(geometric_inliers_i)                    (local feature matches that agree on one transform)
         - w_mot   · d_mahalanobis(candidate_i, VIO_prediction)²  (distance in units of VIO uncertainty)
         - w_route · route_penalty_i                             (distance from planned route, WEAK, capped)
         + w_temp  · agreement_with_recent_fixes_i
```

- **Motion term:** use the **VIO-predicted position and its uncertainty**, not just the last fix. Right after a good fix, candidates must be close; after 10 km of drift the window widens automatically. Mahalanobis distance does this.
- **Geometric verification:** match local features with the top few candidates and count consistent matches. This is the strongest single reranking signal, and the standard one in place recognition.
- **Route prior: keep it weak and capped.** The drone may genuinely be off-route (wind, avoidance, or a spoofed GPS earlier pushed it off). A strong route prior would "snap" the estimate back onto the route and **hide the very error we want to catch**. Use it only to break ties.
- **Temporal consistency:** a candidate that agrees with the last few fixes (after moving them forward with VIO) is more likely right.
- **Start simple:** hand-set weights, tuned on simulation data. **Later:** learn the weights (a small model or logistic regression) from simulated flights with ground truth.

**Upgrade path → multi-hypothesis / particle filter.** Over repetitive terrain (identical fields, forest), two far-apart candidates can look equally good. Instead of picking one, keep several hypotheses alive and let the next frames decide. A particle filter does this naturally: particles move with VIO, get weighted by the scores above, and collapse to one place when the evidence is clear. This is the "proper" version of the reranker and the best long-term design.

### 4. Precise alignment
- Best candidate: XFeat + LighterGlue matches between the camera frame and the satellite crop → homography / PnP → position (and heading).
- Output: position + **covariance** (from match count, reprojection error, spread of inliers).

### 5. Check and fuse
- **Gate:** reject the fix if it's too far from the VIO prediction given the uncertainty (chi-square test), or if inliers are too few.
- **Fuse:** send accepted fixes with covariance to PX4 EKF2 (`/fmu/in/vehicle_visual_odometry` / external vision position). VIO runs continuously; fixes arrive ~1–5 Hz.
- **Spoof check:** if GPS is available, compare it with the visual fix. Consistent disagreement beyond uncertainty → flag GPS as spoofed and stop fusing it.
- **Health flag:** report "confident / degraded / lost" to the autopilot so its failsafes can act.

## Failure modes and what handles them
| Failure | Handling |
|---|---|
| Repetitive terrain (fields, forest) | Multi-hypothesis / particle filter; temporal consistency |
| Water, snow, featureless ground | Few inliers → no fix; VIO carries on; uncertainty grows; widen search when texture returns |
| Season/year differences vs map | Augmentations in training; reference imagery from multiple dates |
| Night, fog, low cloud | No fix; thermal camera later |
| Wrong fix accepted | Gating + temporal consistency; never let one fix jump the estimate far |
| Long gap → large drift | Window widens with σ; fall back to wide search |
| Low altitude (little ground visible) | Lower match quality; tune minimum altitude; larger field of view |

## Rescue terrain (added 2026-10-30, see `Product_Vision.md`)
The product is now a search-and-rescue drone, so the hard cases above become the **normal** ones: mountains, forest, snow, night. Satellite-image matching alone won't be enough there.

| Situation | Problem | Plan |
|---|---|---|
| **Snowfields** | Almost no texture; snow changes the look of the terrain vs the satellite map. | Match on **terrain shape** instead of appearance: ridgelines, valleys, cliffs. Compare the camera/rangefinder view with a digital elevation model (DEM; Copernicus DEM 30 m is free). Use winter satellite imagery where it exists. |
| **Dense forest** | Repetitive canopy; changes with seasons (leaves, snow on trees). | Multi-hypothesis / particle filter; match on forest edges, clearings, roads, rivers; multi-season reference imagery. |
| **Night** | Visual camera useless. | Thermal camera + VIO. Thermal↔satellite matching is a hard research problem: start with terrain-shape (DEM) matching and thermal-visible features (rivers, roads, buildings). Thermal VIO is possible but less mature. |
| **Fog, cloud, rain** | Nothing visible at times. | VIO + barometer + DEM; accept growing uncertainty; the drone flies conservatively (higher, back toward the last good fix) when "lost". |
| **Deep valleys** | GPS degraded (blocked sky), steep terrain close to the drone. | Good for us: strong terrain features. Terrain-following altitude from DEM + rangefinder. |
| **Link loss** | No operator. | Not a localization problem, but depends on it: autonomous search only continues while health is "confident/degraded"; "lost" → climb and return toward last good fix. |

**Implications for the roadmap:** keep M0–M4 as planned (daytime, summer, satellite matching first). Add later milestones:
- **DEM / terrain-shape matching** as a second "fix source" in the reranker (another likelihood term).
- **Thermal datasets** (search for drone thermal geolocalization datasets) and night tests.
- Test terrain: Carpathian areas (Bucegi, Făgăraș) in winter and summer, in simulation first.

## How to test (ties to the simulation plan)
1. **Phase D:** simulate candidate lists instead of fixes (correct tile + distractors with realistic scores) to tune the reranker before the model exists.
2. **Phase E:** real retrieval + alignment in the loop over Romanian terrain in Gazebo.
3. **Ablations:** measure what each term adds: retrieval only → + geometric verification → + motion prior → + route prior → + temporal → particle filter.

## Metrics
- **Recall@1 / @N within 25 m:** is the right place in the candidates, and is it ranked first?
- **Median and 95th-percentile position error** (metres).
- **False-fix rate:** accepted fixes that were wrong. The most dangerous error.
- **Calibration:** do errors match the reported covariance?
- **Time to relocalize** after getting lost.
- **Latency on the Jetson** per stage.

## References
- [FoundLoc: Vision-based Onboard Aerial Localization in the Wild](https://anyloc.github.io/FoundLoc/assets/FoundLoc_draft.pdf)
- [NaviLoc: Trajectory-Level Visual Localization for GNSS-Denied UAV Navigation (Drones, 2026)](https://www.mdpi.com/2504-446X/10/2/97)
- [Leveraging Map Retrieval and Alignment for Robust UAV Visual Geo-Localization (IEEE TIM, 2024)](https://ui.adsabs.harvard.edu/abs/2024ITIM...7318097H/abstract)
- [Robust GNSS Denied Localization for UAV Using Particle Filter and Visual Odometry](https://arxiv.org/abs/1910.12121)
- [SWA-PF: Semantic-Weighted Adaptive Particle Filter for UAV Localization](https://arxiv.org/pdf/2509.13795)
- [Range–Visual–Inertial Odometry with Coarse-to-Fine Image Registration (Drones)](https://www.mdpi.com/2504-446X/7/8/540)
- [Are VLMs Lost Between Sky and Space? LinkS²Bench](https://arxiv.org/pdf/2604.02020)
- [Multimodal Drone Cross-view Geo-localization Based on Vision-language Model (Robot)](https://robot.sia.cn/en/article/doi/10.13973/j.cnki.robot.240283)
- [Drone-to-Satellite Visual Geo-Localization: State of the Art 2026](https://egordmitriev.dev/blog/2026-05-23-drone-to-satellite-localization-2026)
