# Implementation Roadmap: Localization Algorithm

Written 2026-10-14. How to turn `Localization_Algorithm.md` into working code, on the laptop only (RTX 3050 Ti 4 GB, 16 GB RAM).

## Key idea: build it offline first, on real data
The algorithm doesn't need the simulator to start. Public datasets contain **real drone photos with their true GPS positions plus satellite maps of the same area**. We can:
1. Run retrieval + alignment on each drone photo.
2. **Fake the VIO** by taking the true trajectory and adding realistic drift (~0.5–2% of distance) and a growing uncertainty.
3. Run the reranker and measure error against the true positions.

This gives real numbers in weeks, runs in **plain Python on Windows** (no WSL/ROS needed), and uses little VRAM. The simulator (Gazebo/PX4) comes later, to test the closed loop.

## Milestones

| # | Milestone | Output | Time |
|---|---|---|---|
| M0 | Environment | Python 3.11 + PyTorch (CUDA) on Windows, repo, git | 1 day |
| M1 | Data pipeline | Satellite map cut into georeferenced tiles; drone photos with true positions in a local metric frame | 3–5 days |
| M2 | Retrieval baseline | DINOv2-S embeddings for all tiles; Recall@1/@10 within 25 m (zero-shot) | 3–4 days |
| M3 | Geometric verification + alignment | XFeat + LighterGlue → homography → position; inlier counts per candidate | 1 week |
| M4 | Fake VIO + reranker | Drifting trajectory with uncertainty; the 5-term score; gating; ablation table | 1 week |
| M5 | Particle filter | Multi-hypothesis version; compare with M4 on repetitive terrain | 1 week |
| M6 | Fine-tuning | DINOv2-S + SALAD fine-tuned on training split (LoRA, mixed precision, small batches, overnight) | 1–2 weeks |
| M7 | Closed loop in simulation | ROS 2 node feeding PX4 EKF2 in Gazebo over Romanian terrain (Phase E of `Simulation_and_Model_Plan.md`) | 2–3 weeks |
| M8 | Edge export | ONNX → TensorRT FP16; latency per stage; Jetson when available | 1 week |

**First demo-able result: end of M4** (~4 weeks): "on real drone flights, with simulated VIO drift, error stays under X m".

## M0: Environment
- Windows, Python 3.11, virtual env (`venv` or `uv`).
- PyTorch with CUDA; `kornia`, `opencv-python`, `rasterio`, `pyproj`, `numpy`, `scipy`, `faiss-cpu`, `matplotlib`, `pandas`.
- Git repo in this folder (e.g. `localization/`), experiment tracking with MLflow (local) or W&B.
- ⚠️ Disk: datasets need space (see `Laptop_Simulation_Setup.md`, ~38 GB free).

## M1: Data
**Datasets** (check each license before use; most are research-only, fine for development, not for the shipped product):
- **UAV-VisLoc:** downward drone photos with GPS + satellite maps, several areas in China, different altitudes and terrains. Main dataset.
- **VPAIR:** aerial photos vs orthophotos, Germany; closer to European terrain.
- Later: our own simulator renders over Romanian orthophotos (ANCPI) and real test flights.

**Steps:**
1. Load the satellite GeoTIFF with `rasterio`; convert everything to a **local metric frame** (UTM via `pyproj`). Mahalanobis distances need metres, not lat/lon.
2. Cut tiles at a fixed ground resolution (e.g. 0.5 m/px), size ≈ camera footprint at flight altitude, **50% overlap**. Store each tile's centre coordinates.
3. For each drone photo: true position, altitude, heading → rotate to north, scale to the tile resolution (preprocessing step 1 of the algorithm).
4. Split by **area**, not by photo, so test areas are never seen in training.

## M2: Retrieval
- Model: DINOv2 ViT-S/14 (`torch.hub`), start with a simple pooling (GeM or the CLS token) as a zero-shot baseline; then a pretrained SALAD / BoQ head.
- Embed all tiles once → store in a FAISS index. Embed each query photo → cosine similarity → top-N.
- Measure **Recall@1, @5, @10, @50 within 25 m**, globally and within a search window.
- VRAM: ViT-S inference at 224–322 px fits easily in 4 GB.

## M3: Geometric verification and alignment
- XFeat + LighterGlue (from the `accelerated_features` repo; Apache 2.0) between the query photo and each of the top-K candidates (K ≈ 5–10).
- `cv2.findHomography(..., cv2.USAC_MAGSAC)` → **inlier count** (for the score) and the homography.
- Project the photo centre through the homography → pixel in the tile → metres in the map frame = **position estimate**.
- Covariance: start with a simple heuristic (e.g. σ ∝ 1/√inliers × reprojection error); calibrate later.

## M4: Fake VIO + reranker
**Fake VIO:**
```python
# true positions p_t (metres), step d_t = p_t - p_{t-1}
# VIO step = true step + noise; noise grows with distance, plus a slow bias (scale/heading drift)
vio_step = R(heading_bias) @ (d_t * (1 + scale_bias)) + noise(sigma_step)
P = P + Q(dist_step)          # uncertainty grows with distance flown
# on an accepted fix: Kalman update → position snaps toward fix, P shrinks
```
Tune drift so it matches published VIO numbers (and later our own Phase A/B results).

**Reranker (the 5-term score):**
```python
def score(c, vio_pred, P, route, recent_fixes, w):
    s  = w.app   * c.similarity
    s += w.geo   * np.log1p(c.inliers)
    d  = c.pos - vio_pred
    s -= w.mot   * d @ np.linalg.solve(P, d)                 # squared Mahalanobis
    s -= w.route * min(dist_to_route(c.pos, route), ROUTE_CAP) / ROUTE_CAP
    s += w.temp  * temporal_agreement(c.pos, recent_fixes)   # fixes propagated with VIO
    return s
```
**Gate before accepting:** squared Mahalanobis of the best candidate below the chi-square threshold (e.g. 9.21 for 99%, 2-D) **and** inliers ≥ minimum. Otherwise, no fix this frame.

**Ablation table** (the core result):
| Variant | Median error | 95th pct | False-fix rate |
|---|---|---|---|
| VIO only (no fixes) | | | |
| Retrieval top-1 only | | | |
| + geometric verification | | | |
| + motion prior | | | |
| + temporal | | | |
| + route prior | | | |
| Particle filter (M5) | | | |

**Weights:** start by hand; then grid-search on a validation area; later fit a logistic regression ("is this candidate within 25 m of truth?") on the five features.

## M5: Particle filter
- ~500–2,000 particles (x, y, heading). Move each with the VIO step + noise.
- Weight each particle by the evidence at its position: appearance + inliers of the nearest candidate tiles; route as a weak prior.
- Resample when weights collapse; report the weighted mean + covariance; detect multiple clusters (= ambiguity → don't send a fix).
- Compare with M4, especially on repetitive farmland.

## M6: Fine-tuning (laptop)
- DINOv2-S backbone frozen except the last 2–4 blocks, or LoRA; SALAD head trained.
- Mixed precision (`torch.autocast`), gradient checkpointing, batch 16–32 with hard-negative mining (look-alike tiles far away).
- Augmentations: seasons/colour, haze, blur, small rotation/scale errors.
- Train overnight; evaluate Recall@N on held-out areas, then rerun the M4 ablation.

## M7: Simulation (closed loop)
- Wrap the pipeline in a **ROS 2 node**: subscribes to camera + VIO odometry, publishes position + covariance to PX4 (`/fmu/in/vehicle_visual_odometry`).
- Gazebo world with Romanian orthophoto + DEM; **different imagery for the world and the onboard map**.
- Fly missions with GPS disabled; measure the same metrics. Add a spoofing scenario (fake GPS offset) and check detection.

## M8: Edge export
- Export retrieval and matcher to ONNX → TensorRT FP16; time each stage.
- The laptop GPU is faster than the Orin Nano Super, so treat laptop latency as optimistic.

## Repo layout
```
localization/
  data/          # dataset loaders, tiling, georeferencing
  retrieval/     # embedding models, FAISS index
  matching/      # XFeat + LighterGlue, homography, position + covariance
  vio_sim/       # fake VIO drift model
  rerank/        # 5-term score, gating, particle filter
  eval/          # metrics, ablations, plots
  ros2_node/     # M7
  configs/       # weights, thresholds, dataset paths
  notebooks/
```

## Licensing reminders
- XFeat / LighterGlue: Apache 2.0 ✅. DINOv2: Apache 2.0 ✅. SALAD / BoQ: check repos.
- No SuperPoint/SuperGlue weights in the product.
- Datasets: check each license; research-only data is fine for development but not for the product.
