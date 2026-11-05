# Simulation & Model Plan: GPS-Free Navigation

Created 2026-10-09. Goals:
1. Set up the software stack.
2. Measure how much VIO/SLAM drifts, and what affects the drift.
3. Pick the map-matching models to fine-tune for the Jetson Orin Nano Super (8 GB).

---

## 1. Software

### Base system (dev PC and Jetson both)
| Software | Version | Why |
|---|---|---|
| **Ubuntu** | 22.04 LTS | JetPack 6 (Orin) is 22.04, PX4 + Gazebo Harmonic are supported on it, and it's ROS 2 Humble's platform. Use the same OS everywhere. |
| **ROS 2** | Humble | Middleware: topics, bag recording, visualization |
| **Docker + NVIDIA Container Toolkit** | latest | Reproducible environments; avoids dependency conflicts between SLAM libraries |
| **Git + VS Code** | – | Code and experiment versioning |

A Windows PC can work for ML training, but run simulation and ROS on native Ubuntu (dual-boot). WSL2 is painful for Gazebo/Isaac graphics.

### Flight simulation
| Software | Role |
|---|---|
| **PX4 Autopilot** (v1.15 or newer) | The real autopilot code, run in SITL (software-in-the-loop) |
| **Gazebo Harmonic** (`gz sim`) | Physics + sensors (camera, IMU). Basic graphics, fine for drift experiments |
| **Micro XRCE-DDS Agent** + `px4_msgs` + `px4_ros_com` | Bridge between PX4 and ROS 2 |
| **QGroundControl** | Ground station: missions, parameters, failure injection |
| **NVIDIA Isaac Sim + Pegasus Simulator** *(phase 2)* | Photorealistic rendering for testing vision models |
| **Unreal Engine + Cesium (+ Colosseum, the AirSim fork)** *(alternative)* | Real satellite imagery and 3D terrain of Romania |

### VIO / SLAM (try 2, keep the best)
| Software | Notes |
|---|---|
| **OpenVINS** | Filter-based (MSCKF), good ROS 2 support, very configurable. **Start here.** |
| **NVIDIA Isaac ROS Visual SLAM (cuVSLAM)** | GPU-accelerated on Jetson, stereo + IMU. Strong candidate for the onboard version |
| **VINS-Fusion** | Optimization-based. Mostly ROS 1; ROS 2 ports exist |
| **ORB-SLAM3** | Strong accuracy, has loop closure; GPLv3 (license problem for a closed product) |
| **Basalt** | Fast, accurate VIO; good alternative |

### Calibration & evaluation
| Tool | Role |
|---|---|
| **evo** (`pip install evo`) | Trajectory metrics: ATE, RPE, plots. **The main measurement tool.** |
| **Kalibr** | Camera intrinsics + camera–IMU extrinsics and time offset (for the real hardware) |
| **allan_variance_ros** | Measures real IMU noise so the simulator uses realistic values |
| **rosbag2, RViz2, Foxglove** | Recording and visualizing flights |

### ML
| Software | Role |
|---|---|
| **PyTorch** + **Lightning** (optional) | Training / fine-tuning |
| **ONNX → TensorRT** | Deploying models on the Jetson (FP16, then INT8) |
| **jetson-containers** (dusty-nv) | Prebuilt PyTorch/TensorRT containers for Jetson |
| **Weights & Biases or MLflow** | Experiment tracking |
| **GDAL / rasterio** | Handling satellite tiles and coordinates |

### Data
- **VIO datasets:** EuRoC MAV, TUM-VI, UZH-FPV (fast flights).
- **UAV ↔ satellite matching datasets:** UAV-VisLoc, VPAIR, ALTO, University-1652, SUES-200.
- **Satellite / orthophoto imagery of Romania:** ANCPI orthophotos (national, high resolution; check access and terms), Sentinel-2 (free, but 10 m/pixel, too coarse for fine matching), commercial tiles (check licenses: Google/Bing tiles generally can't be used to train or ship a product).
- **Elevation:** Copernicus DEM (free, ~30 m).

### Our current hardware (2026-10-09)
- Laptop with **RTX 3050 Ti (4 GB VRAM)**, no Jetson yet.
- Good for: OpenVINS/VIO, PX4 + Gazebo, evo, inference tests, TensorRT export, light fine-tuning (ViT-S with small batches + mixed precision + gradient checkpointing, or LoRA).
- Not enough for: Isaac Sim (below its minimum spec), Unreal + Cesium beyond low settings, larger training runs.
- Plan: develop locally; rent cloud GPUs (RunPod / Vast.ai / Lambda, roughly $0.3–2/hr for 24 GB cards) for training and photorealistic sim; apply for startup credits (NVIDIA Inception, AWS Activate, Google for Startups).
- The 3050 Ti is still **faster** than the Orin Nano Super for inference (more CUDA/tensor cores, ~2× memory bandwidth). Don't treat laptop timings as Jetson timings.

### PC requirements
- Gazebo + PX4 only: any modern PC with 16 GB RAM.
- Isaac Sim / Unreal + training: NVIDIA RTX with ≥12 GB VRAM (4070 Ti / 4080 / 3090 class), 32–64 GB RAM, 1 TB NVMe.

---

## 2. Drift simulation plan

Goal: find out **how fast VIO drifts and what makes it worse.** The result defines how often and how accurately the map-matching model must correct the position, which becomes the model's spec.

### Metrics (measured with `evo` in every experiment)
- **ATE** (absolute trajectory error): overall RMS position error vs ground truth.
- **RPE** (relative pose error) per 100 m / 1 km: local drift.
- **Drift %** = final position error ÷ distance flown. The headline number.
- **Tracking failures:** how often VIO loses tracking or resets.
- **Compute:** CPU/GPU load and latency per frame (later, on the Jetson).

### Phase A: baseline on real data (week 1)
1. Run OpenVINS on EuRoC (all sequences) and TUM-VI.
2. Evaluate with `evo_ape` / `evo_rpe`, and compare against published numbers to confirm the setup works.
3. Deliverable: a table of drift % per sequence, and a working pipeline (bag → VIO → evo → plots).

### Phase B: open-loop drift in Gazebo (weeks 2–3)
1. Run PX4 SITL + Gazebo with a camera + IMU model (start with the `x500` quad with a mono or stereo camera, then a fixed-wing or `standard_vtol`).
2. Fly scripted missions (straight lines, lawnmower, loops) and **record bags with simulator ground-truth pose.**
3. Run VIO **offline** on the bags, so every configuration is tested on the exact same flight.
4. **Experiment matrix.** Change one factor at a time:

| Factor | Values to test |
|---|---|
| Distance | 1, 5, 10, 20 km |
| Altitude | 50, 100, 300 m |
| Speed | 5, 15, 30 m/s |
| IMU quality | Consumer MEMS (use real Allan-variance numbers) vs. better grade |
| Camera | 20 / 30 / 60 fps; 640×480 vs 1280×720; mono vs stereo |
| Terrain texture | Rich texture, farmland, forest, water/snow |
| Flight pattern | Straight constant velocity vs. maneuvering |

5. **Things to watch closely (these will be real findings):**
   - **Monocular scale drift in straight, constant-speed flight.** Fixed-wing drones flying straight give the IMU little acceleration, so scale becomes hard to estimate.
   - **Stereo degenerates at altitude.** The stereo baseline is tiny compared to 100+ m altitude, so stereo behaves like mono.
   - **Textureless terrain** (water, snow, uniform fields) → tracking loss.
   - Add a barometer and a downward rangefinder/altitude prior and measure how much they help. They're cheap sensors.
6. Deliverable: **drift curves** (error vs distance) for each factor, and a "worst realistic case" drift number.

### Phase C: closed loop, VIO flying the drone (week 4)
1. Feed VIO into PX4's EKF2 through `/fmu/in/vehicle_visual_odometry` (set `EKF2_EV_CTRL`, and disable GPS fusion or use failure injection: enable `SYS_FAILURE_EN`, then `failure gps off`).
2. Fly missions with GPS cut mid-flight. Measure:
   - Does the drone stay stable and keep flying the mission?
   - Final position error vs. where it believes it is.
   - What happens when VIO fails (failsafe behavior).
3. Deliverable: a video plus numbers ("GPS cut at 2 km, flew 10 km more, ended X m off").

### Phase D: simulated absolute corrections (week 4–5) ⭐
**Before the ML model exists,** inject simulated map-matching fixes: noisy ground-truth positions arriving every N seconds with error σ and an outlier rate. Sweep:
- Interval: 1, 5, 10, 30 s
- Accuracy σ: 5, 15, 30, 50 m
- Outlier rate: 0, 5, 20 %

This shows **exactly what the model needs to achieve** (e.g. "a fix every 10 s with σ < 20 m and < 5 % outliers keeps error under 25 m indefinitely"). It's the model's spec, and a strong argument with customers.

### Phase E: real model in the loop (weeks 6–8)
1. Build terrain: either Unreal/Isaac + Cesium over Romanian areas, or a cheaper first step of **draping orthophotos over a DEM as a Gazebo heightmap**.
2. Use **different imagery for the simulated world and for the onboard reference map** (e.g. different years or seasons), so the test isn't cheating.
3. Replace the simulated fixes from Phase D with the real model's output. Measure the same metrics.
4. Move to hardware-in-the-loop: run the model on the Jetson and the simulator on the PC.
5. Deliverable: **demo: "20 km with GPS off, final error X m"** plus Jetson latency numbers.

---

## 3. Model options for map-matching (fine-tuned to fit the Orin Nano Super, 8 GB)

### How the pipeline splits
1. **Coarse retrieval ("which satellite tile am I over?")**: a global image descriptor compared against a pre-computed database of satellite tile descriptors. Needed at start-up and after getting lost. With a VIO prior, search only nearby tiles.
2. **Fine alignment ("exactly where in that tile?")**: match local features between the camera frame and the satellite crop → homography → position (and heading).

Use the drone's sensors to simplify the ML problem: **rotate the image to north with the IMU/compass heading and scale it with barometric altitude** before matching. The model then only handles appearance changes, not rotation and scale too.

The Orin Nano Super only needs to deliver **~1–5 absolute fixes per second.** VIO handles everything in between, so latency of a few hundred ms is fine.

### Option A: coarse retrieval models
| Model | Size | License | Notes |
|---|---|---|---|
| **DINOv2 ViT-S/14** backbone + aggregation head (**SALAD** or **BoQ**) | ~22M params | Apache 2.0 (DINOv2) | **Recommended.** Strong pretrained features, robust to appearance change; fine-tune the last blocks or use LoRA. FP16 TensorRT fits easily |
| **AnyLoc** (DINOv2 + VLAD) | ViT-S–B | Check repo | Zero-shot baseline, no training needed. Good first benchmark |
| **DINOv3 ViT-S** | ~21M | Meta custom license; **check commercial terms** | Newer, stronger features. Includes a satellite-trained variant (large models) worth testing |
| **MixVPR / EigenPlaces / CosPlace** (ResNet-50) | ~25M | MIT-style (check each) | CNNs: fast and INT8-friendly on TensorRT |
| **Sample4Geo** (ConvNeXt) | ~28M+ | Check repo | Built for drone↔satellite cross-view (University-1652, SUES-200) |

### Option B: fine alignment (local feature matching)
| Model | Speed on Jetson | License | Notes |
|---|---|---|---|
| **XFeat + LighterGlue** | Very fast | Apache 2.0 | **Recommended to start.** Designed for edge devices, commercial-friendly |
| **ALIKED + LightGlue** | Fast | Check (BSD-style) | Stronger matches than XFeat, still real-time-ish. ONNX/TensorRT ports exist |
| **SuperPoint + LightGlue / SuperGlue** | Fast | ⚠️ **SuperPoint/SuperGlue weights are non-commercial** | Fine for research and benchmarks, **not** for a product unless you retrain or license |
| **EfficientLoFTR / LoFTR** | Medium | Apache 2.0 | Dense, detector-free; better on low-texture farmland. Heavier |
| **RoMa** | Too slow onboard | MIT | Very robust. **Use offline as a teacher**: generate pseudo-labels and distill into a smaller model |
| **MASt3R / DUSt3R** | Too heavy | ⚠️ CC BY-NC (non-commercial) | Research reference only |

### Recommended starting combo
1. **Retrieval:** DINOv2 ViT-S/14 + SALAD (or BoQ) head, fine-tuned on UAV↔satellite pairs.
2. **Fine alignment:** XFeat + LighterGlue. Upgrade to ALIKED + LightGlue or EfficientLoFTR if farmland/forest accuracy is poor.
3. **Teacher:** RoMa offline, to label hard pairs and distill.
4. **Deployment:** ONNX → TensorRT FP16; INT8 later with a calibration set from Romanian imagery.

### Fine-tuning data & augmentation
- **Training pairs:** UAV-VisLoc, VPAIR, ALTO, University-1652, SUES-200, plus your own simulator renders over Romanian orthophotos (unlimited pairs with perfect labels).
- **Augmentations:** season and color shifts, haze/fog, shadows, blur, small residual rotations and scale errors (as if heading or altitude were slightly wrong), and different imagery dates between query and reference.
- **Hard negatives:** visually similar but distant tiles (repeating fields, forests).
- **Evaluation:** recall@1/@5 within 25 m (retrieval), median position error in meters (alignment), latency on the Jetson.

### Jetson budget (8 GB shared CPU/GPU memory)
- VIO (OpenVINS on CPU or cuVSLAM on GPU) + retrieval model + matcher + map tiles must fit together. Keep models at ViT-S / ResNet-50 size and **FP16 at minimum.**
- Store the satellite tile descriptors for the mission area precomputed on the NVMe; load only tiles near the VIO estimate.
- Measure with `tegrastats` and `trtexec` from the first Jetson test.

---

## 4. 8-week timeline

| Week | You (ML) | Partner (aero) |
|---|---|---|
| 1 | Ubuntu, ROS 2, OpenVINS on EuRoC + evo (Phase A) | PX4 SITL + Gazebo + ROS 2 bridge |
| 2–3 | Gazebo drift experiment matrix (Phase B); download UAV↔satellite datasets | Fixed-wing/VTOL sim model, missions, realistic IMU noise |
| 4 | Simulated absolute fixes (Phase D) → model spec; AnyLoc zero-shot baseline | Closed loop with EKF2 + GPS failure (Phase C) |
| 5–6 | Fine-tune DINOv2-S + SALAD; XFeat + LighterGlue alignment | Build Romanian terrain (Cesium or Gazebo heightmap); pick test airframe |
| 7 | TensorRT export, Jetson latency tests | Hardware-in-the-loop setup |
| 8 | Model in the loop (Phase E) | Demo flight in sim, video + numbers |

**Week 8 deliverable:** a demo video plus a one-page results sheet (drift with VIO only vs VIO + map-matching, Jetson latency). Use it in outreach replies and grant applications.

---

## Licensing checklist (before anything ships)
- [ ] No SuperPoint/SuperGlue weights in the product (non-commercial).
- [ ] No MASt3R/DUSt3R (non-commercial).
- [ ] DINOv3 license reviewed if used.
- [ ] ORB-SLAM3 is GPLv3: avoid in closed-source product code.
- [ ] Satellite imagery terms allow training and onboard use.
