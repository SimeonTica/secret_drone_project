# Person Detection: Architecture and Technical Guide

Written 2026-10-31. Technical companion to `Person_Detection_Plan.md` (requirements, milestones D0–D9, metrics). This file explains **how** the detection system works: the concepts, the candidate models, tiling, and the pipelines.

Model details are from the papers/repos as remembered; check specifics (layer counts, bin counts, resolutions, licences) against the official repos. Model choices here are a **shortlist to test**, not final: the decision comes from the bake-off (section 6).

## Contents
1. What happens during a mission
2. Core concepts: features, queries, attention
3. Detector anatomy and the small-object problem
4. YOLO-style vs DETR-style detectors
5. The candidate models: D-FINE, DEIM, RF-DETR
6. How to choose the model
7. Sizing numbers: pixels per person, speed budget
8. Tiling
9. System components: geolocation, confirmation, thermal, alerts
10. Pipelines: training, evaluation, inference, deployment
11. Code structure
12. Experiment loop
13. Risks and fallbacks

---

## 1. What happens during a mission

```
 Rescuer draws a search area on a map
        │
        ▼
 Drone flies a lawnmower pattern over the area (autonomous)
        │
        ▼
 Cameras take frames  ──►  [A] Tiling  ──►  [B] Detector  ──►  candidate boxes
 (visible + thermal)                                              │
                                                                  ▼
                                    [C] Geolocation: box → coordinates on the ground
                                                                  │
                                                                  ▼
                                    [D] Confirmation: same spot seen in several frames
                                        and/or by both cameras?
                                                                  │
                                                                  ▼
                                    [E] Alert: crop + map pin + confidence
                                        ├─ link up   → sent to rescuer now
                                        └─ link down → queued, sent on reconnect
                                                                  │
                                                                  ▼
                                    Rescuer confirms or rejects → team / supply drop
```

Everything from cameras to alert runs **onboard** (Jetson). Only alerts travel over the radio link, which is what lets the search continue when the link drops. The drone never decides alone: a rescuer confirms.

---

## 2. Core concepts: features, queries, attention

### 2.1 Features: what the network "sees" at each place
Raw pixels are just colours. The **backbone** transforms the image into **features**: at each position, a vector of numbers describing what's there.

For a 640×640 tile, a feature map might be:
```
80 × 80 × 256
│    │    └── 256 numbers per position = the feature vector ("description")
└────┴─────── grid of positions (each covers an 8×8-pixel patch, plus some surroundings)
```

- The numbers are **learned**, not designed. Early layers capture edges/colours/textures; middle layers capture parts and patterns (a shoulder-like curve, snow, a trunk); deep layers capture concepts ("person-like", "canopy", "rock").
- A feature vector is a **fingerprint of a region**: similar-looking regions get similar vectors.
- Feature maps come at several **strides** (how much the grid is shrunk): stride 8 = fine detail, small context (good for tiny objects); stride 32 = coarse, large context ("this is a slope").
- **Tokens** (Vision Transformers, e.g. DINOv2) are the same idea: the image is cut into patches; each patch becomes one feature vector.

### 2.2 Queries: object slots
A DETR-style detector has a fixed number of **queries** (e.g. 300). Each query is also a vector, but it represents a **candidate object**, not a place. Each ends up outputting one box + score, or "nothing".

Analogy: 300 detectives. Each starts with a rough guess of where to look (initial box), **looks at the image** (reads features), **talks to the others** (so two don't report the same person), and after a few rounds reports "person at this box, 87%" or "nothing".

Inside each decoder layer:
1. **Self-attention (query ↔ query):** queries exchange information; duplicates back off. This is why DETRs need no NMS.
2. **Cross-attention (query → features):** each query gathers information from the feature maps. *Feature = the answer, query = the question.*
3. **Update + heads:** the query vector absorbs what it gathered; small heads read it to output a class score and a box correction.

Where queries come from:
- **Original DETR:** 300 learned vectors, same for every image (slow to train).
- **RT-DETR / D-FINE / RF-DETR:** **query selection**: score all feature positions, turn the top-K into queries (with that position's feature and a box guess). Detectives start at the most suspicious spots.

```
 FEATURES: grid of vectors, one per region       "what's here?"
     │ query selection (top-K most promising regions)
     ▼
 QUERIES: K vectors, one per potential object    "is there an object, and exactly where?"
     │ decoder layers: read features, coordinate, refine boxes
     ▼
 OUTPUT: K × (box, score) → keep score > threshold
```

### 2.3 How a query "asks": standard attention (dot product)
Used in query↔query self-attention, ViT backbones, and RT-DETR/D-FINE's coarse-map encoder.

```
q   = W_Q · query            "what I'm looking for"
k_i = W_K · feature_i        "what I contain"
v_i = W_V · feature_i        "what I hand over"

score_i = (q · k_i) / √d     scaled dot product (d = vector size)
w_i     = softmax(score)_i   weights sum to 1
answer  = Σ w_i · v_i        weighted average of values
```

- W_Q, W_K, W_V are learned: the model learns what to look for and how to advertise content.
- **vs cosine similarity:** cosine divides by both vector lengths; standard attention only divides by the constant √d, so vector length matters too. (Some models use normalised/cosine attention, but scaled dot product is standard.)
- Problem for cross-attention: every query compares with **every** position (e.g. 6,400 on an 80×80 map, × scales × queries): expensive and slow to learn where to look.

### 2.4 Deformable attention: the query predicts where to look
Used for query → feature cross-attention in D-FINE, DEIM and RF-DETR. **No keys, no comparison with features.**

Each query has a **reference point** (centre of its current box). Simplified to one head, one map, 4 points:

1. **Predict offsets** with a learned linear layer: `W_off · query` → 8 numbers = 4 pairs (dx, dy), e.g. `[-1.5, 0.0, 1.2, 0.3, 0.0, -2.0, 0.4, 1.8]`. This is the same kind of operation as regressing a box width from a vector; the numbers are just read as displacements (scaled by box size).
2. **Add to the reference point** (40, 30) → sampling points (38.5, 30.0), (41.2, 30.3), (40.0, 28.0), (40.4, 31.8).

   ```
           38   39   40   41   42
     28    .    .    3    .    .
     29    .    .    .    .    .
     30    .   1     R   2     .        R = reference point
     31    .    .    .    .    .        1–4 = sampling points
     32    .    .    4    .    .
   ```
3. **Read features there.** Points fall between cells, so features are blended from the 4 nearest cells (**bilinear interpolation**).
4. **Weigh and combine.** A second linear layer on the query gives importance weights (softmax, e.g. `[0.1, 0.2, 0.6, 0.1]`); `answer = Σ weight_p · W_V · feature(p)`.

How good offsets are learned: W_off starts random. Gradients from the final loss flow back **through the bilinear interpolation into the offsets** ("if this point were 0.3 cells lower, the loss would drop"), so W_off improves. Learned patterns: small box → look close; long thin box (person lying) → look along its length; look just outside the box to compare with background.

Across decoder layers the query changes (it absorbed what it saw), so the same W_off gives **new** offsets: sampling closes in on the object. Real models use several heads (e.g. 8) × several scales (e.g. 3) × several points (e.g. 4) ≈ 96 points per query: still far fewer than thousands of comparisons, which is what makes fine stride-8 maps affordable (good for tiny objects).

Limitation: a query only sees around its reference point. If query selection starts no query near a tiny person, nobody finds them.

| | Standard attention | Deformable attention |
|---|---|---|
| Decides what to read by | **Comparing** query with every feature (scaled dot product after learned projections) | **Predicting** a few sampling points + weights from the query alone |
| Cost | Every query × every position | Every query × a few points |
| Used for | Query↔query, ViT backbones, coarse encoder | Query → feature cross-attention |

### 2.5 How does it "know" the features contain the right information?
**It doesn't.** Nothing verifies anything explicitly.

- **Training:** the whole network is trained end to end from one signal, the loss on the final output. Gradients update everything at once: heads, query updates, offsets, weights, **and the backbone**. Features are shaped to contain what queries need; queries learn to look where features are informative. They co-adapt (like a librarian and a reader who learned each other's habits).
- **Inference:** weights are frozen. Content influences the process indirectly: what a query reads updates it → next layer predicts new offsets → final class head outputs a confidence. **The confidence score is the only verdict**, and it's learned correlation ("features like these were people in training"), not verification.

When it fails, it's because the features lack the right information:

| Situation | Result | Fix in this plan |
|---|---|---|
| Person too small after shrinking | Signal drowned in background → missed | Tiling |
| Unfamiliar appearance (lying in snow) | Low confidence → missed | Train on rescue data, augmentations |
| Person-shaped warm rock | High confidence → false alarm | Hard negatives; confirmation step |
| No query starts near the person | Nobody looks → missed | Tiling (stronger signal for query selection) |

Real verification happens **outside** the model: confirmation across frames and cameras, and the rescuer.

---

## 3. Detector anatomy and the small-object problem

```
 image ──► BACKBONE ──► NECK ──► HEAD ──► boxes + scores
           (features)   (mix       (predict
                        scales)    objects)
```
- **Backbone:** CNN or Vision Transformer → feature maps.
- **Neck:** combines scales so fine maps get context (FPN-style).
- **Head:** features/queries → class + box.

**Why small objects are hard:** a 14-px person at stride 8 covers < 2 feature cells; at stride 16, < 1. Their features are mostly background. Three levers:
1. Keep high-resolution (small-stride) features.
2. **Make the person bigger in pixels** (tiling / higher resolution): the strongest lever.
3. Train on many small examples.

---

## 4. YOLO-style vs DETR-style detectors

**YOLO-style (dense):** predicts a box at every feature cell (thousands), then **NMS** (non-maximum suppression) deletes overlapping duplicates using a hand-set overlap threshold. NMS can delete real people standing close together and is an extra deployment step.

**DETR-style (set prediction):** fixed set of queries; **Hungarian matching** in training assigns each real object to exactly one query (best one-to-one assignment); matched queries learn "person + box", the rest learn "nothing". Result: no duplicates → **no NMS**; output is final.

Original DETR (2020) weaknesses: very slow training, poor small objects (attention on one coarse map). The models below fix exactly those.

Shared building blocks of modern DETRs:
- **Iterative refinement:** several decoder layers, each correcting the previous boxes.
- **Auxiliary losses:** every decoder layer is trained to output, so layers can be **dropped at inference** for speed.
- **Denoising training** (RT-DETR family): extra training queries made from noisy real boxes; the model learns to fix them; speeds up training; off at inference.

Lineage:
```
DETR (2020) ─► Deformable DETR (2020) ─► RT-DETR (2023) ─► D-FINE (2024) ─► DEIM (2025) ─► DEIMv2 (2025)
                       │
                       └──► LW-DETR ──► RF-DETR (2025, + DINOv2 backbone)
```
- **Deformable DETR:** deformable multi-scale attention (section 2.4) → affordable fine maps, faster training.
- **RT-DETR:** real-time DETR: efficient hybrid encoder + quality-aware query selection.

---

## 5. The candidate models

### 5.1 D-FINE (Apache-2.0)
**One line:** RT-DETR's architecture, with boxes predicted as **probability distributions over edge positions** refined by every decoder layer, plus self-distillation from the last layer to earlier ones.

```
 tile (640×640)
   ▼
 HGNetv2 backbone (CNN) ──► feature maps at stride 8, 16, 32   (80×80, 40×40, 20×20)
   ▼
 Hybrid encoder
   ├─ AIFI: transformer attention on stride-32 map only (global context, cheap)
   └─ CCFF: CNN fusion across scales (top-down + bottom-up)
   ▼
 Query selection: score all encoder tokens, keep top-K (e.g. 300) → initial boxes + query features
   ▼
 Decoder layers: self-attention + deformable cross-attention + FDR box refinement
   ▼
 Output: K × (class score, box)
```

1. **Backbone HGNetv2:** efficient CNN (Baidu PaddlePaddle family), bigger variants for N/S/M/L/X. The **stride-8 map (80×80 at 640)** matters most here: a 14-px person covers ~2 cells.
2. **Hybrid encoder:** attention only on the coarsest map (global context, cheap); CNN neck passes context down to fine maps.
3. **Query selection:** top-scoring encoder positions become starting queries with initial boxes.
4. **FDR (Fine-grained Distribution Refinement):** the key idea.
   - First layer predicts an initial box.
   - Box = 4 **edge distances** (left, top, right, bottom) from a reference point.
   - Each edge = a **probability distribution over bins** of possible offsets; bins are **non-uniform** (dense near zero for fine corrections, sparse far out for big ones).
   - Edge offset = weighted average of bins under the distribution, scaled by box size.
   - Each later layer refines the distribution by adding corrections to the previous layer's logits.
   - Benefits: **precise boxes** (1–2 px matters on a 14-px person) and **free uncertainty** (sharp distribution = confident edge; usable as a quality signal for alerts/geolocation).
5. **GO-LSD (training only):** last layer's distributions are soft targets for earlier layers (KL-style distillation), with matches collected across all layers. No inference cost; earlier layers become good enough to drop layers for speed.

**Losses:** varifocal-style classification (target tied to IoU), L1 + GIoU boxes, FGL (loss on edge distributions, IoU-weighted), distillation loss, plus denoising queries.

**For us:** ✅ finest native resolution (stride 8), precise boxes + uncertainty, Apache-2.0, TensorRT export documented. ⚠️ plain training converges slowly (DEIM fixes it); CNN backbone may transfer to aerial views less well than DINOv2 (needs more data).

### 5.2 DEIM (Apache-2.0)
**Not an architecture: a training method** applied to D-FINE (and RT-DETR). "DEIM-D-FINE-S" = the D-FINE-S architecture trained the DEIM way. Identical at inference (speed, export).

**Problem:** one-to-one matching gives very few positive training signals (an image with 2 people trains 2 of 300 queries as positive) → slow training. Our data is the worst case: most tiles have 0–1 person. Earlier fixes (one-to-many matching via extra branches/query groups) add complexity and cost.

**Fix 1: Dense O2O.** Keep one-to-one matching but **put more objects per training image**: **mosaic** (4 images stitched → ~4× objects) and **MixUp** (two images blended). More positives per step, no architecture change. Switched off in the final epochs so training ends on realistic images.

**Fix 2: Matchability-Aware Loss (MAL).** More matches → more low-quality ones (barely overlapping). Varifocal loss handles them poorly (tiny targets, confused confidence). MAL sets each match's target confidence as a smooth function of IoU (IoU raised to a power) and simplifies positive/negative weighting → confidence tracks box quality more consistently.

**Result:** about the same or better accuracy than D-FINE in roughly half the epochs.

**For us:** ✅ directly targets sparse data; faster training on a 4 GB GPU; same deployment as D-FINE. ⚠️ mosaic of tiles keeps person size (good) but creates artificial borders; make sure augmentation is switched off at the end.

**DEIMv2:** swaps in **DINOv3 ViT backbones** with an adapter turning single-scale ViT features into multi-scale, plus ultra-light edge sizes; conceptually close to RF-DETR. **Check licences of the code and the DINOv3 weights.**

### 5.3 RF-DETR (Roboflow; Apache-2.0 for N/S/M/L detection sizes only)
**One line:** a lightweight DETR (LW-DETR lineage) with a **DINOv2 Vision Transformer backbone**, model sizes found by **neural architecture search** over shared weights; optimised to **fine-tune well on new domains**.

```
 tile (multiple of 56, e.g. 560 / 616 / 672)
   ▼
 Cut into ~14×14-px patches → tokens
   ▼
 DINOv2 ViT backbone (windowed + some global attention layers)
   │  features from several intermediate layers
   ▼
 Projector: resamples ViT features into multi-scale maps
   ▼
 Query selection (two-stage: encoder tokens → top-K initial boxes)
   ▼
 Lightweight decoder: self-attention + deformable cross-attention, few layers
   ▼
 Output: queries × (class score, box)
```

1. **Patching:** a 616×616 tile → 44×44 = 1,936 tokens. **A 14-px person ≈ one token**: the main thing to watch.
2. **DINOv2 backbone (key strength):** Meta ViT trained with **self-supervision** on a huge curated image set; general features that transfer to unusual domains (aerial, medical, industrial). **Windowed attention** (most layers attend within local windows, a few global) keeps ~2,000 tokens affordable; hence resolution must be a **multiple of 56**.
3. **Projector:** a ViT gives one grid at one scale; the projector takes features from several layers and resamples them into a few scales. Upsampling helps the decoder but **can't add detail the patches didn't capture** → tiling matters even more.
4. **No heavy encoder:** backbone attention already gives global context.
5. **Query selection + lightweight deformable decoder;** every layer trained to output, so layers can be dropped.
6. **Training: Group DETR:** several groups of queries, each matched one-to-one independently → each object gets one positive per group (effectively one-to-many supervision); only one group kept at inference, so still no NMS. Same problem as DEIM's Dense O2O, different solution. Losses: IoU-aware classification + L1 + GIoU.
7. **Neural architecture search:** one supernet trained while randomly varying resolution, patch size, decoder layers, number of queries, window layout; afterwards the best configurations per speed budget are picked **without retraining** → N/S/M/L. Practical effect: smooth speed/accuracy trade-offs at deployment.
8. **Pretraining:** large detection pretraining (Objects365-scale) then COCO; Roboflow reports **RF100-VL** (100 diverse real-world datasets, incl. aerial) to measure fine-tuning transfer.

**For us:** ✅ best expected transfer with little data; simple fine-tuning (`rfdetr` package); TensorRT benchmarks published; flexible trade-offs. ⚠️ patch ≈ person size (test recall < 20 px; consider smaller/upscaled tiles); resolution multiple of 56 (640 isn't: use 616/672/560); licence split (Atto/Femto/Pico and XL/2XL need a paid Roboflow plan); ~2,000 tokens per tile → watch memory on 4 GB (Small size, mixed precision, small batches).

### 5.4 Side by side
| | **D-FINE** | **DEIM** (on D-FINE) | **RF-DETR** |
|---|---|---|---|
| What it is | Architecture | Training method | Architecture + training |
| Backbone | HGNetv2 (CNN) | Same as D-FINE | DINOv2 (ViT) |
| Finest feature detail | Stride 8 (80×80 at 640) | Same | ~patch size (~14 px), resampled by projector |
| Encoder | Hybrid (coarse attention + CNN fusion) | Same | None |
| Box prediction | Distributions per edge (FDR) | Same | Classic regression, refined per layer |
| Sparse-positives fix | Denoising queries | Dense O2O + MAL | Group DETR |
| Training speed | Slower | ~2× faster than D-FINE | Fast, transfers well |
| Strength for us | Tiny-object detail, precise boxes, uncertainty | Same + better with sparse data | Transfer with little data, flexible sizes |
| Main risk for us | Needs more data for aerial domain | Mosaic artefacts with tiles | Patch ≈ person size; multiple-of-56; licence split |
| Input size | Multiple of 32 (640) | Same | Multiple of 56 (560/616/672) |
| Licence | Apache-2.0 | Apache-2.0 | Apache-2.0 for N/S/M/L only |

### 5.5 Rejected example: Intel/person-detection (Hugging Face)
Ultralytics YOLO26 trained on COCO, filtered to "person", exported to OpenVINO for Intel hardware (metro analytics: crowd counting, fixed cameras). No published metrics; COCO people are eye-level and large, so poor expected recall on tiny top-down people; visible only. Card says MIT, but Ultralytics weights are **AGPL-3.0** (licence risk). OpenVINO targets Intel, not Jetson. Use at most as a zero-shot "general detectors fail" baseline in D3.

---

## 6. How to choose the model

**Step 1: must-have filters:** commercial licence **including weights**; TensorRT export; fine-tunes on 4 GB GPU (S/M, mixed precision); maintained. D-FINE, DEIM and RF-DETR (N/S/M/L) pass.

**Step 2: fair bake-off:** same tiled training data, same location-based test split, same augmentations, similar size and training budget. Measure:

| Metric | Why |
|---|---|
| Recall at fixed false-alarm rate (e.g. ≤5/km²) | Main decision number |
| Recall on people < 20 px | Where models differ most |
| Recall by condition (forest, snow, lying, thermal) | Rescue cases |
| Jetson speed (tiles/s, TensorRT FP16) | Must clear ~8 tiles/s with margin (aim ≥20) |
| Training stability/time | Frequent retraining |

**Step 3: decide:** best recall at fixed false-alarm rate that meets the speed target. Within 1–2 points → pick the simpler one to deploy/maintain. Different winners per camera (e.g. RF-DETR visible, D-FINE thermal) are fine: late fusion doesn't care.

What the bake-off really compares: two architectures (D-FINE vs RF-DETR) and one training method (DEIM vs plain). Run DEIM-D-FINE-S (likely best on tiny people with enough data), RF-DETR-S/M (likely best with scarce data / big domain gap), plain D-FINE-S as a reference. Keep code model-agnostic so swapping costs a config line.

---

## 7. Sizing numbers: pixels per person, speed budget

At **100 m altitude**:

**Visible (4K, 3840×2160, ~70° FOV):** ground width ≈ 2·100·tan(35°) ≈ **140 m** → ~**3.6 cm/px**.
- Person lying (1.7 × 0.5 m): ~**47 × 14 px**.
- Person standing, from above (~0.5 × 0.3 m): ~**14 × 8 px**.

**Thermal (640×512, ~50° FOV):** ground width ≈ **93 m** → ~**15 cm/px**.
- Person lying: ~**12 × 3 px**: nearly invisible. → Thermal search needs **lower altitude (~40–60 m) or a narrower lens**.

**Measured (2026-11-08), size = √(w·h) of the box:** a walking/standing person is ~**0.6 m** from above (NOMAD, 5472 px wide, ~74° FOV: 44 px at 50 m, 32 px at 70 m, 25 px at 90 m). Distance for a target size: `d = 0.6 · image_width / (px · 2·tan(HFOV/2))`. The model finds ~65–70 % of ≥ 40 px people on unseen locations, ~20–29 % at 20–40 px, almost none below 20 px (also hard for humans: see the example sheets).

| Camera | Height for 30 px | for 20 px | Strip width at 30 px | Area/h* |
|---|---|---|---|---|
| 1080p video, ~84° | ~20 m | ~30 m | ~38 m | ~1.1 km² |
| 4K video (3840), ~84° | ~45 m | ~65 m | ~77 m | ~2.2 km² |
| 20 MP 1″ (5472), ~74° | ~75 m | ~110 m | ~110 m | ~3.1 km² |

\* 10 m/s, 20 % overlap. **At a fixed pixel size per person, the strip width (and so search speed) depends only on the number of pixels across the image**, not on height or lens: more megapixels = faster search. Height is then set by the FOV, capped at 120 m by EU/US rules, ≥ 20–30 m above treetops. Practical: 4K camera ~45–60 m over open ground, ~30–40 m above the canopy in forest; 1″ 20 MP ~75–100 m. Prefer full-resolution stills over video if the camera allows (more pixels, less compression). Hidden people look smaller than their distance suggests (NOMAD Forest: 13 px at 50 m under leaves), and no camera fixes that.

**Speed budget:** at 10 m/s, each 4K frame covers ~78 m along track; with 50% overlap → one frame every ~4 s. With ~32 tiles per frame → **~8 tiles/s**. Easy for a Jetson. **SAR doesn't need high FPS**: speed isn't the bottleneck, small targets are. Spend the headroom on resolution, tiling, upscaling, or a larger model.

---

## 8. Tiling

### 8.1 Why
Models are pretrained and run best at ~640×640. **This isn't a hard maximum**: most accept larger inputs, but memory/compute grow fast (especially attention) and accuracy may drop unless trained at that size.

Shrinking a 4K frame to 640 makes everything ~6× smaller: a lying person 47×14 → ~8×2 px; standing 14×8 → ~2×1 px (a dot) → missed.

**Tiling = cut the full-resolution frame into overlapping 640×640 pieces and run the detector on each, without shrinking.** People keep their full pixel size.

**Tiling makes inference slower, not faster** (~32 runs per frame instead of 1). It's done for **accuracy**. Affordable because SAR needs ~8 tiles/s (section 7).

```
No tiling:    [whole 4K frame] → shrink to 640 → person ≈ 2 px  → missed  (1 run, fast)
With tiling:  [4K frame → 32 tiles] → each 640, no shrink → person 14–47 px → found  (32 runs, slower)
```

### 8.2 Slicing
Tile size T, overlap o → step T·(1−o). For T=640, o=0.2: step 512 → 4K frame ≈ 8 × 4 = **32 tiles**. Last row/column snaps to the image edge. Run all tiles as **one batch**.

### 8.3 Model-specific sizes
| Model | Input rule | Tile size |
|---|---|---|
| D-FINE / DEIM | Multiple of 32 | 640 |
| RF-DETR | Multiple of 56 | 616 or 672 |

### 8.4 Upscaled tiles (optional, test in D4)
Cut smaller tiles (e.g. 320×320) and upscale to model size (640): every person becomes **2× bigger in pixels**, covering more feature cells / ViT patches (especially relevant to RF-DETR). Cost: **4× more tiles**. Affordable given the speed headroom.

### 8.5 Merging
- Shift each tile's boxes back to full-frame coordinates.
- **Edge-aware filtering:** if a box touches a tile edge and another tile fully contains that area, drop the edge box.
- **Merge** remaining duplicates with NMS or NMM (non-maximum merging) using **IoS** (intersection over the smaller box): a partial border box has low IoU but high IoS with the full box.
- This reintroduces an NMS-like step even with DETRs, but only at tile borders, with a simple rule.
- **Optional full-frame pass** (whole frame shrunk to tile size) to catch large/close people split by tiles; merge with tile results.

**Implemented (2026-11-05, `pipeline/merge.py`, `merge_mode="edge_aware"`, the default in `detect_frame`):** each box is flagged if it touches an *inner* tile edge (a tile border that is not the frame border, 2 px margin). Duplicates are grouped by IoS ≥ 0.6; within a group a complete box is kept in preference to a cut one even if the cut one scored higher, and the kept box gets the group's highest score (so the threshold sweep never loses the person). A cut box with no complete twin is kept, never dropped: dropping it would turn a missed twin into a missed person. `merge_mode="greedy"` keeps the old score-only rule for comparison (`evaluate --merge greedy`).

### 8.6 Train the way you deploy
Same tile size, scale and preprocessing in training, evaluation and inference. Most "worked in training, not in flight" bugs are mismatches here.

---

## 9. System components

### 9.1 Geolocation: box → ground coordinates
For a detection centred at pixel (u, v):
```
1. ray in camera frame:   d_cam   = K⁻¹ · [u, v, 1]ᵀ        (K = intrinsics, after undistortion)
2. rotate to world:       d_world = R_drone · R_gimbal · R_cam · d_cam
3. march from drone position p along the ray (e.g. 1 m steps) until it goes below the terrain:
      (p + t·d_world).height  ≤  DEM(p + t·d_world).x,y   → refine t
```
- **K:** camera calibration once with a checkerboard (OpenCV).
- **R:** IMU/autopilot attitude + gimbal angles; **timestamps synced** with the camera (otherwise errors in turns).
- **DEM:** Copernicus DEM (free); don't assume flat ground in mountains.
- **Error budget at 100 m:** 1° attitude error ≈ 1.7 m; drone position error adds directly (GPS ~2–5 m; later GPS-free stack); DEM error matters on slopes. Target ≤ 10–20 m.

### 9.2 Confirmation over time
Single-frame detectors produce false alarms (warm rocks, stumps, shadows, animals). A real person stays at the same ground position.

**Simple version: clustering.** Store detections as ground points (+ confidence, time); cluster with **DBSCAN** (radius ~5–10 m, min 2 points); score clusters (frame count, mean confidence, thermal+visible agreement bonus); alert above a threshold chosen from the recall/false-alarm curve. Frame overlap (50%) means each spot is seen 2–3 times per pass. A slowly drifting cluster = moving person; fast-moving = possible animal.

**Better version (later): probability grid** (uses SAR search theory: probability of area, probability of detection):
1. Cells (e.g. 5×5 m), each holding P(person here) as **log-odds** (updates = additions).
2. Each frame: **detection** in a cell → add evidence (weighted by confidence); **no detection where clearly visible** → subtract a little ("looked and didn't see" is evidence), scaled by detection probability for that terrain (lower in forest, higher in the open).
3. Alert when a cell passes a threshold.

Benefits: handles repeats and **negative evidence** (false alarms fade); produces a **map of where and how well we searched** (what coordinators want); **drives autonomy** (revisit uncertain or poorly searched cells instead of a blind lawnmower).

### 9.3 Thermal
- **Sensor:** uncooled microbolometer, long-wave IR (~8–14 µm) = emitted heat. Works in darkness, smoke, through canopy gaps; not through dense canopy, rain or glass.
- **Radiometric** (temperature per pixel) → feed a **fixed temperature range** (e.g. −20 to +40 °C → 0–255) so people look consistent. **Non-radiometric** uses **AGC** (contrast rescaled per frame) → same person looks different by background; if unavoidable, use strong contrast augmentation.
- **Hard cases:** low resolution (fly lower / narrower lens); **thermal crossover** at dawn/dusk (ground ≈ body temperature); sun-heated rocks; insulated clothing (mostly head/hands visible); snow helps (cold, high contrast).

**Fusion levels:**
| Level | How | Needs | When |
|---|---|---|---|
| **Late** (start) | Two detectors; match detections on the ground map | Nothing special | Now |
| Mid | Two backbones; merge feature maps before the head | Aligned visible+thermal pairs | Later, own data |
| Early | Thermal as extra image channel | Precise pixel alignment | Rarely worth it |

**Camera alignment:** cameras a few cm apart viewing ground 100 m away → negligible parallax → one **homography** (calibrated once with a heated checkerboard) maps thermal onto visible pixels. In the confirmation step, clusters seen by both cameras score higher; at night thermal alone with a stricter frame-count rule.

### 9.4 Alerts and human review
- Each alert: 1–3 crops (visible + thermal), map pin, confidence, frame count, time.
- **Link up:** sent to the rescuer's tablet → confirm / reject / unsure.
- **Link down:** queued by score; best sent first on reconnect; crops are a few KB.
- **Rejected alerts → hard-negative training data.**
- Optional: on a high-score alert, pause the search and circle lower for better images.

### 9.5 Privacy (`Red_Lines.md`)
Class "person" only, never identity; keep alert crops + flight logs, delete other footage after the mission (unless kept for training under consent rules); encrypted storage and link.

---

## 10. Pipelines

```
                ┌──────────────── TRAINING ────────────────┐
 datasets ──► tile + label ──► augment ──► model.fit()  ──► weights
                                                              │
                ┌─────────────── EVALUATION ───────────────┐  │
 test frames ──► tile ──► model ──► merge ──► metrics on FULL frames ◄┘
                                                              │
                ┌──────────── DEPLOYMENT ──────────────────┐  │
 weights ──► ONNX ──► TensorRT engine (FP16, fixed batch) ◄───┘
                                                              │
                ┌──────────── INFERENCE (drone) ───────────┐  │
 camera ──► tile ──► engine ──► merge ──► geolocate ──► confirm ──► alert
```

### 10.1 Training pipeline

**Tiling training data:**
```python
def tile_image(img, boxes, tile=640, overlap=0.2):
    step = int(tile * (1 - overlap))
    tiles = []
    for y in range(0, max(img.h - tile, 0) + step, step):
        for x in range(0, max(img.w - tile, 0) + step, step):
            x0, y0 = min(x, img.w - tile), min(y, img.h - tile)   # last tile snaps to edge
            crop = img[y0:y0+tile, x0:x0+tile]
            tile_boxes = []
            for b in boxes:
                clipped = clip_to_tile(b, x0, y0, tile)
                if clipped and visible_fraction(b, clipped) >= 0.5:  # keep if ≥50% inside
                    tile_boxes.append(shift(clipped, -x0, -y0))
            tiles.append((crop, tile_boxes))
    return tiles
```

Decisions:
- **Border-cut boxes:** keep if ≥ ~50% inside; otherwise drop or mark the area "ignore" (don't punish detecting half a person).
- **Empty tiles (~95%+):** keep **all** positive tiles; **sample** empty ones (start ~1–2 empty per positive); **always keep hard negatives** (rocks, logs, animals; later rescuer-rejected false alarms).
- **Offline tiling** (cut once, save) to start; **online** (random tile positions per epoch, people at every position) later.

**Implemented (2026-11-05, `data/tile.py`):** the inference grid (`tile_grid`, 640 px, overlap 0.2), boxes kept if ≥ 50 % visible (clipped), smaller slivers **painted over with the tile's mean colour** so the model is never punished for seeing an unlabelled half-person, 1.5 empty tiles per positive tile sampled deterministically per frame. Train and val only; test stays full frames. KIOS: 16,902 train / 2,056 val tiles.

**Augmentation actually used (DEIM config `configs/deim/deim_dfine_s_kios.yml`):** photometric distortion, zoom-out limited to 1.5× (DEIM default 4× would shrink 12-px people to ~3 px), IoU crop (zooms in), horizontal flip, MixUp in the early epochs, multi-scale 480–800 until the last stage. **Mosaic is off**: it resizes four tiles into one and halves every person; dense tiles already give DEIM's "more positives per image". Rotations / vertical flips from the table are not in yet.

**Augmentations (on tiles):**
| Augmentation | Why |
|---|---|
| Rotation (90° steps + arbitrary), flips | No "up" from above |
| Scale jitter ±30–40% | Simulates 60–120 m altitude |
| Brightness/contrast/colour | Sun, shade, overcast, snow glare |
| Blur, noise, JPEG | Motion, focus, video streams |
| Mosaic / MixUp (DEIM) | More people per image; off in final epochs |
| Copy-paste people (later) | Rare cases (snow, forest) |

**Training loop:** use each model's own training code (D-FINE/DEIM repos, `rfdetr` package), wrapped so each takes **the same tiled COCO-format dataset**. Start from COCO-pretrained weights. On 4 GB: S size, mixed precision, batch 2–8, gradient accumulation if needed.

### 10.2 Evaluation pipeline
**Evaluate on full frames, not tiles** (tile metrics double-count border people, hide merge errors, and FA/km² is defined per frame).
```python
for frame, gt_boxes, meta in test_set:
    dets = detect_frame(frame, model, tile, overlap)   # same function as on the drone
    matches = match(dets, gt_boxes, iou_thr=0.3)       # lower IoU for tiny objects
    record(matches, meta)                               # altitude, size, condition
report(recall_at_fa_per_km2, recall_by_size, recall_by_condition, AP)
```
- **Lower IoU threshold (~0.3)** or match by **ground centre distance** (e.g. ≤ 1 m): a 2-px error kills IoU on a 14-px person but the detection is still useful.
- **FA/km²** = total false alarms ÷ total ground area (frame area from altitude + FOV).
- **Sweep the confidence threshold** → curve → read recall at FA ≤ 5/km².
- **Split by location/flight**; never train on the test split.
- **Visual report:** grid of hits (green), misses (red), false alarms (orange).

**Implemented (2026-11-05):** `eval/evaluate.py` (greedy matching by score at IoU ≥ 0.3, one pass gives the whole threshold sweep; recall at 0.1 / 0.5 / 1 / 2 false alarms **per frame** until datasets carry altitude for FA/km²; recall by size and group; AP@0.3 and AP@0.5; s/frame) and `eval/report.py` (`report.html`: misses smallest first with any sub-threshold detection nearby, false alarms most confident first, sample of hits, worst full frames). Commands in the README.

### 10.3 Inference pipeline (drone)
```python
def detect_frame(frame, engine, tile, overlap, scale=1.0):
    tiles, offsets = make_tiles(frame, tile_src=int(tile/scale), overlap=overlap)
    tiles = [resize(t, tile) for t in tiles] if scale != 1.0 else tiles
    batch = preprocess(tiles)                    # normalise exactly as in training
    raw = engine.infer(batch)                    # one call, all tiles at once
    dets = []
    for (ox, oy), out in zip(offsets, raw):
        for box, score in out:
            if score >= DET_THR:                 # LOW threshold, e.g. 0.2–0.3
                dets.append((unscale_and_shift(box, scale, ox, oy), score))
    return merge(dets)                            # edge-aware + NMS/NMM with IoS
```
- **Batch** all tiles; the TensorRT engine has a fixed batch (16/32); pad the last batch.
- **Low detector threshold (0.2–0.3):** a missed person can't be recovered later; a weak candidate can be filtered by confirmation.
- After merging: geolocate → confirmation → alert queue (all model-agnostic).
- **Run stages in parallel:**
  ```
  thread 1: capture frames + attach drone pose/time
  thread 2: tile + batch inference (GPU)
  thread 3: geolocate + confirmation grid + alerts (CPU)
  ```

### 10.4 Deployment pipeline
```
PyTorch weights ──► ONNX (fixed input: batch × 3 × tile × tile)
               ──► TensorRT builder (trtexec) ON THE JETSON (engines are device-specific)
                    ├─ FP16 (default; ~2× faster than FP32, negligible accuracy loss)
                    └─ INT8 (later: calibrate with ~500 real aerial tiles, then re-evaluate;
                             small-object recall is often the first casualty)
               ──► .engine loaded by the inference pipeline
```
- Check that `grid_sample` (deformable attention) exports cleanly for the chosen model version.
- Preprocessing (resize, normalise) on the GPU.
- **Verify:** evaluation with the TensorRT engine must match PyTorch within ~1 point (mismatch is usually preprocessing).
- Hardware note: Orin Nano has no DLA; Orin NX has 1–2 DLAs (e.g. thermal model on DLA, visible on GPU).

---

## 11. Code structure (model-agnostic)

```
detection/
├── data/
│   ├── convert.py        # each dataset → COCO JSON, one class "person", + metadata
│   ├── split.py          # split by location/flight
│   └── tile.py           # offline tiling + empty/hard-negative sampling
├── models/
│   ├── base.py           # Detector interface
│   ├── dfine.py          # adapter for D-FINE / DEIM
│   └── rfdetr.py         # adapter for RF-DETR
├── pipeline/
│   ├── tiler.py          # make_tiles, offsets, optional upscaling
│   ├── merge.py          # edge-aware filtering + NMS/NMM with IoS
│   ├── detect.py         # detect_frame(): used by eval AND drone
│   ├── geolocate.py      # pixel → ray → DEM
│   └── confirm.py        # clustering → later probability grid
├── eval/
│   ├── evaluate.py       # full-frame metrics, FA/km², by size/condition
│   └── report.py         # visual grid: hits / misses / false alarms
├── deploy/
│   ├── export_onnx.py
│   └── build_trt.py
└── configs/              # one YAML per experiment: model, tile, overlap, scale, thresholds
```

Key interface:
```python
class Detector:
    input_size: int                      # 640 for D-FINE, 616/672 for RF-DETR
    def predict(self, tiles: Tensor) -> list[tuple[Tensor, Tensor]]:  # boxes (xyxy, tile px), scores
        ...
```
Tiling, merging, evaluation and geolocation only talk to this interface; swapping models = one config line.

---

## 12. Experiment loop (D3–D4)

```
1. configs/dfine_s_640.yaml      ──► train ──► evaluate ──► row in results table
2. configs/rfdetr_s_616.yaml     ──► train ──► evaluate ──► row
3. same + overlap 0.3            ──► ...
4. same + upscaled tiles (2×)    ──► ...
5. same + hard negatives         ──► ...
```
Each row: recall at ≤5 FA/km², recall < 20 px, recall by condition, tiles/s. **Change one thing at a time.** ~10 rows → decide model, tile size and tricks. The ablation table doubles as grant material.

---

## 13. Risks and fallbacks

| Risk | Signs | Fallback |
|---|---|---|
| Too little rescue-like training data | Low recall on lying/forest/snow | Synthetic data (pasted people, simulator renders); record own data with volunteers |
| Thermal resolution too low | Poor thermal recall above 60 m | Fly thermal lower; narrower lens; visible by day |
| Too many false alarms | > 10/km² after confirmation | More hard negatives; require thermal+visible agreement by day; stricter frame count |
| Dataset licences block commercial use | Best data academic-only | Research/benchmark only; product model on permissive + own data |
| Geolocation error too large | > 20 m | Better attitude sensor/calibration/time sync; circle lower before alerting |
| Jetson too slow | < 8 tiles/s | Smaller model; INT8; fewer tiles (lower altitude / narrower strip) |
| PyTorch vs TensorRT mismatch | Eval differs > 1 point | Check preprocessing, export ops (`grid_sample`), precision |
