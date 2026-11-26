# Graph Report - Drone_Secret_Project  (2026-11-25)

## Corpus Check
- 146 files · ~127,024 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 14 file(s) not represented in the graph (top: .geojson 7, .patch 4, (none) 2)

## Summary
- 1724 nodes · 3887 edges · 99 communities (81 shown, 18 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 131 edges (avg confidence: 0.85)
- Token cost: 307,058 input · 0 output

## Community Hubs (Navigation)
- PV Labelling Scripts
- KIOS Training Config
- PV Training Config
- Detector Interface
- Sentinel-2 Fetching
- PV Fault Classifier
- Satellite Zone Anomalies
- Hail Evaluation Scripts
- Solar Outreach and Review
- Tiling and Upscaling
- Synthetic PV Faults
- Whole-Field Drop Test
- All-Data Low-LR Config
- Detection Evaluation
- Farming Data Sources
- Annotation Schema
- v4 16-Epoch Config
- Crop Stage and Cause
- Image Augmentation
- All-Data GPU Config
- Modal Training Jobs
- Detection Dependencies and Cameras
- PV Eval and Hard Mining
- v6 Fresh Config
- v6 Fine-Tune Config
- PV Pseudo-Labels
- Base 640 Config
- Train/Val Split
- PV 5-Epoch Config
- Detection Report
- Satellite Report
- PV Reduced Config
- Detector Architecture
- Solar Market
- Review Tasks and Samples
- v5 Small Config
- GPS Failure Modes
- Laptop Simulation
- All-Data Config
- WiSARD Converter
- Civilian GPS-Free Market
- Navigation Roadmap
- SARD Converter
- Cross-Camera Check
- Whole-System Eval
- Crop Re-Look Scoring
- Frame Tiler
- LinkedIn Outreach
- Temporal Alerts
- Rescue Datasets
- KIOS 32-Epoch Config
- COCO Merge
- Per-Person Recall
- Localization Algorithm
- Review Server
- PV Labelling Agents
- WiSARD Cleaning
- Paired Camera Linking
- Vegetation Indices
- Physical Re-Look
- Rescue Leads
- Visible Test Config
- Tile Balancing
- Missed Detections
- Crop Health RGB
- Product Vision
- KIOS Converter
- Weather Check
- MLflow Tracking
- HERIDAL Test Config
- Nature Test Config
- v3 Test Config
- AIResQ Converter
- Tile Dropping
- Detection Milestones
- Financial Plan
- Modal Remote Scoring
- Modal Train Remote
- HERIDAL Converter
- Balanced Test Config
- Geolocation
- Rescue Requirements
- Pod Train Script
- Pod v6 Chain
- Modal Upload Extra
- Modal Upload Weights
- Pod Balanced Test
- Pod Nature Chain
- Pod Test Script
- Epoch Build Script

## God Nodes (most connected - your core abstractions)
1. `README: Autonomous Thermal Search Platform` - 35 edges
2. `Person Detection Plan` - 28 edges
3. `Person Detection: Architecture and Technical Guide` - 28 edges
4. `Detections` - 27 edges
5. `run_field()` - 25 edges
6. `panel_ref()` - 24 edges
7. `panel_temp()` - 22 edges
8. `Grid` - 21 edges
9. `prepare()` - 21 edges
10. `build_vn()` - 21 edges

## Surprising Connections (you probably didn't know these)
- `Own-data labelling (detector pre-labels -> SAM 2.1 -> CVAT / Label Studio)` --semantically_similar_to--> `Pseudo-label review (keep / re-class / reject detector boxes)`  [INFERRED] [semantically similar]
  docs/detection/Person_Detection_Plan.md → .claude/agents/pv-checker.md
- `One alert per object (detection.eval.temporal)` --semantically_similar_to--> `Confirmation over time (DBSCAN clustering, probability grid)`  [INFERRED] [semantically similar]
  README.md → docs/detection/Person_Detection_Technical.md
- `Visible + thermal paired evaluation (detection.eval.paired)` --semantically_similar_to--> `Thermal sensing and fusion levels (late / mid / early)`  [INFERRED] [semantically similar]
  README.md → docs/detection/Person_Detection_Technical.md
- `one()` --indirect_call--> `grid()`  [INFERRED]
  agri/satellite/fetch.py → detection/eval/report.py
- `test_wisard_folder_names()` --uses--> `ConvertWiSARD`  [INFERRED]
  tests/test_convert.py → detection/data/convert.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Satellite crop watch pipeline (Sentinel-2 -> mask -> indices -> tests -> zones -> cause -> outputs)** — docs_agri_satellite_watch_sentinel_2_l2a, docs_agri_satellite_watch_clear_pixel_mask, docs_agri_satellite_watch_vegetation_indices, docs_agri_satellite_watch_crop_stage, docs_agri_satellite_watch_anomaly_tests_a_d, docs_agri_satellite_watch_fielddrop_test_e, docs_agri_satellite_watch_zone_tracking_alerts, docs_agri_satellite_watch_cause_hint, docs_agri_satellite_watch_outputs [EXTRACTED 1.00]
- **Whole-system detection chain (first look, software re-look, thermal check, scored per person)** — docs_detection_person_detection_technical_detect_frame, docs_detection_person_detection_plan_software_relook, docs_detection_person_detection_plan_cross_camera_check, readme_system_eval, readme_per_person_recall [EXTRACTED 1.00]
- **Year-round thermal verticals on one platform (solar, district heating, site security, rescue)** — docs_market_agri_solar_use_cases_solar_inspection_service, docs_market_heating_security_use_cases_district_heating_leaks, docs_market_heating_security_use_cases_site_security_addon, docs_market_heating_security_use_cases_seasonal_calendar, readme_autonomous_thermal_search_platform [EXTRACTED 1.00]
- **GPS-free localization pipeline (retrieve, rerank, align, gate, fuse)** — docs_navigation_localization_algorithm_hybrid_retrieval_reranking, docs_navigation_simulation_and_model_plan_dinov2_salad, docs_navigation_simulation_and_model_plan_xfeat_lighterglue, docs_navigation_implementation_roadmap_five_term_score, docs_navigation_implementation_roadmap_chi_square_gate, docs_navigation_simulation_and_model_plan_px4_ekf2_external_vision [EXTRACTED 1.00]
- **Drift simulation phases A-E** — docs_navigation_simulation_and_model_plan_phase_a_baseline, docs_navigation_simulation_and_model_plan_phase_b_open_loop_drift, docs_navigation_simulation_and_model_plan_phase_c_closed_loop, docs_navigation_simulation_and_model_plan_phase_d_simulated_fixes, docs_navigation_simulation_and_model_plan_phase_e_model_in_loop [EXTRACTED 1.00]
- **PV review page annotation flow** — scripts_pv_review_page_init, scripts_pv_review_page_show, scripts_pv_review_page_renderopts, scripts_pv_review_page_choose, scripts_pv_review_page_saveboxes, scripts_pv_review_page_post, scripts_pv_review_page_answers_api [EXTRACTED 1.00]

## Communities (99 total, 18 thin omitted)

### Community 0 - "PV Labelling Scripts"
Cohesion: 0.05
Nodes (59): ahash(), box_dt(), build_alfaro(), build_brazil(), build_certh(), find(), union(), build_dtu() (+51 more)

### Community 1 - "KIOS Training Config"
Cohesion: 0.04
Nodes (47): mixup_epochs, stop_epoch, ann_file, img_folder, transforms, epoches, flat_epoch, HGNetv2 (+39 more)

### Community 2 - "PV Training Config"
Cohesion: 0.05
Nodes (45): checkpoint_freq, base_size_repeat, mixup_epochs, mixup_prob, stop_epoch, ann_file, img_folder, transforms (+37 more)

### Community 3 - "Detector Interface"
Cohesion: 0.10
Nodes (16): Detections, Detector, detect_frame(), ios(), merge(), touches_inner_edge(), BrightSpotDetector, test_edge_aware_merge_keeps_the_complete_person() (+8 more)

### Community 4 - "Sentinel-2 Fetching"
Cohesion: 0.09
Nodes (18): fetch(), one(), field_windows(), merge_collections(), _read(), scene_key(), area_ha(), Field (+10 more)

### Community 5 - "PV Fault Classifier"
Cohesion: 0.13
Nodes (24): augment(), block(), load(), main(), module_crop(), Net, norm_crop(), build() (+16 more)

### Community 6 - "Satellite Zone Anomalies"
Cohesion: 0.11
Nodes (24): clean(), drop_flag(), elongation(), history_z(), overlap(), Params, Patch, patches() (+16 more)

### Community 7 - "Hail Evaluation Scripts"
Cohesion: 0.09
Nodes (16): load_cached(), past_series(), series(), load_fields(), neighbour_test(), Obs, prepare(), change_across() (+8 more)

### Community 8 - "Solar Outreach and Review"
Cohesion: 0.09
Nodes (33): DroneFlight Romania, Calendar termografie AI (PV roadmap Gantt), Defect type + severity (dT) classifier, Final detector validated on Romanian data (May 2027), PV defect detector v1 (done 16 Oct - 17 Nov 2026), PV detector v2 (corrected labels), Full automatic report (GPS + row/column, EUR loss), Pilot flights 15 Mar - 30 Apr 2027 (+25 more)

### Community 9 - "Tiling and Upscaling"
Cohesion: 0.10
Nodes (19): clip_box(), main(), tile_coco_dataset(), work(), tile_frame(), person_px_from_altitude(), person_px_from_labels(), tile_src_for() (+11 more)

### Community 10 - "Synthetic PV Faults"
Cohesion: 0.15
Nodes (17): main(), bbox(), export(), local_median(), main(), merge(), poly_mask(), render() (+9 more)

### Community 11 - "Whole-Field Drop Test"
Cohesion: 0.15
Nodes (23): _confirmed(), DropParams, field_entry(), group_of(), history_drop(), _km(), neighbour_drop(), _pairs() (+15 more)

### Community 12 - "All-Data Low-LR Config"
Cohesion: 0.06
Nodes (33): base_size_repeat, mixup_epochs, mixup_prob, stop_epoch, transforms, epoches, flat_epoch, __include__ (+25 more)

### Community 13 - "Detection Evaluation"
Cohesion: 0.11
Nodes (19): average_precision(), evaluate(), main(), match(), operating_points(), print_summary(), _recall_by(), save() (+11 more)

### Community 14 - "Farming Data Sources"
Cohesion: 0.11
Nodes (30): rasterio>=1.4 (satellite crop watch dependency), Multispectral drone datasets for crop-health training, Botrytis vineyard dataset, Tomiño, Caroppo et al. 2026 dataset survey (Remote Sensing 18:659), EscaYard dataset (Vélez et al. 2024, CC BY 4.0), GD-RGBMS-DB rice grain discoloration (Mavic 3M), First drone model: index + anomaly, no training, DJI Mavic 3M bands (G 560, R 650, RE 730, NIR 860 nm + 20 MP RGB) (+22 more)

### Community 15 - "Annotation Schema"
Cohesion: 0.09
Nodes (11): Annotation, Category, ConvertAiresqBenchmark, ConvertDataset, ConvertNomad, Image, main(), _contrast() (+3 more)

### Community 16 - "v4 16-Epoch Config"
Cohesion: 0.07
Nodes (30): checkpoint_freq, mixup_epochs, mixup_prob, stop_epoch, ann_file, transforms, epoches, flat_epoch (+22 more)

### Community 17 - "Crop Stage and Cause"
Cohesion: 0.12
Nodes (11): guess(), FieldData, history_baseline(), history_same_crop(), Track, crop_group(), smooth(), stages() (+3 more)

### Community 18 - "Image Augmentation"
Cohesion: 0.12
Nodes (7): NaturalColorJitter, SmallSafeZoomOut, sample(), test_big_people_are_shrunk_and_boxes_follow(), test_empty_tiles_can_be_shrunk_and_p_is_respected(), test_natural_color_jitter_keeps_boxes_and_never_swaps_channels(), test_tiles_with_small_people_are_left_alone()

### Community 19 - "All-Data GPU Config"
Cohesion: 0.07
Nodes (27): mixup_epochs, stop_epoch, transforms, epoches, flat_epoch, __include__, no_aug_epoch, optimizer (+19 more)

### Community 20 - "Modal Training Jobs"
Cohesion: 0.10
Nodes (12): check_tiles(), download(), get_lists(), pv_score(), relook(), score(), status(), train() (+4 more)

### Community 21 - "Detection Dependencies and Cameras"
Cohesion: 0.13
Nodes (25): Detection deps (mlflow, pycocotools, opencv-python, pyproj, pandas, matplotlib, pytest), PyTorch builds per GPU (cu124 laptop RTX 3050, cu128 RTX 5090), Aligned cameras requirement (visible checked by thermal), Cross-camera check with asymmetric rule, Software re-look (detection.eval.relook, crop rescaled to 48 px), Split by location / flight, never random frames, Full-frame evaluation pipeline (eval/evaluate.py, IoU 0.3), Thermal sensing and fusion levels (late / mid / early) (+17 more)

### Community 22 - "PV Eval and Hard Mining"
Cohesion: 0.16
Nodes (12): iou(), main(), ap50(), hit(), main(), metrics(), predict(), _xyxy() (+4 more)

### Community 23 - "v6 Fresh Config"
Cohesion: 0.09
Nodes (22): mixup_epochs, stop_epoch, transforms, epoches, flat_epoch, __include__, no_aug_epoch, optimizer (+14 more)

### Community 24 - "v6 Fine-Tune Config"
Cohesion: 0.09
Nodes (22): mixup_epochs, stop_epoch, transforms, epoches, flat_epoch, __include__, no_aug_epoch, optimizer (+14 more)

### Community 25 - "PV Pseudo-Labels"
Cohesion: 0.17
Nodes (13): iou(), main(), near(), poly(), delta_t(), hot_score(), hot_spots(), hotspot_map() (+5 more)

### Community 26 - "Base 640 Config"
Cohesion: 0.09
Nodes (21): data, empty_per_positive, min_visible, overlap, test, tile_src, train, inference (+13 more)

### Community 27 - "Train/Val Split"
Cohesion: 0.18
Nodes (14): assign_groups(), _group_key(), main(), _print_summary(), split_by_group(), _summary(), load(), make_dataset() (+6 more)

### Community 28 - "PV 5-Epoch Config"
Cohesion: 0.10
Nodes (20): checkpoint_freq, mixup_epochs, stop_epoch, transforms, ema, decay, start, type (+12 more)

### Community 29 - "Detection Report"
Cohesion: 0.15
Nodes (10): classify(), crop(), draw(), _frame_image(), _html(), grid(), main(), make_report() (+2 more)

### Community 30 - "Satellite Report"
Cohesion: 0.22
Nodes (12): alert_png(), _drop_id(), drop_markdown(), field_png(), mask_polygons(), _outline(), _rgb(), write_all() (+4 more)

### Community 31 - "PV Reduced Config"
Cohesion: 0.10
Nodes (19): checkpoint_freq, mixup_epochs, stop_epoch, ann_file, transforms, ema, warmups, epoches (+11 more)

### Community 32 - "Detector Architecture"
Cohesion: 0.20
Nodes (18): Person Detection: Architecture and Technical Guide, D-FINE (FDR edge distributions, GO-LSD, HGNetv2), Deformable attention (predicted sampling points), DEIM training method (Dense O2O + MAL), DEIMv2 (DINOv3 backbones, licence to check), detect_frame() inference pipeline, Model-agnostic Detector interface (models/base.py), DETR-style set prediction vs YOLO + NMS (+10 more)

### Community 33 - "Solar Market"
Cohesion: 0.20
Nodes (19): Solar and Farming: Can They Pay the Bills?, DroneFlight Romania (BVLOS services, partner or competitor), IEC TS 62446-3 thermography standard, Red-lines amendment for civilian inspection services, Romanian solar market (8.5 GW, 4-5 GW utility-scale), Solar inspection competitors (Sitemark, Raptor Maps, Zeitview, TÜV Rheinland RO), Solar-park thermography service (Phase 0 revenue), Solar inspection pricing assumption (€150-400 per MW) (+11 more)

### Community 34 - "Review Tasks and Samples"
Cohesion: 0.18
Nodes (10): crop(), draw_boxes(), false_alarms(), fresh(), italy_boxes(), align(), grad(), main() (+2 more)

### Community 35 - "v5 Small Config"
Cohesion: 0.11
Nodes (18): checkpoint_freq, mixup_epochs, stop_epoch, ann_file, transforms, epoches, flat_epoch, __include__ (+10 more)

### Community 36 - "GPS Failure Modes"
Cohesion: 0.13
Nodes (18): How Drones Fail Without GPS, BVLOS autopilot missions, Control link jamming (not fixed by module), GPS spoofing failure mode, What our module fixes, Return-to-home failsafe needs GPS, Health flag confident/degraded/lost, GPS spoof check vs visual fix (+10 more)

### Community 37 - "Laptop Simulation"
Cohesion: 0.14
Nodes (16): Laptop Simulation Setup, Blockers: disk, OS version, WSL RAM, Laptop RTX 3050 Ti 4 GB / 16 GB RAM, Simulation & Model Plan: GPS-Free Navigation, 8-week timeline (ML + aero partner), evo trajectory metrics, Jetson Orin Nano Super (8 GB) budget, Licensing checklist (no SuperPoint/MASt3R, ORB-SLAM3 GPL) (+8 more)

### Community 38 - "All-Data Config"
Cohesion: 0.12
Nodes (17): mixup_epochs, stop_epoch, ann_file, img_folder, transforms, epoches, flat_epoch, __include__ (+9 more)

### Community 39 - "WiSARD Converter"
Cohesion: 0.17
Nodes (6): ConvertWiSARD, make_wisard(), test_wisard_conversion(), test_wisard_rejects_other_classes(), test_wisard_rejects_unknown_folder_names(), test_wisard_yolo_to_coco_and_clipping()

### Community 40 - "Civilian GPS-Free Market"
Cohesion: 0.20
Nodes (17): Civilian Use Cases: Is GPS-Free Navigation Useful?, Ranked civilian uses (eastern Europe delivery, ports, linear infrastructure), MedLife / Skyy Network lab-sample drone case study, GPS-free navigation module for civilian BVLOS operators, EASA SORA 2.5 / JARUS STS-02 GNSS monitoring, Competitor Research: GPS-Denied Drone Navigation, Civilian gap: satellite-anchored PX4/ArduPilot navigation module, Civilian options (Spleenlab, ModalAI, ASTROC, GISNav) (+9 more)

### Community 41 - "Navigation Roadmap"
Cohesion: 0.18
Nodes (16): Implementation Roadmap: Localization Algorithm, Ablation table (core result), Mahalanobis chi-square gate (9.21, 99%), Closed loop in simulation (M7, ROS 2 node), Edge export ONNX -> TensorRT FP16 (M8), Fake VIO drift model, DINOv2-S + SALAD fine-tuning on laptop (M6), 5-term reranker score function (+8 more)

### Community 42 - "SARD Converter"
Cohesion: 0.24
Nodes (8): ConvertSard, make_kios(), make_sard(), test_kios_conversion_ignores_broken_filename_tag(), test_sard_conversion(), test_sard_corr_must_match_one_frame(), test_sard_pose_names(), test_sard_scene_from_frame_number()

### Community 43 - "Cross-Camera Check"
Cohesion: 0.20
Nodes (8): analyse(), build(), frames_on_disk(), gt_track(), _iou_any(), main(), to_other(), frame_index()

### Community 44 - "Whole-System Eval"
Cohesion: 0.25
Nodes (11): mapping(), boxes_by_frame(), hits_per_track(), main(), _metrics(), _print(), _py(), report() (+3 more)

### Community 45 - "Crop Re-Look Scoring"
Cohesion: 0.14
Nodes (6): iou_matrix(), score_crops(), flush(), check_tiles_remote(), relook_remote(), flush()

### Community 46 - "Frame Tiler"
Cohesion: 0.25
Nodes (8): make_tiles(), _starts(), Tile, tile_grid(), to_frame_coords(), test_4k_frame_gives_32_tiles_covering_everything(), test_small_frame_is_padded_to_one_tile(), test_upscaled_tile_boxes_map_back_to_frame()

### Community 47 - "LinkedIn Outreach"
Cohesion: 0.14
Nodes (15): Estonian Police and Border Guard Board (PPA), LinkedIn Outreach Messages: GPS-Denied Navigation, BlueSpace Drones Engineering Lab (ETTI), BraveX Aero (dropped: defence), Competitor founders (Zero Industries, Theseus, Raysilience), EDRONE / OVES Enterprise, LinkedIn sending plan, Twist Robotics OSCAR (+7 more)

### Community 48 - "Temporal Alerts"
Cohesion: 0.29
Nodes (9): evaluate_alerts(), false_scores(), link(), main(), threshold_for_load(), _frame(), test_evaluate_alerts_finds_person_per_object_only(), test_link_follows_moving_box_and_splits_far_one() (+1 more)

### Community 49 - "Rescue Datasets"
Cohesion: 0.28
Nodes (13): Person Detection Plan, AIResQ thermal dataset (research-only terms), ForestPersons dataset (rejected, CC BY-NC-SA), HERIDAL dataset (CC BY 3.0), KIOS Small Object Aerial Person dataset (CC BY 4.0), NOMAD dataset (altitude series 10-90 m, CC BY 4.0), SARD dataset (+ Corr, CC BY 4.0), Technology decisions table (datasets, model, tiling, MLflow, TensorRT, labelling) (+5 more)

### Community 50 - "KIOS 32-Epoch Config"
Cohesion: 0.14
Nodes (13): mixup_epochs, stop_epoch, transforms, epoches, flat_epoch, __include__, no_aug_epoch, output_dir (+5 more)

### Community 51 - "COCO Merge"
Cohesion: 0.25
Nodes (7): CocoDataset, main(), merge_coco(), coco(), test_merge_rejects_duplicate_files(), test_merge_renumbers_ids_and_keeps_links(), write()

### Community 52 - "Per-Person Recall"
Cohesion: 0.27
Nodes (7): _centre_size(), link_tracks(), main(), per_person(), _img(), test_link_tracks_two_people_and_gap(), test_per_person_found_once_counts()

### Community 53 - "Localization Algorithm"
Cohesion: 0.23
Nodes (12): Localization Algorithm: Hybrid Retrieval + Reranking, Calibrated uncertainty (differentiator), DEM terrain-shape matching, FoundLoc, GISNav (stalled open-source PX4 project), Hybrid retrieval + probabilistic reranking, LinkS2Bench, Localization metrics (Recall@N, false-fix rate, calibration) (+4 more)

### Community 54 - "Review Server"
Cohesion: 0.20
Nodes (5): load_answers(), main(), do_GET(), do_POST(), send()

### Community 55 - "PV Labelling Agents"
Cohesion: 0.24
Nodes (12): pv-checker agent (PV pseudo-label checker), Candidates: M* detector boxes and C* warm areas with dT, Checker sheet (inferno frame at 1.5x + 4x candidate zooms), Pseudo-label review (keep / re-class / reject detector boxes), Reject criteria (ground, row-wide patterns, reflections, duplicates), pv-labeler agent (PV labelling from scratch), Ignore regions (other / unsure labels), scripts/pv/label_agent.py CLI (next / zoom / record / status) (+4 more)

### Community 56 - "WiSARD Cleaning"
Cohesion: 0.26
Nodes (6): audit(), filter_coco(), _folder_state(), keep_frame(), main(), test_wisard_clean_rules()

### Community 57 - "Paired Camera Linking"
Cohesion: 0.23
Nodes (6): _centre(), evaluate_paired(), fit_mapping(), link_cameras(), main(), test_fit_mapping_recovers_affine_and_links_cameras()

### Community 58 - "Vegetation Indices"
Cohesion: 0.30
Nodes (6): clear_mask(), cloud_nearby(), compute(), norm_diff(), reflectance(), test_indices_and_clear_mask()

### Community 59 - "Physical Re-Look"
Cohesion: 0.27
Nodes (7): analyse(), build(), fa_and_recall(), first_look_scale(), load(), main(), two_stage()

### Community 60 - "Rescue Leads"
Cohesion: 0.24
Nodes (12): Rescue & Humanitarian Leads, ICRC, IGSU / ISU, IKAR-CISA, Questions for every rescue contact, Salvamont Gorj (Ranca dock drone), Salvamont Romania (national association), Salvamont: first messages (+4 more)

### Community 61 - "Visible Test Config"
Cohesion: 0.18
Nodes (10): stop_epoch, ann_file, epoches, flat_epoch, __include__, no_aug_epoch, output_dir, train_dataloader (+2 more)

### Community 62 - "Tile Balancing"
Cohesion: 0.31
Nodes (5): balance(), main(), build(), main(), merge()

### Community 63 - "Missed Detections"
Cohesion: 0.33
Nodes (6): crop(), find_misses(), _iou(), main(), sheets(), operating_point()

### Community 64 - "Crop Health RGB"
Cohesion: 0.29
Nodes (9): Excluded non-commercial datasets (TTADDA-UAV, Merlot, PlantWild...), Crop damage assessment for insurers (Agra Asigurări, Groupama), Plant Health from RGB Drone Images, Chouette (French vine AI competitor), Cluj team vine dataset (Székely et al. 2024, licence not stated), Flavescence dorée outbreak in Romania (quarantine phytoplasma), What RGB can and can't see (height limits, VARI / ExG on closed canopy), Season clash: vineyard symptoms vs solar thermography (May-Sep) (+1 more)

### Community 65 - "Product Vision"
Cohesion: 0.31
Nodes (7): Product Vision: Autonomous Thermal Search Platform, Crop-damage assessment vertical, District heating leaks vertical, Mountain rescue and civil protection vertical, Phase 0: solar inspection service, Phase 1: own payload on PX4 drone, Solar-park thermography vertical

### Community 66 - "KIOS Converter"
Cohesion: 0.28
Nodes (3): ConvertKios, test_kios_group_from_file_name(), test_wisard_folder_names()

### Community 69 - "HERIDAL Test Config"
Cohesion: 0.29
Nodes (7): ann_file, __include__, output_dir, train_dataloader, dataset, val_dataloader, dataset

### Community 70 - "Nature Test Config"
Cohesion: 0.29
Nodes (7): ann_file, __include__, output_dir, train_dataloader, dataset, val_dataloader, dataset

### Community 71 - "v3 Test Config"
Cohesion: 0.29
Nodes (7): ann_file, __include__, output_dir, train_dataloader, dataset, val_dataloader, dataset

### Community 72 - "AIResQ Converter"
Cohesion: 0.32
Nodes (3): ConvertAiresq, make_airesq(), test_airesq_conversion()

### Community 73 - "Tile Dropping"
Cohesion: 0.39
Nodes (4): filter_list(), main(), tiles_to_drop(), test_drop_tiles_only_listed_datasets()

### Community 74 - "Detection Milestones"
Cohesion: 0.32
Nodes (8): D7b physical re-look of uncertain candidates (descend / zoom to >=30 px), Milestones D0-D9 (data, eval harness, baseline, thermal, geolocation, simulation, edge, field test), Own training data flights (Romanian terrain, both cameras), Alerts and human review (link-down queue, rejected alerts -> hard negatives), Confirmation over time (DBSCAN clustering, probability grid), Geolocation (pixel ray -> DEM, Copernicus DEM), Mission flow (tiling -> detector -> geolocation -> confirmation -> alert), One alert per object (detection.eval.temporal)

### Community 75 - "Financial Plan"
Cohesion: 0.39
Nodes (7): 5-Year Financial Plan, Base case 5-year plan (costs, revenue, outside funding), Cash-flow traps (12+ months runway rule), Funding sources (humanitarian funds, EEA grants, angels, Horizon Europe, EIC), What decides the scenario (detection demo, Salvamont pilot, repeat buyer, BVLOS), Downside / base / upside scenarios, Valuation after 5 years (revenue multiples by revenue type)

### Community 76 - "Modal Remote Scoring"
Cohesion: 0.25
Nodes (4): get_lists_remote(), pv_predict_remote(), score_remote(), status_remote()

### Community 77 - "Modal Train Remote"
Cohesion: 0.29
Nodes (4): _output_dir(), train_remote(), _unpack_pack(), _unpack_tiles()

### Community 78 - "HERIDAL Converter"
Cohesion: 0.33
Nodes (3): ConvertHeridal, make_heridal(), test_heridal_conversion()

### Community 79 - "Balanced Test Config"
Cohesion: 0.33
Nodes (5): ann_file, __include__, output_dir, train_dataloader, dataset

### Community 81 - "Rescue Requirements"
Cohesion: 0.40
Nodes (5): Recall at fixed false-alarm rate (main comparison metric), Person detection requirements (onboard, small targets, recall first, few false alarms), Fawn rescue before mowing (thermal), Rescue competition (DJI, Skydio, Eagle Eyes, ADIAT, SARUAV, Lifeseeker), Contributor principles (commercial licences, no GPS jamming, EU dual-use, privacy by design)

### Community 82 - "Pod Train Script"
Cohesion: 1.00
Nodes (3): say(), pod_train.sh script, stop_pod()

### Community 83 - "Pod v6 Chain"
Cohesion: 1.00
Nodes (3): say(), pod_v6_chain.sh script, stop_pod()

## Knowledge Gaps
- **39 isolated node(s):** `Caroppo et al. 2026 dataset survey (Remote Sensing 18:659)`, `Risks and fallbacks`, `Cash-flow traps (12+ months runway rule)`, `Control link jamming (not fixed by module)`, `VPAIR dataset` (+34 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 623 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **18 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Product Vision: Autonomous Thermal Search Platform` connect `Product Vision` to `Solar Market`, `Civilian GPS-Free Market`, `LinkedIn Outreach`, `Localization Algorithm`, `Rescue Leads`?**
  _High betweenness centrality (0.016) - this node is a cross-community bridge._
- **What connects `Caroppo et al. 2026 dataset survey (Remote Sensing 18:659)`, `Risks and fallbacks`, `Cash-flow traps (12+ months runway rule)` to the rest of the system?**
  _39 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `PV Labelling Scripts` be split into smaller, more focused modules?**
  _Cohesion score 0.05207835642618251 - nodes in this community are weakly interconnected._
- **Why does `iou_matrix()` connect `Crop Re-Look Scoring` to `Synthetic PV Faults`, `Physical Re-Look`, `Modal Training Jobs`, `Detection Evaluation`?**
  _High betweenness centrality (0.013) - this node is a cross-community bridge._
- **Should `KIOS Training Config` be split into smaller, more focused modules?**
  _Cohesion score 0.04343971631205674 - nodes in this community are weakly interconnected._
- **Why does `README: Autonomous Thermal Search Platform` connect `Detection Dependencies and Cameras` to `Detector Architecture`, `Solar Market`, `Civilian GPS-Free Market`, `Detection Milestones`, `Financial Plan`, `Rescue Datasets`, `Rescue Requirements`?**
  _High betweenness centrality (0.012) - this node is a cross-community bridge._
- **Should `PV Training Config` be split into smaller, more focused modules?**
  _Cohesion score 0.04541062801932367 - nodes in this community are weakly interconnected._