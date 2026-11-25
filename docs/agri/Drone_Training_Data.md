# Multispectral drone datasets for crop-health training (checked 2026-11-25)

Goal: data to train / test the drone part of Plan 2 (DJI Mavic 3M). Only datasets whose licence allows commercial use count.

**Mavic 3M bands:** G 560 ± 16, R 650 ± 16, RE 730 ± 16, NIR 860 ± 26 nm, plus 20 MP RGB.
- **DJI Phantom 4 Multispectral** (450/560/650/730/840) is almost the same.
- **MicaSense RedEdge / Altum** (475/560/668/717/840) has its red-edge at 717 nm, not 730. Indices still transfer roughly, but a model trained on raw reflectance needs a band adjustment or fine-tuning on our own flights.

## With crop-health labels (usable for training or testing)

| Dataset | Crop, place | Camera | Labels | Licence | Size | Link |
|---|---|---|---|---|---|---|
| Vineyard disease detection via multispectral imaging (Parma 2025) | grapevine (Lambrusco), Italy | MicaSense RedEdge-P, **handheld in front of the plants** (not aerial) | healthy / Flavescence dorée / Esca per plant | CC BY 4.0 | 4.8 GB | [zenodo 14936376](https://zenodo.org/records/14936376) |
| EscaYard (Vélez et al. 2024) | grapevine, Spain | MicaSense Altum on M210, 30 m | per-plant phytosanitary status, RTK plant positions, smartphone photos | CC BY 4.0 | | [Data in Brief](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11106823/) |
| Precision viticulture dataset (Vélez et al. 2023) | grapevine, Spain | 5-band multispectral orthomosaics | plant phytosanitary status (`datasheet.csv`), RTK plant and trunk positions | CC BY 4.0 | 8.6 GB | [zenodo 10362568](https://zenodo.org/records/10362568) |
| Botrytis vineyard, Tomiño (Vélez et al. 2022) | grapevine, Spain | MicaSense RedEdge 3, 30 m, 3 view angles | shapefile of Botrytis clusters (GPS) | CC BY 4.0 | 31 GB | [zenodo 7064895](https://zenodo.org/records/7064895) |
| Maize water stress and common rust 2025 | maize | 5 bands + alpha (camera not named) | pixel masks: soil, low/high water stress, healthy, rust. **Pseudo-labels made from indices, not manual** | CC BY 4.0 | 1.4 GB | [zenodo 22062459](https://zenodo.org/records/22062459) |
| Cercospora leaf spot in table beets (Cornell) | table beet, NY | 5-band (2021–22); 4-band 560/650/730/860 in 2023, the same bands as the Mavic 3M | visual disease severity per plot | CC BY 4.0 | | [mendeley v9b7rwrwx9](https://data.mendeley.com/datasets/v9b7rwrwx9) |
| GD-RGBMS-DB rice grain discoloration | rice | **DJI Mavic 3M**, RGB + MS co-aligned | pixel masks of discoloured grain | CC BY 4.0 | 1 GB | [zenodo 17008818](https://zenodo.org/records/17008818) |
| Household smallholder crops (Colombia) | coffee (MS), potato, strawberry, fique (RGB) | **DJI Mavic 3M** for coffee | crop segmentation masks, NDVI (no disease) | CC BY 4.0 | 0.6 GB | [zenodo 17823418](https://zenodo.org/records/17823418) |
| WeedMap (ETH 2018) | sugar beet, CH/DE | RedEdge-M, Sequoia | pixel crop / weed / soil | **not confirmed** (ETH page has no licence, DOI page down) | 5.4 GB | [ETH](https://projects.asl.ethz.ch/datasets/weedmap-2018/) |

## Unlabelled (for pretraining, band and calibration checks, testing the index pipeline)

| Dataset | Crop | Camera | Licence | Size | Link |
|---|---|---|---|---|---|
| Sunflower lifecycle, Apr–Sep 2023 (Sofia Univ. / SAP Bulgaria) | sunflower, Bulgaria | Phantom 4 Multispectral | CC BY 4.0 | 447 GB | [HF su-fmi/msi-drone-crop-surveys](https://huggingface.co/datasets/su-fmi/msi-drone-crop-surveys) |
| Sunflower density 2024 (same group) | sunflower | Phantom 4 Multispectral | CC BY 4.0 | | [HF su-fmi/sunflower-density-estimation-2024](https://huggingface.co/datasets/su-fmi/sunflower-density-estimation-2024) |
| Paddy, Sri Lanka | rice | DJI 4-band G/R/RE/NIR + 20 MP RGB (Mavic 3M-type) | CC BY 4.0 | 336 images | [mendeley h8s5mn52j6](https://data.mendeley.com/datasets/h8s5mn52j6/1) |
| Agricultural fields, Finland | several | 475/560/668/717/840 (MicaSense-type) | CC BY 4.0 | | [zenodo 18233335](https://zenodo.org/records/18233335) |
| Wheat, soybean, barley, East Kazakhstan | cereals, soybean | 5-band | CC BY 4.0 | | [Data 8(5):88](https://www.researchgate.net/publication/370739607_A_Multispectral_UAV_Imagery_Dataset_of_Wheat_Soybean_and_Barley_Crops_in_East_Kazakhstan) |
| Cherry tomato, Mexico | tomato (field) | Mapir Survey3W (G/R/NIR) | Dryad (Dryad publishes everything as CC0) | 220 GB | [dryad 63xsj3vbd](https://datadryad.org/landing/show?id=doi%3A10.5061%2Fdryad.63xsj3vbd) |
| UK vineyard June 2024 (ICAERUS) | grapevine | **DJI Mavic 3M** RTK | not shown on the page | 36 GB | [zenodo 14334273](https://zenodo.org/records/14334273) |
| Pix4D winter barley sample | barley, 11 ha | **DJI Mavic 3M**, with calibration target | Pix4D sample (terms not checked) | 1,236 MS images | [pix4d](https://www.pix4d.com/dji-mavic-3-multispectral-dataset/) |

## Second search (Zenodo catalogue search + web, 2026-11-25)
A search of the Zenodo catalogue (3 queries) returned 156 datasets: 139 CC BY 4.0, 4 CC0, 4 CC BY-NC, 1 CC BY-NC-ND, 6 with no licence. The relevant new ones (all CC BY 4.0 unless noted):

| Dataset | Crop, place | Camera | Labels / ground truth | Size | Link |
|---|---|---|---|---|---|
| **Rapeseed field damage** | rapeseed, 38 fields (~1 ha each), Podlasie, Poland; March + May | **DJI Mavic 3M**, 28 m, 1.3 cm | list of fields with wildlife damage (field level, no masks); only part published, the rest "on request" | 45 GB | [zenodo 20560944](https://zenodo.org/records/20560944) |
| **Winter wheat in-situ + UAV, Zlatia (Bulgaria)** | winter wheat, commercial fields, 2 seasons (ESA TS2AgroBg) | UAV multispectral | LAI, phenology, biophysical / biochemical crop and soil measurements | 14 GB | [zenodo 17475742](https://zenodo.org/records/17475742) |
| Wheat stripe rust, Luancheng 2025 | winter wheat, China | 5-band, 3 dates (booting, heading, flowering) | field survey of stripe rust | 19 GB | [zenodo 20512395](https://zenodo.org/records/20512395) |
| Early wheat stripe rust, thermal + multispectral | wheat | thermal + MS | features per tile and date, disease labels, models (no images) | small | [zenodo 22769969](https://zenodo.org/records/22769969) |
| Maize crop and weed, multitemporal | maize, 2 sites, 2 seasons | 5-band | herbicide-treated and untreated areas | 89 GB | [zenodo 22275502](https://zenodo.org/records/22275502) |
| Multispectral crop–weed patches (from WeedsGalore) | maize | RGB + RE + NIR | pixel masks: background / crop / weed | 3 GB | [zenodo 18361816](https://zenodo.org/records/18361816) |
| SPADE barley (VITAFields) | barley, young, Mediterranean | 4-band G/R/RE/NIR (the Mavic 3M bands) | LabelMe polygons + masks on orthomosaic tiles | 11.5 GB | [zenodo 21426182](https://zenodo.org/records/21426182) |
| CamelinaWeed | camelina, Greece, 2025–26 | Phantom 4 Pro RGB + **Mavic 3M** | expert weed polygons (on RGB) | 69 GB | [zenodo 20148697](https://zenodo.org/records/20148697) |
| Cereal monitoring with proximal sensing | cereals (variety trial) | RGB + red-edge | yield, genotypes, Plant-O-Meter readings, plot shapefiles | 29 GB | [zenodo 15133473](https://zenodo.org/records/15133473) |
| Wheat under low nitrogen (GWAS) | wheat, 210 varieties, 0 / 240 kg N | RedEdge-MX | N treatment, yield, biomass, 5 growth stages | 0.6 GB | [zenodo 20500495](https://zenodo.org/records/20500495) |
| Maize growth, N uptake, yield | maize | 5-band | LAI, SPAD, height, biomass, N uptake per plot (table, no images) | small | [zenodo 19176737](https://zenodo.org/records/19176737) |
| Maize N response time series (CyVerse) | maize, 2019 | UAV | plot images + indices (N trial) | ? | [cyverse](https://dc.cyverse.org/dataset/bf66b177-bcaa-4404-a77b-744af41b8d4c) (PDDL) |
| Potato, Slovenia | potato, 8 varieties | RedEdge-MX | SPAD, stomatal conductance, photosynthesis, Alternaria scores (last date only) | 1.9 GB | [zenodo 10934163](https://zenodo.org/records/10934163) |
| Cherry tree disease | 577 cherry trees, Greece | UAV + ground MS | agronomist-labelled Armillaria stress | 42 GB | [zenodo 7144071](https://zenodo.org/records/7144071) |
| Maize multistate yield trials | maize, USA | UAV + satellite | yield per plot | 3 GB | [zenodo 11167576](https://zenodo.org/records/11167576) (CC0) |
| msuav500k | mixed (about 40 % Europe) | Mavic 3M, P4M, MicaSense, Sequoia | none; 137k aligned MS + RGB pairs, for pretraining | 169 GB | [zenodo 16743975](https://zenodo.org/records/16743975) |
| UMN hyperspectral wheat | wheat, 1,021 plots | hyperspectral | yield | 2 GB | [UMN conservancy](https://conservancy.umn.edu/items/20109e0d-e010-43ed-a361-0b40a672de33) |
| **Mavic 3M spectral response curves** (Univ. Helsinki) | - | Mavic 3M MS + RGB | measured band responses: needed to convert other cameras' (and Sentinel-2) bands to Mavic 3M | tiny | [zenodo 11102543](https://zenodo.org/records/11102543) |

More vineyards: Canyelles (ICAERUS, ~15 dates 2023–24, about 25 GB each), Ribera del Duero ([zenodo 5733926](https://zenodo.org/records/5733926)), vineyard RGB + MS + thermal ([zenodo 18678620](https://zenodo.org/records/18678620)).

## Third search (Mendeley, Figshare, Hugging Face, 2026-11-25)
Licences checked on the dataset page or on DataCite (the DOI registry). All are CC BY 4.0.

| Dataset | Crop, place | Camera | Labels / ground truth | Link |
|---|---|---|---|---|
| **Weed detection in barley and rapeseed** (UPM 2026) | barley + rapeseed, Madrid | 8 layers: R, G, B, NIR, RE + NDVI, NDRE, VARI | segmentation patches (726 + 524 + … + 423 for rapeseed), few-shot splits | [mendeley mb4jvxk9dk](https://data.mendeley.com/datasets/mb4jvxk9dk) |
| **Winter wheat, water × nitrogen** (Aranjuez 2019) | winter wheat, Spain, 133 plots | UAV multispectral | yield, grain protein, N exported, per plot; 4 experiments with water and N combinations | [mendeley 6v8syv3khp](https://data.mendeley.com/datasets/6v8syv3khp) |
| Common bean nitrogen | bean, Brazil | G / R / RE / NIR | leaf N content, N source and rate 0–200 kg/ha, plot shapefiles | [mendeley fyct5d7sz7](https://data.mendeley.com/datasets/fyct5d7sz7) |
| Table beet root yield (Cornell) | table beet, NY | 5-band MS + hyperspectral + LiDAR | root yield, root count, plant density, foliage dry weight | [mendeley d9d5h5xbr5](https://data.mendeley.com/datasets/d9d5h5xbr5) |
| Lishu maize full season 2023 | maize, NE China (conservation tillage) | UAV MS + Sentinel-1 + Landsat-8 | tillage treatments, growth over the season | [figshare 30416383](https://doi.org/10.6084/m9.figshare.30416383) (10 GB) |
| HySpex maize–weed patches, converted to Altum and P4M bands | maize, 2025 | real hyperspectral, converted to drone bands | weed / maize patches | [figshare 32841389](https://doi.org/10.6084/m9.figshare.32841389) |
| Synthetic maize–weed (DART radiative transfer) | maize | simulated Altum / P4M | synthetic labels | [figshare 32841041](https://doi.org/10.6084/m9.figshare.32841041) |
| Soybean yield from drone indices | soybean, Brazil, 2 water × 2 N | UAV | yield (table) | [figshare 20017997](https://doi.org/10.6084/m9.figshare.20017997) |
| Wheat stripe mosaic virus | wheat, South Africa | modified DSLR on the ground (not a drone) | diseased / early, 424 images | [HF Project-AgML](https://huggingface.co/datasets/Project-AgML/wheat_mosaic_classification_multispectral) |

Hugging Face otherwise has almost no drone multispectral crop data (mostly satellite NDVI tables, and RGB yield sets of cashew, cocoa and coffee). The Figshare API was failing during the search, so Figshare items were found by search and checked on DataCite. Kaggle needs a login for its API, and web search found no relevant multispectral drone set there.

Not checked yet:
- the Bonn multi-crop dataset ([Sci Data 2025](https://www.nature.com/articles/s41597-025-06462-y): page needs a login);
- UC-HSI and WHU-Hi (hyperspectral; terms unclear);
- University of Idaho potato stress (page gone).

Not searched yet: the about 22 datasets in Caroppo et al. that are "available on request" (they can be asked for a commercial-use licence).

## Downloads and decisions (2026-11-25, updated 2026-11-26)
Everything goes to `data/agri/drone_public/<name>/`. Free space went from 18 GB to 130 GB after the local rescue and solar PV data were deleted. All sets are CC BY 4.0 (checked at download time).

**Role of each set** (see "Drone method" below): **W** = weed masks (test the row rule, train the dense-crop weed model), **T** = plot-level ground truth (test set for the index + anomaly method), **U** = unlabelled (false-alarm rate, normal range per stage, calibration and pipeline checks), **V** = vineyard pilot (test + demo).

| Folder | Dataset | Taken | Role |
|---|---|---|---|
| `spade_barley` | SPADE barley (Mavic 3M, LabelMe + binary masks) | downloading, 10.7 GB | W |
| `weeds_barley_rapeseed_es` | Weeds in barley and rapeseed (UPM) | done, 0.7 GB. Only 100 patches per subset are on Mendeley (paper: 423–726); `cebada_v2` has masks but no images; v1 is reflectance, v2 / rapeseed are raw counts; mask values 1–3 undocumented (used as weed) | W |
| `crop_weed_patches` | WeedsGalore maize patches (bg / crop / weed) | done. The train split holds augmented copies: deduplicate before use | W |
| `beet_cercospora_us` | Cercospora in table beet | done | T |
| `maize_water_rust` | Maize water stress and rust | done (masks are index pseudo-labels: test with care) | T |
| `wheat_stripe_rust_cn` | Wheat stripe rust, 3 dates | downloading, 17.7 GB | T |
| `stripe_rust_features` | Early stripe rust, features per tile | done | T |
| `wheat_low_n` | Wheat 0 / 240 kg N | done | T |
| `bean_nitrogen_br` | Common bean nitrogen | done, 3.9 GB | T |
| `potato_si` | Slovenian potato, SPAD + Alternaria | done | T |
| `rapeseed_pl` | Rapeseed field damage (Mavic 3M) | fields 12, 24 (damaged), 25, 42 (undamaged), March + May, 8.7 GB | T |
| `wheat_bg` | Winter wheat Zlatia (UAV + Sentinel-2 + in-situ LAI) | spring flights + tables, 6.4 GB | T, satellite–drone check |
| `sunflower_bg` | Sunflower lifecycle 2023 (P4M) | 12 flights, band maps only (~21 GB): 25.04, 07.05, 09.06, 26.06, 10.07, 24.07, 01–04.08, 21.08, 04.09. One field; only labels are the farm log (sowing, fertiliser, sprays) | U |
| `msuav500k_nitrogen_m3m` | msuav500k Mavic 3M "nitrogen" trial | done, 2.1 GB (cut from `RGBMS.zip` by range requests) | U |
| `rice_discoloration_m3m`, `colombia_smallholder_m3m` | Mavic 3M sets | done | U (real Mavic 3M files) |
| `mavic3m_spectral_curves` | Mavic 3M band responses | done | band conversion |
| `wheat_water_n_es` | Wheat water × N (Aranjuez) | table only (images not published) | — |
| `precision_viticulture_es` | Precision viticulture | downloading, 8 GB | V |
| `msuav500k_portugal_vineyard_m3m` | msuav500k Portugal vineyard (Mavic 3M) | queued, 13 GB | V |
| `botrytis_vineyard_es` | Botrytis, Tomiño | queued, 29 GB (labels, nadir flights, then 30° / 45°; stops if < 12 GB would stay free) | V |

**Dropped after download or check (2026-11-26):** HySpex maize–weed (no labels, 48×16 px radiance cubes), DART maize–weed (simulated), table beet yield (yield is not in the plan), maize N table (no images), Lishu maize (labels are tillage treatments), soybean yield (figshare files return 404).

**Looked at and not taken**

| Dataset | Why not |
|---|---|
| Cherry tomato, Mexico (Dryad, 220 GB) | Mapir Survey3W has only green / red / NIR (no red-edge, so no NDRE), healthy plants only (no stress, no labels), and Dryad blocks scripted downloads (7 zips of 25–44 GB) |
| msuav500k, the rest (185 GB, CC BY 4.0) | unlabelled patches for pre-training a model, which we don't need yet. `RGBMS.zip` is mostly Mavic 3M but vineyards and olive groves: UK vineyard 54 GB, Portugal vineyard 16 GB, olive groves 27 GB, mining waste 10 GB, cocoa 16 GB (P4M). The Portugal vineyard is worth taking for the vineyard pilot. The UK vineyard is the same ICAERUS data whose own page shows no licence, so ask its authors before product use |
| Other big sets (CamelinaWeed 69 GB, maize crop–weed 89 GB, cherry trees 42 GB, cereal trial 29 GB) | disk space; revisit if the weed model needs more data |
| WeedMap, UK vineyard (own page), Pix4D sample | licence not confirmed |
| Kazakhstan cereals, Bonn multi-crop, Idaho potato | no direct download (ResearchGate / login / page gone) |
| Wheat mosaic virus (HF), Parma vineyard | not aerial (ground DSLR, handheld) |

## Excluded
- **TTADDA-UAV** (potato, Japan/NL): CC BY-NC-SA 4.0.
- **Other non-commercial sets:** spring wheat N trial, Brazil ([mendeley jzh4x3svv5](https://data.mendeley.com/datasets/jzh4x3svv5/2), CC BY-NC 3.0); black-grass weeds in wheat and barley (zenodo 15212209, CC BY-NC-ND); ARC South Africa maize / wheat / barley (CC BY-NC 4.0, on request).
- The global nitrogen dataset (Castilho et al., *Scientific Data* 2024) is a table of results from published studies, not images.
- Vineyard RGB (Cluj, Heliyon 2024): RGB only; licence unknown (see `docs/market/Crop_Health_RGB.md`).
- Merlot and PlantWild are non-commercial.

## What this means
- **There is no public labelled Mavic 3M dataset for our crops** (wheat, maize, sunflower, rapeseed in Romania). The labelled data is mostly vineyards (Spain, Italy) and a few single-disease sets (maize rust, beet CLS, rice).
- **Drone method (decided 2026-11-26):**
  - *Where:* the satellite's index + anomaly method (`agri/satellite/anomaly.py`) at cm scale, with a soil mask first; one visit means a within-field comparison.
  - *Weeds:* a row rule for row crops (maize, sunflower: green between the rows = weed). A model is trained **only** where the rule fails (dense crops: barley, wheat, rapeseed). The rule is tested first on the labelled weed masks.
  - *What (problem type):* a model trained later on our own pilot flights with the agronomist's verdict per zone. Public plot-level sets are test sets only.
- **The first drone model should not need training.** Use the same index plus anomaly approach as the satellite, at cm scale. The NDVI, NDRE and GNDVI maps of the flagged zone, compared with healthy parts of the field, plus the RGB image, give a diagnosis hint that an agronomist confirms.
- **Use the public sets to test the pipeline** (reflectance calibration, indices, zone finding) and for the vineyard pilot (EscaYard, Botrytis, FD/Esca).
- **The real training data must come from our own pilot flights:** every drone visit with the farmer's or agronomist's verdict per zone (e.g. "nitrogen", "waterlogging", "wireworm", "hail", "nothing"). Store each visit as a labelled sample from day one.
- **References:** dataset survey in Caroppo et al., *Remote Sensing* 18:659 (2026), [doi 10.3390/rs18040659](https://doi.org/10.3390/rs18040659), 39 datasets, 17 openly downloadable.
