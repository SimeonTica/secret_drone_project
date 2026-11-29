# RGB plant-symptom datasets (for the low-altitude close-up step)

Search of 2026-11-26 for the second mission of a drone visit: RGB close-ups from about 3–5 m of the spots the multispectral map flags. The search covers our crops (wheat, barley, maize, sunflower, rapeseed, soybean, potato, sugar beet, grapevine) plus multi-crop sets. It is not every plant-disease dataset in existence. Licences come from the Zenodo, Mendeley and Figshare APIs unless marked "not checked".

**Setting score** (how close the images are to our drone close-ups):
- **5:** drone or boom, top-down onto the canopy in the field.
- **4:** in the field, whole plant or canopy, handheld.
- **3:** in the field, leaf close-up with a natural background.
- **2:** field leaves photographed on a plain background (white paper, holder, segmented) or scanned.
- **1:** lab or greenhouse, plain background, controlled light.
- **W:** web-scraped mix of field photos from many sources.

**Commercial use:** CC BY, CC0 and MIT are OK; NC is not.

| Crop | Dataset | What | Setting | Licence | Use? |
|---|---|---|---|---|---|
| Maize | NLB field images, Wiesner-Hanks 2018 (OSF; label file in `data/agri/drone_public/maize_nlb_drone_us`) | 18,222 images: drone 7,669 at ~6 m, boom 8,766, handheld 1,787; 105,705 northern leaf blight lesions | **5** / 4 | CC0 per the data note (OSF page not checked) | **Yes**: the only big drone close-up set; 55 GB for the drone images |
| Maize | IIITDMJ_Maize (IEEE DataPort) | 416 drone images: rust, NLB, gray leaf spot, healthy | 5 | IEEE DataPort login; users report the download is broken | Only if it can be downloaded |
| Maize | Nitrogen deficiency in maize (Mendeley g7xnn2bm4g) | 1,200 canopy images, N0 / N69 / full N, 238 genotypes | 4 | CC BY 4.0 | Yes (nitrogen, not disease) |
| Maize | Diseases of maize in the field (Pretoria, Figshare 20237613) | 2,355 images: gray leaf spot, NCLB, common rust, southern rust, Phaeosphaeria; wet leaves, hands, mixed diseases | 3–4 | CC BY 4.0 | **Yes** |
| Maize | CCMT crop pest and disease (Ghana, Mendeley bwh3zbpkpv) | 5,389 maize images of 24,881 raw: fall armyworm, grasshopper, leaf beetle, leaf blight, leaf spot, streak virus | 3 | CC BY 4.0 | Yes (pests too); 8 GB |
| Maize | CD&S (Purdue, OSF s6ru5) | 1,597 raw field images: NLB, gray leaf spot, northern leaf spot | 3 | not stated | Ask |
| Maize | Multi-format maize leaves (Bangladesh, Mendeley sb4wwjs8bz) | 10 diseases + healthy, June 2026 | 3 (background not checked) | CC BY 4.0 | Maybe; 3 GB |
| Maize | Maize nutrient deficiency (India, Mendeley 34gb2gr7p2) | smartphone field survey: N, P, K, Mg, healthy | 3 | CC BY 4.0 | Yes (small) |
| Wheat | Wheat disease images, John Innes Centre (Zenodo 7573133) | 999 images (subset of 19,172): healthy, yellow rust, brown rust, mildew, Septoria; mostly breeding plots, some glasshouse | 4 | CC BY 4.0 | **Yes**; ask JIC for the full 19k |
| Wheat | Wheat Leaf Dataset (Ethiopia, Mendeley wgd66f8n6h) | 407 images: stripe rust, Septoria, healthy; real farm | 3 | CC BY 4.0 | Yes |
| Wheat | Wheat N deficiency and leaf rust (IARI, Mendeley th422bg4yd) | leaf images, background removed (Otsu) | 2 | CC BY 4.0 | Pretraining only |
| Wheat | Septoria leaf time series (Anderegg et al. 2019) | 12,520 leaf images at 0.03 mm/px on a holder | 2 | CC BY 4.0 (as listed, not checked) | Pretraining only |
| Barley | Net blotch / scald / healthy (Debre Berhan, Mendeley 8nzpnwkncp) | 3,012 leaves on white paper | 2 | CC BY 4.0 | Pretraining only; 10 GB |
| Barley | Brown rust / Ramularia (Mendeley 4ny92p2r8f) | flag leaves on a flatbed scanner | 1 | MIT | No (scanner) |
| Barley | Net blotch / scald field trials (Murdoch) | 312 images 6000×4000, field | 4 | not public | Ask the authors |
| Sunflower | Sunflower leaf disease (Bangladesh, Mendeley c5mxmfmprt) | 1,053 in-field smartphone: Alternaria, downy mildew, powdery mildew, wilted, healthy | 3 | CC BY 4.0 | Yes |
| Sunflower | Sunflower fruits and leaves (BARI, Mendeley b83hmrzth8) | 467 originals: downy mildew, leaf scars, gray mold, healthy | 3 | CC BY 4.0 | Yes |
| Rapeseed | Oilseedrape_Foliar_Pathogens (INRAE, doi 10.57745/UCEKI8) | leaf fragments collected in the field | 2 | not checked | Check the licence |
| Potato | Late blight, Cajamarca (Mendeley kh8xjh2zyh) | 484 images, smartphone held 1.5 m above the plants, natural background | 4 (top-down) | CC BY 4.0 | **Yes**: closest viewpoint after the maize drone set |
| Soybean | MH-SoyaHealthVision (India, Mendeley hkbgh5s3b7) | 5,680 images: UAV part (healthy, rust, mosaic virus, caterpillar / semilooper damage) + leaf part (also Septoria brown spot, frogeye) | **5** (UAV height not stated) / 3 | CC BY 4.0 | **Yes**: the second drone set after maize NLB; 10 GB |
| Soybean | ASDID, Auburn (Zenodo 7304859) | 9,981 images: bacterial blight, Cercospora, downy mildew, frogeye, rust, target spot, potassium deficiency, healthy | 3 (some on a controlled background: 2) | CC0 | **Yes** |
| Soybean | Multi-class soybean leaf disease (Mendeley 6fhphxg297) | field leaves: bacterial blight, Cercospora, sudden death syndrome, rust, healthy | 3 | CC BY 4.0 | Yes; 1.9 GB |
| Soybean | SoyNet (India, Mendeley w2r855hpx8) | 29,000+ field images, healthy / diseased, several angles | 3 | CC BY 4.0 | **Skip** (no disease names, user 2026-11-26); 9.8 GB |
| Soybean | Soybean healthy and diseased (Kolhapur, Mendeley w8vm4mm8t4) | phone photos from farms, healthy / diseased | 3 | CC BY 4.0 | **Skip** (no disease names, user 2026-11-26); 10 GB |
| Soybean | Soybean stress leaves (Iowa State, 9 classes incl. iron chlorosis 1,844 and SDS 1,247) | 16,573 leaf images | 2 (not checked) | not found | Ask; the UAV iron-chlorosis studies (Minnesota, Hausmann) released no images |
| Sugar beet | DND-SB (Zenodo 4106221) | 5,648 field plot images, N / P / K omission | 4 | CC BY-NC-SA | **No** |
| Grapevine | EscaYard (Zenodo 10362567) | UAV orthomosaics + phone photos, esca per vine | 5 / 3 | CC BY 4.0 | Yes |
| Grapevine | Flavescence dorée / esca (Tardif et al. 2023, INRAE) | field photos, 5 varieties | 3–4 | CC BY 4.0 (from the paper) | Yes |
| Grapevine | GVLiD (Mendeley wkymf8bhcg) | 3,477 field leaves: black rot, esca, leaf blight, healthy | 3 | CC BY 4.0 | Yes |
| Grapevine | Merlot downy mildew (Mendeley yxf2yv5ymt) | 99 field images | 4 | CC BY-NC-ND | No |
| Many | PlantDoc | 2,598 web images, 13 plants, 17 diseases | W | CC BY 4.0 | Pretraining |
| Many | PlantSeg (Zenodo 17719108) | 11,458 web images with lesion masks, 115 diseases | W | CC BY-NC 4.0 | **No** |
| Many | PlantWild | web images | W | CC BY-NC-ND | No |
| Many | PlantVillage | 54k leaves, lab | 1 | unclear (CC0 vs CC BY-SA 3.0) | No: lab only |

**What this means**
- Only maize northern leaf blight has a large public set taken the way we will shoot: drone, top-down, a few metres up. Soybean has a smaller drone set (MH-SoyaHealthVision, flight height unknown). The Peru potato set at 1.5 m and the JIC wheat plots are the next closest.
- Soybean is the best-covered crop overall: about 10k labelled field images under CC0 (ASDID) plus the drone set.
- For our main crops the field sets are small (hundreds to a few thousand images). The Romanian key problems are missing or leaf-level only: wheat Fusarium head blight, sunflower Phomopsis / Sclerotinia, rapeseed Phoma.
- Score-2 and score-1 sets help only as pretraining. Expect a large drop when moving from leaf photos to canopy views.
- Plan stays: first visits = a person names the cause from our close-ups; those become the training labels. A public-data classifier is a hint at most.
- **Catalogs for more:** Heider et al. 2025 field-dataset survey (45 sets, [smartfarminglab.github.io/field_dataset_survey](https://smartfarminglab.github.io/field_dataset_survey)); data-centric review of plant disease datasets, [arXiv 2610.07087](https://arxiv.org/abs/2610.07087).

**Download size** (commercially usable, disease named, from the repository APIs, 2026-11-26): about **113 GB**: maize NLB drone part 55, soybean 12.5, other maize 21.8, barley 10.2, grapevine 9.1, wheat 2.9, sunflower 2.7, PlantDoc 0.9, potato 0.02. Not counted: NLB handheld + boom parts (size unknown) and the sets whose licence or download is unconfirmed.

## Pest datasets (2026-11-26)

**What a drone sees:** at 3–5 m the Mavic 3M RGB gives about 1–1.5 mm per pixel. Most Romanian pests are smaller than a few pixels: aphids, pollen beetle and flea beetle are 2–3 mm, spider mites 0.5 mm. Caterpillars and Colorado beetle larvae are just visible. What shows is the **damage**: holes and defoliation, stippling and bronzing (mites), lodging (rootworm), missing plants (wireworm, *Tanymecus*), rodent and wild boar patches. So a pest model should classify the damage type. Crop, date and region then give the likely pest by rules, e.g. notched maize seedlings in April–May in the south = *Tanymecus*.

| Crop | Dataset | What | Damage visible from 3–5 m? | Licence | Use? |
|---|---|---|---|---|---|
| Soybean | Images of Soybean Leaves (Brazil, Mendeley bycbh73438) | 6,410 images: caterpillar damage 3,309, *Diabrotica speciosa* damage 2,205, healthy 896; phones and a drone, field | **yes** (chewing damage) | CC BY 4.0 | **Yes**, 0.8 GB |
| Soybean | MH-SoyaHealthVision (in the disease table) | UAV + leaf: caterpillar / semilooper damage | yes | CC BY 4.0 | Yes |
| Maize | Beet armyworm damage, graded (Mendeley xwnvpkpkxk) | field leaves, 3 seedling stages, damage grades | yes | CC BY 4.0 | **Yes**, 0.4 GB |
| Maize | CCMT Ghana (in the disease table) | fall armyworm, grasshopper, leaf beetle damage | yes | CC BY 4.0 | Yes |
| Maize | Fall armyworm thermal + RGB (Figshare 28388018) | iPhone + FLIR leaf photos, 35k RGB after augmentation | yes | CC BY 4.0 | Maybe: 19.8 GB, mostly augmented copies; fall armyworm is not established here, but the damage looks like other caterpillars |
| Maize | Corn leaf pests, Cameroon (Data in Brief 2025, PMC11905841) | field leaves | yes | not checked | Check |
| Potato | POBED Colorado beetle (TU Wien 2024), AgriScout (832 field images) | beetle life stages, boxes | larvae just visible | no download found | Ask the authors |
| Grapevine | Leafhopper sticky traps (Zenodo 11441757) | 615 trap images, *Scaphoideus titanus* (FD vector) | no (traps) | CC BY 4.0 | Only for a trap service, not the drone |
| Many | IP102 | 75k web images, 102 pest species | no (the insect itself) | academic use only | **No** |
| Many | AgroInsect (Mendeley 4jyp4m9gxj) | 1,510 field images, YOLO boxes; partly from iNaturalist | no (the insect itself) | CC BY 4.0, but iNaturalist photos carry their own licences, some NC | Check |
| Maize | Lodging from UAV RGB (TU Darmstadt tustorage 21014/21015) | lodging degree | yes | not checked | Not needed: the height map + a rule cover it |

**Second search (2026-11-26, the pests missing above).** The data exists in three forms:

*1. Damage datasets, public (few):*
- Corn Leaf Disease Classification (Mendeley hmkd6nbngr, 2026): ~17,000 field leaf images, one class "Insect Damage" (insect not named), CC BY 4.0, 1.6 GB.
- AgriPest (Sensors 2021): 49.7k smartphone field images, 4 crops, 14 pest species, 264.7k boxes; CC BY per the paper, download link and species list not found.
- Wheat Plant Diseases (Zenodo 15056570): includes Aphid and Mite classes, but it is a copy of a Kaggle set (record is CC BY 4.0, Kaggle source licence not checked).

*2. Photos of the insects themselves (GBIF, mostly iNaturalist; occurrences with at least one photo; CC0 + CC BY only, so commercial use is OK with attribution):*

| Pest (crop) | CC0 + CC BY | all licences |
|---|---|---|
| *Tanymecus dilaticollis* (maize, sunflower) | 55 | 93 |
| *Diabrotica virgifera* (maize) | 601 | 2,089 |
| *Ostrinia nubilalis* (maize) | 3,046 | 11,080 |
| *Agriotes* / wireworm (all) | 2,036 | 5,387 |
| *Oulema melanopus* (wheat, barley) | 622 | 1,029 |
| *Sitobion avenae* (wheat aphid) | 1,847 | 2,049 |
| *Eurygaster integriceps* (sunn pest) | 100 | 447 |
| *Zabrus tenebrioides* (wheat) | 460 | 1,140 |
| *Psylliodes chrysocephala* (rapeseed) | 293 | 663 |
| *Phyllotreta* (rapeseed flea beetles) | 2,473 | 5,981 |
| *Brassicogethes aeneus* (pollen beetle) | 1,570 | 1,898 |
| *Ceutorhynchus pallidactylus* (stem weevil) | 852 | 2,520 |
| *Tetranychus urticae* (spider mite) | 624 | 785 |
| *Leptinotarsa decemlineata* (Colorado beetle) | 2,953 | 34,645 |
| *Lobesia botrana* (grape berry moth) | 277 | 1,229 |
| *Helicoverpa armigera* (cotton bollworm; maize, sunflower, soybean) | 7,075 | 25,836 |
| *Microtus arvalis* (common vole) | 738 | 3,182 |
| *Orobanche cumana* (sunflower broomrape) | 255 | 365 |

These show the insect, not the field damage, and include pinned specimens, so filtering is needed. Use: identifying insects in RGB close-ups where they are big enough (Colorado beetle, caterpillars, broomrape spikes) and a phone check by the agronomist. Not for damage seen from the drone.

*3. Damage data held by research groups (papers, no download; ask the authors):*
- **Cabbage stem flea beetle damage on young winter rapeseed, >20,000 images**: abstract at the IULS Iași congress, Oct 2026. A **Romanian** group: the best lead.
- Cereal leaf beetle damage, UAV RGB (MATE Hungary, *Remote Sensing* 18:58, 2026).
- Wheat aphid (*Sitobion avenae*) infestation, UAV RGB + deep learning (*Agriculture* 16:640, 2026).
- Flea beetle damage per oilseed rape plant, field photos (multistage deep learning, *AI in Agriculture* 2024).
- GranoScan (CNR Italy): wheat pests incl. *Oulema*, 910 real field images (*Front. Plant Sci.* 2024).
- Colorado beetle: POBED (TU Wien 2024), AgriScout field robot (832 images).
- Western corn rootworm pheromone-trap images (Serbia, Raspberry Pi traps).
- Common vole burrows, UAV, 6,100 annotated burrows (*Remote Sensing* 13:3191, 2021), and Iberian drone study (2025).
- Wild boar damage in maize, UAV RGB + LiDAR (Poland, *Agronomy* 15:238, 2025); wildlife damage segmentation, 14 sites, 360 ha (*Precision Agriculture* 2024).
- Broomrape in sunflower, UAV multispectral time series (Israel, *Smart Agric. Technol.* 10:100809, 2025).
- Spider mites in cotton, UAV multispectral (2018, 2025).
- *Tanymecus*, sunn pest, *Zabrus*: no image work found; Romanian institutes (INCDA Fundulea, SCDA stations) are the likely holders of photos.

**What this means:** public damage data covers chewing damage on soybean and maize leaves. For the Romanian pests the insects themselves are well photographed (GBIF), but damage data sits with research groups: ask them (Iași first), and collect our own on visits.

## On disk (2026-11-27)
- `data/agri/rgb_symptoms/<set>/`: each archive is unpacked next to itself into a folder of the same name, photos shrunk to 2048 px long side (`scripts/agri/shrink_symptom_sets.py --unpack-to`), with `sizes.csv` (original and new size) per folder. Archives are kept until deleted by hand.
- Loose-photo sets were shrunk in place. `maize_multiformat_bd` is left full size: its box CSVs use the iPhone-rotated sizes.
- Pixels are stored as captured (EXIF rotation ignored), so pixel labels stay valid after scaling by `w / orig_w`. ASDID was shrunk earlier with rotation applied (it has no coordinates).
- Maize NLB drone: `maize_nlb_drone/images_drone/` + `annotations_drone_2048.csv` (lesion lines scaled to 2048 px, ~0.9 mm/px).
- Skipped: the HEIC copy of the EscaYard photos, `Leaf_Aug.zip` (augmented copies).
- About 80 CCMT maize photos and 14 MH-SoyaHealthVision leaf photos are truncated or corrupt in the source: drop unreadable / part-grey images when building the dataset.

## Built dataset (2026-11-27)
`scripts/agri/build_symptom_dataset.py` -> `data/agri/symptom_dataset/` (train balanced to 600 per class with varied copies; val / test originals only; `neardomain_soy_uav/` held out). 40 classes after a visual check of 15 photos per class. Removed as bad data:
- PlantDoc entirely: web stock photos with watermarks, a food bowl and drawings as "healthy grape", tomato leaves as potato early blight, an NLB lesion labelled gray leaf spot. Potato early blight is gone with it (PlantDoc was its only source).
- CCMT maize grasshopper / leaf beetle / fall armyworm: photos of the insect, not of damage. CCMT maize "leaf blight": not NLB.
- maize multiformat "Corn Leaf Blight": mostly dry or senescent leaves.
- beet armyworm "mild": no visible damage.
- maize N-rate set (N0 / N75 / NFull) and wheat N-deficient set: no visible difference between rates.
- India wheat "leaf rust": pustules in stripes, looks like stripe rust.
- JIC wheat mildew: greenhouse pots, mildew not visible in most photos.
- GVLiD (grape) pads folders with byte-identical copies: black rot has 99 different photos behind 808 files.

Kept but weak: grape leaf blight vs esca look alike in GVLiD; Peru potato late blight photos are often whole plants with small lesions; maize eyespot (multiformat only) and maize N deficiency (npk set only) have under 100 photos.
