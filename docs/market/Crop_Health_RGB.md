# Plant Health from RGB Drone Images: Vineyards and High-Value Crops

Research started 2026-11-21. This revisits the "crop health: skip" row in `Agri_Solar_Use_Cases.md`, but narrows the question: what an ordinary RGB camera can find, in which crops, for whom.

## Short answer

| Crop | Verdict | Why |
|---|---|---|
| **Vineyards** | **Worth a pilot** | Big area (≈187,000 ha). Outdoor rows that suit drones. A quarantine disease (flavescence dorée) is spreading in Romania. A Romanian team already has RGB drone data. |
| **Greenhouse tomatoes / cucumbers** | **Not with drones (for now)** | Indoors there is no GPS, little height and people in the rows. Big glasshouses buy rail or fixed cameras (iUNU, Fermata, Viscon). Small tunnels can't pay. |
| **Field tomatoes** | Weak | Early blight and late blight lesions are too small to see from survey height with RGB. |
| **Flowers** | Skip | The Romanian sector is tiny (growers of about 1.5 ha) and imports dominate. |

## What RGB can and can't see

- **RGB sees only what the eye sees**: lesions, yellowing, red leaves, dead or missing plants, gaps in the canopy, hail damage. Multispectral cameras (red-edge, NIR) catch stress earlier, before symptoms show.
- **RGB "health maps" (VARI, ExG, TGI) work on a closed green canopy.** They break down where soil shows between plants: in harvested fields their correlation with NDVI was r < 0.15. In vineyards the rows between vines are soil or grass, so **we have to mask the vine pixels first**. Our detector and segmentation work does that.
- **Height decides what is detectable:**
  - **Leaf-level disease** (downy mildew spots) needs millimetre pixels, so the drone flies 1–3 m above the canopy. The Cluj study below did this with a DJI Mini 2 and still got only mAP50 ≈ 0.54–0.57.
  - **Vine-level problems** (a whole vine yellow or red, dead, missing, hail-hit) are visible from a normal survey height of 20–40 m. Albetis et al. reached 95 % accuracy for esca with a CNN on UAV RGB.
- **The same limit applies to tomatoes.** A 2024 study says drone ML gives "poor results" for early late blight because the resolution at that distance is too low.

## Vineyards

### Market and need
- **Area:** about 187,000–188,000 ha in Romania (2022–2023, OIV/Statista), 8th in the world. About one third of it is in Moldova (the Romanian region).
- **Flavescence dorée** (a quarantine phytoplasma, spread by a leafhopper):
  - first found in Botoșani in 2021;
  - then several eastern counties in 2022–2024;
  - western Romania in 2024;
  - **two outbreaks in the south in 2025**.

  Status: "present, restricted distribution, under eradication" (EPPO). Infected vines must be found and pulled out, and people find them today by walking the rows. Symptoms (red or yellow leaves, unripe shoots) show in Aug–Sep, at vine level, so they are visible in RGB.
- **Downy mildew:** long outbreaks in 2023 across Europe. Romanian wine output fell 19.8 % in 2024 (hail and drought). We found no number for Romanian losses to mildew alone.
- **Slopes:** Romanian growers already use DJI spraying drones because tractors can't work slopes after rain (≈ 70 €/ha spraying service, DJI case study). Drones are therefore already accepted in vineyards.

### What a product could look like
1. **Vine-by-vine map at 20–40 m** (the main product):
   - missing, dead and weak vines (for replanting and yield);
   - **suspect vines for flavescence dorée and esca in Aug–Sep**;
   - hail damage for insurers (see the Agra/Groupama lead in `Agri_Solar_Use_Cases.md`).

   This is close to our panel-by-panel solar report: every problem gets a row/vine position on the map.
2. **Close-flight downy mildew scouting at 1–3 m**: later, and only on hotspot blocks, because it is slow and current accuracy is weak.
3. **Thermal for water stress** (CWSI): canopy temperature shows which vines are thirsty. This is well established in research (e.g. Bellvert et al.), and we already have a thermal pipeline. We have not checked demand in Romania.

### Competition and prices
- **Chouette** (France): AI per vine from tractor cameras or drones, flavescence dorée detection, €5M raised (Demeter, Kubota). French sources quote **≈ 10–20 €/ha** for automated flavescence dorée detection, falling with area. The provider is not named, so that figure isn't confirmed as Chouette's price.
- **UK vineyard mapping firm:** a fee per visit plus £3–8/acre. A 30-acre survey costs ≈ £345, which is **≈ £28/ha**.
- **Agremo / Solvi:** generic plant-count and health software (Agremo Starter ≈ $1,650/yr, an unverified third-party figure). They are not vineyard-specific.
- **Romania:** Skyline Drones lists disease analysis (2021 KPMG report). The USAMV Bucharest research uses multispectral. We found no Romanian provider of vine-level disease maps.

### Possible partner: the Cluj team
- Székely et al., *Heliyon* 2024 (open access, CC BY), "Bacterial-fungicidal vine disease detection with proximal aerial images". Authors are from TU Cluj-Napoca (Automation), Babeș-Bolyai (CS) and USAMV Cluj; Levente Tamás is the corresponding author.
- **Data:** ≈ 10,000 RGB images, May–Oct 2023, DJI Mini 2 at 1–3 m. Most of it is from Romania:
  - USAMV Cluj collection;
  - Apoldu de Sus (Sibiu);
  - Lechința, Sebeș-Apold, Bonțida;
  - Șimleu Silvaniei, Carastelec, Diosig, Beltiug;
  - plus Hungary, Croatia and Bordeaux.
- **Results:** YOLOv8, "unhealthy leaf" class, mAP50 0.48–0.57. The authors say small, distant leaves hurt recall, and higher flights did worse.
- **Licence:** the dataset licence is **not stated**, and the linked GitHub repo (`tamaslevente/vineye`) returned 404 for us. Ask the authors. They could be a research or data partner (shared Romanian data, grant projects). They are not a competitor.

## Greenhouse tomatoes and cucumbers

- **Area:** protected vegetables grew from 1,700 to 3,600 ha (quoted by the agriculture minister; the period is unclear). Most of it is small plastic tunnels.
- **Programul Tomata 2026:** 1,500 € per year for each grower, with at least 1,000 m² in protected cultivation, and other vegetables are now allowed too. This shows the typical customer is a small farm that won't pay for analysis.
- **Big glasshouse projects:**
  - Vectr Fresh: 10 ha, from March 2027;
  - Roșii Românești (Citronex): € 20M hydroponic tomatoes;
  - Green Tech International: geothermal, 10 ha growing to 50 ha.

  These are the only customers who could pay. Glasshouses like these use **fixed or rail cameras and robots**, not drones:
  - iUNU LUNA (camera on rails, a tomato product);
  - Fermata (any camera, photos twice a day);
  - Ecoation;
  - Viscon EVA;
  - Arugga ViewNetic.
- **Indoor drones** are still at the R&D or early product stage. Examples are Corvus Drones, the TU Delft + Royal Brinkman + Mapture drone with radio beacons, and the Metafarmers cherry tomato UAV (94 % fruit counting). All of them need special navigation without GPS.
- **Pests:** Tuta absoluta leaf mines can be detected in close RGB leaf photos (U-Net/Mask R-CNN, YOLOv8), but only at leaf distance.
- **Verdict:** not a drone business for us now. If we ever go in, it would be software for cameras fixed in a few large glasshouses. That is a different product and a different sale.

## Flowers
The Romanian sector is small. Recent data is missing; 2006 data shows 160 ha of greenhouses, 67 % of them carnations, with a typical grower at ≈ 1.5 ha. Demand is met by imports (≈ € 40M from the Netherlands in 2021). The work is also indoors, so the same limits apply as for greenhouse vegetables. **Skip.**

## Training data (commercial use only)

| Dataset | What | Licence | Use? |
|---|---|---|---|
| **EscaYard** (Zenodo 10362567, Spain) | UAV orthomosaics + 3D + geotagged phone photos, esca status per vine | CC BY 4.0 | **Yes**, for vine-level esca |
| Roboflow "disease-leaf-grapevine" | leaf photos: healthy, black rot, esca | CC BY 4.0 (as listed) | Pretraining only; these are leaf photos, not drone images |
| PlantDoc | leaf photos in the wild, incl. tomato | CC BY 4.0 | Pretraining only |
| PlantVillage | lab leaf photos | **unclear** (CC0 vs CC BY-SA 3.0) | Check before use; transfers poorly to drones anyway |
| Merlot downy mildew (Mendeley) | 99 tractor RGB images | CC BY-NC-ND | **No** (non-commercial) |
| PlantWild | in-the-wild leaves | CC BY-NC-ND | **No** |
| Cluj vine set (Székely 2024) | ≈ 10k UAV RGB, mostly Romanian | not stated | Ask the authors |

Lab and leaf-photo datasets don't transfer well to drone images, so the useful data will be **our own flights** (as with solar).

## Fit with what we have
- **Reusable:**
  - tiling plus small-object detection;
  - RGB–thermal alignment (`scripts/pv/sample_report_rgb.py`);
  - per-object reports with position (the panel row/column idea becomes vine row/position);
  - the analyst-check workflow.
- **New work:** vine row segmentation, an orthomosaic or geo-referencing pipeline, and vine-level classes (missing/dead/weak/FD-suspect/esca-suspect/hail).
- **Season clash:** vineyard symptoms peak in May–Sep, which is also the best solar thermography season (high irradiance). Both rely on the same people and drones in summer.
- **Partner:** DroneFlight (or any operator) could fly vineyards too, so the same white-label model as solar works.

## Next steps (proposed)
1. **Discovery calls in winter:**
   - 3–5 large wineries;
   - ANSVSA or county phytosanitary offices (who surveys for flavescence dorée, how, at what cost);
   - Agra / Groupama (vineyard hail claims).

   Ask whether they would pay ≈ 15–30 €/ha for a vine-by-vine map.
2. **Email the Cluj team** (Levente Tamás): ask about the dataset licence and a possible collaboration.
3. **Download EscaYard** and check it (licence file, labels, image resolution).
4. **One test flight in Aug–Sep 2027** on a partner vineyard at 20–40 m, together with a ground check.
5. Don't build anything for greenhouses or flowers now.

## Sources
- [Székely et al. 2024, Heliyon: vine disease detection with proximal aerial images (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11301173/)
- [Albetis et al. 2019, UAV multispectral for flavescence dorée and trunk disease (Remote Sensing)](https://mdpi.com/2072-4292/11/1/23/htm)
- [Albetis et al. 2017, flavescence dorée from UAV (Remote Sensing)](https://mdpi.com/2072-4292/9/4/308)
- [Kerkech et al., vine disease in UAV multispectral images (arXiv)](https://arxiv.org/pdf/1912.05281)
- [Zottele et al. 2022, RGB vs multispectral drones for grapevine yellows](https://openpub.fmach.it/retrieve/08601c30-8ccb-4fb7-9312-69147908db60/2022%20Extreme%20viticulture%20Zottele%2017-22.pdf)
- [Downy mildew detection on debina vineyards, UAV RGB (Information 2024)](https://www.mdpi.com/2078-2489/15/4/178)
- [EPPO: flavescence dorée in Romania](https://gd.eppo.int/taxon/PHYP64/distribution/RO) · [EPPO reporting note](https://gd.eppo.int/reporting/article-8491)
- [Statista: vineyard area in Romania](https://statista.com/statistics/559412/surface-area-of-land-under-vines-in-romania) · [Charlois: Romanian vineyards](https://charlois.com/en/?p=26624)
- [Economica: Romanian wine output −19.8 % in 2024](https://www.economica.net/productia-de-vin-a-romaniei-a-scazut-in-2024-cu-198-pana-la-37-milioane-de-hectolitri_829605.html/amp)
- [DJI: vineyard spraying in Romania](https://ag.dji.com/case-studies/agras-t50-vineyard-romania)
- [Plein Champ: automated flavescence dorée detection (prices)](https://www.pleinchamp.com/actualite/la-detection-de-la-flavescence-doree-de-la-vigne-s-automatise) · [INRAE: remote-sensing start-ups](https://www.inrae.fr/en/news/remote-sensing-dossier-three-budding-projects)
- [UK vineyard drone mapping prices](https://www.gbvg.uk/node/13122)
- [FitGap: Agremo pricing (third party)](https://us.fitgap.com/products/026211/agremo)
- [KPMG Romania: drones in agribusiness (2021)](https://assets.kpmg.com/content/dam/kpmg/ro/pdf/2021/Monitoring-with-drones-in-agribusiness-EN.pdf)
- [RGB vs multispectral indices (arXiv 2505.07840)](https://arxiv.org/html/2505.07840v1) · [RGB indices on harvested fields (ISPRS 2025)](https://isprs-archives.copernicus.org/articles/XLVIII-G-2025/163/2025/)
- [Late blight: drone resolution limits (arXiv 2409.17119)](https://arxiv.org/abs/2409.17119)
- [FreshPlaza: Romanian protected vegetables](https://www.freshplaza.com/europe/article/9790254/romanian-domestic-vegetable-production-increasing/) · [Vectr Fresh 10 ha](https://www.freshplaza.com/latin-america/article/9877081/romania-vectr-fresh-advances-towards-10-hectare-tomato-production-in-2027/) · [Roșii Românești € 20M](https://www.romania-insider.com/polish-group-hydroponic-tomatoes-farm-dec-2025) · [Green Tech geothermal greenhouses](https://balkangreenenergynews.com/romanian-company-to-build-geothermal-hydroponic-greenhouses-on-50-hectares/)
- [Programul Tomata 2026 (BZI)](https://www.bzi.ro/programul-tomata-2026-aprobat-oficial-termen-limita-15-aprilie-pentru-cereri-si-subventii-de-1-500-euro-pentru-fermieri-5466420)
- [Greenhouse Grower: computer imaging for greenhouse diseases](https://www.greenhousegrower.com/technology/computer-imaging-for-early-detection-of-greenhouse-diseases/) · [TechCrunch: Fermata](https://techcrunch.com/2025/01/07/fermata-uses-computer-vision-to-detect-diseases-and-pests-in-plants/) · [TechCrunch: iUNU](https://techcrunch.com/2022/03/16/iunu-uses-robots-to-keep-an-eye-on-greenhouse-crops)
- [TU Delft: self-flying greenhouse drones](https://tudelft.nl/en/2022/tu-delft/self-flying-drones-that-monitor-greenhouse-diseases-and-pests) · [Greenhouse Grower: Corvus and other scouting drones](https://www.greenhousegrower.com/?p=161062) · [Cherry tomato UAV without GNSS (arXiv)](https://arxiv.org/html/2505.00995v1)
- [Tuta absoluta YOLO detection (PMC)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12130032/)
- [Dutch embassy: ornamentals and cut flowers in Romania](https://www.agroberichtenbuitenland.nl/actueel/nieuws/2023/08/30/market-study-release-ornamentals-and-cut-flowers-in-romania)
- [EscaYard dataset (PMC)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11106823/) · [PlantDoc (GitHub)](https://github.com/pratikkayal/PlantDoc-Dataset) · [Roboflow grapevine leaf disease](https://universe.roboflow.com/wsai/disease-leaf-grapevine) · [Merlot downy mildew (Mendeley)](https://data.mendeley.com/datasets/yxf2yv5ymt) · [PlantWild (HF)](https://huggingface.co/datasets/Voxel51/PlantWild)
