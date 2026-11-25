# Solar and Farming: Can They Pay the Bills?

Researched 2026-11-12. Question: rescue brings almost no cash for years (public buyers, grants, slow procurement). Can solar-park inspection or farming bring revenue **now**, without throwing away the rescue work? Sources are mostly trade press and vendor blogs; **no Romanian price list was found**, so every euro figure below is an estimate to check with real quotes.

## Short answer
- **Solar inspection: yes, as a service, soon.** Real buyers with budgets, a fast-growing Romanian fleet, simple flights. Crowded globally, but the Romanian market looks thin on local providers. Our tech edge is small; the business is the service.
- **Farming: mostly no, for cash.** The best tech fit (fawn rescue) is run by volunteers on subsidies. The one farming buyer with money and pain is **crop insurers** (damage assessment), still a hypothesis.
- **Recommendation:** make solar thermography the new Phase 0 (replacing the navigation module as the cash source), keep rescue as the long-term product, and validate crop insurance as a second line.

## Solar parks

### The market in Romania
- Installed solar passed **8.5 GW** in Aug 2026; ~1.8 GW added Jan–Aug 2026 (1 GW utility-scale); industry expects **~2.5 GW added in 2026**, another record. 2025 added 2.2 GW.
- Roughly half is prosumers (rooftops); utility-scale parks are an estimated **4–5 GW** and growing ~1–1.5 GW/year.
- Big parks are being built: 1 GW Dama/Damar (Arad, completion ~2028), OMV Petrom + CE Oltenia 550 MW, Simtel's park on degraded land, Studina (CWP Europe), Allview 46 MWp.
- O&M (operation and maintenance) is ~1–3% of total investment over 20 years; inspection is part of that budget.

### What buyers pay (estimates)
| Source | Price |
|---|---|
| Vendor blogs (mostly US) | $150–500 per MW for drone thermography of utility-scale parks; manual inspection $800–1,200/MW |
| One market report | $15–30/MW (outlier, uncorroborated) |
| Romania | **Not public.** TÜV Rheinland Romania sells aerial PV inspection on quote only |

Working assumption: **€150–400 per MW** per inspection. A pilot covers **50–100 MW/day** (vendor claim).

### Rough size (estimate)
- Annual inspection of all Romanian utility parks: 4–5 GW × €150–400/MW ≈ **€0.6–2M/year** total market.
- Acceptance inspections of new parks (EPC hands the park to the owner): ~1–1.5 GW/year ≈ **€0.15–0.6M/year**.
- **For us, year 1:** 300–600 MW inspected ≈ **€45–240k**, i.e. 5–10 flight days plus analysis. The 5-year plan currently expects €0–30k revenue in year 1.

### Competition
- **Software platforms:** Sitemark (Belgium), Raptor Maps (US, moving to drone docks and robots), SenseHawk, SkyVisor, vHive, DroneDeploy, Pix4D. DJI FlightHub 2 has a free basic thermal tool.
- **Service networks:** Zeitview (large pilot network), Cyberhawk.
- **Romania:** TÜV Rheinland Romania; Skyline Drones (thermal/RGB, mostly power lines and wind, 2021 info); **DroneFlight Romania** (new BVLOS services company, lists solar inspection; also in `outreach/Civilian_Leads.md`).
- A Polish firm offers GPS-independent drone + AI inspection for wind/solar (see `Civilian_Leads.md`).

### Where we could be better
- **Analysis speed and cost:** our detection pipeline (tiling, small-object detection, thermal + visible) transfers to hotspot / diode / soiling detection; automated reports cut the expensive human part.
- **Local, Romanian-speaking, cheap**, able to be on site in days.
- **Eastern Romania:** if parks near Constanța / Tulcea / Galați see GPS jamming, our navigation work becomes a real advantage. **Unverified.** Ask operators.
- Weak spots: no track record yet; customers may ask for the IEC TS 62446-3 thermography standard and a certified thermographer.

### What it takes
- An off-the-shelf thermal drone (DJI Mavic 3T / Matrice 4T class, est. €5–10k, check current price). For a **service**, DJI is fine; the "no DJI" rule in `Product_Vision.md` is about our own payload.
- EU drone operator registration + A2 certificate of competence + liability insurance; parks are fenced and away from people, so most flights should fit the open category (check with AACR).
- **MApN approval (aviz)** for aerial photography/filming/mapping is likely needed per job (Law 73/2025); see `Heating_Security_Use_Cases.md` → "Rule that applies to every vertical".
- A sample report from one real park (do the first one free).

## Farming

| Use | Tech fit | Who pays | Verdict |
|---|---|---|---|
| **Fawn rescue before mowing** (thermal search of meadows) | Excellent: small warm body in grass = our thermal person detector | Volunteer associations. Germany gives them a fixed €3,000 per drone (€2.1M budget in 2026); Swiss service is free to farmers. 22,400 fawns saved on ~250,500 ha in one German season | **No cash.** Good for thermal training data and goodwill; Romania has no such programme |
| **Crop damage assessment for insurers** (hail, storm, drought, wildlife) | Medium: mapping + AI segmentation, not our detector | Insurers: Agra Asigurări (market leader) hit record claims (41% of insured farmers reported damage) and was recruiting 50 damage assessors; Groupama is the other big agri insurer | **Best farming lead.** Hypothesis: drones speed up assessment in peak season. Ask Agra and Groupama |
| **Wildlife damage (boars, bears)** | Medium | State compensation via evaluation commissions (HG 3/2023); no drone use found | Low priority; small, bureaucratic |
| **Livestock counting / finding animals** | Good (thermal) | Farmers; only research projects in Europe (RISE Sweden, NIBIO reindeer), commercial players in NZ/US | Low willingness to pay; skip for now |
| **Spraying, crop health (NDVI)** | Spraying: none. Vine-level health from RGB: medium | Farmers, wineries | Spraying: skip (DJI/XAG dominate). Revisited 2026-11-21: vineyards worth a pilot, greenhouses/flowers no. See `Crop_Health_RGB.md` |

Funding note: AFIR's farm digitalisation scheme (DR-27, up to €100k per farm, drones eligible) was in public consultation in Aug 2025; 2026 call status unconfirmed. If it opens, farmers could pay for drone services with grant money.

## How it fits the plan
- **Red lines:** `Red_Lines.md` §1 allows civilian companies "navigation module only". Inspection services need a one-line amendment (civilian inspection services ✅). No conflict with the mission otherwise.
- **Rescue benefits:** flight hours, a clean safety record, operator certificates and SORA experience are exactly what rescue services and EASA will ask for later.
- **Cost:** founder time. Keep the rescue outreach (Salvamont) going at low intensity.
- **Grants:** humanitarian funds won't pay for this; revenue replaces them in years 1–2.

## Next steps
1. Both founders agree on the red-lines amendment.
2. Get 2–3 real quotes for a 50 MW park inspection (TÜV Rheinland RO, DroneFlight, a Polish provider) to learn the price.
3. Discovery calls: O&M companies (**Nomad Electric Services**, 260 MWp pipeline in Romania; **Monsson Operation**), park owners/EPCs (Allview Energy, Electrica, Simtel, CWP Europe), **DroneFlight** (partner or subcontractor), **Agra Asigurări** and **Groupama** (crop damage).
4. Ask every solar contact: how often do you inspect, who does it, what do you pay, what is wrong with today's reports, any GPS problems (east)?
5. Buy or rent a thermal drone, get the A2 certificate, inspect one park for free, publish the sample report.
6. ~~Adapt the detector to PV defects (public PV thermal datasets first).~~ Done 2026-11-17 (`deim_dfine_s_pv_r` e2: ~95 % of real faulty panels found on Vietnam test, ~92 % on India test). The model is as good as the public data allows; the public PV data was deleted locally on 2026-11-25 (labels kept). **Next improvement comes only from our own flights** (step 5).

## Sources
- [Romania's solar capacity exceeds 8.5 GW (pv magazine, Aug 2026)](https://www.pv-magazine.com/2026/08/04/romanias-solar-capacity-exceeds-8-5-gw/)
- [Romania on course for another record solar year (pv magazine, Jun 2026)](https://www.pv-magazine.com/2026/06/25/romania-on-course-for-another-record-solar-year/)
- [Romania installs 2.2 GW of solar in 2025 (pv magazine)](https://www.pv-magazine.com/2026/01/14/romania-installs-2-2-gw-of-solar-in-2025/)
- [Prosumers neck and neck with commercial PV (Balkan Green Energy News)](https://balkangreenenergynews.com/prosumers-in-romania-are-neck-and-neck-with-commercial-pv-plants-in-capacity/)
- [Prosumers: 3.4 GW PV + 800 MW storage (Romania Insider, Mar 2026)](https://www.romania-insider.com/romania-prosumers-storage-pv-capacity-march-2026)
- [S&P Global on Romania's 1 GW solar project (Romania Insider)](https://www.romania-insider.com/sp-romania-solar-project-july-2026)
- [Rezolv 1 GW Damar project (Enerdata)](https://www.enerdata.net/publications/daily-energy-news/rezolv-targets-eus-largest-solar-park-1-gw-damar-project-romania.html)
- [OMV Petrom and CE Oltenia 550 MW (ChemXplore)](https://chemxplore.com/news/solar-parks-construction-omv-petrom)
- [Simtel's largest solar park (Business Forum)](https://www.businessforum.ro/energy/20251120/simtel-completes-romanias-largest-solar-park-on-degraded-land-2581)
- [Allview Energy 46 MWp (Business Forum)](https://businessforum.ro/energy/20260219/allview-energy-completes-46-mwp-solar-plant-in-southern-romania-2889)
- [CWP Europe Studina (Balkan Green Energy News)](https://balkangreenenergynews.com/rs/cwp-europe-pustio-u-rad-najveci-solarni-park-u-rumuniji-studina/)
- [Nomad Electric Services expands O&M in Romania](https://nomadelectric.com/news/nomad-electric-services-expands-om-footprint-in-romania-our-pipeline-reaches-260-mwp-solar-and-350-mwh-bess/)
- [Cutting O&M costs in solar parks (pv Europe)](https://www.pveurope.eu/maintenance/investor-newsletter-cutting-om-costs-solar-parks)
- [Drone solar inspection cost 2026 (Averroes, vendor blog)](https://averroes.ai/blog/how-much-does-drone-solar-panel-inspection-cost-2026)
- [AI vs manual inspection cost (Omdena, vendor blog)](https://www.omdena.com/blog/solar-panel-inspection-cost-ai-vs-manual)
- [Solar farm drone inspection market (Marketintelo)](https://marketintelo.com/report/solar-farm-drone-inspection-market)
- [TÜV Rheinland Romania aerial PV inspection](https://www.tuv.com/romania/en/aerial-inspection-of-pv-systems.html)
- [KPMG Romania: drones in energy (2021)](https://assets.kpmg.com/content/dam/kpmg/ro/pdf/2021/Monitorizarea-drone-industria-energetica-EN.pdf)
- [Best solar inspection software 2026 (Sitemark, vendor)](https://www.sitemark.com/research/best-solar-inspection-software/)
- [Raptor Maps (Robotics Press)](https://www.robotics.press/companies/raptor-maps/)
- [Drones for fawn rescue: €2.1M funding (top agrar)](https://www.topagrar.com/betriebsleitung/news/rehkitzrettung-21-mio-eur-fur-drohnen-mit-warmebildtechnik-a-20023627.html)
- [Fawn rescue 2026 BLE funding rules (drohnen.de)](https://www.drohnen.de/80125/rehkitzrettung-2026-ble-foerderung-fuer-drohnen-mit-waermebildkamera-antrag-fristen-regeln/)
- [Millions in funding for fawn rescue (Drones Magazin)](https://www.drones-magazin.de/en/articles/millions-in-funding-for-fawn-rescue/)
- [Swiss farmers use drones to find fawns (Swissinfo)](https://www.swissinfo.ch/eng/swiss-farmers-use-drones-to-find-sheltering-fawns%2c-to-save-them-from-equipment-harm/80342439)
- [Agra Asigurări record claims (Profit.ro)](https://profit.ro/povesti-cu-profit/financiar/asigurari/agra-asigurari-anunta-cifre-record-pentru-dosarele-de-dauna-peste-41-dintre-asigurati-au-raportat-pagube-in-acest-sezon-agricol-21660931)
- [Agra recruits 50 damage assessors (Revista Biz)](https://www.revistabiz.ro/agra-asigurari-recruteaza-50-de-evaluatori-de-daune-agricole/)
- [Groupama crop damage guide](https://www.groupama.ro/wp-content/uploads/2025/12/Indrumator_daune_la_culturile_agricole-standard_sept2023.pdf)
- [Wildlife damage in Cluj (Actual de Cluj)](https://actualdecluj.ro/?p=313582)
- [RISE: drone and AI livestock monitoring](https://www.ri.se/en/what-we-do/projects/drone-and-ai-assisted-livestock-monitoring)
- [NIBIO: counting reindeer with drones and AI](https://nibio.no/en/news/counting-reindeer-using-drones-and-artificial-intelligence)
- [Farm digitalisation call up to €100k (Meat-Milk)](https://meat-milk.ro/en/article/digitalizarea-fermelor-apelul-de-100000-euro-intra-in-consultare-publica-in-septembrie-2025-0habVvxD)
