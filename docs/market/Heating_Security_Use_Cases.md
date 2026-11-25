# District Heating Leaks and Site Security: Two More Verticals

Researched 2026-11-12. Companion to `Agri_Solar_Use_Cases.md` and `docs/vision/Product_Vision.md` (one platform, several customers). Sources are mostly news, vendor and industry pages; **no Romanian prices were found for either service**, so every euro figure is an estimate to check with real quotes.

## Short answer
| | District heating leaks | Site security |
|---|---|---|
| Fit with our core | **High:** thermal anomaly search over an area, at night | **High:** thermal person detection at night + re-look |
| Pain in Romania | **Large and documented:** 30–37% of heat lost in city networks | Real (cable/panel theft) but thinly documented in Romania |
| Who pays | Municipal heating operators: slow, some near bankruptcy | Site owners via licensed guard companies |
| Season | **Winter** (needs cold): fills the gap left by solar | All year |
| Regulation | Night flights over cities: hard | Automated patrols: BVLOS approval; GDPR |
| Verdict | **Strong second line** for winter; pilot with one city | **Add-on** for solar/industrial customers through a guard-company partner, under strict limits |

## Rule that applies to every vertical (solar too)
Romanian law requires a **MApN approval (aviz)** for flights that photograph, film or map, unless another authorisation covers it (Law 73/2025 on control of national airspace; MApN aerial photo/video approval page, contact survol@mapn.ro). Thermal inspection imagery almost certainly counts. Build this into every job's lead time. To confirm with MApN which inspections need it and how long approval takes.

## District heating leak detection

### The pain in Romania
- Romania's centralised heating (SACET) networks total **4,380+ km** and serve ~**1.05 million customers** (EPG, 2025). Largest losses: Constanța, Iași, Arad.
- City networks lose **30–37%** of their heat; in Bucharest ~**€100M/year** (Horváth analysis, 2024).
- Bucharest 2024: **37.73% real losses**, 1.7 million MWh/year (Bucharest City Hall document).
- Bucharest 2026: 102 km of network rehabilitated, losses said to be down 3–4% (mayor's statement). CET Sud uses **twice the usual make-up water**, a sign of many leaks. Termoenergetica's debt to ELCEN is expected to reach **1.75 billion lei** in 2026; the system is described as near bankruptcy.
- Cities still on old central systems include Bucharest, Timișoara (Colterm), Cluj-Napoca (Termoficare Napoca, modernised neighbourhood plants), Oradea, Iași, Brașov, Constanța.

### It works elsewhere
- **Drone Systems** (Aarhus, Denmark, founded 2015) has inspected **30,000+ km** of district heating pipes. For HOFOR it flies Copenhagen's ~3,000 km network **at night** with thermal cameras and covers the whole network; ground methods cover ~50–70%. A two-person crew; results go on a map/cloud platform.
- HOFOR now combines drones (find the leak area) with acoustic sensors (pinpoint it).
- Others: Adven (Finland), Geofly (Germany); ENGIE built in-house drone teams. Academic work (KIT, DTU) on automated thermal leak detection: an AI niche, which is our strength.

### Prices (indirect only)
| Source | Figure |
|---|---|
| Satellite-monitoring vendor (marketing) | €220/km/year, "50% cheaper than drone scans", so drones ≈ **€440/km** implied |
| Same vendor | Finding a leak by drone flights or manual digging: €10–15k per leak |
| CORDIS (water pipes, not heating) | Ground detection €1,000–5,000/km; airborne €50–200/km |

Working assumption: **€200–450 per km** per survey.

### Rough size (estimate)
- All Romanian networks once a year: ~4,400 km × €200–450 ≈ **€0.9–2M/year**.
- For us, a first city contract covering 200–500 km ≈ **€40–225k**, flown over winter nights.

### Who pays, and the catch
- Buyers: **Termoenergetica București** / Bucharest City Hall, **CMTEB** (manages the EU-funded SACET modernisation), Colterm, Termoficare Napoca, and the operators in Iași, Brașov, Constanța, Oradea, Arad (names to confirm).
- **Payment risk:** some operators are deep in debt. Safer routes: work paid from EU-funded modernisation projects, or as a subcontractor to the companies doing rehabilitation work.
- **Flying:** night flights over streets and people in cities will need the "specific" category (SORA) and MApN approval; expect months of paperwork for the first city. Thermal images of streets can show people: privacy rules apply (see GDPR below).
- **Season:** only works with a big temperature difference: roughly November–March, at night. **Exactly the months solar thermography can't be done.**
- **Data we need from them:** the network map (GIS) so we search along pipe routes and ignore other warm spots.

## Site security (surveillance)

### What exists
- **Azur Drones / Skeyetech** (France): drone in a dock, autonomous patrols, launches on an intrusion alarm, operated by a guard. 45,000–62,000 autonomous BVLOS flights reported, 11 countries; **G4S** distributes it in 24 countries. In 2026 it is being acquired by **Tonner Drones** and turning toward **defence and government** customers.
- **Nightingale Security** (US): robot-as-a-service subscription (hardware, software, maintenance, operations). **Percepto**, **Rift** (France) also active.
- No public prices. A generic pricing guide suggests **$1,500–3,000/month** base fee per site plus usage.

### Romania
- **DroneFlight România** (2026, Dutch partner RomHold) sells drone surveillance and inspection as a service; first clients: logistics parks, energy/utilities, builders, industrial sites and **security companies**; partnered with Autel Robotics; helps with SORA paperwork. Competitor or partner (also in `Agri_Solar_Use_Cases.md`).
- No Romanian guard company found offering its own drone service. Pütz Security (Germany) is entering the market.
- **Guards are cheap:** ~3,250 lei net/month (eJobs via BZI). A 24/7 post needs ~4–5 people, roughly **€4–6k/month** in employer cost (our estimate). A drone at €1.5–3k/month only pays off if it replaces part of a post or speeds up alarm response. The sector is also under ANAF investigation for under-declared wages (62 firms), so price pressure is high. **The business case is weaker here than in Western Europe.**
- **Theft is real:** Romanian gangs arrested in Germany for stealing up to 80 km of copper cable from solar parks (2026; another group, >€1M damage). In Romania: a man in Timiș detained for stealing 40 panels (May 2026). Romanian park-theft statistics not found.

### Law
- **Private security is licensed** in Romania (Law 333/2003 on guarding sites and goods). Simplest route: we supply the technology; a **licensed guard company** sells and runs the service. To confirm with a lawyer.
- **GDPR** (EDPB Guidelines 3/2019 on video devices): film **only the premises**, not neighbours or public areas; try fences and patrols first (surveillance must be necessary); legal basis is usually legitimate interest; a **DPIA** is needed in most cases; signs/notices on site. ANSPDCP's own drone guidance not found.
- **Flight:** automated patrols without a pilot on site are BVLOS, "specific" category (SORA/PDRA). Plus MApN approval for imaging (see above).

### Our boundary (proposed, for `Red_Lines.md`)
If we do site security, only this:
- ✅ **Fenced private sites** (solar parks, industrial, logistics), for the site owner.
- ✅ Detection only: "a person is inside the fence here", alert to the guard; re-look to cut false alarms.
- ❌ No identifying people, no facial recognition, no number plates.
- ❌ No following anyone outside the site; the drone stays over the premises.
- ❌ No police, border, public-space, event or crowd surveillance; no state customers for this product.
- Footage kept only as long as needed (proposed: 30 days unless an incident is reported to police).
- Watch out: the market is drifting toward defence (Azur → Tonner). Partners and investors must accept these limits.

### Verdict
An **add-on, not a business of its own** at first: offer it to solar and industrial customers we already inspect, through a licensed guard company. The selling point is **alarm verification in 1–2 minutes at night** without sending a car, not replacing guards.

## How the calendar fits
| Months | Work |
|---|---|
| Apr–Oct | Solar thermography (needs strong sun); crop-damage season for insurers |
| Nov–Mar | District heating leaks (needs cold nights); building heat-loss audits |
| All year | Site security add-on; rescue work |

One team, one thermal drone (later our own payload), one AI pipeline.

## Next steps
1. Ask MApN (survol@mapn.ro) which inspection flights need an aviz and how long it takes. This affects solar too.
2. District heating: contact CMTEB and Termoficare Napoca (best-run network) for a pilot over part of the network this winter; ask for the network GIS map, typical leak-finding cost, and who pays.
3. Learn the trade: request a quote or case study from Drone Systems (Denmark); read the KIT thesis on automated thermal leak detection.
4. Security: talk to DroneFlight România and one licensed guard company (e.g. a Pütz Security contact) about alarm-verification pilots on a solar park; ask what a 24/7 post costs them.
5. Founders: decide the security boundary above and add it to `Red_Lines.md` together with the inspection amendment.

## Sources
- [Romanian heating networks lose 30–37%; Bucharest €100M/year (Economica)](https://www.economica.net/pierderile-din-retelele-de-termoficare-sunt-de-30-37-in-orasele-din-romania-in-bucuresti-ele-se-ridica-la-100-de-milioane-de-euro-pe-an_795719.html/amp)
- [Bucharest: losses equal heating 75,000 flats (Financial Intelligence)](https://financialintelligence.ro/ivan-echivalentul-incalzirii-zilnice-a-75-000-de-apartamente-se-pierde-in-bucuresti-din-cauza-retelelor-de-termoficare-vechi/)
- [ELCEN: losses too high in the network (Revista Biz)](https://www.revistabiz.ro/elcen-justifica-de-ce-nu-este-caldura-in-bucuresti-pierderi-prea-mari-in-retea/)
- [Bucharest heating system near bankruptcy (Digi24)](https://www.digi24.ro/digieconomic/energie/sistemul-de-termoficare-al-capitalei-in-pragul-falimentului-primarul-anunta-reforme-urgente-la-termoenergetica-83549)
- [2,000 tonnes of hot water lost every hour (Newsweek RO)](https://newsweek.ro/actualitate/motivul-pentru-care-bucurestenii-nu-au-suficienta-caldura-2000-tone-de-apa-fierbinte-se-pierd-in-fiecare-ora)
- [Bucharest heating network problems (Bugetul.ro)](https://www.bugetul.ro/bucurestenii-risca-sa-ramana-fara-caldura-si-apa-calda-in-mijlocul-iernii-reteaua-de-termoficare-are-probleme/)
- [CMTEB: SACET trunk-line modernisation completed](https://cmteb.ro/comunicate/20251013_Finalizare_lucrari_proiect_Modernizare_magistrale_termoficare_SACET.pdf)
- [EPG: Romanian district heating serves 1.05M customers (Agerpres)](https://agerpres.ro/economic/2025/02/14/epg-reteaua-de-sisteme-centralizate-de-incalzire-in-romania-deserveste-1-05-milioane-de-clienti-si-d--1422543)
- [District heating collapsing in big cities (Newsweek RO)](https://newsweek.ro/economie/termoficarea-centralizata-se-prabuseste-in-marile-orase-ce-solutii-exista)
- [Drones detect leaks in Copenhagen's grid at night (State of Green)](https://stateofgreen.com/en/news/drones-flying-over-copenhagen-at-night-detect-leakages-in-the-district-heating-grid/)
- [Drone Systems (DBDH)](https://dbdh.dk/drone-systems)
- [Checking your pipes from the air (DBDH)](https://dbdh.dk/checking-your-pipes-from-the-air/amp)
- [HOFOR combines drones and acoustics (DK Havenergi)](https://doi.dk/en/innovation/artikel/hofor-bruger-ny-teknologi-til-at-opdage-utaetheder-i-fjernvarmeroer)
- [Adven: drones to detect heat leakage](https://adven.com/news/drones-to-detect-heat-leakage/)
- [Geofly: district heating thermography](https://web.geofly.eu/en/services/thermographic-aerial-survey/district-heating)
- [ENGIE: drones and acoustic monitoring for district heating](https://innovation.engie.com/en/news/news/research-and-innovation/drones-and-electro-acoustic-monitoring-an-innovation-to-optimize-district-heating-networks/30511)
- [Lagrand: satellite district-heating monitoring (vendor pricing claims)](https://lagrand.ch/products/district-heating)
- [CORDIS: airborne vs ground leak detection costs](https://cordis.europa.eu/article/id/124946-from-ground-to-sky-to-detect-water-leaks/it?format=pdf)
- [KIT thesis on thermography leak detection](https://publikationen.bibliothek.kit.edu/1000192773)
- [Tonner Drones acquires Azur Drones (The Defense Post)](https://thedefensepost.com/2026/08/28/tonner-drones-azur-acquisition/)
- [Azur and G4S EMEA partnership (Security World Market)](https://www.securityworldmarket.com/me/News/Business-News/azur-and-g4s-agree-emea-distribution-partnership1)
- [Azur Drones profile (Robotics Press)](https://www.robotics.press/companies/azur-drones/)
- [Nightingale aerial security (Security Sales)](https://www.securitysales.com/news/nightingale-aerial-security/75988/)
- [Pricing subscription drone security (Monetizely)](https://www.getmonetizely.com/articles/how-to-price-subscription-based-drone-surveillance-amp-security-services)
- [Rift surveillance drones (DroneXL)](https://dronexl.co/2025/11/20/french-rift-surveillance-service-drones/)
- [DroneFlight România and Autel partnership (StartupCafe)](https://startupcafe.ro/unul-dintre-cei-mai-mari-producatori-chinezi-de-drone-intra-pe-piata-din-romania-printr-un-parteneriat-cu-o-firma-locala-tehnologii-pentru-politie-si-infrastructura-critica-108543)
- [DroneFlight remote-operated drones business (StartupCafe)](https://startupcafe.ro/antreprenor-roman-si-parteneri-olandezi-lanseaza-o-afacere-cu-drone-operate-de-la-distanta-investitii-de-pana-la-1-milion-eur-in-primul-an-108126)
- [Pütz Security enters Romania (Profit.ro)](https://profit.ro/povesti-cu-profit/exclusiv-foto-germanii-de-la-p-tz-security-vin-in-romania-avem-primele-contracte-planurile-companiei-privind-gama-de-servicii-si-angajarile-confirmare-22791153)
- [Security guard salary 2025 (BZI)](https://www.bzi.ro/ce-salariu-are-un-agent-de-paza-in-2025-venitul-difera-pentru-cei-care-lucreaza-in-sectorul-privat-5219554)
- [ANAF checks 62 guard companies (Profit.ro)](https://profit.ro/taxe-si-consultanta/anaf-controleaza-62-de-firme-de-paza-la-nivel-national-firmele-sunt-suspectate-ca-nu-declara-sau-subdeclara-veniturile-salariatilor-22357098)
- [Law 333/2003 on guarding sites and goods (Rubinian)](https://www.rubinian.com/legea-333-2003-privind-paza-obiectivelor-bunurilor-valorilor-si-protectia-persoanelor)
- [Romanians arrested in Germany for 80 km of solar-park copper cable (Digi24)](https://www.digi24.ro/stiri/externe/sase-romani-au-fost-arestati-in-germania-dupa-ce-au-furat-peste-80-de-kilometri-de-cablu-de-cupru-3615621)
- [10 Romanians arrested, solar-park thefts >€1M (Observator)](https://observatornews.ro/eveniment/10-romani-arestati-in-germania-dupa-furturi-din-parcuri-solare-paguba-de-peste-1-milion-de-euro-657907)
- [Timiș: man detained for stealing 40 PV panels (Agerpres)](https://agerpres.ro/justitie/2026/05/18/timis-barbat-retinut-de-politisti-pentru-furtul-a-40-de-panouri-fotovoltaice--1557459)
- [MApN aerial photo/video approval](https://www.defense.ro/aerial-photo-video-approval)
- [Law 73/2025 on control of national airspace](https://legislatie.just.ro/Public/DetaliiDocument/298142)
- [EDPB Guidelines 3/2019 on video devices](https://www.edpb.europa.eu/sites/default/files/files/file1/edpb_guidelines_201903_video_devices_en.pdf)
- [EDPB video devices summary (2026)](https://www.edpb.europa.eu/system/files/2026-04/summary_edpb_guidelines_201903_video_devices_en.pdf)
