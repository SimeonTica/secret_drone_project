# Civilian Leads: GPS-Free Navigation

> **Update 2026-11-12:** these are **navigation-module** leads (civilian operators); no longer Phase 0, which is now the solar inspection service (`docs/market/Agri_Solar_Use_Cases.md`). DroneFlight Romania (solar inspection) is also a solar partner lead. Rescue & humanitarian leads: `Rescue_Humanitarian_Leads.md`. The Estonian PPA lead falls under the open question in `Red_Lines.md` section 1.

Researched 2026-10-14. Follows `Civilian_Use_Cases.md`. For each use case: who has **documented** GPS problems, and who **likely needs** the module.

**Evidence level:**
- 🔴 **Documented:** public reporting that this organisation (or its exact area/activity) lost drones or had to stop flying because of GPS interference.
- 🟠 **Strong fit:** operates long or BVLOS flights inside a documented interference zone, but no public report of its own problems.
- 🟡 **Possible:** right type of operation, but outside known interference zones or with unclear current activity.

**Important finding:** almost no *company* has publicly said "we lost drones to jamming". Companies don't advertise failures. The documented losses come from government agencies and news reports about anonymous professional pilots. For companies, the outreach itself has to confirm the pain.

---

## 1. Long-distance medical / logistics delivery

| Lead | Country | Level | Why | Angle |
|---|---|---|---|---|
| **Farada Group / LabAir** | Poland | 🟠 | Poland's first commercial BVLOS medical flights (Feb 2022): ALAB lab in Warsaw ↔ hospitals in Sochaczew, Pułtusk; routes ~60–80 km; reports 133,000+ km flown in 16 months. Further routes requested to Łomża, Ostrów Mazowiecki, Ostrołęka (north-east Poland, closer to Kaliningrad/Belarus). Mentions of a Gdańsk–Hel link (unconfirmed; Gdańsk had significant interference on 70% of days in May–June 2026). | Ask about GPS problems on north-eastern routes and any coastal plans. ⚠️ Also does defence work (Wartownik contract; now controlled by investor JRH). Pitch only the civilian side. |
| **Skyy Network** (MedLife's operator) | Romania / Australia | 🟡 | Runs MedLife lab-sample flights (Bihor–Arad, up to ~120 km), expanding in 2026 and hiring pilots. Routes in western Romania, no documented interference. | Spoofing safety + readiness for routes further east. See `Civilian_Use_Cases.md`. |
| **Aviant** | Norway | 🟡 | Ran Helsinki's medical drone pilot (Oct–Nov 2025, 7 km, CITYAM/EU-funded). Norwegian operator; northern Norway (Finnmark) had GPS jamming on 294 days in 2023, so bad that authorities stopped logging it. Unconfirmed whether Aviant flies there. | Ask where they fly and whether Finnmark / Baltic routes are planned. |
| **Forum Virium Helsinki** (City of Helsinki innovation company) | Finland | 🟡 | Organised the Helsinki pilot, aimed partly at crisis resilience. A public buyer that cares about resilience. | Pitch "deliveries that keep working when GPS is jammed" as a crisis-readiness feature. |
| **Wing (Alphabet)** in Finland | Finland | 🟡 | Large-scale parcel delivery in Finland. Big company, unlikely to buy from a startup early. | Long-shot; skip for now. |

## 2. Port, coastal and offshore work

| Lead | Country | Level | Why | Angle |
|---|---|---|---|---|
| **Klaipėda port area operators** + **Lithuanian professional drone pilots** | Lithuania | 🔴 | June 2025: GPS jamming near Kaliningrad up 7×; professional pilot Saulius Balčiūnas reports two colleagues' drones crashed; **commercial drone flights banned in the Klaipėda port area**; worst along the coast and Curonian Lagoon. Military suggested "visual navigation" as a workaround. | Find the Klaipėda port authority and Lithuanian drone service companies; the ban shows a clear unmet need. Contact via the pilot community (e.g. Nida Air Park, head Bronius Zaronskis). |
| **Gdańsk / Gdynia / Sopot drone service companies** | Poland | 🔴 (area) | May 2026: several commercial and recreational drones crashed into the Baltic or became uncontrollable in the Tricity area; spoofing suspected. Poland's telecom institute told drone users to avoid flying. Companies not named. | Find Tricity drone service firms (filming, port/shipyard inspection, survey) and ask directly. Good place for first civilian discovery calls. |
| **Port of Constanța** (CN Administrația Porturilor Maritime Constanța) | Romania | 🟠 | Constanța/Mangalia among Europe's highest-interference areas (2026); port avoided radio jamming of drones because it would disrupt its own AIS/GSM. Uses drones? Not confirmed; it bought an anti-drone system in 2026. | Ask whether they or their contractors use drones for inspection/security and what happens near the jammed coast. Romanian lead: easy to meet in person. |
| **Baltic Power** (ORLEN + Northland Power) offshore wind | Poland | 🟡 | Poland's first offshore wind farm, first power July 2026, operations base in Łeba. PM Tusk said GPS interference disrupted offshore wind construction (experts disputed it for large ships). Germany planned drone spare-part deliveries to offshore wind farms. | Long-term lead for drone logistics/inspection offshore. Note: open water is hard for satellite matching; turbines and coast help. |

## 3. Power lines, pipelines, infrastructure inspection

| Lead | Country | Level | Why | Angle |
|---|---|---|---|---|
| **Estonian Environmental Board** (Keskkonnaamet) | Estonia | 🔴 | Reported close calls on an inspection flight near Jõhvi (Ida-Viru) from GPS interference. Civilian agency doing environmental monitoring. | Strong civilian lead with documented pain. Ask what they fly and how they cope. |
| **Hepta Airborne** + **Elektrilevi** | Estonia | 🟠 | Hepta inspects **100% of Estonia's medium-voltage lines** for Elektrilevi with long-endurance BVLOS drones (H19: up to 3 h); aims for hundreds of km per flight. Eastern Estonia (Narva, Ida-Viru) has daily jamming and spoofing; TTJA says jammers affect drones as soon as they rise above the treetops. Lithuanian utility (Lietuvos Energija, now Ignitis) is an investor. | **Best-fit lead overall:** long BVLOS linear flights, civilian, inside a jammed zone, a drone maker that could integrate a module. Ask how they cover Ida-Viru lines. |
| **DroneFlight Romania** | Romania | 🟡 | New Romanian BVLOS service company (€300k start, up to €1M investment): energy/utilities, perimeter patrol, solar inspection, drone-in-a-box. Helps clients get SORA approvals. | Romanian, early-stage, could become a partner and test site. Ask whether clients have assets in Dobrogea / near Galați. |
| **Transelectrica** | Romania | 🟡 | National grid operator; planned to buy 9 drones for line inspection (~5 years ago). Lines cross Dobrogea and the east (interference zones). Current drone status unknown. | Check public procurement (SEAP/SICAP) for drone contracts first. Slow public buyer. |
| **Polish company offering GPS-independent autonomous inspection** (EU EEN listing, Aug 2026) | Poland | n/a | Polish deep-tech firm offering drones + AI for wind/solar inspection "operating independently of the GPS signal". **Possible competitor or partner**, not a customer. | Identify the company via the [EEN listing](https://een.ec.europa.eu/partnering-opportunities/integrated-system-autonomous-drones-and-ai-software-automate-inspection). |

## Government (gray area: civilian law enforcement, not military)

| Lead | Country | Level | Notes |
|---|---|---|---|
| **Estonian Police and Border Guard Board (PPA)** | Estonia | 🔴 | Lost drones in Ida-Viru; security sector damage >€500k in 3 months; crews hit by jamming at launch; PPA says it is upgrading drones. Border surveillance: civilian law enforcement, but close to the line you drew on 2026-10-12. Decide before contacting. |

---

## Suggested first 5 contacts
1. **Hepta Airborne** (Estonia): best fit; ask how they handle Ida-Viru.
2. **Estonian Environmental Board**: documented close calls, civilian.
3. **Farada Group / LabAir** (Poland): long BVLOS medical routes heading north-east; civilian side only.
4. **A Tricity (Gdańsk) drone service company** and **a Lithuanian coastal one**: documented area losses; find names via local drone associations (e.g. UAV Chamber Poland member list).
5. **DroneFlight Romania**: local partner and possible test operator.

Questions for all: see `Competitor_Research.md` (civilian outreach questions) and `Civilian_Use_Cases.md` (Skyy Network questions).

## Sources
- [Farada Group BVLOS medical authorisation (Unmanned Airspace)](https://www.unmannedairspace.info/uncategorized/farada-group-authorised-to-begin-first-bvlos-drone-medical-deliveries-in-poland/)
- [Poland's first long-haul hospital drone connection (Notes from Poland)](https://notesfrompoland.com/2022/02/17/hospitals-launch-polands-first-long-haul-drone-delivery-connection/)
- [JRH takes control of Farada Group (Comparic, PL)](https://comparic.pl/przelomowa-akwizycja-jrh-przejmie-kontrole-nad-farada-group-nalezaca-do-liderow-technologii-dronowej-w-europie/)
- [Farada defence contract (XYZ.pl)](https://xyz.pl/?p=183630)
- [Skyy Network expansion (sUAS News)](https://www.suasnews.com/2026/01/skyy-network-to-hire-drone-pilots-for-expanded-medical-missions/)
- [Helsinki medical drone pilot (City of Helsinki)](https://www.hel.fi/en/news/drones-deliver-medical-supplies-to-a-health-station)
- [Healthcare drone deliveries (Forum Virium Helsinki)](https://forumvirium.fi/en/healthcare-delivery-drones/)
- [Helsinki pilot (DroneLife)](https://dronelife.com/2025/11/03/helsinki-pilots-drone-medical-supply-transport/)
- [Finnmark stops registering GPS disruptions (High North News)](https://en.highnorthnews.com/politics/stops-registering-gps-disruptions-in-finnmark-northern-norway/212107)
- [Norwegian GPS jamming almost daily (Arctic Today)](https://arctictoday.com/russian-jamming-is-now-messing-up-gps-signals-for-norwegian-aviation-practically-every-day)
- [Drone chaos on Lithuania's coast (LRT, June 2025)](https://www.lrt.lt/en/news-in-english/19/2586184/drone-chaos-on-lithuania-s-coast-gps-jamming-near-kaliningrad-increased-sevenfold)
- [Lithuanian coast drones crash (Baltic Sentinel)](https://balticsentinel.eu/8266822/russian-gps-jamming-near-kaliningrad-disrupts-lithuanian-coast-causing-drones-to-crash-or-fly-out-of-control)
- [GPS jamming incidents continue in Lithuania (LRT, Mar 2026)](https://www.lrt.lt/en/news-in-english/19/2862230/gps-jamming-incidents-reported-by-pilots-continue-in-lithuania-regulator-says)
- [Civilian drones lost in northern Poland (Dronewatch Europe)](https://www.dronewatch.eu/multiple-civilian-drones-lost-due-to-severe-gps-interference-in-northern-poland/)
- [GPS malfunctions across Poland (Euronews)](https://www.euronews.com/my-europe/2026/08/25/phones-drones-and-ships-running-blind-as-gps-malfunctions-across-poland)
- [Constanța port anti-drone system (USM)](https://en.usm.media/anti-drone-system-implemented-in-the-port-of-constanta/)
- [GPS jamming before Constanța explosion (Jurnalul)](https://jurnalul.ro/stiri/observator/bruiaj-gps-constanta-explozie-drona-port-1035092.html)
- [Constanța lessons (Forumul Securității Maritime)](https://www.forumulsecuritatiimaritime.ro/anti-drone-defence-of-romanias-territorial-waters-and-port-infrastructure-lessons-from-the-incident-in-the-port-of-constanta-5-june-2026/)
- [Baltic Power (Northland Power)](https://www.northlandpower.com/en/projects-and-updates/baltic-power-polish-offshore-wind.aspx)
- [Tusk: GPS interference disrupts offshore wind (Baltic Sentinel)](https://balticsentinel.eu/8302965/baltic-sea-power-under-pressure-russia-s-gps-warfare-in-kaliningrad-disrupts-poland-s-offshore-wind-construction-says-prime-minister-tusk)
- [Drones to deliver spare parts to German offshore wind (Baltic Wind)](https://balticwind.eu/drones-will-deliver-spare-parts-to-offshore-wind-farms-in-germany/)
- [Estonia losing drones to GPS interference (ERR)](https://news.err.ee/1609590611/estonia-losing-drones-to-russian-gps-interference)
- [New Russian jammer on Estonia's eastern border (ERR)](https://news.err.ee/1609752713/russia-s-new-jammer-increases-gps-interference-on-estonia-s-eastern-border)
- [GPS jamming damage over €500,000 (ERR)](https://news.err.ee/1609759581/damage-from-russia-s-gps-jamming-amounts-to-over-500-000-estonia-says)
- [Estonia: 100% of power lines inspected by drones (e-Estonia)](https://e-estonia.com/estonia-the-only-country-in-the-world-where-100-of-power-lines-are-inspected-by-drones/)
- [Hepta Airborne raises €2M (EU-Startups)](https://www.eu-startups.com/2021/02/estonian-startup-hepta-airborne-raises-e2-million-to-grow-its-drone-based-power-line-inspection-and-analysis-solutions/)
- [Hepta power line inspection drones](https://heptainsights.com/power-line-inspection-drones/)
- [DroneFlight launches Romanian BVLOS services (Romania Insider)](https://www.romania-insider.com/business/droneflight-launches-romanian-bvlos-drone-services-eur-300000)
- [Transelectrica buys drones (Profit.ro)](https://www.profit.ro/povesti-cu-profit/energie/video-document-transelectrica-isi-cumpara-drone-pentru-a-depista-avariile-si-a-verifica-lucrarile-la-sistemul-de-transport-al-energiei-angajatii-nu-vor-mai-urca-pe-stalpi-20394347)
- [Polish GPS-independent inspection offer (EU EEN)](https://een.ec.europa.eu/partnering-opportunities/integrated-system-autonomous-drones-and-ai-software-automate-inspection)
- [UAV Chamber Poland members](https://pisb.pl/en/members/)
