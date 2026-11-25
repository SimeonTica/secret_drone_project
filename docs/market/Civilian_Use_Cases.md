# Civilian Use Cases: Is GPS-Free Navigation Useful?

> **Update 2026-11-12:** Phase 0 (early revenue) is now the **solar-park inspection service** (`Product_Vision.md`, `Agri_Solar_Use_Cases.md`). The navigation module is part of the shared core and still sellable on its own if a customer asks; this file covers that market. Demand looked thin, which is one reason it stopped being Phase 0.

Researched 2026-10-14. Companion to `Competitor_Research.md`. Sources are mostly press releases and news; no operator has published how it handles GPS loss.

## Short answer
Yes, but only for **specific** civilian operations: long flights (tens of km), beyond the pilot's sight (BVLOS), in or near GPS-interference zones (eastern Romania, the Black Sea coast, Poland, the Baltics), or where a spoofed drone could cause real harm. Short flights in quiet areas don't need it: GPS + VIO + a return-home failsafe is enough.

## Case study: MedLife lab-sample drones

### What exists
- Launched Nov 2023 by MedLife (Romania's largest private medical network) with **Skyy Network** (Australia), which provides software, risk models and operations.
- Routes in **western Romania**: collection points in Bihor (Aleșd, Beiuș, Marghita, Salonta) → labs in Oradea and Arad. Oradea–Arad is ~120 km, flown in under an hour: described as Europe's longest medical-sample drone route.
- Aircraft: 3 **Swoop Aero Kite** fixed-wing VTOL drones, fully autonomous, one pilot supervising several.
- Approved by the Romanian Civil Aeronautical Authority (AACR/RoCAA), county public-health directorates, and the Ministry of Defence.
- Planned expansion: Arad, Hunedoara, Mehedinți, Gorj, Timiș, Caraș-Severin.
- **Swoop Aero went bankrupt** (administration Oct 2024, liquidation Nov 2024); its assets were bought for ~$1M and became **Kite Aero**.
- **Jan 2026:** Skyy Network announced expansion of the network (new routes, more flights, more cities) and is hiring drone pilots. Which aircraft it flies now is unconfirmed.

### Does it need GPS-free navigation?
| For | Against |
|---|---|
| Long BVLOS routes (up to ~120 km): VIO alone would drift kilometres, so only absolute fixes (satellite matching) help over that distance. | Current routes are in **western Romania**, far from the known interference zones (Constanța, Dobrogea, Galați, Tulcea, Iași). No evidence of GPS problems there. |
| Medical cargo over towns: a **spoofed** drone flying confidently to the wrong place is a safety and regulatory problem, worse than a jammed one. | Their risk case was already approved without it, so there's no regulatory push today. |
| If the network expands **east** (Iași, Galați, Constanța), interference becomes a real operational risk. | Planned expansion counties are all west/south-west. |
| A one-off report says Romanian GPS problems can extend far inland. | Not confirmed for the west. |

**Verdict:** a **good reference customer later, a weak first customer now.** The pain isn't present on their current routes. Worth a conversation, framed as safety/spoofing resilience and readiness for expansion east.

### Who would actually buy
MedLife buys a delivery **service**. The navigation module would be bought by whoever builds or operates the aircraft: **Skyy Network** (operator) or the aircraft maker (**Kite Aero**, or whoever replaced Swoop). Pitch to them, with MedLife as the end user who benefits.

### Questions to ask Skyy Network
- Have you seen GPS anomalies on Romanian routes? Any aborted flights?
- What happens today if GPS is lost or spoofed mid-route?
- Did AACR ask about GNSS loss in your risk assessment (SORA)?
- Are eastern Romanian routes planned? Would GNSS resilience be a condition?
- Who decides on avionics: you, or the aircraft maker?

## Other civilian uses (ranked by fit)

| Use | Why it fits | Caveats |
|---|---|---|
| **Long-range medical/logistics delivery in eastern Europe** (Baltics, Poland, eastern Romania) | Long BVLOS flights, documented interference: Poland had partial GNSS interference on 48% of days in 2026 and civilian drones were lost; Baltic states banned drone flights near the Russian border. | Few operators yet; regulators may just ban flights in bad zones instead. |
| **Port, coastal and offshore inspection** (Constanța, Mangalia, Baltic coast, offshore wind) | Constanța/Mangalia are among Europe's highest-interference areas in 2026; no mobile coverage at sea, so cellular positioning fails. | **Water is textureless:** satellite matching only works near the coast or structures. Needs other aids offshore. |
| **Power-line, pipeline and rail inspection** (Transelectrica, Transgaz, CFR) | Long linear routes, often rural with weak mobile coverage; the line itself is a strong visual feature to match. | Many inspections are within visual line of sight and short. |
| **Large-area mapping and agriculture** in eastern Romania / Moldova border | Large distances, flat terrain near interference zones. | Uniform fields are hard to match; buyers are price-sensitive. |
| **Search and rescue, emergency services** near borders | Must keep flying when GPS fails. | Public procurement is slow. |

## Regulation
- EASA uses **SORA 2.5** for higher-risk ("specific" category) operations. GNSS is treated as an external service that must be **monitored**, with alerts when it degrades (JARUS STS-02).
- **No rule requires** GNSS-independent navigation. It can still help an operator's risk case (fewer loss-of-control scenarios), which may make approvals easier. To check with AACR or an operator who has done a SORA.

## What this means for us
1. Civilian demand exists but is **narrow**: long BVLOS flights in eastern Europe, coastal/port work, linear infrastructure.
2. Lead with **spoofing resilience and safety**, not just "flies without GPS". For civilian operators a drone that *knows* GPS is lying matters most.
3. Sell to **operators and aircraft makers**, not end users like MedLife.
4. Combine with cellular positioning where available (see `Competitor_Research.md`).
5. Next: contact Skyy Network (Romanian operations), an eastern-Europe delivery operator, and an infrastructure-inspection company.

## Sources
- [MedLife drone lab samples (Romania Insider)](https://www.romania-insider.com/society/romanian-medical-network-medlife-drone-lab-samples-2023)
- [MedLife press release (RO)](https://www.medlife.ro/comunicat-de-presa/transport-probe-biologice-cu-drone)
- [MedLife drone page (RO)](https://www.medlife.ro/laboratoarele-medlife/drone)
- [MedLife to transport lab samples (Unmanned Systems Technology)](https://www.unmannedsystemstechnology.com/2023/11/medlife-to-transport-lab-samples-with-drones/)
- [MedLife + Skyy Network (Unmanned Airspace)](https://www.unmannedairspace.info/aam-uam-route-and-programme-news/medlife-and-skyy-network-partner-to-introduce-romanias-first-medical-delivery-network/)
- [Oradea–Arad route (ZF English)](https://www.zfenglish.com/capital-market/medlife-set-to-transport-lab-samples-between-oradea-and-arad-via-22184138)
- [Skyy Network expansion (sUAS News, Jan 2026)](https://www.suasnews.com/2026/01/skyy-network-to-hire-drone-pilots-for-expanded-medical-missions/)
- [Swoop Aero bankruptcy (DroneXL)](https://dronexl.co/2024/10/22/drone-delivery-pioneer-swoop-aero-files-for-bankruptcy/)
- [Swoop Aero liquidation (Startup Daily)](https://www.startupdaily.net/topic/business/drone-delivery-startup-swoop-aero-lands-in-liquidation/)
- [Swoop Aero sale (Capital Brief)](https://www.capitalbrief.com/article/inside-swoop-aeros-tumultuous-sale-99c58285-fa85-4bc5-b452-f3b433fd99aa/)
- [Constanța among most jammed areas (Newsweek RO)](https://newsweek.ro/international/constanta-printre-cele-mai-afectate-zone-din-europa-de-bruiaj-rusesc-gps-inaintea-exploziei-dronei-maritime)
- [GPS signal in Romania over a month (Europa Liberă)](https://romania.europalibera.org/amp/cum-a-fost-semnalul-gps-în-românia-în-ultima-lună-/32918573.html)
- [Romania GPS problems can extend inland (RNT Foundation)](https://rntfnd.org/2023/10/26/romania-gps-problems-can-extend-far-inland-report/)
- [Black Sea & Romanian airspace GNSS interference (Spire)](https://spire.com/blog/space-reconnaissance/gnss-interference-report-black-sea-romanian-airspace/)
- [Constanța sea-drone incident (Romania Insider)](https://www.romania-insider.com/ucraine-russian-jamming-drone-constanta-romania=june-2026)
- [Romanian Chief of Defence Staff on GPS jamming (Militarnyi)](https://militarnyi.com/en/news/chief-of-defense-staff-of-romania-russians-are-jamming-gps-signals-in-country/)
- [Civilian drones lost in northern Poland (Dronewatch Europe)](https://www.dronewatch.eu/multiple-civilian-drones-lost-due-to-severe-gps-interference-in-northern-poland/)
- [GPS malfunctions across Poland (Euronews)](https://www.euronews.com/my-europe/2026/08/25/phones-drones-and-ships-running-blind-as-gps-malfunctions-across-poland)
- [Baltic GPS jamming and drone restrictions (Yahoo/AP)](https://www.yahoo.com/news/articles/know-russias-gps-jamming-operation-163006622.html)
- [Spoofing threats to medical delivery drones (arXiv)](https://arxiv.org/pdf/2005.01503)
- [GNSS performance for SAIL III UAS operations (Drones journal)](https://doi.org/10.3390/drones9110776)
- [JARUS STS-02](http://jarus-rpas.org/wp-content/uploads/2023/07/jar_doc_6_sora_sts_02_edition1.0.pdf)
