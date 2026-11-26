# Rescue & Humanitarian Market: Use Cases, Competition, Money

Researched 2026-10-30. Goes with `Product_Vision.md`. Older research (`Civilian_Use_Cases.md`) covers the navigation-module revenue line. **Update 2026-11-12:** Phase 0 revenue is now solar-park inspection (`Agri_Solar_Use_Cases.md`); rescue is one vertical of the platform (`Product_Vision.md`).

## Key findings
1. **Salvamont România is already well equipped with basic thermal drones.** Vodafone donated DJI Mavic 3T drones (40 delivered Dec 2025; reports of 150–250 drones nationally, one AI + thermal drone per county/local service). They also use 4G/5G "signal bubble" drones as mobile cell towers. → We **can't** sell "a drone with a thermal camera" in Romania. Our value has to be what DJI-donated drones don't do: **autonomous wide-area search beyond line of sight, link-loss autonomy, GPS-free navigation, delivery.**
2. **Others in Romania are already exploring parts of our idea:**
   - Gorj Salvamont tested a **night patrol drone** at Rânca that launches from a dock, patrols on its own, recharges, and sends thermal data to dispatch (presented at the FIPS meeting, Sinaia, March 2025; maker not named).
   - Sinaia planned a drone to **carry food and first-aid kits** to lost hikers, with camera + microphone to talk to them (date/supplier unclear).
   → Good news: the demand is real and Salvamont is open to new technology. Bad news: we're not the first; we need to find out who built these (possible partners or competitors).
3. **Phone detection exists as a product:** Lifeseeker (Centum, Spain) finds phones without coverage from the air; vendor claims 1,000+ rescues, 25 countries. Avalanche-beacon drones are still research (Univ. of Bologna, TUM). → Phase 3: partner/integrate rather than build.
4. **Humanitarian drones in conflict zones: no operational programme found (2026).** WFP's autonomous delivery work (AHEAD, with DLR) is ground robots. Armed drones are attacking aid convoys in Ukraine and Sudan; the ICRC warns drones make communities "paranoid". Experts (e.g. Nathaniel Raymond, Yale, co-author of humanitarian drone guidelines) argued drone aid delivery in Ukraine would add risk without much benefit. → Phase 4 is a long-term mission, not a market we can sell into now.
5. **Selling point: speed against ground teams, and it scales** (estimates 2026-11-11, to be checked with Salvamont's own numbers):

   | 1 km² searched by | Time | Notes |
   |---|---|---|
   | 10-person ground line, open meadow (30–50 m spacing, ~2 km/h) | ~1.5–2 h | + 1–3 h approach walk in the mountains |
   | 10-person ground line, forest (~20 m spacing, ~1 km/h) | ~5–8 h | rule of thumb: 20–100 searcher-hours per km² of forest |
   | 10-person careful grid, dense or steep forest (5–10 m spacing) | ~20–30 h | needed for an unresponsive person |
   | **One drone at 50 m, 8 m/s** (visible strip ~72 m) | **~20–30 min** | ~1 km² per battery; starts minutes after arrival |

   - **10–50× faster than a ground team** in forest, no approach walk, and it can fly at night when thermal works best. Detection on our test sets (v6 + software re-look, 2026-11-11): 83 % of people found in visible, 92 % in thermal, 95 % on NOMAD; comparable to a wide ground line, which also misses people.
   - **Easily parallel:** each drone takes its own segment (search areas are already split into 0.1–1 km² segments). Because the search is autonomous, **one operator can supervise several drones**; ground teams scale only with trained people, who must also walk in. 3 drones ≈ 3 km² per battery cycle.
   - **Honest limit:** dense canopy. The drone does not replace ground teams there; it clears the open and semi-open segments fast and sends teams to its alerts and to the forest it cannot see into. The pitch is **searcher-hours saved and time to first find**, not "no more ground teams".
   - This is also the difference from the DJI Mavic 3T drones Salvamont already has: those need one pilot each, flying and watching the video by hand.
   - Per km², all estimates: piloted drone with a human watching the video ~1–2 h (2 people per drone: pilot + observer; slower and lower flight for human eyes, ~45 m useful strip, fatigue after ~20–30 min; reviewing recorded footage afterwards adds ~1–2 h); **piloted drone + AI alerts ~30–60 min hand-flown, ~25–35 min on a waypoint mission** (1 pilot per drone, line of sight only); **autonomous drone + AI ~20–30 min, one operator for several drones** (beyond line of sight needs EASA specific-category approval). Piloted + AI already partly exists (DJI enterprise person detection), so our edge is small-person detection tuned for SAR, the re-look, link-loss autonomy and several drones per operator. D9 measures the drone against a human watching the same video.
   - **How many searches (Romania)?** Salvamont: ~6,500 rescue actions and 7,562 people in 2024 (4,080 in winter, mostly ski slopes); 7,247 actions / 8,025 people in 2025; 14,469 dispatch calls in 2021. No national count of searches for lost people is published. Clues: dog teams took part in 68 search operations in 2021 (a lower bound); Salvamont Bihor 2024: 7 interventions for 13 lost or stuck people out of 188 rescued. Our rough guess: ~250–650 lost / stuck cases a year, of which maybe 100–300 become real area searches. Searches by police, IGSU and gendarmerie (dementia, children, floods) come on top. Ask Salvamont's national dispatch for the real figure.
   - **Staffing shortage makes the pitch stronger:** 326 Salvamont rescuers employed nationally where 1,531 would be appropriate (head of Salvamont, Sabin Cornoiu); staffing coverage 17.85 %; no hiring for 3–4 years (March 2025). One rescuer supervising several search drones answers this directly. Sources: stiripesurse.ro (2024 report; "Oamenii sunt epuizați"), informat.ro (2025), spotmedia.ro (2021), salvamontbihor.ro (Raport de activitate 2024), g4media.ro, digi24.ro (2026-11-11 search).

6. **EU funding fits well:** Horizon Europe topic **HORIZON-CL3-2026-01-DRS-03** ("innovative tools… for search and rescue in hazardous conditions", explicitly mentions autonomous drones). Deadline **5 Nov 2026**: too soon for us, but this topic family recurs. Plan to join a consortium for the next call.

## Where the full product fits best
The sweet spot is where **rescue + GPS jamming + weak coverage** overlap. There every feature matters and governments pay:

| Area | Why | Buyer |
|---|---|---|
| **Eastern Estonia (Ida-Viru), Finnish Lapland, northern Norway (Finnmark)** | Daily GPS jamming (Finnmark: 294 days in 2023), huge remote areas, cold, few rescuers. | Rescue services, Red Cross SAR groups, police SAR (see red lines) |
| **Carpathians (Romania)** | Many interventions, forest + night + link loss; Salvamont open to tech. GPS mostly works. | Salvamont county services, county councils, mountain resorts |
| **Alps** | Rich rescue organisations (Air Zermatt, CNSAS, Bergwacht), avalanche search. | National rescue organisations |
| **Disasters (floods, earthquakes)** | Coverage down, roads cut, wide search areas. | IGSU / civil protection, Red Cross, EU rescEU |
| **Conflict-zone humanitarian (later)** | Jamming everywhere, roads cut. | ICRC, Red Cross, MSF, UN (donor-funded) |

## Competition
| Who | What | Gap we fill |
|---|---|---|
| DJI Matrice 30T / 4T, Mavic 3T | Cheap, excellent thermal drones flown by hand within visual range; dominant in rescue. | No real autonomy beyond line of sight, no GPS-free navigation, closed; growing EU/US concerns about Chinese suppliers. |
| Skydio X10 | Strong autonomy and obstacle avoidance; US. | Expensive, short range, needs GPS for wide-area search. |
| Teledyne FLIR, Parrot ANAFI USA | Thermal public-safety drones. | Same: hand-flown, short range. |
| Avy (NL), Everdrone (SE) | Emergency-response drone networks, AED delivery. | Urban/suburban, GPS-dependent. |
| Wingcopter (DE), Zipline (US) | Humanitarian/medical delivery. | Delivery only, no search, GPS-dependent. |
| Lifeseeker (ES) | Phone detection payload. | A component: potential partner. |
| Eagle Eyes (software) | Person detection live in the pilot app + desktop scanner, CalTopo integration; "150+ SAR, fire and police teams". | Runs on the phone/PC, not onboard; no published detection rates. Closest software competitor. |
| ADIAT (Texas SAR, free) | Desktop/live-stream "AI Person Detector" (v2.1, 2026) for SAR imagery. | Free: run it on our test sets for a direct comparison. |
| SARUAV (PL) | Post-flight photo analysis with neural networks; one documented real find (2021). | No published rates, no onboard detection. |
| Loc8 | Colour / thermal anomaly flagging, no learning. | Older approach. |
| DJI onboard detection (Matrice 4 / 30 series) | Generic person/vehicle detection in DJI's software. | DJI-only, not tuned for small/hidden people. |

**Detection software, as of 2026-11:** no product publishes recall at a fixed false-alarm rate on unseen locations. Papers often report AP50 on random frame splits (neighbouring video frames in train and test), which overstates results. Our selling point: onboard, no link needed, and honestly measured (see `Person_Detection_Plan.md`, findings 2026-11-08).
| Unknown Romanian makers (Rânca dock drone, Sinaia delivery drone) | Local pilots. | Find out who; could be partners. |

## Can we make money? Honest answer
**Yes, but not from mountain rescue alone, and not from conflict-zone aid for years.**

- **Mountain rescue alone is a small, poor market.** Teams are volunteer- or county-funded, and in Romania they already get DJI drones for free from sponsors. Great for pilots, credibility and press; weak for revenue.
- **The money comes from four places:**
  1. **Navigation module sales to civilian operators** (was Phase 0; now replaced by solar inspection, see `Agri_Solar_Use_Cases.md`): BVLOS inspection/delivery in jammed areas. Business customers, faster decisions. Rough price: €5–15k per unit + yearly software licence.
  2. **Grants** (years 0–3): Horizon Europe Cluster 3 (disaster resilience), EIC Accelerator, Interreg, ESA, Romanian/EU structural funds. A humanitarian mission scores well. Can realistically fund much of the R&D.
  3. **Public-safety procurement** (years 1–3+): rescue services, fire brigades, civil protection in the Nordics/Baltics/Alps, where budgets are bigger and jamming is real. Rough price: €30–100k per system + training + support contracts. Broaden from "mountain rescue" to **"search and rescue for emergency services"** (missing persons, floods, wildfires): a much larger market.
  4. **Services**: drone-search-as-a-service for counties/resorts/insurers; training; data analysis.
- **Conflict-zone humanitarian work** will be donor-funded projects with NGOs, probably at cost. It's the mission, not the profit centre.
- **What makes it a real business:** software that works on several airframes (recurring licences), a European non-Chinese supplier (procurement rules increasingly favour this), and certifications that are slow for others to copy.
- **Biggest money risks:** slow public tenders (6–18 months), DJI being "good enough" and cheap, hardware costs, certification time. Avoid building our own airframe until there are paying customers.

Rough path: grants + module pilots in year 1 → first paid rescue-service pilots in year 2 → repeatable sales in year 3. A sustainable company of 10–30 people is realistic; becoming huge would require the broader public-safety market.

## Next steps
1. Talk to **one Salvamont rescuer** (which features matter? what fails with DJI today?).
2. Find who built the Rânca dock drone and the Sinaia delivery drone.
3. Contact one rescue service in Estonia/Finland/northern Norway about jamming during searches.
4. Watch for the next Horizon CL3 DRS call; find a consortium to join.

## Sources
- [Vodafone delivers drones to Salvamont (Mobilissimo)](https://www.mobilissimo.ro/stiri-diverse/tehnologia-ajunge-in-varf-de-munte-vodafone-livreaza-drone-de-cautare-si-salvare-echipelor-salvamont)
- [Vodafone donation to Salvamont (Euronews RO)](https://www.euronews.ro/articole/vodafone-si-fundatia-vodafone-doneaza-echipamente-in-valoare-de-150-000-eur-catre)
- [Salvamont România and Vodafone drones (Euronews RO)](https://www.euronews.ro/articole/p-salvamont-romania-scrie-istorie-cu-ajutorul-vodafone-dupa-drone-de-salvare-comp)
- [From stretchers to drones and AI (Wall-Street.ro)](https://www.wall-street.ro/articol/IT-C-Tehnologie/314682/tehnologia-pe-munte-cum-a-ajuns-salvamont-de-la-targa-sfoara-si-suflet-la-drone-si-ai.html)
- [Vodafone & Salvamont #TechForGood (Economedia)](https://economedia.ro/137528.html)
- [AI drone search at Gherla (Actual de Cluj)](https://actualdecluj.ro/copilul-disparut-in-somes-la-gherla-cautat-cu-drona-cu-ai/)
- [Thermal drone search near Rânca (Gândul)](https://www.gandul.ro/actualitate/o-persoana-disparuta-in-zona-ranca-este-cautata-de-salvamontisti-cu-un-caine-si-o-drona-cu-termoviziune-19716032)
- [Night patrol drone, FIPS Sinaia (TPS/AGERPRES)](https://tps.co.il/articles/romania-unveils-groundbreaking-nighttime-patrolling-drone-at-european-ski-rescue-conference/)
- [Rânca night drone patrol (Stiri pe surse)](https://www.stiripesurse.ro/nighttime-drone-patrol-introduced-for-ranca-skiing-slopes-in-breakthrough-mountain-rescue-initiative_3603419.html)
- [Dock drone patrolling ski slopes (Puterea)](https://www.puterea.ro/?p=460472)
- [Sinaia supply drone for lost hikers (Profit.ro)](https://profit.ro/perspective/premiera-nationala-in-sinaia-o-drona-va-ajuta-turistii-rataciti-pe-munte-le-va-duce-alimente-si-truse-de-prim-ajutor-21231623)
- [Sinaia supply drone (Digi24)](https://www.digi24.ro/stiri/actualitate/premiera-nationala-in-sinaia-o-drona-va-ajuta-turistii-rataciti-pe-munte-le-va-duce-alimente-si-truse-de-prim-ajutor-2391249)
- [Eagle Eyes](https://www.eagleeyessearch.com/) and [its tool comparison](https://www.eagleeyessearch.com/blog/comparison)
- [ADIAT, Texas Search and Rescue](https://www.texsar.org/automated-drone-image-analysis-tool/)
- [Open Problems in Computer Vision for Wilderness SAR (SARUAV case)](https://arxiv.org/pdf/2307.14527)
- [Lifeseeker innovation award (Commercial UAV News)](https://www.commercialuavnews.com/centum-s-lifeseeker-wins-innovation-spotlight-at-commercial-uav-expo)
- [UNIBO avalanche drone test](https://www.unibo.it/it/ricerca/@@multilingual-selector/dcc87bf56c83417597baedb3081711a4/en)
- [TUM: locating avalanche victims with a drone](https://webarchiv.typo3.tum.de/EI/ls-rcs/rcs/vortraege/startseitenoarchsingleview/article/locating-avalanche-victims-with-a-drone-using-electromagnetic-beacons/index.html)
- [Why drones can't deliver aid to Ukraine (Devex)](https://www.devex.com/news/here-s-why-drones-can-t-be-used-to-deliver-aid-to-ukraine-102856)
- [Dubious prospects for cargo drones in Ukraine (War on the Rocks)](https://warontherocks.com/the-dubious-prospects-for-cargo-delivery-drones-in-ukraine/)
- [UN robots for food aid (Dawn)](https://www.dawn.com/news/1763576/un-plans-to-use-robots-for-food-aid-deliveries)
- [Armed drones threaten aid workers (AllAfrica)](https://allafrica.com/stories/202608190211.html)
- [UN aid chief: drones threaten aid work in Ukraine (CTV)](https://www.ctvnews.ca/world/russia-ukraine-war/article/un-aid-chief-warns-russian-drones-threaten-civilians-and-aid-work-in-ukraine/)
- [ICRC warns of shrinking access (The National)](https://www.thenationalnews.com/video/1Pacuf76/icrc-warns-of-shrinking-access-to-war-zones/)
- [Horizon CL3 Disaster-Resilient Society (REA)](https://rea.ec.europa.eu/funding-and-grants/horizon-europe-cluster-3-civil-security-society/disaster-resilient-society-europe_en)
- [HORIZON-CL3-2026-01-DRS-03 (EU Agenda)](https://euagenda.eu/events/2026/11/05/development-of-innovative-tools-processes-equipment-and-technologies-through-responses-to-disasters-and-emergencies-for-search-and-rescue-in-hazardo-horizon-cl3-2026-01-drs-03)
- [Finnmark GPS disruptions (High North News)](https://en.highnorthnews.com/politics/stops-registering-gps-disruptions-in-finnmark-northern-norway/212107)
