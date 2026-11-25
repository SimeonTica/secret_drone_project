# Product Vision: Autonomous Thermal Search Platform

Written 2026-10-30 as a rescue-and-humanitarian drone; **reframed 2026-11-12 (DRAFT, both founders to agree)**. Reason: rescue brings almost no cash for years (small public buyers, grants, slow procurement), while other customers need the same technology and pay now. Research: `docs/market/Agri_Solar_Use_Cases.md`, `Heating_Security_Use_Cases.md`, `Rescue_Humanitarian_Market.md`, `Civilian_Use_Cases.md`.

## One line
A drone that searches an area on its own with thermal and visible cameras and flags what doesn't belong (a missing person, a failing solar panel, a thirsty vine), even when GPS fails.

## Mission
Help people, never end lives. Unchanged: **we do not sell to armies**; `Red_Lines.md` applies to every customer. New: civilian inspection services are allowed (needs the §1 amendment, see "What changes elsewhere").

## The core: one platform, several customers
The product is the core. Each customer type ("vertical") is a different use of it.

| Core capability | Solar | Crop insurers / vineyards | Rescue |
|---|---|---|---|
| **Autonomous area coverage:** plans and flies a search pattern, keeps going when the link drops | Whole park, row by row | Damaged fields, vineyard blocks | Search sector beyond line of sight |
| **Thermal + visible anomaly detection** (tiling, small objects, both cameras combined) | Hotspots, failed diodes/strings, broken or soiled modules | Water stress, damage extent | People under trees, in snow, at night |
| **Re-look:** descends or zooms over uncertain detections before alerting | Close-up of each defect for the report | Confirms damage boundaries | Fewer false alarms for rescuers |
| **Onboard AI (Jetson)** | Optional (reports can be made after the flight) | Optional | Essential (alerts in real time) |
| **GPS-free navigation** (VIO + map matching) | Parks in jammed eastern Romania (unverified) | Rarely needed | Deep valleys, forest, jammed borders |
| **Reports and alerts** | Defect list + map, per IEC TS 62446-3 if asked | Damage map for the claim | Alert to the rescuer's phone/tablet |
| **Privacy by design** | Blur/discard people and plates | Same | Record only what the mission needs |

## Customers (verticals)

| # | Vertical | Who pays | Money when | Role |
|---|---|---|---|---|
| 1 | **Solar-park thermography** | O&M companies, park owners, EPCs (acceptance inspections) | **Months** | Cash now, flight hours, sample reports |
| 2 | **Crop-damage assessment** | Crop insurers (Agra Asigurări, Groupama) | 2027 season, if validated | Second cash line, seasonal |
| 3 | **Vineyards and orchards** (water stress, irrigation) | Wine estates, fruit growers | 2027+ | Test; only high-value crops beat free satellite images |
| 3b | **District heating leaks** (night thermal over buried pipes) | City heating operators (Bucharest, Cluj, Timișoara, …), EU-funded modernisation projects | Winter 2026–27 pilot, if a city agrees | Winter work when solar can't be flown; payment risk with indebted operators |
| 3c | **Site security add-on** (intruder alerts on fenced sites) | Site owners via a licensed guard company | With solar customers | Add-on only, under the boundary in `Heating_Security_Use_Cases.md` |
| 4 | **Mountain rescue and civil protection** | Salvamont, ISU/IGSU, Nordic rescue services, sponsors | Years 2–3 | Hardest customer, highest value, the mission |
| 5 | **Humanitarian aid** | ICRC, Red Cross, MSF, UN agencies | Year 3+ | Only under `Red_Lines.md` |

Not pursued: crop spraying and large-field crop-health maps (DJI/XAG and satellites already cover them); fawn rescue as revenue (volunteer-run on subsidies; still useful for thermal training data and goodwill).

## How we pick the main business
Whichever vertical **pays, renews and refers** becomes the main business. That may turn out not to be rescue, and that is acceptable.
- Review every 6 months, together.
- Compare: revenue, repeat customers, margin, length of the sales cycle, how much each customer improves the core, fit with the mission.
- Rescue stays in the plan as long as the core keeps getting better for it, even if another vertical pays the bills.

## Phases

### Phase 0: Solar inspection service, now → ~month 6
- Off-the-shelf DJI thermal drone; **our** AI does the analysis and the report. (The "no DJI" rule is about our own payload, not about services.)
- EU operator registration, A2 certificate, liability insurance; first park inspected for free to produce a sample report.
- Adapt the detector to PV defects (public PV thermal datasets first).
- Rescue: keep the Salvamont conversations going at low intensity.

### Phase 1: Own payload, ~months 3–12
- Jetson + thermal/visible camera + our software on an **existing** PX4 drone (DJI is closed: no low-level control).
- Autonomous coverage, onboard detection, re-look, link-loss behaviour, GPS-free navigation.
- **Solar parks are the test site:** fenced, repeatable, safe, paying. Then a pilot with **one Salvamont team** and, if possible, one rescue service in a GPS-jammed area (Estonia / Finland / northern Norway).
- 2027 growing season: validate crop insurers and one vineyard estate.

### Phase 2: From service to product, ~year 2
- Sell or license the payload + software to inspection operators and rescue services, not only flights.
- EASA "specific category" approval for BVLOS (needed for large parks and for rescue alike).
- Rescue only: precise drop of light aid (radio, blanket, first-aid kit, meds; ≤3 kg), night/snow localisation (`Localization_Algorithm.md` → "Rescue terrain"), disaster response with IGSU and Red Cross.

### Phase 3: Own aircraft and more sensors, year 2–3+
- Own cold-rated VTOL airframe only if customers ask and existing airframes limit us.
- Rescue: radio relay, phone/avalanche-beacon detection (each needs ANCOM/spectrum licences).

### Phase 4: Conflict-zone humanitarian use, year 3+
Only through humanitarian organisations, only with the consent arrangements they negotiate, only under `Red_Lines.md`. Reality check (2026): no humanitarian organisation runs delivery drones in an active conflict yet; armed drones attack aid convoys (Ukraine, Sudan) and the ICRC warns more drones make communities more suspicious. This phase has to be earned with years of safe flights and an NGO partner that wants it.

### What happened to the navigation module
It was Phase 0 as a product of its own, sold to civilian BVLOS operators. Demand looks thin (`Civilian_Use_Cases.md`). It is now part of the core; still sellable on its own if a customer asks.

## What changes elsewhere (to do)
- [ ] `Red_Lines.md` §1: add "✅ Civilian inspection services (solar, agriculture, insurance, district heating)"; the navigation-module-only limit goes.
- [ ] `Red_Lines.md`: decide the site-security boundary (fenced private sites, detection only, no identification, no tracking off-site, no state/public-space surveillance); proposal in `Heating_Security_Use_Cases.md`.
- [ ] Ask MApN which inspection flights need an aerial-imaging approval (aviz) and how long it takes.
- [ ] `Financial_Plan_5Y.md`: years 1–2 revenue from solar services; lower reliance on humanitarian grants.
- [ ] Outreach: solar and insurer leads list (see `Agri_Solar_Use_Cases.md` → Next steps).
- [ ] Company name/brand: neutral, not rescue-only.

## Open questions
1. Do both founders accept that rescue might not end up as the main business?
2. How long do we run a service business before selling the payload as a product?
3. When do we switch solar flights from DJI to our own PX4 payload?
4. Rescue: same aircraft for search and delivery, or two?
5. Which PX4 airframe for Phase 1 (VTOL vs multirotor)?
6. Partner's view on all of the above, especially `Red_Lines.md`.
