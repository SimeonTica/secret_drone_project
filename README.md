# Search-and-Delivery Drone for Rescue and Humanitarian Aid

A long-range drone that finds people in harsh terrain and gets help to them, even when GPS and radio links fail.

**Status (Nov 2026):** early stage. Two founders in Romania (ML + aerospace engineering). Currently building the **person detection module** (milestone D0: research and environment setup). Repository holds planning, research and technical design documents; code will follow in `detection/`.

> ⚠️ **Private repository.** Contains business plans, financials, leads and outreach. Keep it private.

## Mission
Help people, never end lives. We work with **rescue services, civil protection and humanitarian NGOs, not armies**. Rules we commit to: [`docs/vision/Red_Lines.md`](docs/vision/Red_Lines.md) (draft, pending both founders' sign-off).

## What the drone does
- **Finds people:** thermal + visual cameras with onboard AI spot a person under trees, in snow, at night.
- **Searches on its own:** autonomous area search beyond line of sight; keeps searching when the link drops and reports back on reconnect.
- **Navigates without GPS:** cameras + IMU (visual-inertial odometry) plus satellite/terrain map matching.
- **Delivers help:** drops a radio, thermal blanket, first-aid kit or medicine next to the person.
- **Later:** cold-rated own airframe, radio relay, phone/avalanche-beacon detection, conflict-zone humanitarian use (only through humanitarian organisations).

## Roadmap (phases)
| Phase | What | When |
|---|---|---|
| 0 | GPS-free navigation module (also sold to civilian BVLOS operators for early revenue) | now → ~month 9 |
| 1 | Autonomous search payload (Jetson + cameras + software) on an existing PX4 drone; pilot with Salvamont | ~months 3–12 |
| 2 | Precise delivery, night/snow localization, EASA approvals, disaster response | ~year 2 |
| 3 | Own airframe, radio relay, phone/beacon detection | year 2–3+ |
| 4 | Conflict-zone humanitarian use with NGOs | year 3+ |

Details: [`docs/vision/Product_Vision.md`](docs/vision/Product_Vision.md).

## Documents (`docs/`)

```
docs/
├── vision/       product vision, red lines
├── detection/    person detection module (current work)
├── navigation/   GPS-free navigation and simulation
├── market/       market, competitors, use cases
├── outreach/     leads and outreach messages
└── finance/      5-year financial plan
```

**Vision and principles** (`docs/vision/`)
- [`Product_Vision.md`](docs/vision/Product_Vision.md): product, features, phases, open questions
- [`Red_Lines.md`](docs/vision/Red_Lines.md): who we sell to, what the product never does, data, contracts (draft)

**Person detection, current work** (`docs/detection/`)
- [`Person_Detection_Plan.md`](docs/detection/Person_Detection_Plan.md): requirements, milestones D0–D9, metrics, technology decisions table
- [`Person_Detection_Technical.md`](docs/detection/Person_Detection_Technical.md): architecture guide: features/queries/attention, D-FINE / DEIM / RF-DETR, tiling, geolocation, confirmation, thermal, pipelines, code structure

**GPS-free navigation** (`docs/navigation/`)
- [`Localization_Algorithm.md`](docs/navigation/Localization_Algorithm.md): retrieval + probabilistic reranking + alignment; rescue-terrain extensions
- [`Implementation_Roadmap.md`](docs/navigation/Implementation_Roadmap.md): milestones M0–M8 (offline on real datasets first)
- [`Simulation_and_Model_Plan.md`](docs/navigation/Simulation_and_Model_Plan.md): software stack, drift experiments, model options
- [`Laptop_Simulation_Setup.md`](docs/navigation/Laptop_Simulation_Setup.md): WSL2 + Gazebo + PX4 SITL on the laptop
- [`How_Drones_Fail_Without_GPS.md`](docs/navigation/How_Drones_Fail_Without_GPS.md): failure modes under jamming/spoofing

**Market** (`docs/market/`)
- [`Rescue_Humanitarian_Market.md`](docs/market/Rescue_Humanitarian_Market.md): use cases, competition, how we make money
- [`Competitor_Research.md`](docs/market/Competitor_Research.md): GPS-denied navigation competitors
- [`Civilian_Use_Cases.md`](docs/market/Civilian_Use_Cases.md): Phase 0 navigation-module market

**Outreach** (`docs/outreach/`)
- [`Rescue_Humanitarian_Leads.md`](docs/outreach/Rescue_Humanitarian_Leads.md): rescue services, NGOs, partners; discovery questions
- [`Civilian_Leads.md`](docs/outreach/Civilian_Leads.md): Phase 0 navigation-module leads
- [`LinkedIn_Outreach_Messages.md`](docs/outreach/LinkedIn_Outreach_Messages.md): early outreach (defence contacts dropped)

**Finance** (`docs/finance/`)
- [`Financial_Plan_5Y.md`](docs/finance/Financial_Plan_5Y.md): 5-year costs/revenue/funding, scenarios, valuation, yearly actuals table

## Planned code layout
```
detection/        # person detection module (see docs/detection/Person_Detection_Technical.md, section 11)
localization/     # GPS-free navigation (see docs/navigation/Implementation_Roadmap.md)
```

## Principles for contributors
- Every model, library and dataset must allow **commercial use** (check licences, including model weights).
- Never jam GPS for real tests: ignore GPS in software and use it as ground truth.
- Follow EU dual-use export rules (Reg. 2021/821).
- Privacy by design: detect "a person", never identify who.
