# Product Vision: Search-and-Delivery Drone for Rescue and Humanitarian Aid

Written 2026-10-30. Replaces the earlier "navigation module for anyone" direction. The GPS-free navigation work (`Localization_Algorithm.md`, `Implementation_Roadmap.md`) stays: it is now the backbone of this product.

## One line
A long-range drone that finds people in harsh terrain and gets help to them, even when GPS and radio links fail.

## Mission
Help people, never end lives. We work with rescue services, civil protection and humanitarian NGOs. **We do not sell to armies.** Red lines: `Red_Lines.md`.

## What it does
| Capability | What it means | Phase |
|---|---|---|
| **Finds people** | Thermal + visual cameras with onboard AI spot a person under trees, in snow, at night. Later: phone signal and avalanche-beacon detection. | 1 (AI), 3 (radio detection) |
| **Searches on its own** | Covers a search area autonomously beyond line of sight; keeps searching when the link drops and reports back when it reconnects. | 1 |
| **Navigates without GPS** | Cameras + IMU (VIO) plus map matching keep its position in deep valleys, forest, or under jamming. | 1 (VIO + map matching), 2 (night/snow) |
| **Delivers help** | Drops a radio, thermal blanket, first-aid kit or medicine precisely next to the person. | 2 |
| **Handles harsh conditions** | Wind, cold, rain, altitude; batteries that keep charge in the cold. | 3 (own airframe) |
| **Connects rescuers** | Hovers as a temporary radio relay where coverage is down. | 3 (needs spectrum licence) |
| **Protects privacy and neutrality** | Records only what the mission needs, discards the rest; encrypted data; nothing that could lead someone hostile to the people found. | 1 (designed in from day one) |

## Phases

### Phase 0: Navigation module (revenue + technology), now → ~month 9
Build the GPS-free navigation stack (roadmap M0–M8). It can be sold on its own to **civilian** BVLOS operators that fly in jammed areas (power-line inspection, medical delivery; see `Civilian_Leads.md`). This pays the bills and proves the core technology.

### Phase 1: Autonomous search payload, ~months 3–12
- Jetson + thermal/visual camera + our software, mounted on an **existing** PX4 drone (not DJI: closed system, no low-level control).
- Autonomous area search, person detection, link-loss behaviour, GPS-free navigation.
- Pilot with **one Salvamont team** (Romania) and **one rescue service in a GPS-jammed area** (Estonia / Finland / northern Norway). See `Rescue_Humanitarian_Leads.md`.

### Phase 2: Delivery, ~year 2
- Precise drop mechanism (radio, blanket, first-aid kit, meds; 1–3 kg).
- Night/snow localization (thermal + terrain shape), see `Localization_Algorithm.md` → "Rescue terrain".
- EASA "specific category" approval for BVLOS + dropping.
- Disaster response (floods, earthquakes) with civil protection (IGSU) and Red Cross.

### Phase 3: Own aircraft + full feature set, year 2–3+
- Partner designs a cold-rated VTOL airframe (or two aircraft: long-range searcher + short-range deliverer; open question).
- Radio relay, phone/beacon detection (each needs licences: ANCOM, spectrum).

### Phase 4: Conflict-zone humanitarian use, year 3+
Only through humanitarian organisations (ICRC, Red Cross societies, MSF, UN agencies), only with the consent arrangements they negotiate, only under `Red_Lines.md`. Goal: find injured civilians and deliver medicine where roads are cut, including occupied areas.

Reality check (2026): no humanitarian organisation runs delivery drones in an active conflict yet. Armed drones are attacking aid convoys (Ukraine, Sudan) and the ICRC warns more drones make communities more suspicious. Experts have argued the technology isn't yet safe for this. So this phase has to be earned: years of safe flights in rescue, a clean record, and an NGO partner that wants it.

## Open questions
1. Same aircraft for search and delivery, or two?
2. Which PX4 airframe for Phase 1 (VTOL vs multirotor)?
3. Company name/brand that signals "humanitarian" (helps with NGOs and public grants).
4. Partner's view on all of the above, especially `Red_Lines.md`.
