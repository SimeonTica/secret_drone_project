# How Drones Fail Without GPS

Written 2026-10-14. Background for outreach and pitching; see `Civilian_Leads.md` for the documented cases.

## Who flies the drone
- Long inspection and delivery flights are flown **beyond visual line of sight (BVLOS)**: the drone may be 20–100+ km away, and the operator can't see it.
- The operator plans the route before take-off as GPS waypoints (e.g. "follow this power line for 40 km"). The **autopilot flies it**.
- In flight, the operator watches video and telemetry on a screen and steps in if something goes wrong. One operator often supervises several drones (e.g. MedLife / Skyy Network).
- Hepta specifically: confirmed long-range BVLOS; exact level of automation unknown.

## How they crash when GPS is jammed or spoofed
1. **The drone loses its position.** The IMU keeps it level, but it can't hold position and drifts with the wind. Near the pilot, a skilled operator can take over and fly by sight (the Estonian police said this is how they keep working).
2. **Far away, manual control barely works.** The operator only has video and a now-wrong map position; the radio link is weaker. Over sea or forest the drone drifts until the battery runs out. This is likely what happened to the drones lost in the Baltic.
3. **The failsafe makes it worse.** On GPS or link loss the default action is "return to home", which needs GPS. Without it the drone lands where it is, or hovers and drifts.
4. **Spoofing is the most dangerous.** Fake GPS signals make the drone believe it's somewhere else. It confidently corrects toward the wrong place, and the operator's map shows the fake position too, so nobody notices in time. Suspected on the Gdańsk coast.
5. **The control link can be jammed too.** In Estonia, the police report attempts to cut the drone–operator radio link, so the operator can't intervene at all.

## What our module fixes
| Problem | Fixed? | How |
|---|---|---|
| 1. Lost position | ✅ | Camera + IMU keep estimating position without any signal |
| 2. Hard manual recovery far away | ✅ | The autopilot keeps flying the mission; no manual flying needed |
| 3. Return-to-home fails | ✅ | The module still knows where home is |
| 4. Spoofing | ✅ | Detects it: if GPS says one place and the camera matches another, GPS is ignored |
| 5. Control link jammed | ❌ | Needs other measures (backup radio, satellite link). Our module lets the drone finish the mission or come home on its own |

## Pitch implications
- The people to talk to are **operators who plan BVLOS missions**: they know what their drone does when GPS drops and how often it happens.
- For civilian buyers, lead with **spoofing detection + reliable return-to-home**, not just "flies without GPS".
- Good discovery questions:
  - What does your drone do today when GPS drops? When it's spoofed?
  - How far from the operator do your flights go?
  - Have you lost or nearly lost a drone this way? Where?
