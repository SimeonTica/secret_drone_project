# Competitor Research: GPS-Denied Drone Navigation

Researched 2026-10-14 (web search; most sources are vendor press releases and trade press, not independent tests). No vendor publishes prices; all sell through quotes.

## Summary
- **The defense side is crowded and well-funded.** Big primes (Honeywell, Palantir, Auterion, UAV Navigation, Vantor) plus a wave of 2025–2026 startups, several of them European (Vydar, Fiducial, SE3 Labs, Zero Industries).
- **The civilian side is close to empty for our specific product:** a satellite-map-matching module that plugs into PX4/ArduPilot for commercial operators. Civilian options found are either VIO only (drifts over distance) or general perception software.
- **Civilian pain is real and documented:** in 2026, Poland reported GNSS interference on 48% of days, and civilian drones were lost over the Baltic coast.
- **The underlying ML is becoming commodity; the integrated, reliable system is not.** Open-source pieces (retrieval + LightGlue/XFeat + PnP) are mature, but no open project ships a maintained satellite-anchored stack (GISNav, the only PX4 one, is stalled since 2024).

## Defense-focused competitors

| Company | Where | What | Notes |
|---|---|---|---|
| **Vermeer** | New York, ops in Kyiv | VPS: 1–4 EO/IR cameras + AI matching imagery to maps; "VPS Box" hardware or software-only | $10M Series A (Oct 2025, Draper Associates). Customers: governments, drone makers, defense primes. Draganfly integrated it (2023). Mentions dual-use. |
| **OKSI** | US | OMNInav, multi-method GPS-denied nav | Claims PX4/ArduPilot integration. No price. |
| **Palantir** | US | VNav, onboard visual navigation | Defense. |
| **Honeywell** | US | Vision Aided Navigation: live imagery vs preloaded maps; software-only version planned Q3 2025 | Defense/aerospace. |
| **Auterion** | Switzerland/US | Visual Navigation on Skynode N; Vision Kit S | Used in strike drones (Artemis, swarm tests). Also owns a big share of the PX4 ecosystem: could bundle this into its autopilot. |
| **UAV Navigation (Grupo Oesía)** | Spain | VNS01; Sept 2026 update added satellite map matching + terrain-referenced nav | Claims ~30 m error on long flights over unflown routes. Targets NATO Class I/II UAS; supplies Ukraine. |
| **Vantor (ex-Maxar)** | US | Air-to-ground visual positioning with Niantic Spatial (announced Dec 2025) | Owns satellite imagery: a strong data advantage. Unverified detail. |
| **Vydar** | Delft, NL | Compact module matching camera to preloaded satellite maps | ~$1.5M from US investors. Sells to system integrators → defense ministries. Mentions dual-use. |
| **Fiducial** | Delft, NL | Autonomy without GPS or radar | €2M+ (Graduate Ventures, Secfund). Integrated by drone makers on European front lines. |
| **SE3 Labs** | Munich, DE | VIO + real-time map matching + swarm control | Out of stealth June 2026 (Lakestar, Seedcamp); Bundeswehr contracts. |
| **Zero Industries** | Toulouse, FR | "Light, cheap, plug-and-play" GPS-denied nav | Explicitly defense-only mission. |

## Civilian / commercial options

| Company | What | Gap vs our idea |
|---|---|---|
| **Spleenlab** (Germany) | VISIONAIRY perception software: SLAM, GPS-denied nav, precision landing, collision avoidance. Works with PX4/Auterion/ROS. Customers: Volocopter, Deutsche Bahn, DroneUp, Aerialloop, Blueflite. | Broad perception suite, SLAM-based; satellite matching not mentioned. One unconfirmed source says Quantum Systems (a defense drone maker) acquired it in Oct 2025. |
| **ModalAI** (US) | VOXL 2 boards with VIO; dev drones ~$3,000–3,400 (2023–2025 prices) | VIO only: fine for short flights, drifts on long ones. US export terms for Europe handled by direct contact. |
| **Skydio, DJI** | VIO / visual positioning for hover, landing, short flights | Not satellite-anchored; closed ecosystems. |
| **Elsight** (Oct 2026) | Positioning from cellular networks, plus spoofing detection | **Different technology, real civilian threat:** civilian drones usually fly where there's mobile coverage. Weak over sea, forests, remote areas. |
| **ASTROC** | VIO module, claims <0.5% drift | VIO only. |
| **GISNav** (open source) | PX4 satellite matching | Stalled since Aug 2024, one contributor. |

## Civilian demand evidence
- **Poland 2026:** partial GNSS interference on 48% of days, complete outages on 6%; the national telecom institute advised drone users to avoid flights. Multiple recreational and commercial drones crashed into the Baltic or became uncontrollable (May 2026); spoofing suspected.
- **Kaliningrad** spoofing antennas grew from 3 (early 2025) to 36, per Lithuania's regulator.
- **Romania:** older report of weekly spoofing incidents (date unconfirmed).
- Market size estimate for GPS-denied drone navigation: ~$163M in 2026 (Fact.MR; market-report numbers are rough).

## What this means for us
1. **Don't compete on defense:** crowded, well-funded, and against our 2026-10-12 decision anyway.
2. **The civilian gap is real but unproven commercially.** Nobody clearly sells "satellite-anchored, PX4/ArduPilot plug-in, priced for commercial operators" in Europe. That's either an opportunity or a sign civilians won't pay enough. Outreach must answer it.
3. **Best-fit civilian customers:** long-distance flights where VIO drift matters and cellular positioning is weak: pipeline/power-line/rail inspection, coastal and maritime survey, border-region mapping, agriculture over large areas, delivery near jammed regions (Baltic, Poland, Romania).
4. **Possible advantages:** price; open PX4/ArduPilot integration; EU supplier (no US export hassle); honest published accuracy numbers; civilian certification support (EASA SORA); spoofing detection as a bonus feature.
5. **Threats to watch:** Auterion bundling visual nav into its autopilot; defense startups (Vermeer, Vydar) moving into dual-use; cellular positioning (Elsight) covering most civilian use cases cheaply; satellite-imagery owners (Vantor) with a data advantage.
6. **Questions for civilian outreach:**
   - Have you lost flights or aircraft to GPS interference? How often?
   - What do you do today (VIO, cellular, abort the flight)?
   - How long are your flights, and over what terrain?
   - What would you pay for a module that keeps position within ~X m with GPS off?

## Sources
- [Elsight cellular positioning (DroneLife, 2026-10-13)](https://dronelife.com/2026/10/13/elsight-launches-cellular-based-positioning-for-gps-denied-uncrewed-systems/)
- [UAV Navigation VNS01 update (GPS World)](https://www.gpsworld.com/uav-navigation-enhances-vns01-for-precision-drone-navigation-in-gnss-denied-environments/)
- [VNS01 TRN + satellite matching (sUAS News, Sept 2026)](https://www.suasnews.com/2026/09/uav-navigation-grupo-oesia-enhances-its-vns01-visual-navigation-system-with-terrain-referenced-navigation-trn-and-satellite-map-matching-for-precision-gnss-denied-operations/)
- [Vantor (Wikipedia)](https://en.wikipedia.org/wiki/Vantor_(company))
- [Palantir visual navigation](https://blog.palantir.com/the-future-of-drone-navigation-7236075fdedf?gi=30fbf3eacd5c)
- [Drone-to-satellite geo-localization state of the art 2026](https://egordmitriev.dev/blog/2026-05-23-drone-to-satellite-localization-2026)
- [GPS-denied drone navigation market (Fact.MR)](https://www.factmr.com/report/gps-denied-drone-alternative-navigation-market)
- [ASTROC GPS-denied module](https://astrocastech.in/projects/gps-denied-navigation.html)
- [OKSI OMNInav](https://oksi.ai/omninav-gps-denied-navigation/)
- [Vermeer Series A (DroneLife)](https://dronelife.com/2025/10/23/vermeer-secures-10-million-series-a-to-advance-gps-free-drone-navigation-for-defense-and-dual-use-applications/)
- [Vermeer (Valor portfolio)](https://valor.vc/portfolio/vermeer-aerocine)
- [Vermeer (Dealroom)](https://app.dealroom.co/companies/vermeer_1)
- [Draganfly + Vermeer VPS (DroneDJ)](https://dronedj.com/2023/02/24/draganfly-adds-vermeers-ai-enhanced-vps-sensor-to-commander-3xl-drones/)
- [Vydar funding (Bits&Chips)](https://bits-chips.com/article/delfts-vydar-secures-us-funding-for-gps-free-drone-navigation/)
- [Vydar (Brainport Eindhoven)](https://brainporteindhoven.com/en/in-depth/vydar-wants-to-make-gps-denied-navigation-a-european-stronghold)
- [Fiducial funding (Bits&Chips)](https://bits-chips.com/article/delft-startup-fiducial-raises-e2m-for-drone-autonomy-without-gps-or-radar/)
- [SE3 Labs (Defence Blog)](https://defence-blog.com/german-ai-startup-powers-military-drones-without-gps/)
- [Zero Industries](https://www.zeroindustries.eu/)
- [Honeywell Vision Aided Navigation](https://www.honeywellaerospace.com/us/en/products-and-services/products/navigation-and-sensors/navigation-systems/vision-aided-navigation)
- [Auterion Artemis tests (Interesting Engineering)](https://interestingengineering.com/military/new-drone-targets-1000-miles-away)
- [Auterion swarm test (The Defense Post)](https://thedefensepost.com/2026/01/20/auterion-tests-strike-drone-swarm/)
- [Auterion Vision Kit S](https://auterion.com/introducing-the-auterion-vision-kit-s/)
- [Spleenlab VISIONAIRY (Auterion)](https://auterion.com/product/skynode/spleenlabs-modular-visonairy-perception-software/)
- [Spleenlab profile (Unmanned Systems Technology)](https://www.unmannedsystemstechnology.com/company/spleenlab/)
- [ModalAI Starling (DroneDJ)](https://dronedj.com/2023/08/03/modalai-launches-its-smallest-development-drone-voxl-2-starling/)
- [ModalAI Stinger (BusinessWire, May 2025)](https://www.businesswire.com/news/home/20250519112937/en)
- [Civilian drones lost in northern Poland (Dronewatch Europe)](https://www.dronewatch.eu/multiple-civilian-drones-lost-due-to-severe-gps-interference-in-northern-poland/)
- [GPS malfunctions across Poland (Euronews, Aug 2026)](https://www.euronews.com/my-europe/2026/08/25/phones-drones-and-ships-running-blind-as-gps-malfunctions-across-poland)
- [Russia jams GPS on Poland's Baltic coast (MR East)](https://www.mreast.eu/2026/08/russia-jams-gps-across-polands-baltic-coast/)
- [GPS interference and civil aviation (Liga.net)](https://news.liga.net/en/society/news/droneua-co-founder-names-european-regions-most-vulnerable-to-gps-interference)
