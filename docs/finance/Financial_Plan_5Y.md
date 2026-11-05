# 5-Year Financial Plan

Written 2026-10-31. Goes with `Product_Vision.md`, `Rescue_Humanitarian_Market.md` and `Red_Lines.md`. Civilian path (NGOs, rescue services, civil protection; no armies).

**All figures are rough estimates in euros, not financial advice.** Assumes a lean team in Romania (an engineer costs the company ~€45–65k/year). Grants count as funding, not revenue. Check with an accountant before relying on any number. Update the "Actuals" table every year to see where reality takes us.

## Base case (Year 1 ≈ Nov 2026 – Oct 2027)

| | **Year 1** | **Year 2** | **Year 3** | **Year 4** | **Year 5** |
|---|---|---|---|---|---|
| **Focus** | Detection demo, company setup, Salvamont contact | Autonomous search payload, first pilots | First sales, certification | Repeatable sales, Nordics/Alps | Scale, first branch (wildfire/demining) |
| **Team** | 2 founders | 4–5 | 8–12 | 14–20 | 20–30 |
| **Costs** | €70–110k | €300–450k | €0.8–1.2M | €1.5–2M | €2–3M |
| **Revenue** | €0–30k | €50–150k | €300–700k | €1–2M | €2.5–5M |
| **Outside funding needed** | €80–150k | €300–600k | €1–2.5M | €0.5–1.5M | ~0 (near break-even) |

**Total outside money until break-even: ~€3–6M**, of which ~40–60% can be non-dilutive (grants). Break-even possible around years 4–5.

### Year 1: prove it cheaply
- **Costs:** founders on minimal pay (~€40–50k combined), hardware (Jetson, thermal camera, second-hand PX4 drone) €15–25k, company setup/legal/accounting €5–8k, travel/conferences (IKAR, FIPS) €5–10k, GPU/cloud a few thousand.
- **Funding:** founders' savings + part-time ML consulting (most reliable money this year); 1–2 small grants (humanitarian innovation funds, Romanian startup grant, EEA/Norway Grants: €50–150k); in-kind sponsorship (e.g. Vodafone via Salvamont).
- **Revenue:** ~zero; maybe a paid navigation-module feasibility study.
- **Unlocks money:** detection demo on real footage (`Person_Detection_Plan.md`, end of D4) + Salvamont letter of support.

### Year 2: first pilots
- **Hires:** robotics/embedded engineer, drone operations/regulatory person (part-time first), later an ML engineer.
- **Costs:** salaries ~€200–300k, prototypes €40–60k, EASA/SORA approval work €20–40k.
- **Funding:** pre-seed from angels / Romanian VCs (€300–700k); Horizon Europe consortium application as tech partner; first EIC Accelerator attempt.
- **Revenue:** 1–3 paid pilots (Nordic rescue service, Romanian county council, Salvamont via sponsor) at €30–80k each; first navigation-module pilot units.

### Year 3: first real sales
- **Revenue:** 5–10 search systems at €40–80k + yearly software licences (€5–15k/system) + training + navigation-module sales.
- **Funding:** seed round €1–2M, or EIC grant up to €2.5M (success rate low, often <10%: don't count on it); Horizon share arrives (~€300–800k over 3 years).
- **Costs:** mostly people; plus certification and a small production run.

### Year 4: repeatable sales
- **Revenue:** €1–2M from rescue/civil protection in several countries + licence renewals.
- **Decision:** build our own cold-rated aircraft (€0.5–1M+) only if customers ask and existing airframes limit us.
- **Funding:** optional Series A (€3–6M) for faster growth; skip if revenue covers it.

### Year 5: break-even and branching
- **Revenue:** €2.5–5M, growing share from recurring licences.
- **Branches:** wildfire monitoring or humanitarian demining survey (Ukraine), partly grant-funded.

## Where the money comes from

```
Year:        1        2        3        4        5
Grants     ████     ████     █████    ███      ██
Investors           ███      ██████   ███
Revenue    ·        █        ███      ███████  ██████████
```

## Funding sources
| Source | Typical size | When |
|---|---|---|
| Humanitarian innovation funds (Elrha HIF, UNICEF Venture Fund, WFP Innovation Accelerator) | ~€50–250k | Year 1–2 |
| EEA & Norway Grants, Interreg, Romanian structural funds / PNRR | €50k–1M+ | Year 1–3 (slow, often reimbursement) |
| Sponsors (e.g. Vodafone) | In-kind or €10–100k | Year 1–2 |
| Romanian/CEE angels & VCs (e.g. Gapminder, Early Game Ventures, Sparking Capital) | €200k–2M | Year 2–3, after traction |
| Horizon Europe Cluster 3 (disaster resilience), in a consortium | Several €M shared | Apply year 2, money year 3 |
| EIC Accelerator | Grant up to €2.5M + optional equity | Year 2–3, needs a working prototype |
| Series A (optional) | €3–6M | Year 4 |

Investor rule from `Red_Lines.md`: no defence funds, no conditions that push toward military sales.

## Cash-flow traps
- **Grants pay late:** structural funds usually reimburse costs already paid; Horizon pays part upfront, the rest later. Keep cash in the bank ahead of grant money.
- **Public buyers pay late:** tenders take 6–18 months, then payment 30–90 days after delivery.
- **Hardware ties up cash:** parts are paid for months before the customer pays.
- **Certification gates revenue:** no BVLOS approval → no real deployments.
- **Rule:** always keep **12+ months of runway**; don't hire ahead of signed money.

## Scenarios
- **Downside (more likely than founders think):** grants rejected, sales slip a year. Stay at 3–6 people funded by navigation-module sales, ML consulting and small grants; timeline stretches to 7–8 years, company survives.
- **Base:** table above.
- **Upside:** early EIC grant + a strong Nordic customer (rescue under GPS jamming) → €5M+ revenue by year 5, autonomy software licensed to other drone makers.

## What decides the scenario
1. **Detection demo** (end of D4) → small grants.
2. **Salvamont pilot + one Nordic pilot** → Horizon, EIC, pre-seed.
3. **First customer who buys a second time** → seed round.
4. **BVLOS certification** → scaling.

## Valuation after 5 years (estimate)
Private companies like this are valued at a multiple of revenue; the multiple depends on the revenue type:

| Revenue type | Typical multiple |
|---|---|
| Hardware (drones, payloads) | ~1–3× |
| Mixed hardware + software + services | ~2–5× |
| Recurring software licences | ~5–10× |

| Scenario | Value |
|---|---|
| Downside (3–6 people, €0.5–1M revenue; acquired mainly for team/tech) | €0.5–3M |
| **Base** (€2.5–5M revenue, growing 50%+, near break-even, mixed revenue) | **€8–25M** |
| Upside (€5M+, 40%+ licences, several countries, platform licensing) | €30–60M |

- **Founders' stake:** after raising €3–6M (about half grants), plausibly ~40–60% combined → base case €3–15M on paper (only real on a sale or a later round).
- **Value up:** recurring licences, growth, software margins 60%+, certifications, GPS-free navigation know-how, multi-country customers, European (non-Chinese) supplier.
- **Value down:** mostly hardware, few public buyers, slow tenders, losses without a path to profit.
- **Red lines cost some value** (fewer possible buyers), but open grants and impact investors. Protect the mission in any sale: golden share with veto on military use, or steward ownership / foundation holding shares. Set up early, alongside `Red_Lines.md`.
- **Comparison (decided against, 2026-10-31):** a defence path was estimated at ~€50–250M base case (more money, higher multiples, but crowded, bubble risk, heavier dilution, loss of control over use). Founders judged the civilian base case good enough.

## Actuals vs plan (update every year)
| Year | Team (plan / actual) | Costs (plan / actual) | Revenue (plan / actual) | Funding raised | Grants won / rejected | Key milestones hit | Notes |
|---|---|---|---|---|---|---|---|
| 1 | 2 / | €70–110k / | €0–30k / | | | | |
| 2 | 4–5 / | €300–450k / | €50–150k / | | | | |
| 3 | 8–12 / | €0.8–1.2M / | €300–700k / | | | | |
| 4 | 14–20 / | €1.5–2M / | €1–2M / | | | | |
| 5 | 20–30 / | €2–3M / | €2.5–5M / | | | | |
