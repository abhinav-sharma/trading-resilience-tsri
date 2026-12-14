# Dataset Audit — `incident_dataset_seed.csv`
**Auditor:** Claude (Cowork session) | **Date:** 2026-06-20  
**Purpose:** Pre-Phase-1 quality gate for IEEE Access submission. Every finding here must be resolved before data enters the manuscript.

---

## Executive Summary

The 32-row seed dataset is a **solid starting skeleton** — the high-profile incidents are real, dates are mostly correct, and the coding schema is consistent. However, it has **4 definite factual errors**, **widespread weak sourcing** (≥10 rows cite only "news" or single-wire services without article URLs), **1 future-dated row that needs a date correction**, and **8 rows that are too thin or low-severity to defend at IEEE peer review** in their current form. The dataset needs ~8 additional rows to reach the ~40-incident target. Nothing needs to be deleted outright, but several rows need substantial upgrading before the paper can cite them.

---

## Tier 1 — Definite Errors (Fix Before Anything Else)

### Row 29 — CME Group: Date is wrong, duration is not "unknown"

| Field | Dataset | Verified |
|---|---|---|
| `date` | 2025-11-26 | **2025-11-27** (cooling cascade began 3:40 AM CT; Globex went dark at 8:40 PM CT Nov 27) |
| `duration_min` | *(blank / unknown)* | **~630 min (~10.5 h)** — halt from ~8:40 PM CT Nov 27 to 7:30 AM CT Nov 28 |
| `root_cause_class` | third-party/supply-chain | **hardware** at third-party site (CyrusOne CHI1 chiller plant failure — human error drained cooling towers before freeze). "third-party/supply-chain" is defensible but "hardware" is the proximate cause. Recommend: `hardware` with resilience note naming CyrusOne. |
| `scope` | partial/full | **full-halt** — CME Globex frozen entirely (E-mini S&P, Nasdaq 100, Treasuries, WTI, gold, FX all halted) |
| `source` | Reuters | Add: CNBC (primary), Bloomberg (primary). Cite specific articles. |

**Primary sources:** CNBC 2025-11-28; Bloomberg 2025-11-28; The TRADE 2025-11-28; InsiderFinance 2025-11-28.

---

### Row 9 — Robinhood (2020-03-02): Fine amount understated by an order of magnitude

| Field | Dataset | Verified |
|---|---|---|
| `regulatory_outcome` | "fine (FINRA later)" | **"fine ($70M total: $57M fine + $13M restitution, FINRA, June 2021)"** |

The June 2021 FINRA action was the **largest FINRA penalty in history at the time** and explicitly covered the March 2020 outages. This number is material to the paper's cost-of-downtime section. The current entry is technically true but strips out the critical quantitative detail.

**Primary source:** CNBC 2021-06-30; FINRA press release 2021-06-30.

---

### Row 28 — ASX CHESS (2024-12-20): "Enforcement (ASIC suit)" is inaccurate

| Field | Dataset | Verified |
|---|---|---|
| `regulatory_outcome` | "enforcement (ASIC suit re CHESS)" | **"inquiry/investigation (ASIC commenced formal investigation; directed appointment of independent technical expert; RBA co-signatory)"** |
| `root_cause_class` | software/deploy | Partially wrong — the memory allocation bug was **introduced in 2014** and triggered by a large settlement volume, not a new deployment. Better: `software/deploy` (latent bug) or add note. |

ASIC launched a formal investigation and issued a direction for an independent technical review of CHESS. This is a **regulatory investigation**, not a lawsuit. Confusing the two could introduce a factual error into the paper. The broader ASIC/ASX saga (the failed DLT CHESS replacement, 2022) is a separate matter.

**Primary sources:** ASIC media release 25-050MR; ASX CHESS Batch Settlement Incident Review (ASX.com.au); RBA media release 2025.

---

### Row 21 — Schwab (2024-08-05): Scope overstated; duration understated; root cause is mixed

| Field | Dataset | Verified |
|---|---|---|
| `scope` | "full-halt (login/trade)" | **"partial"** — trading was impaired/degraded, not a full halt. Schwab's own statement called it "temporary outages on its trading platform." Some users traded; login was the primary failure point. |
| `duration_min` | 120 | **~240 min (≈4h)** — issue began ~9 AM ET, resolved by Schwab statement at ~1 PM ET (confirmed "resolved" announcement). 120 min is the low-end estimate for the peak impairment window. |
| `root_cause_class` | capacity-under-volatility | **Mixed** — Schwab disclosed "high trading volumes AND a technical issue with a key vendor." Both capacity AND third-party failure. Recommend retaining `capacity-under-volatility` as primary with resilience note flagging vendor involvement. |

**Primary sources:** Schwab statement via Reuters/Investors.com 2024-08-06; Cybernews 2024-08-05; Fortune 2024-08-05.

---

## Tier 2 — Factual Corrections (Minor but Must Fix)

### Row 6 — NYSE (2015-07-08): Duration is 218 min, not 210

Trading suspended at 11:32 AM ET, resumed at 3:10 PM ET = **218 minutes**. Dataset says 210 (approx), which is close but the exact figure is on the record. Recommend: update `duration_min` to 218 and change `duration_precision` to `exact`. The cause (bad software upgrade rolled out the night before) is correctly coded as `software/deploy`.

**Primary source:** Bloomberg 2015-07-08; CNN Money 2015-07-08; SEC Data Highlight 2016-01.

### Row 5 — Nasdaq SIP (2013-08-22): "Inquiry" appears correct; no confirmed fine

The dataset's `regulatory_outcome = "inquiry"` is likely **correct**. The SEC convened a meeting of exchange leaders in September 2013 but did not issue a specific monetary penalty for the SIP outage. The $10M Nasdaq fine was for the **Facebook IPO (Row 3)**, not this incident. The two must not be conflated. No fine found for the SIP freeze in SEC enforcement records.

### Row 16 — NSE India (2021-02-24): Duration is ~230 min, not 240

Trading halted at ~11:40 AM IST, resumed at 3:30 PM IST = **230 minutes**. The telecom/SAN cascade is well-documented. Root cause was connectivity → SAN → risk management system failure (correctly coded `connectivity`). SEBI investigation is confirmed. Recommend changing `duration_min` to 230.

**Primary source:** SEBI clarification note (taxguru.in/SEBI); Business Standard coverage; Data Center Dynamics 2021.

---

## Tier 3 — Source Quality Issues (Must Upgrade Before IEEE Submission)

These rows currently cite "news" or a single outlet without a URL/article identifier. For IEEE peer review, every data point needs a traceable primary or well-established secondary source.

| Row | Entity | Current Source | Required Action |
|---|---|---|---|
| 19 | Fidelity (2023-12-01) | "news" | ThinkAdvisor (2023-12-01) confirmed this. Add: ThinkAdvisor article. No Reuters/Bloomberg article found — this may not meet "primary source" bar on its own. Consider downgrading to resilience note only, or finding an additional wire report. |
| 20 | CrowdStrike (2024-07-19) | "news" | Major documented event — cite: CrowdStrike post-mortem blog (July 2024), CISA advisory AA24-201A, Reuters 2024-07-19. |
| 22 | Fidelity (2024-08-05) | "news" | Cite: Axios 2024-08-05; MarketBeat 2024-08-05 |
| 23 | Vanguard (2024-08-05) | "news" | Cite: Axios 2024-08-05; Fortune 2024-08-05 |
| 24 | Robinhood (2024-08-05) | "news" | Cite: Axios 2024-08-05 |
| 25 | E*TRADE (2024-08-05) | "news" | Cite: Axios 2024-08-05 |
| 26 | Interactive Brokers (2024-08-05) | "news" | Cite: Axios 2024-08-05. Note: IBKR itself published a post-mortem on IBKR Campus (good primary source — see "What the CME Outage Teaches Us" for their approach to transparency). |
| 27 | TD Ameritrade/Schwab (2024-08-05) | "news" | Cite: Axios 2024-08-05 |

**The Aug 5, 2024 cluster (Rows 21–27) is a structural problem.** Seven separate rows for a single-day event inflates the incident count and may look like data padding to reviewers. Recommend **treating August 5, 2024 as one "cluster event" row** with a sub-count: "Multiple US retail brokerages (n=6 impaired: Schwab, Fidelity, Vanguard, Robinhood, E*TRADE, TD Ameritrade/Schwab)" — then a separate detailed row for Schwab as the most severe/well-documented. This reduces 7 rows to 2 and makes the methodology section more defensible.

---

## Tier 4 — Rows That Need Independent Verification (verify=TRUE, no primary source confirmed)

| Row | Entity | Concern |
|---|---|---|
| 4 | BATS Global Markets (2012-03-23) | Duration is blank. The IPO cancellation happened within minutes of opening — the incident was near-instantaneous software bug forcing withdrawal, not a prolonged halt. Add: duration ~<5 min (or "minutes"); note source (Reuters 2012-03-23 confirmed event). |
| 7 | NYSE Arca (2015-03-31) | Blank duration; "technical glitch" with no detail. Single Reuters wire cite. Very low severity. This row may not add value — consider replacing with a more documented incident. |
| 14 | Euronext/STOXX (2020-11-02) | "index data input problems" is vague. Single Reuters cite. Needs a second source or more specific resilience detail to be useful in the dataset. |
| 17 | HKEX (2021-09-06) | 50 min outage, single Reuters cite. Needs independent verification (HKEX exchange notice or HKEX press release). |
| 18 | ASX24 (2022-03-21) | "hardware-related issue" is very vague. Needs ASIC acknowledgment or ASX ASX24 market notice. |
| 30 | TSE (2018-10-09) | Market data transmission issue affecting ~40 brokers. Single Reuters cite. Relatively minor; verify with TSE notice or FSA statement. |
| 32 | BSE India (2014-07-03) | Single Business Standard cite. Verify the date and duration independently — BSE India outages in this period are less well-covered in English. |

---

## Tier 5 — Structural / Methodology Notes

### "verify=TRUE" on every row
The `verify=TRUE` flag appears on all 32 rows, which effectively makes the flag meaningless — it was intended to mark rows with uncertain quantitative fields. Once corrections in Tiers 1–3 are made, go through and set `verify=FALSE` on rows with confirmed primary-source citations, so the flag is actually informative.

### Regulatory outcome for Row 5 vs Row 3
Be explicit in the methodology section that Nasdaq was fined **twice** but for **different incidents**: $10M (May 2013) for the Facebook IPO (Row 3), and an inquiry (no fine confirmed) for the SIP freeze (Row 5). A reviewer who knows the history will spot any conflation.

### Root-cause coding consistency
Three rows have `root_cause_class` that doesn't match the schema's controlled vocabulary:
- Row 1 (Knight Capital): coded `software/deploy` — correct ✓  
- Row 20 (CrowdStrike): coded `third-party/supply-chain` for both `sector` AND `root_cause_class` — `sector` should be `brokerage` or left as `third-party` with a note; using the same value for sector and root cause is a schema violation.
- Row 2 (Flash Crash): coded `capacity-under-volatility` — this is correct but should note that HFT algorithmic feedback was the mechanism, which is distinct from pure infrastructure overload.

---

## Dataset Completeness: Current vs Target

**Current:** 32 rows (but 7 share the same date — functionally ~27 distinct events)  
**Target:** ~40 distinct incidents

**Net new incidents needed after restructuring:** 13–15 (if Aug 5 cluster collapses to 2 rows) or 8–10 (if cluster stays as-is)

### Recommended additions (high-quality, well-documented candidates):

| Candidate | Date | Why it fits |
|---|---|---|
| Coinbase — IPO day crash | 2021-04-14 | Full app outage on Nasdaq direct-listing day; capacity-under-volatility; brokerage sector; cited by Reuters/Bloomberg |
| Robinhood — GameStop/meme restrictions | 2021-01-28 | Trading restrictions (not outage per se); regulatory fallout (SEC/FINRA/Congress); controversial — only include if scope definition allows "partial trading halt" |
| Nasdaq — options halt | 2023-02-13 | Options market routing issue; exchange/infrastructure; SEC inquiry |
| SGX Singapore Exchange — halt | 2020-12-05 | Trading halt due to software issue; exchange/infrastructure; well-documented |
| Euronext — various 2019 | 2019-10-XX | Several minor incidents; check if a 2019 full halt exists |
| CBOE — SPX options glitch | 2018-02-06 | Options market halt during VIX spike; capacity-under-volatility; exchange |
| Interactive Brokers — 2020 negative oil | 2020-04-20 | System failure handling negative WTI prices; brokerage; documented regulatory follow-up |
| Schwab/TD Ameritrade — 2020-03-20 | 2020-03-20 | Additional 2020 COVID volatility outage cluster |
| Binance/crypto exchange outages | 2021–2024 | If crypto in scope; multiple well-documented halts |
| Deutsche Boerse — additional | 2021+ | Follow-up incidents post 2020 |

**Priority additions:** Coinbase 2021 (strong brokerage case), CBOE 2018 (exchange + volatility), SGX 2020 (geographic diversity), and an IB/negative oil event for novelty.

---

## Summary Scorecard

| Category | Count | Status |
|---|---|---|
| Definite factual errors | 4 | 🔴 Must fix |
| Minor factual corrections | 3 | 🟡 Fix before writing |
| Rows with "news" sourcing only | 10 | 🔴 Unacceptable for IEEE — upgrade all |
| Rows with single wire cite, unverified | 7 | 🟡 Verify with second source |
| Structural/schema issues | 3 | 🟡 Fix |
| Rows solid enough to cite as-is | 12 | 🟢 Rows 1–3, 5–6, 9, 12–13, 15–16, 29 (after date fix), 31 |
| Rows to consider removing/replacing | 1–2 | Row 7 (NYSE Arca, low severity), possibly Row 14 |
| Additional incidents needed | 8–15 | Phase 1 task |

---

## Recommended Next Steps (Phase 1 Action Items)

1. **Fix Tier 1 errors** (Rows 6, 9, 21, 28, 29) — these are the ones most likely to be caught by a reviewer.
2. **Upgrade all "news" sources** to named outlet + date + URL. Even one named Reuters article per row satisfies the standard.
3. **Restructure the Aug 5, 2024 cluster** — either keep all 7 rows with proper Axios/Reuters citations, or collapse to 1 "cluster" row + 1 "Schwab detailed" row.
4. **Add 8–13 new incidents** from the recommended list above, each with a primary-source citation attached at creation.
5. **Reset verify flag** — once a row has a confirmed primary source and no open quantitative questions, set `verify=FALSE`.
6. **Add a `primary_source_url` column** — the current `source` field mixes outlet names and URLs; a dedicated URL field will make the methodology section cleaner and citations traceable.
7. **Check CME 2025 regulatory outcome** — the dataset says "inquiry" but the outage was massive (~$1T in derivatives frozen). Search for CFTC investigation or CME self-reporting to regulators; update if found.

---

*Audit complete. See `CHANGELOG.md` (to be created) for version history.*
