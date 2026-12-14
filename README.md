# Trading System Resilience: Incident Dataset, TSRI Scoring, and Analytical Models

Replication package for:

> A. Sharma and V. Ragupathy, "Quantifying Resilience in Always-On Trading
> Systems: A Markov Chain, Queueing-Theoretic, and Simulation-Validated
> Framework with an Empirical Incident Dataset," submitted to *IEEE Access*,
> 2026.

This repository contains everything needed to regenerate every number, figure,
and table in the paper: the incident dataset, the coding rubric, the analysis
and modelling scripts, and the validation guards that check the models against
independent references.

---

## Contents

| Path | What it is |
|---|---|
| `incident_dataset.csv` | **The dataset.** 40 trading-infrastructure incidents, 2010–2025, hand-coded from public sources. |
| `incident_dataset_seed.csv` | The 32-row seed dataset, retained for provenance (see `dataset_audit.md`). |
| `incident_dataset_tsri.csv` | The dataset plus the six TSRI dimension scores and the composite index, written by `tsri.py`. |
| `dataset_audit.md` | The pre-analysis quality audit of the seed dataset: the factual errors found, the sourcing weaknesses, and what was corrected or added to reach 40 rows. |
| `analysis.py` | Descriptive statistics, Fisher's exact and chi-square tests, Kaplan–Meier survival analysis, log-rank test, logistic regression. |
| `ctmc_model.py` | Continuous-time Markov chain availability model and one-at-a-time sensitivity analysis. |
| `queueing_model.py` | M/M/c (Erlang-C) order-gateway model, capacity headroom, and cost optimisation. |
| `tsri.py` | The Trading System Resilience Index: rubric, weights, and scoring. |
| `simulation.py` | SimPy discrete-event simulation (50 replications) used to validate the analytical models. |
| `run_all.py` | Runs all five in dependency order and writes `results.json`. |
| `validation.py` | Shared correctness guards (see below) and the `results.json` recorder. |
| `test_guards.py` | Tests for the guards themselves — they must reject known-bad inputs, not merely accept good ones. |
| `results.json` | Machine-written. Every number quoted in the manuscript traces to this file. |
| `figures/` | 23 figures, PNG and PDF. |
| `tables/` | 14 LaTeX tables. |
| `tsri-interrater/` | Blind second-rater scoring sheet, rubric reference, and the inter-rater agreement script (weighted Cohen's kappa, Krippendorff's alpha). |

---

## Reproducing the results

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python run_all.py            # everything (the simulation dominates the runtime)
python run_all.py --skip-sim # statistics and analytical models only
python test_guards.py        # verify the correctness guards
```

Scripts resolve all paths relative to their own location, so they can be run
from any working directory, individually or through `run_all.py`. Each writes
its figures to `figures/`, its tables to `tables/`, and merges its numbers into
`results.json`. `run_all.py` recreates `results.json` from scratch, records the
Python and package versions under `_meta.environment`, and prints a summary.

The intended workflow for checking a change is to re-run and **diff
`results.json`**: it is the single machine-written record of every quantity the
paper asserts, so a diff shows exactly which claims moved.

### Verified reproduction

The committed `results.json` was independently reproduced on a second machine
(Linux aarch64, Python 3.10.12, with newer scipy, statsmodels, and simpy builds
than the original run). All 42 recorded scalar quantities and every seeded
simulation output — availability, confidence intervals, downtime per session,
and outage counts at each redundancy level — agreed to at least 15 significant
figures. The only quantities that moved at all were five p-values and one
simulated drop rate, each in its 9th or later significant figure, which is
floating-point summation order rather than a change in result.

---

## The dataset

40 incidents affecting exchanges, brokerages, market-data providers, and
clearing infrastructure between 2010 and 2025. Every record was compiled from
public material only — regulatory filings and enforcement actions, exchange and
broker post-incident reports, and contemporaneous press coverage. No proprietary
or employer-internal data was used. The `source` and `verify` columns record the
material behind each row.

### Schema

| Column | Values | Notes |
|---|---|---|
| `id` | integer | Stable row identifier. |
| `date` | `YYYY-MM-DD` | Incident onset. |
| `entity` | string | Affected organisation. |
| `sector` | `exchange`, `brokerage`, … | Normalised in `sector_clean`. |
| `root_cause_class` | `software`, `hardware`, `capacity`, `configuration`, `third-party/supply-chain`, `human-error`, … | Proximate cause as reported. |
| `during_volatility` | `yes` / `no` | Whether onset fell in an identified high-volatility window. |
| `duration_min` | integer or blank | Minutes from onset to restoration of normal service. |
| `duration_precision` | `exact`, `approx`, `unknown` | **Read this before using `duration_min`.** Rows are right-censored where restoration time was never published. |
| `scope` | `degraded`, `partial`, `full-halt` | Ordinal; `scope_ord` is the numeric form. |
| `reach_proxy` | string | Rough indicator of affected user or volume reach. |
| `regulatory_outcome` | string | Fine, censure, undertaking, or none; `reg_ord` / `reg_label` are the coded forms. |
| `resilience_notes` | free text | What failed and what recovery was attempted — the basis for the TSRI coding. |
| `source`, `verify` | string | Sources and the verification status of the row. |

`incident_dataset_tsri.csv` adds `dur_imp` (imputed duration, used only where
the paper says so), `D1`–`D6`, and `TSRI`.

### Coding rules

Incidents were coded from the public record, not from inference. Where a field
could not be established from a source, it is marked unknown rather than
estimated — `duration_precision` exists so that unknown durations are visible
to anyone reusing the data rather than silently averaged in. The seed dataset
was audited before analysis; `dataset_audit.md` lists every error found and
every correction made, including four definite factual errors in the original
coding.

---

## The TSRI

The Trading System Resilience Index scores each incident on six dimensions,
each on a 0–10 anchored rubric, combined as a weighted sum:

| Dimension | Weight |
|---|---|
| D1 Redundancy and failover | 0.25 |
| D2 Detection and alerting | 0.10 |
| D3 Recovery time | 0.25 |
| D4 Blast radius containment | 0.20 |
| D5 Control-layer integrity | 0.10 |
| D6 Market-data feed resilience | 0.10 |

The full anchor text for every level of every dimension is in `tsri.py`
(`RUBRIC`) and reproduced in `tsri-interrater/rubric_reference.md`. Weights
were set by the authors a priori and are stated in `tsri.py` (`WEIGHTS`); the
paper reports the sensitivity of the ranking to them.

**Scoring provenance.** Scores were assigned by consensus between the two
authors against the rubric, and independently re-scored by the second author.
`tsri-interrater/` contains a blind scoring sheet for an additional independent
rater, together
with `compute_agreement.py`, so that a formal inter-rater agreement statistic
can be computed by anyone who wishes to re-score the corpus. See that folder's
README.

---

## Validation guards

The models in this repository are checked by assertions, not only by
inspection of their output. `validation.py` provides:

- `assert_stationary(pi, Q)` — verifies that a claimed CTMC stationary
  distribution really is one: that it is a probability vector, that the
  residual ‖πQ‖ is negligible *relative to the characteristic flow of the
  chain* rather than in absolute terms, and that flow balances state by state.
- `assert_flow_ratio(pi, i, j, rate_in, rate_out)` — checks a specific
  analytically known ratio between two state probabilities.
- `assert_erlang_c_sane(fn)` — cross-checks the Erlang-C implementation
  against an independent Erlang-B recursion across 413 (c, a) pairs, plus
  range, saturation, and monotonicity properties.

These exist because an earlier version of `ctmc_model.py` contained a
normalisation bug in its linear solve that produced a plausible-looking but
wrong stationary distribution, and survived months of review of its *output*.
Verifying a manuscript against a script's printed numbers catches transcription
errors; it does not catch a wrong script. `test_guards.py` therefore tests the
guards against the known-bad solver as well as the corrected one — a guard that
cannot fail is not a guard.

---

## Licence

- **Code** — MIT. See `LICENSE`.
- **Dataset, figures, and tables** — CC BY 4.0. See `LICENSE-DATA`.

Copyright in the underlying source documents cited by the dataset remains with
their publishers; the licence above covers the compilation, coding, and scoring.

## Citation

See `CITATION.cff`, or cite the paper above.
