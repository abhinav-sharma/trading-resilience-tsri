# TSRI scoring rubric — reference for the second rater

Score each of D1, D2, D4, D5 and D6 on a 0-10 scale using the criteria below.
Use the rubric anchors where an incident matches one; interpolate where it falls between.

**Do not score D3.** It is computed deterministically as 10*exp(-duration/180),
so it carries no rater judgement.


## D1_redundancy

- **10** — Effective automated failover; system stayed up or switched <1 min
- **8** — Partial failover; degraded service but not full halt
- **5** — Manual failover initiated but delayed (>15 min lag)
- **2** — Failover attempted but failed; full outage resulted
- **0** — No failover mechanism; no backup; single point of failure

## D2_detection

- **10** — Automated monitoring detected issue <1 min; alert fired
- **7** — Issue detected within 5–15 min via monitoring or customer reports
- **4** — Delayed detection (>15 min); reactive not proactive
- **0** — No documented detection mechanism; issue noticed externally

## D3_recovery_time

- **Formula** — 10 × exp(−duration / 180) where duration is in minutes; NaN → 5.0 (neutral)

## D4_blast_radius

- **10** — Single symbol or isolated partition; <5% of instruments affected
- **7** — Partial outage; one asset class or product line
- **4** — Multiple product classes; significant subset of market
- **0** — Full-halt; entire exchange or firm trading suspended

## D5_control_layer

- **10** — Kill switch + circuit breakers + cancel-on-disconnect all present and effective
- **7** — Circuit breakers active; partial kill-switch coverage
- **4** — Some controls present; ineffective or absent for root cause
- **0** — No documented control layer; runaway orders or unchecked cascade

## D6_data_feed

- **10** — Redundant data feeds; single-feed failure caused no trading impact
- **7** — Some feed redundancy; partial impact when primary failed
- **4** — Single feed; failure propagated to trading but recovered fast
- **0** — Single feed; SIP or primary feed failure halted all trading
