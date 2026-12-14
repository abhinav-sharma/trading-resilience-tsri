# TSRI inter-rater agreement — how to get a real kappa

The manuscript currently reports **consensus coding**: the first author scored the rubric
dimensions and the second author reviewed and agreed them. That is honest and it is what
Section X-A says. It does **not** support a chance-corrected agreement statistic, because a
second rating made with the first in view is not independent of it.

If you want to report Cohen's kappa — and it is the single highest-value remaining
strengthening of the TSRI contribution — the scoring has to be blind. Three steps:

1. Send `rater2_blind_scoring_sheet.csv` and `rubric_reference.md` to the second rater.
   The sheet has all 40 incidents with the source material (entity, date, root cause, scope,
   regulatory outcome, resilience notes, citation) and **five empty score columns**. No
   existing scores are visible anywhere in it. Do not discuss the first author's scores
   beforehand — that is what makes the resulting coefficient meaningful.

2. They fill D1, D2, D4, D5 and D6 on the 0-10 scale using the rubric. D3 is deliberately
   absent: it is computed as 10*exp(-duration/180) and carries no judgement.
   Scoring a subset is acceptable — 20 of 40 gives a usable estimate — but score them
   consecutively from the top rather than cherry-picking.

3. Run `python compute_agreement.py`. It reports exact agreement, quadratic-weighted kappa
   (the right variant for ordered 0-10 scores), Krippendorff's alpha, and the incidents where
   you diverge most.

Then rewrite Section X-A to state that two raters scored independently and blind, give the
pooled weighted kappa, and put the per-dimension table in an appendix. If agreement comes out
low, that is still a publishable and useful finding about the rubric — it tells you which
dimensions need tighter anchors, and reporting it is far better than not measuring it.

One caution: reconciling your disagreements afterwards and rescoring is fine and normal, but
the kappa you publish must be the one computed from the **pre-discussion** independent scores.
Keep both files.
