"""
compute_agreement.py — inter-rater agreement between the two TSRI score sets.

Run AFTER the second rater has filled in rater2_blind_scoring_sheet.csv without
having seen the first rater's scores. Blindness is the whole point: if the second
rating was made with the first in view, the ratings are not independent and no
chance-corrected coefficient below is meaningful.

    python compute_agreement.py

Reports, per dimension and pooled:
  - exact agreement (%)
  - quadratic-weighted Cohen's kappa (appropriate for ordered 0-10 scores, since
    disagreeing by 1 point is far less serious than disagreeing by 8)
  - Krippendorff's alpha (interval), which handles any missing cells
  - mean absolute difference, and the incidents where the raters diverge most

Conventional reading of weighted kappa: <0.40 poor, 0.40-0.60 moderate,
0.60-0.80 substantial, >0.80 near-perfect.
"""
import csv, os, sys
import numpy as np

DIMS = ["D1_redundancy", "D2_detection", "D4_blast_radius", "D5_control_layer", "D6_data_feed"]
HERE = os.path.dirname(os.path.abspath(__file__))
R1   = os.path.join(HERE, "..", "incident_dataset_tsri.csv")
R2   = os.path.join(HERE, "rater2_blind_scoring_sheet.csv")


def load(path, dims):
    out = {}
    with open(path) as fh:
        for row in csv.DictReader(fh):
            out[row["id"]] = {d: row.get(d, "").strip() for d in dims}
    return out


def weighted_kappa(x, y, lo=0, hi=10):
    """Quadratic-weighted Cohen's kappa on an integer scale [lo, hi]."""
    cats = list(range(lo, hi + 1))
    k    = len(cats)
    idx  = {c: i for i, c in enumerate(cats)}
    O    = np.zeros((k, k))
    for a, b in zip(x, y):
        O[idx[int(round(a))], idx[int(round(b))]] += 1
    n = O.sum()
    if n == 0:
        return float("nan")
    W  = np.array([[((i - j) ** 2) / ((k - 1) ** 2) for j in range(k)] for i in range(k)])
    r  = O.sum(axis=1) / n
    c  = O.sum(axis=0) / n
    E  = np.outer(r, c) * n
    den = (W * E).sum()
    return 1.0 - (W * O).sum() / den if den > 0 else float("nan")


def krippendorff_alpha_interval(pairs):
    """Krippendorff's alpha, interval metric, two coders, complete pairs only."""
    vals = np.array([v for p in pairs for v in p], dtype=float)
    n_u  = len(pairs)
    if n_u < 2:
        return float("nan")
    Do = np.mean([(a - b) ** 2 / 2.0 for a, b in pairs])
    N  = len(vals)
    De = sum((vals[i] - vals[j]) ** 2 for i in range(N) for j in range(N) if i != j) / (2.0 * N * (N - 1))
    return 1.0 - Do / De if De > 0 else float("nan")


def main():
    if not os.path.exists(R2):
        sys.exit(f"second rater sheet not found: {R2}")
    r1, r2 = load(R1, DIMS), load(R2, DIMS)
    shared = [i for i in r1 if i in r2]
    print(f"incidents in both sets: {len(shared)}\n")

    all_pairs, rows = [], []
    for d in DIMS:
        pairs = [(float(r1[i][d]), float(r2[i][d]))
                 for i in shared
                 if r1[i][d] not in ("", None) and r2[i][d] not in ("", None)]
        if not pairs:
            print(f"{d:20s} no scored pairs — second rater has not filled this column")
            continue
        x, y  = zip(*pairs)
        exact = 100.0 * np.mean([abs(a - b) < 0.5 for a, b in pairs])
        mad   = float(np.mean([abs(a - b) for a, b in pairs]))
        kw    = weighted_kappa(x, y)
        al    = krippendorff_alpha_interval(pairs)
        rows.append((d, len(pairs), exact, kw, al, mad))
        all_pairs += pairs

    print(f"{'dimension':20s} {'n':>4} {'exact%':>8} {'w-kappa':>9} {'alpha':>8} {'MAD':>6}")
    for d, n, e, kw, al, mad in rows:
        print(f"{d:20s} {n:4d} {e:8.1f} {kw:9.3f} {al:8.3f} {mad:6.2f}")

    if all_pairs:
        x, y = zip(*all_pairs)
        print(f"\n{'POOLED':20s} {len(all_pairs):4d} "
              f"{100.0*np.mean([abs(a-b)<0.5 for a,b in all_pairs]):8.1f} "
              f"{weighted_kappa(x, y):9.3f} "
              f"{krippendorff_alpha_interval(all_pairs):8.3f} "
              f"{float(np.mean([abs(a-b) for a,b in all_pairs])):6.2f}")

    print("\nlargest disagreements (review these together):")
    diffs = []
    for i in shared:
        for d in DIMS:
            a, b = r1[i][d], r2[i][d]
            if a not in ("", None) and b not in ("", None):
                diffs.append((abs(float(a) - float(b)), i, d, float(a), float(b)))
    for gap, i, d, a, b in sorted(diffs, reverse=True)[:10]:
        print(f"  id {i:>3}  {d:20s} rater1={a:5.1f} rater2={b:5.1f}  gap={gap:.1f}")

    print("\nReport the POOLED weighted kappa in Section X-A, state that scoring was")
    print("independent and blind, and give the per-dimension table in an appendix.")


if __name__ == "__main__":
    main()
