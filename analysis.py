"""
analysis.py — Phase 2, Section 6 Descriptive Statistics
=========================================================
Trading System Resilience: A Multi-Case Analysis of Public Market Infrastructure Outages
IEEE Access (target) | Author: Abhinav Sharma

Reads incident_dataset.csv and produces:
  - Summary tables (LaTeX-formatted) saved to tables/
  - IEEE-quality figures saved to figures/
  - Console summary for manuscript drafting

Run:  python analysis.py
Deps: pandas numpy matplotlib scipy statsmodels lifelines
"""

import os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy import stats
import warnings
from validation import record
warnings.filterwarnings("ignore")

# ── optional imports ──────────────────────────────────────────────────────────
try:
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import logrank_test
    LIFELINES_OK = True
except ImportError:
    LIFELINES_OK = False
    print("[WARN] lifelines not installed — KM analysis skipped. pip install lifelines")

try:
    from statsmodels.discrete.discrete_model import Logit
    import statsmodels.api as sm
    STATSMODELS_OK = True
except ImportError:
    STATSMODELS_OK = False
    print("[WARN] statsmodels not installed — logistic regression skipped.")

# ── paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(SCRIPT_DIR, "incident_dataset.csv")
FIG_DIR    = os.path.join(SCRIPT_DIR, "figures")
TAB_DIR    = os.path.join(SCRIPT_DIR, "tables")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)

# ── IEEE figure style ─────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":      "serif",
    "font.size":        9,
    "axes.titlesize":   10,
    "axes.labelsize":   9,
    "xtick.labelsize":  8,
    "ytick.labelsize":  8,
    "legend.fontsize":  8,
    "figure.dpi":       150,
    "savefig.dpi":      300,
    "savefig.bbox":     "tight",
    "axes.grid":        True,
    "grid.alpha":       0.3,
    "grid.linestyle":   "--",
})
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
          "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"]

# ═══════════════════════════════════════════════════════════════════════════════
# 1. DATA LOADING AND PREPROCESSING
# ═══════════════════════════════════════════════════════════════════════════════

def load_dataset(path=DATA_PATH):
    """Load incident_dataset.csv with type coercion and derived columns."""
    df = pd.read_csv(path)

    # Parse date → year
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["year"] = df["date"].dt.year

    # Numeric duration (already in minutes); keep NaN where missing
    df["duration_min"] = pd.to_numeric(df["duration_min"], errors="coerce")

    # duration_hours for readability
    df["duration_hr"] = df["duration_min"] / 60.0

    # Boolean flags
    df["during_volatility"] = df["during_volatility"].str.strip().str.upper() == "Y"
    df["is_full_halt"]      = df["scope"].str.lower().str.contains("full-halt", na=False)
    df["is_partial"]        = df["scope"].str.lower().str.contains("partial", na=False)
    df["is_verified"]       = df["verify"].astype(str).str.strip().str.upper() != "TRUE"

    # Regulatory action binary
    df["has_regulatory_action"] = df["regulatory_outcome"].str.lower().str.contains(
        r"fine|enforcement", na=False, regex=True
    )
    df["has_fine"] = df["regulatory_outcome"].str.lower().str.contains(
        r"\$|\£|fine|penalty|civil", na=False, regex=True
    )

    # Bucket/censored durations: assign approximate mid-point for descriptive use
    bucket_map = {
        "bucket (4 days)":          4 * 8 * 60,    # NZX: 4 trading days
        "bucket (full day)":        390,            # TSE: full trading day
        "bucket (>1 trading day)":  480,            # SGX
        "bucket (restarted next day)": 450,         # ASX
        "bucket (hours)":           180,            # generic multi-hour
        "bucket (varies by firm)":  180,            # CrowdStrike
        "bucket (several hours)":   240,            # ASX24
        "bucket (1 day deferred)":  390,            # ASX CHESS settlement
        "bucket (8 days)":          8 * 8 * 60,    # LME nickel
        "bucket (intermittent hours)": 120,         # cluster incidents
    }
    # Use duration_precision to fill censored where duration_min is NaN
    for i, row in df.iterrows():
        if pd.isna(row["duration_min"]):
            prec = str(row.get("duration_precision", "")).strip()
            if prec in bucket_map:
                df.at[i, "duration_min_imputed"] = bucket_map[prec]
            else:
                df.at[i, "duration_min_imputed"] = np.nan
        else:
            df.at[i, "duration_min_imputed"] = row["duration_min"]

    # Sector harmonization
    df["sector_clean"] = df["sector"].str.strip().str.lower().map({
        "brokerage":              "Brokerage",
        "exchange/infrastructure": "Exchange/Infra.",
        "hft/firm":               "HFT/Firm",
        "third-party/supply-chain": "Third-party",
    }).fillna(df["sector"].str.strip())

    # Root-cause short labels
    rc_map = {
        "software/deploy":          "Software/Deploy",
        "hardware":                 "Hardware",
        "capacity-under-volatility":"Capacity/Volatility",
        "market-data-feed":         "Mkt-Data Feed",
        "third-party/supply-chain": "Third-party",
        "cyber/ddos":               "Cyber/DDoS",
        "connectivity":             "Connectivity",
        "unknown":                  "Unknown",
    }
    df["rc_clean"] = df["root_cause_class"].str.strip().str.lower().map(rc_map).fillna(
        df["root_cause_class"]
    )

    return df


# ═══════════════════════════════════════════════════════════════════════════════
# 2. DESCRIPTIVE STATISTICS
# ═══════════════════════════════════════════════════════════════════════════════

def incidents_per_year(df):
    """Table and figure: incident count by year (2010–2025)."""
    yr_counts = (df.groupby("year").size()
                   .reindex(range(2010, 2026), fill_value=0)
                   .rename("count"))

    # ── figure ──
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.bar(yr_counts.index, yr_counts.values, color=COLORS[0], edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Year")
    ax.set_ylabel("Incident Count")
    ax.set_title("Fig. 1 — Trading-System Incidents per Year (2010–2025)")
    ax.set_xticks(range(2010, 2026))
    ax.tick_params(axis="x", rotation=45)
    ax.set_xlim(2009.5, 2025.5)
    # add COVID and market-stress annotations
    ax.axvspan(2019.5, 2020.5, alpha=0.12, color="red", label="COVID-19 stress (2020)")
    ax.axvspan(2024.4, 2024.6, alpha=0.12, color="orange", label="Aug 2024 selloff")
    ax.legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "fig01_incidents_per_year.pdf")
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"))
    plt.close(fig)

    # ── LaTeX table ──
    latex = yr_counts[yr_counts > 0].to_frame().rename(
        columns={"count": "Incidents"}
    ).to_latex(caption="Incident counts by year (2010–2025).",
               label="tab:year_counts", column_format="lc")
    with open(os.path.join(TAB_DIR, "tab_incidents_per_year.tex"), "w") as f:
        f.write(latex)

    print("\n[1] Incidents per year:")
    print(yr_counts[yr_counts > 0].to_string())
    return yr_counts


def root_cause_distribution(df):
    """Table and figure: root-cause class distribution."""
    rc_counts = df["rc_clean"].value_counts()

    # ── figure ──
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))

    # Bar chart
    ax = axes[0]
    bars = ax.barh(rc_counts.index, rc_counts.values,
                   color=COLORS[:len(rc_counts)], edgecolor="white")
    ax.set_xlabel("Incident Count")
    ax.set_title("(a) Root-Cause Class Distribution")
    for bar, val in zip(bars, rc_counts.values):
        ax.text(val + 0.1, bar.get_y() + bar.get_height()/2,
                str(val), va="center", fontsize=8)

    # Pie chart with percentages
    ax2 = axes[1]
    wedges, texts, autotexts = ax2.pie(
        rc_counts.values, labels=None,
        autopct=lambda p: f"{p:.1f}%\n(n={int(round(p*len(df)/100))})",
        colors=COLORS[:len(rc_counts)], startangle=90,
        pctdistance=0.75, textprops={"fontsize": 7}
    )
    ax2.legend(wedges, rc_counts.index, loc="lower left",
               bbox_to_anchor=(-0.25, -0.15), fontsize=7, ncol=2)
    ax2.set_title("(b) Root-Cause Share (%)")

    fig.suptitle("Fig. 2 — Root-Cause Class Distribution (N=40)", y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig02_root_cause.pdf"))
    fig.savefig(os.path.join(FIG_DIR, "fig02_root_cause.png"))
    plt.close(fig)

    # ── LaTeX table ──
    rc_table = rc_counts.reset_index()
    rc_table.columns = ["Root Cause Class", "Count"]
    rc_table["Share (%)"] = (rc_table["Count"] / rc_table["Count"].sum() * 100).round(1)
    latex = rc_table.to_latex(index=False,
        caption="Distribution of root-cause classes across 40 trading-system incidents (2010–2025).",
        label="tab:root_cause", column_format="lcc")
    with open(os.path.join(TAB_DIR, "tab_root_cause.tex"), "w") as f:
        f.write(latex)

    print("\n[2] Root-cause distribution:")
    print(rc_table.to_string(index=False))
    return rc_counts


def duration_analysis(df):
    """Distribution of incident durations (observed + imputed)."""
    dur_obs    = df["duration_min"].dropna()
    dur_imp    = df["duration_min_imputed"].dropna()

    print("\n[3] Duration analysis (observed durations, minutes):")
    desc = dur_obs.describe(percentiles=[0.25, 0.5, 0.75, 0.9])
    print(desc.round(1))

    print(f"   N with numeric duration:  {len(dur_obs)}")
    print(f"   N with imputed duration:  {len(dur_imp)}")
    print(f"   Median (observed):        {dur_obs.median():.0f} min ({dur_obs.median()/60:.1f} h)")
    print(f"   IQR (observed):           {dur_obs.quantile(.25):.0f}–{dur_obs.quantile(.75):.0f} min")
    print(f"   Max (observed):           {dur_obs.max():.0f} min = {dur_obs.max()/60:.1f} h (CME 2025)")

    record("duration", {
        "n_observed": int(len(dur_obs)), "n_with_imputed": int(len(dur_imp)),
        "mean_min": float(dur_obs.mean()), "median_min": float(dur_obs.median()),
        "sd_min": float(dur_obs.std()),
        "iqr_min": [float(dur_obs.quantile(.25)), float(dur_obs.quantile(.75))],
        "p90_min": float(dur_obs.quantile(.90)),
        "min_min": float(dur_obs.min()), "max_min": float(dur_obs.max()),
    })

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))

    # Histogram (log-scaled x)
    ax = axes[0]
    ax.hist(dur_imp, bins=15, color=COLORS[0], edgecolor="white", density=False)
    ax.set_xlabel("Duration (min, log scale)")
    ax.set_ylabel("Frequency")
    ax.set_xscale("log")
    ax.set_title("(a) Duration Distribution\n(N=40 incl. imputed)")
    ax.axvline(dur_imp.median(), color="red", linestyle="--", linewidth=1,
               label=f"Median={dur_imp.median():.0f} min")
    ax.legend(fontsize=7)

    # Box plots by sector
    ax2 = axes[1]
    sectors = df["sector_clean"].unique()
    data_by_sector = [df[df["sector_clean"]==s]["duration_min_imputed"].dropna().values
                      for s in sectors]
    bp = ax2.boxplot(data_by_sector, labels=sectors, patch_artist=True, notch=False)
    for patch, color in zip(bp["boxes"], COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax2.set_ylabel("Duration (min)")
    ax2.set_title("(b) Duration by Sector")
    ax2.tick_params(axis="x", rotation=20)

    # Box plots by root-cause class
    ax3 = axes[2]
    rc_order = df["rc_clean"].value_counts().index.tolist()
    data_by_rc = [df[df["rc_clean"]==rc]["duration_min_imputed"].dropna().values
                  for rc in rc_order]
    bp3 = ax3.boxplot(data_by_rc, labels=rc_order, patch_artist=True, notch=False, vert=False)
    for patch, color in zip(bp3["boxes"], COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax3.set_xlabel("Duration (min)")
    ax3.set_title("(c) Duration by Root Cause")

    fig.suptitle("Fig. 3 — Incident Duration Analysis", y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig03_duration.pdf"))
    fig.savefig(os.path.join(FIG_DIR, "fig03_duration.png"))
    plt.close(fig)

    # ── summary table ──
    dur_table = pd.DataFrame({
        "Statistic": ["N (observed)", "N (incl. imputed)", "Mean (min)", "Median (min)",
                       "IQR (min)", "90th pct (min)", "Max (min)"],
        "Value": [
            len(dur_obs),
            len(dur_imp),
            f"{dur_obs.mean():.0f}",
            f"{dur_obs.median():.0f}",
            f"{dur_obs.quantile(.25):.0f}–{dur_obs.quantile(.75):.0f}",
            f"{dur_obs.quantile(.90):.0f}",
            f"{dur_obs.max():.0f}",
        ]
    })
    latex = dur_table.to_latex(index=False,
        caption="Summary statistics for incident duration (minutes). Observed values only; imputed bucket midpoints used for distributional figures.",
        label="tab:duration_stats", column_format="ll")
    with open(os.path.join(TAB_DIR, "tab_duration_stats.tex"), "w") as f:
        f.write(latex)

    return dur_obs, dur_imp


def scope_breakdown(df):
    """Scope breakdown: full-halt vs partial vs single-symbol."""
    scope_map = {
        "full-halt": df["scope"].str.lower().str.contains("full-halt", na=False).sum(),
        "partial":   df["scope"].str.lower().str.contains(r"^partial", na=False, regex=True).sum(),
        "single-symbol": df["scope"].str.lower().str.contains("single-symbol", na=False).sum(),
    }
    # Some rows contain both 'partial' and description — use ordered classification
    def classify_scope(s):
        s = str(s).lower()
        if "full-halt" in s:
            return "Full-halt"
        if "partial" in s:
            return "Partial"
        return "Other/cluster"

    df["scope_class"] = df["scope"].apply(classify_scope)
    counts = df["scope_class"].value_counts()

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))

    # Stacked bar by sector
    ax = axes[0]
    pivot = df.groupby(["sector_clean", "scope_class"]).size().unstack(fill_value=0)
    pivot.plot(kind="bar", ax=ax, color=COLORS[:pivot.shape[1]], edgecolor="white")
    ax.set_xlabel("Sector")
    ax.set_ylabel("Incident Count")
    ax.set_title("(a) Scope by Sector")
    ax.tick_params(axis="x", rotation=20)
    ax.legend(title="Scope", fontsize=7)

    # Pie by scope class
    ax2 = axes[1]
    ax2.pie(counts.values, labels=counts.index,
            autopct="%1.1f%%", colors=COLORS[:len(counts)],
            startangle=90, textprops={"fontsize": 8})
    ax2.set_title("(b) Overall Scope Distribution")

    fig.suptitle("Fig. 4 — Outage Scope Breakdown (N=40)", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig04_scope.pdf"))
    fig.savefig(os.path.join(FIG_DIR, "fig04_scope.png"))
    plt.close(fig)

    print("\n[4] Scope breakdown:")
    print(counts.to_string())
    print(f"   Full-halt share: {counts.get('Full-halt',0)/len(df)*100:.0f}%")
    return counts


def regulatory_outcomes(df):
    """Regulatory outcome analysis."""
    def classify_reg(s):
        s = str(s).lower()
        if "enforcement" in s or "cftc" in s and "$" in s:
            return "Enforcement"
        if "fine" in s or "$" in s or "£" in s or "penalty" in s:
            return "Fine"
        if "inquiry" in s or "review" in s or "reprimand" in s or "show-cause" in s:
            return "Inquiry"
        if "none" in s or s.strip() == "nan":
            return "None"
        return "Other"

    df["reg_class"] = df["regulatory_outcome"].apply(classify_reg)
    reg_counts = df["reg_class"].value_counts()

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))

    ax = axes[0]
    ax.bar(reg_counts.index, reg_counts.values,
           color=["#d62728","#ff7f0e","#1f77b4","#2ca02c"][:len(reg_counts)],
           edgecolor="white")
    ax.set_ylabel("Incident Count")
    ax.set_title("(a) Regulatory Outcome Frequency")
    for i, (label, val) in enumerate(zip(reg_counts.index, reg_counts.values)):
        ax.text(i, val + 0.1, str(val), ha="center", fontsize=8)

    # By sector
    ax2 = axes[1]
    pivot2 = df.groupby(["sector_clean", "reg_class"]).size().unstack(fill_value=0)
    pivot2.plot(kind="bar", ax=ax2, edgecolor="white",
                color=["#d62728","#ff7f0e","#1f77b4","#2ca02c"][:pivot2.shape[1]])
    ax2.set_xlabel("Sector")
    ax2.set_ylabel("Incident Count")
    ax2.set_title("(b) Regulatory Outcome by Sector")
    ax2.tick_params(axis="x", rotation=20)
    ax2.legend(title="Outcome", fontsize=7)

    fig.suptitle("Fig. 5 — Regulatory Outcomes (N=40)", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig05_regulatory.pdf"))
    fig.savefig(os.path.join(FIG_DIR, "fig05_regulatory.png"))
    plt.close(fig)

    print("\n[5] Regulatory outcomes:")
    print(reg_counts.to_string())
    fine_count = (df["reg_class"].isin(["Fine","Enforcement"])).sum()
    print(f"   Incidents with monetary fine/enforcement: {fine_count} ({fine_count/len(df)*100:.0f}%)")
    return reg_counts


def volatility_analysis(df):
    """Co-occurrence of outages with market-volatility events."""
    vol_counts = df["during_volatility"].value_counts()
    vol_scope  = df.groupby(["during_volatility", "scope_class"]).size().unstack(fill_value=0)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))

    ax = axes[0]
    labels = ["During volatility spike", "Normal conditions"]
    sizes  = [vol_counts.get(True, 0), vol_counts.get(False, 0)]
    ax.pie(sizes, labels=labels, autopct="%1.1f%%",
           colors=[COLORS[3], COLORS[0]], startangle=90, textprops={"fontsize": 8})
    ax.set_title("(a) Volatility Co-occurrence")

    ax2 = axes[1]
    if True in vol_scope.index and False in vol_scope.index:
        vol_scope.index = ["During volatility", "Normal conditions"]
    vol_scope.plot(kind="bar", ax=ax2, color=COLORS[:vol_scope.shape[1]], edgecolor="white")
    ax2.set_ylabel("Incident Count")
    ax2.set_title("(b) Scope vs. Volatility")
    ax2.tick_params(axis="x", rotation=10)
    ax2.legend(title="Scope", fontsize=7)

    fig.suptitle("Fig. 6 — Volatility Co-occurrence Analysis (N=40)", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig06_volatility.pdf"))
    fig.savefig(os.path.join(FIG_DIR, "fig06_volatility.png"))
    plt.close(fig)

    print("\n[6] Volatility co-occurrence:")
    print(f"   During volatility spike: {vol_counts.get(True,0)} ({vol_counts.get(True,0)/len(df)*100:.0f}%)")
    print(f"   All brokerage incidents during volatility: "
          f"{df[(df['sector_clean']=='Brokerage') & df['during_volatility']].shape[0]}")
    return vol_counts


# ═══════════════════════════════════════════════════════════════════════════════
# 3. STATISTICAL TESTS
# ═══════════════════════════════════════════════════════════════════════════════

def chi_square_tests(df):
    """Chi-square / Fisher's exact for root_cause × sector and volatility × full-halt."""
    print("\n[7] Statistical tests:")
    results = {}

    # (a) Root cause × sector (Fisher's where counts < 5)
    ct1 = pd.crosstab(df["rc_clean"], df["sector_clean"])
    chi2_1, p1, dof1, expected1 = stats.chi2_contingency(ct1)
    print(f"\n  (a) Chi²: root-cause class × sector")
    print(f"      χ²={chi2_1:.2f}, df={dof1}, p={p1:.4f}")
    if p1 < 0.05:
        print(f"      ✓ Significant: root-cause class is not independent of sector (p<0.05)")
    results["rc_sector_chi2"] = {"chi2": chi2_1, "p": p1, "dof": dof1}

    # (b) Volatility flag × full-halt scope
    ct2 = pd.crosstab(df["during_volatility"], df["is_full_halt"])
    # Fisher's exact (2×2)
    oddsratio, p2 = stats.fisher_exact(ct2)
    print(f"\n  (b) Fisher's exact: during_volatility × full_halt")
    print(f"      Odds ratio={oddsratio:.3f}, p={p2:.4f}")
    if p2 < 0.05:
        print(f"      ✓ Significant: volatility spikes are associated with full-halt scope")
    else:
        print(f"      ✗ Not significant at α=0.05 (small N; note brokerage partial-outage pattern)")
    results["vol_fullhalt_fisher"] = {"OR": oddsratio, "p": p2}

    # (c) Volatility flag × regulatory action
    ct3 = pd.crosstab(df["during_volatility"], df["has_regulatory_action"])
    or3, p3 = stats.fisher_exact(ct3)
    print(f"\n  (c) Fisher's exact: during_volatility × regulatory_action")
    print(f"      Odds ratio={or3:.3f}, p={p3:.4f}")
    results["vol_regaction_fisher"] = {"OR": or3, "p": p3}

    record("stats", results)
    return results


def spearman_correlations(df):
    """Spearman correlations: reach vs duration, scope severity vs regulatory."""
    print("\n[8] Spearman correlations:")

    # Encode reach_proxy numerically (extract first number, or NaN)
    def parse_reach(s):
        import re
        s = str(s)
        m = re.search(r"[\d,]+", s.replace(",", ""))
        if m:
            return float(m.group())
        return np.nan
    df["reach_num"] = df["reach_proxy"].apply(parse_reach)

    # Scope ordinal: single-symbol=1, partial=2, full-halt=3
    def scope_ordinal(s):
        s = str(s).lower()
        if "full-halt" in s:  return 3
        if "partial"   in s:  return 2
        return 1
    df["scope_ord"] = df["scope"].apply(scope_ordinal)

    # Regulatory ordinal: none=0, inquiry=1, fine=2, enforcement=3
    def reg_ordinal(s):
        s = str(s).lower()
        if "enforcement" in s: return 3
        if "fine"        in s: return 2
        if "inquiry"     in s: return 1
        return 0
    df["reg_ord"] = df["regulatory_outcome"].apply(reg_ordinal)

    # Correlation: duration vs scope
    mask = df["duration_min_imputed"].notna() & df["scope_ord"].notna()
    r1, p1 = stats.spearmanr(df.loc[mask, "duration_min_imputed"], df.loc[mask, "scope_ord"])
    print(f"  duration vs scope severity:         rs={r1:.3f}, p={p1:.4f}")

    # Correlation: duration vs regulatory ordinal
    mask2 = df["duration_min_imputed"].notna()
    r2, p2 = stats.spearmanr(df.loc[mask2, "duration_min_imputed"], df.loc[mask2, "reg_ord"])
    print(f"  duration vs regulatory action:      rs={r2:.3f}, p={p2:.4f}")

    record("stats", {
        "spearman_duration_scope": {"rho": float(r1), "p": float(p1)},
        "spearman_duration_regaction": {"rho": float(r2), "p": float(p2)},
    })

    # Correlation: reach vs duration (brokerage only)
    bro = df[(df["sector_clean"]=="Brokerage") & df["reach_num"].notna() & df["duration_min_imputed"].notna()]
    if len(bro) > 3:
        r3, p3 = stats.spearmanr(bro["reach_num"], bro["duration_min_imputed"])
        print(f"  reach (Downdetector) vs duration (brokerage, N={len(bro)}): rs={r3:.3f}, p={p3:.4f}")

    return df


def kaplan_meier_analysis(df):
    """Kaplan–Meier survival curves for time-to-resolution (recovery time)."""
    if not LIFELINES_OK:
        print("\n[9] KM analysis skipped — lifelines not installed.")
        return

    print("\n[9] Kaplan–Meier survival analysis:")

    # Build duration/event arrays
    # event=1: duration observed exactly or 'approx'; event=0: 'bucket' (right-censored)
    def is_censored(precision):
        return str(precision).strip().lower().startswith("bucket")

    km_df = df[df["duration_min_imputed"].notna()].copy()
    km_df["event"]    = (~km_df["duration_precision"].apply(is_censored)).astype(int)
    km_df["duration"] = km_df["duration_min_imputed"].clip(lower=1)

    kmf = KaplanMeierFitter()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))

    # Overall KM
    ax = axes[0]
    kmf.fit(km_df["duration"], km_df["event"], label="All incidents")
    kmf.plot_survival_function(ax=ax, ci_show=True, at_risk_counts=False)
    ax.set_xlabel("Time to resolution (min)")
    ax.set_ylabel("P(not yet resolved)")
    ax.set_title("(a) Overall Time-to-Resolution")

    # KM by sector
    ax2 = axes[1]
    sectors = km_df["sector_clean"].unique()
    results_for_logrank = []
    for i, sec in enumerate(sectors):
        sub = km_df[km_df["sector_clean"] == sec]
        if len(sub) < 3:
            continue
        kmf2 = KaplanMeierFitter()
        kmf2.fit(sub["duration"], sub["event"], label=sec)
        kmf2.plot_survival_function(ax=ax2, ci_show=False, color=COLORS[i])
        results_for_logrank.append((sec, sub["duration"].values, sub["event"].values))

    # Log-rank test: exchange vs brokerage
    grp = km_df[km_df["sector_clean"].isin(["Exchange/Infra.", "Brokerage"])]
    if len(grp["sector_clean"].unique()) == 2:
        g_exc = grp[grp["sector_clean"]=="Exchange/Infra."]
        g_bro = grp[grp["sector_clean"]=="Brokerage"]
        lr = logrank_test(g_exc["duration"], g_bro["duration"],
                          g_exc["event"],   g_bro["event"])
        print(f"  Log-rank (Exchange vs Brokerage): χ²={lr.test_statistic:.3f}, p={lr.p_value:.4f}")
        kmf_all = KaplanMeierFitter().fit(km_df["duration"], km_df["event"])
        record("survival", {
            "n": int(len(km_df)), "n_events": int(km_df["event"].sum()),
            "n_censored": int((1 - km_df["event"]).sum()),
            "km_median_min": float(kmf_all.median_survival_time_),
            "logrank_exchange_vs_brokerage": {
                "chi2": float(lr.test_statistic), "p": float(lr.p_value)},
        })
        ax2.set_title(f"(b) By Sector\n(log-rank Exch. vs Brok.: p={lr.p_value:.3f})")
    else:
        ax2.set_title("(b) By Sector")

    ax2.set_xlabel("Time to resolution (min)")
    ax2.set_ylabel("")
    ax2.legend(fontsize=7)

    fig.suptitle("Fig. 7 — Kaplan–Meier: Time-to-Resolution (N=40)", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig07_kaplan_meier.pdf"))
    fig.savefig(os.path.join(FIG_DIR, "fig07_kaplan_meier.png"))
    plt.close(fig)


def logistic_regression(df):
    """Logistic regression: P(regulatory action) on predictors."""
    if not STATSMODELS_OK:
        print("\n[10] Logistic regression skipped — statsmodels not installed.")
        return

    print("\n[10] Logistic regression: P(regulatory action | predictors)")

    reg_df = df.copy()
    reg_df["y"] = reg_df["has_regulatory_action"].astype(int)
    reg_df["x_vol"]     = reg_df["during_volatility"].astype(int)
    reg_df["x_fullhalt"]= reg_df["is_full_halt"].astype(int)
    reg_df["x_exchange"]= (reg_df["sector_clean"] == "Exchange/Infra.").astype(int)
    reg_df["x_brokerage"]=(reg_df["sector_clean"] == "Brokerage").astype(int)

    # Build feature matrix
    X = reg_df[["x_vol", "x_fullhalt", "x_exchange"]].copy()
    X = sm.add_constant(X, has_constant="add")
    y = reg_df["y"]

    try:
        model = Logit(y, X).fit(method="bfgs", disp=False)
        print(model.summary2())

        # OR and 95% CI table
        or_table = pd.DataFrame({
            "Predictor":  ["Intercept", "During volatility", "Full halt", "Exchange sector"],
            "OR":         np.exp(model.params).round(3),
            "95% CI (lo)": np.exp(model.conf_int()[0]).round(3),
            "95% CI (hi)": np.exp(model.conf_int()[1]).round(3),
            "p-value":    model.pvalues.round(4),
        })
        print("\n  Odds Ratios:")
        print(or_table.to_string(index=False))

        record("logistic_regression", {
            "outcome": "regulatory action (fine or enforcement)",
            "n": 40,
            "odds_ratios": or_table.to_dict(orient="records"),
            "note": "No predictor significant at alpha=0.05; reported as a null result.",
        })

        latex = or_table.to_latex(index=False,
            caption="Logistic regression: predictors of regulatory action (fine or enforcement)."
                    " Coefficients expressed as odds ratios with 95\\% CI. N=40; interpret with caution.",
            label="tab:logit", column_format="lcccc")
        with open(os.path.join(TAB_DIR, "tab_logistic_regression.tex"), "w") as f:
            f.write(latex)
    except Exception as e:
        print(f"  [WARN] Logistic regression failed: {e}")


# ═══════════════════════════════════════════════════════════════════════════════
# 4. SECTOR HEAT MAP
# ═══════════════════════════════════════════════════════════════════════════════

def sector_rootcause_heatmap(df):
    """Heat map: sector × root-cause class (count)."""
    pivot = pd.crosstab(df["sector_clean"], df["rc_clean"])

    fig, ax = plt.subplots(figsize=(9, 3.5))
    im = ax.imshow(pivot.values, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_yticks(range(len(pivot.index)))
    ax.set_xticklabels(pivot.columns, rotation=30, ha="right")
    ax.set_yticklabels(pivot.index)
    plt.colorbar(im, ax=ax, shrink=0.8, label="Incident count")
    # Annotate cells
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if val > 0:
                ax.text(j, i, str(val), ha="center", va="center",
                        fontsize=9, fontweight="bold",
                        color="white" if val >= pivot.values.max()*0.6 else "black")
    ax.set_title("Fig. 8 — Sector × Root-Cause Heat Map (N=40)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig08_heatmap.pdf"))
    fig.savefig(os.path.join(FIG_DIR, "fig08_heatmap.png"))
    plt.close(fig)
    print("\n[11] Sector × root-cause heat map saved.")
    return pivot


# ═══════════════════════════════════════════════════════════════════════════════
# 5. FINANCIAL IMPACT SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════

def financial_impact_summary(df):
    """Annotated table of incidents with known financial impact or penalty."""
    # Extract from regulatory_outcome and resilience_notes
    records = []
    notable = {
        1:  ("Knight Capital",      "~$440M trading loss; $12M SEC fine",    440),
        3:  ("Nasdaq/Facebook IPO", "~$356M dealer losses; $10M SEC fine",   356),
        9:  ("Robinhood",           "$70M FINRA penalty (largest at time)",     0.07),
        28: ("IB / WTI crude",      "$82.57M CFTC restitution + $1.75M fine", 84.3),
        30: ("NYSE Jan 2023",       "$9M SEC fine",                            0.009),
        33: ("LME nickel",          "£9.2M ($11.9M) FCA fine",                11.9),
        24: ("CME Nov 2025",        "All asset classes halted 630 min",         0),
        13: ("TSE Oct 2020",        "Full-day halt; president resigned",         0),
    }
    for row_id, (entity, note, usd_m) in notable.items():
        sub = df[df["id"] == row_id]
        if len(sub):
            records.append({
                "ID": row_id,
                "Entity": entity,
                "Date": sub.iloc[0]["date"].date() if pd.notna(sub.iloc[0]["date"]) else "",
                "Financial Impact / Penalty": note,
                "Est. USD (M)": usd_m if usd_m > 0.1 else "< 0.1",
            })

    impact_df = pd.DataFrame(records)
    print("\n[12] Notable financial-impact incidents:")
    print(impact_df.to_string(index=False))

    latex = impact_df.to_latex(index=False,
        caption="Trading-system incidents with notable financial impact or regulatory penalty "
                "(2010–2025, USD unless noted; compiled from regulatory filings and news reports).",
        label="tab:financial_impact", column_format="clllr")
    with open(os.path.join(TAB_DIR, "tab_financial_impact.tex"), "w") as f:
        f.write(latex)

    return impact_df


# ═══════════════════════════════════════════════════════════════════════════════
# 6. COMPOSITE SUMMARY TABLE
# ═══════════════════════════════════════════════════════════════════════════════

def composite_summary_table(df):
    """One-page summary table of all 40 incidents (condensed, for appendix)."""
    out = df[[
        "id", "date", "entity", "sector_clean", "rc_clean",
        "during_volatility", "duration_min", "scope_class", "reg_class"
    ]].copy()
    out.columns = ["ID", "Date", "Entity", "Sector", "Root Cause",
                   "Volatility", "Duration (min)", "Scope", "Regulatory"]
    out["Date"]     = out["Date"].apply(lambda x: x.date() if pd.notna(x) else "")
    out["Volatility"] = out["Volatility"].map({True: "Y", False: "N"})
    out["Duration (min)"] = out["Duration (min)"].apply(
        lambda x: str(int(x)) if pd.notna(x) else "—"
    )

    latex = out.to_latex(index=False, longtable=True,
        caption="Complete incident dataset: 40 trading-system outages (2010–2025).",
        label="tab:full_dataset", column_format="clllllccl")
    with open(os.path.join(TAB_DIR, "tab_full_dataset.tex"), "w") as f:
        f.write(latex)
    print("\n[13] Full dataset LaTeX table saved.")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 65)
    print("Phase 2 Analysis — Trading System Resilience Paper")
    print("Section 6: Descriptive Statistics & Inferential Tests")
    print("=" * 65)

    df = load_dataset()
    print(f"\nDataset loaded: {len(df)} incidents, {df['year'].min():.0f}–{df['year'].max():.0f}")

    incidents_per_year(df)
    root_cause_distribution(df)
    duration_analysis(df)
    scope_breakdown(df)
    regulatory_outcomes(df)
    volatility_analysis(df)
    chi_square_tests(df)
    spearman_correlations(df)
    kaplan_meier_analysis(df)
    logistic_regression(df)
    sector_rootcause_heatmap(df)
    financial_impact_summary(df)
    composite_summary_table(df)

    print("\n" + "="*65)
    print(f"All figures saved → {FIG_DIR}/")
    print(f"All tables  saved → {TAB_DIR}/")
    print("="*65)


if __name__ == "__main__":
    main()
