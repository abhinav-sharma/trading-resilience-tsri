"""
ctmc_model.py — Phase 2, Section 4 Analytical Models
======================================================
Continuous-Time Markov Chain (CTMC) Analysis of Trading System Availability

Model: 4-state CTMC
  State 0 — Operational    (normal, full-service)
  State 1 — Degraded       (partial outage, reduced capacity)
  State 2 — Failed         (full outage, trading halted)
  State 3 — Recovering     (failover/repair in progress)

Calibration: transition rates derived from incident_dataset.csv
  - λ_d : Operational → Degraded  (rate of degradation)
  - λ_f : Operational → Failed    (rate of catastrophic failure)
  - μ_s : Degraded → Operational  (self-recovery / auto-mitigation)
  - λ_c : Degraded → Failed       (cascade to full failure)
  - μ_i : Failed → Recovering     (initiate failover / incident response)
  - μ_r : Recovering → Operational(restoration complete)

Outputs:
  - Steady-state probability vector π
  - Availability A = π₀ + α·π₁  (π₁ partial credit)
  - MTTF, MTTR (from first-passage times)
  - Sensitivity: availability vs λ_f and μ_r sweeps
  - Nines budget comparison table
  - Figures saved to figures/

Run: python ctmc_model.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.linalg import solve
from validation import assert_stationary, assert_flow_ratio, record

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR    = os.path.join(SCRIPT_DIR, "figures")
TAB_DIR    = os.path.join(SCRIPT_DIR, "tables")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.size": 9,
    "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "figure.dpi": 150,
    "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.grid": True, "grid.alpha": 0.3, "grid.linestyle": "--",
})
COLORS = ["#1f77b4","#ff7f0e","#2ca02c","#d62728","#9467bd","#8c564b"]


# ═══════════════════════════════════════════════════════════════════════════════
# 1. DATASET-CALIBRATED PARAMETERS
# ═══════════════════════════════════════════════════════════════════════════════

def calibrate_from_dataset():
    """
    Derive CTMC transition rates from incident_dataset.csv.

    Method
    ------
    • 40 incidents observed across ~30 distinct entities over 15 years (2010-2025).
    • For a 'representative exchange entity' we estimate:
        - Mean incidents per entity per year ≈ 40 / (30 × 15) ≈ 0.089/yr ≈ 1 per 11 yr
        - Split partial : full-halt ≈ 37% : 50% (13 partial, 20 full-halt, 7 other)
    • From observed durations (N=23 with numeric values):
        - Median MTTR (all) ≈ 180 min   → μ_r ≈ 1/180 per min
        - Median partial duration ≈ 90 min → μ_s ≈ 1/90 per min
        - Failover initiation lag ≈ 15 min → μ_i ≈ 1/15 per min
    • Annual operation = 365 × 24 × 60 = 525,600 min/yr (exchange; 24/7 assumption)
      For exchange trading hours only (6.5 h/day × 252 trading days):
          = 252 × 6.5 × 60 = 98,280 min/yr
      We use 24/7 continuous exposure for a conservative (worst-case) estimate.
    """
    # Annual incident rate per entity (all severity)
    n_incidents = 40
    n_entities  = 30          # distinct entities in dataset
    n_years     = 15          # observation window
    lambda_total_per_year = n_incidents / (n_entities * n_years)   # ≈ 0.089 incidents/entity/yr

    # Fraction going to degraded vs. direct full-failure
    frac_degraded   = 0.37    # partial outages
    frac_failed     = 0.50    # full-halt outages
    frac_cascade    = 0.15    # degrade-then-fail (estimated; e.g., some partial→full)

    # Convert to per-minute rates (24/7 continuous exposure)
    MINS_PER_YEAR = 365 * 24 * 60.0   # 525,600
    lambda_annual = lambda_total_per_year / MINS_PER_YEAR

    lambda_d = frac_degraded * lambda_annual   # Operational → Degraded
    lambda_f = frac_failed   * lambda_annual   # Operational → Failed
    lambda_c = frac_cascade  * lambda_annual   # Degraded    → Failed

    # Repair / recovery rates
    mu_s = 1.0 / 90.0    # Degraded → Operational: median 90 min
    mu_i = 1.0 / 15.0    # Failed → Recovering:    ~15 min to initiate
    mu_r = 1.0 / 180.0   # Recovering → Operational: median 180 min MTTR

    params = dict(
        lambda_d=lambda_d, lambda_f=lambda_f, lambda_c=lambda_c,
        mu_s=mu_s, mu_i=mu_i, mu_r=mu_r,
        MINS_PER_YEAR=MINS_PER_YEAR,
    )
    return params


# ═══════════════════════════════════════════════════════════════════════════════
# 2. CTMC STEADY-STATE SOLVER
# ═══════════════════════════════════════════════════════════════════════════════

def build_generator(p):
    """
    Construct the 4×4 generator matrix Q for the CTMC.

    States: 0=Operational, 1=Degraded, 2=Failed, 3=Recovering

    Q[i,j] = rate from state i → state j  (for i≠j)
    Q[i,i] = -(sum of rates leaving state i)

    Transition diagram:
      0 →(λ_d)→ 1 →(λ_c)→ 2 →(μ_i)→ 3 →(μ_r)→ 0
      0 →(λ_f)→ 2
      1 →(μ_s)→ 0
    """
    Q = np.zeros((4, 4))

    # Operational (0)
    Q[0, 1] = p["lambda_d"]   # → Degraded
    Q[0, 2] = p["lambda_f"]   # → Failed (direct)
    Q[0, 0] = -(p["lambda_d"] + p["lambda_f"])

    # Degraded (1)
    Q[1, 0] = p["mu_s"]       # → Operational (auto-recovery)
    Q[1, 2] = p["lambda_c"]   # → Failed (cascade)
    Q[1, 1] = -(p["mu_s"] + p["lambda_c"])

    # Failed (2)
    Q[2, 3] = p["mu_i"]       # → Recovering (failover initiation)
    Q[2, 2] = -p["mu_i"]

    # Recovering (3)
    Q[3, 0] = p["mu_r"]       # → Operational (restoration complete)
    Q[3, 3] = -p["mu_r"]

    return Q


def steady_state(Q):
    """
    Solve πQ = 0 with Σπᵢ = 1.

    Method: replace last equation in QᵀA = 0 with normalization constraint.
    """
    n  = Q.shape[0]
    A  = Q.T.copy()
    A[-1, :] = 1.0            # normalisation constraint: replace the last ROW of Q.T
                              # (was A[:, -1] = 1.0, which replaced a COLUMN -- that does
                              #  not encode pi Q = 0 and produced a non-stationary vector
                              #  that the abs()/sum() cleanup below silently normalised)
    b  = np.zeros(n)
    b[-1] = 1.0
    pi = solve(A, b)
    # Numerical cleanup
    pi = np.abs(pi)
    pi /= pi.sum()
    return pi


def compute_availability(pi, partial_credit=0.5):
    """
    Availability = π₀ + α·π₁
    where α=partial_credit accounts for degraded-state partial service.
    """
    return pi[0] + partial_credit * pi[1]


def compute_mttf_mttr(pi, p):
    """
    From steady-state:
      MTTF ≈ π₀ / (failure rate from state 0) — mean time before first failure
      MTTR ≈ (π₂ + π₃) / (π₀ + π₁) × effective repair cycle
    Simple approximation: use first-passage time formulas.
    """
    # Rate of entering failure from Operational
    rate_into_fail = p["lambda_f"] + p["lambda_d"] * p["lambda_c"] / (p["mu_s"] + p["lambda_c"])
    MTTF = 1.0 / rate_into_fail if rate_into_fail > 0 else np.inf

    # MTTR = expected time in {Failed, Recovering} per incident
    # Mean time in Failed state  = 1/mu_i
    # Mean time in Recovering    = 1/mu_r
    MTTR = 1.0 / p["mu_i"] + 1.0 / p["mu_r"]

    return MTTF, MTTR


# ═══════════════════════════════════════════════════════════════════════════════
# 3. AVAILABILITY NINES TABLE
# ═══════════════════════════════════════════════════════════════════════════════

NINES = {
    "99%    (2 nines)":   0.99,
    "99.9%  (3 nines)":   0.999,
    "99.99% (4 nines)":   0.9999,
    "99.999%(5 nines)":   0.99999,
}
MINS_PER_YEAR = 365 * 24 * 60.0


def nines_table():
    rows = []
    for label, avail in NINES.items():
        downtime_min = (1 - avail) * MINS_PER_YEAR
        rows.append({
            "Availability": label,
            "Annual downtime (min)": f"{downtime_min:,.0f}",
            "Annual downtime (h:m)": f"{int(downtime_min//60)}h {int(downtime_min%60)}m",
        })
    df = pd.DataFrame(rows)
    print("\n[CTMC-3] Availability 'nines' downtime budget:")
    print(df.to_string(index=False))
    latex = df.to_latex(index=False,
        caption="Annual downtime budget by availability target.",
        label="tab:nines", column_format="lcc")
    with open(os.path.join(TAB_DIR, "tab_nines.tex"), "w") as f:
        f.write(latex)
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# 4. SENSITIVITY ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

def sensitivity_analysis(base_params):
    """
    Sweep λ_f (failure rate) and μ_r (recovery rate) independently;
    plot availability surface and sensitivity curves.
    """
    p = base_params.copy()
    Q_base = build_generator(p)
    pi_base = steady_state(Q_base)
    A_base  = compute_availability(pi_base)
    MTTF_base, MTTR_base = compute_mttf_mttr(pi_base, p)

    # ── sweep λ_f (scale factor 0.1x – 20x baseline) ──
    lf_scale = np.logspace(-1, 1.5, 60)   # 0.1× to ~32×
    avail_vs_lf = []
    for s in lf_scale:
        pp = p.copy(); pp["lambda_f"] = p["lambda_f"] * s
        pi  = steady_state(build_generator(pp))
        avail_vs_lf.append(compute_availability(pi))

    # ── sweep μ_r (recovery rate) ──
    # Equivalently, vary MTTR: 30 min to 720 min
    mttr_range = np.linspace(30, 720, 60)
    avail_vs_mttr = []
    for mttr_val in mttr_range:
        pp = p.copy(); pp["mu_r"] = 1.0 / mttr_val
        pi  = steady_state(build_generator(pp))
        avail_vs_mttr.append(compute_availability(pi))

    # ── sweep redundancy (k-of-n approximation) ──
    # For k-of-n active-active: system fails only when ≥ (n-k+1) nodes down
    # Simple series/parallel: A_system = 1 - (1 - A_node)^n  for active-active n-of-n
    n_range = np.arange(1, 8)
    A_node  = A_base  # availability of a single node
    avail_vs_n = [1 - (1 - A_node)**n for n in n_range]  # n active-active (fail only if all down)
    # 2-of-n k-of-n: fail if >=n-1 fail → P(system_up) = 1 - P(≥n-1 fail)
    # via binomial:
    from scipy.stats import binom
    avail_kofn_2 = []
    for n in n_range:
        # System fails if fewer than 2 servers up, i.e., ≥ n-1 servers fail
        p_up = A_node
        # Prob ≥ 1 server up = 1 - (all fail)
        p_sys_up = sum(binom.pmf(k, n, p_up) for k in range(2, n+1))
        avail_kofn_2.append(max(p_sys_up, 0))

    # ── figures ──
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))

    ax = axes[0]
    ax.semilogx(lf_scale, [a * 100 for a in avail_vs_lf], color=COLORS[0], linewidth=1.5)
    ax.axhline(A_base * 100, color="gray", linestyle="--", linewidth=1, label=f"Baseline A={A_base*100:.4f}%")
    ax.axhline(99.9,  color="green",  linestyle=":", linewidth=1, label="99.9% target")
    ax.axhline(99.99, color="orange", linestyle=":", linewidth=1, label="99.99% target")
    ax.set_xlabel("λ_f scale factor (×baseline)")
    ax.set_ylabel("Availability (%)")
    ax.set_title("(a) Availability vs. Failure Rate")
    ax.legend(fontsize=7)
    ax.set_ylim(99, 100.01)

    ax2 = axes[1]
    ax2.plot(mttr_range, [a * 100 for a in avail_vs_mttr], color=COLORS[1], linewidth=1.5)
    ax2.axhline(A_base * 100, color="gray", linestyle="--", linewidth=1, label=f"Baseline")
    ax2.axhline(99.9,  color="green",  linestyle=":", linewidth=1, label="99.9%")
    ax2.axhline(99.99, color="orange", linestyle=":", linewidth=1, label="99.99%")
    ax2.set_xlabel("MTTR (min)")
    ax2.set_ylabel("Availability (%)")
    ax2.set_title("(b) Availability vs. Recovery Time")
    ax2.legend(fontsize=7)
    ax2.set_ylim(99, 100.01)

    ax3 = axes[2]
    ax3.plot(n_range, [a*100 for a in avail_vs_n],     "o-", color=COLORS[2],
             linewidth=1.5, label="Active-active (all-of-n)")
    ax3.plot(n_range, [a*100 for a in avail_kofn_2],   "s--", color=COLORS[3],
             linewidth=1.5, label="2-of-n majority")
    ax3.axhline(99.999, color="purple", linestyle=":", linewidth=1, label="99.999%")
    ax3.set_xlabel("Number of replicas (n)")
    ax3.set_ylabel("System Availability (%)")
    ax3.set_title("(c) Availability vs. Redundancy")
    ax3.legend(fontsize=7)
    ax3.set_xticks(n_range)

    fig.suptitle("Fig. 9 — CTMC Sensitivity Analysis", y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig09_ctmc_sensitivity.pdf"))
    fig.savefig(os.path.join(FIG_DIR, "fig09_ctmc_sensitivity.png"))
    plt.close(fig)

    return avail_vs_n


# ═══════════════════════════════════════════════════════════════════════════════
# 5. STEADY-STATE VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════════

def visualize_steady_state(pi, p, A):
    """Bar chart of steady-state probabilities and CTMC state diagram (text)."""
    state_labels = ["Operational\n(State 0)", "Degraded\n(State 1)",
                    "Failed\n(State 2)", "Recovering\n(State 3)"]
    colors = [COLORS[2], COLORS[1], COLORS[3], COLORS[0]]

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))

    ax = axes[0]
    bars = ax.bar(state_labels, pi * 100, color=colors, edgecolor="white", linewidth=0.5)
    for bar, val in zip(bars, pi * 100):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.0001,
                f"{val:.5f}%", ha="center", va="bottom", fontsize=7)
    ax.set_ylabel("Steady-state probability (%)")
    ax.set_title("(a) Steady-State Distribution")
    ax.set_yscale("log")

    # Annotate with availability
    ax.text(0.98, 0.98,
            f"System Availability: {A*100:.5f}%\n"
            f"Annual downtime: {(1-A)*MINS_PER_YEAR:,.0f} min\n"
            f"           ≈ {(1-A)*MINS_PER_YEAR/60:.1f} h/yr",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=8, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))

    # CTMC state-transition diagram (as annotated axes)
    ax2 = axes[1]
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.axis("off")
    ax2.set_title("(b) CTMC State-Transition Diagram")

    # Draw states as circles
    positions = {0: (2, 7), 1: (8, 7), 2: (8, 3), 3: (2, 3)}
    state_names = {0: "Operational", 1: "Degraded", 2: "Failed", 3: "Recovering"}
    state_colors = {0: "#2ca02c", 1: "#ff7f0e", 2: "#d62728", 3: "#1f77b4"}
    for s, (x, y) in positions.items():
        circle = plt.Circle((x, y), 0.9, color=state_colors[s], alpha=0.8, zorder=3)
        ax2.add_patch(circle)
        ax2.text(x, y, state_names[s], ha="center", va="center",
                 fontsize=7, fontweight="bold", color="white", zorder=4)

    # Draw transitions as arrows
    transitions = [
        (0, 1, f"λ_d={p['lambda_d']*1e6:.1f}×10⁻⁶/min",  "top"),
        (1, 0, f"μ_s=1/90/min",                             "bottom"),
        (0, 2, f"λ_f={p['lambda_f']*1e6:.1f}×10⁻⁶/min",   "left"),
        (1, 2, f"λ_c={p['lambda_c']*1e6:.1f}×10⁻⁶/min",   "right"),
        (2, 3, f"μ_i=1/15/min",                             "bottom"),
        (3, 0, f"μ_r=1/180/min",                            "left"),
    ]
    for (s, d, label, side) in transitions:
        x0, y0 = positions[s]
        x1, y1 = positions[d]
        dx, dy = x1-x0, y1-y0
        norm = np.sqrt(dx**2+dy**2)
        # Offset arrow start/end to circle edge
        x0e = x0 + 0.9*dx/norm; y0e = y0 + 0.9*dy/norm
        x1e = x1 - 0.9*dx/norm; y1e = y1 - 0.9*dy/norm
        ax2.annotate("", xy=(x1e, y1e), xytext=(x0e, y0e),
                     arrowprops=dict(arrowstyle="->", color="black", lw=1.0))
        mx, my = (x0e+x1e)/2, (y0e+y1e)/2
        ax2.text(mx, my, label, ha="center", va="center", fontsize=6,
                 bbox=dict(boxstyle="round,pad=0.1", facecolor="white", alpha=0.7))

    fig.suptitle("Fig. 10 — CTMC Steady-State Analysis", y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig10_ctmc_states.pdf"))
    fig.savefig(os.path.join(FIG_DIR, "fig10_ctmc_states.png"))
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════════
# 6. ENTITY-SPECIFIC AVAILABILITY BENCHMARKS
# ═══════════════════════════════════════════════════════════════════════════════

def entity_availability_benchmarks():
    """
    Compute per-entity historical availability from observed incidents.

    For entities with multiple incidents, aggregate total downtime and compute
    observed availability over the observation window.
    """
    # Load dataset
    data_path = os.path.join(SCRIPT_DIR, "incident_dataset.csv")
    df = pd.read_csv(data_path)
    df["duration_min"] = pd.to_numeric(df["duration_min"], errors="coerce")

    # Impute bucket durations
    bucket_map = {
        "bucket (4 days)": 1920, "bucket (full day)": 390,
        "bucket (>1 trading day)": 480, "bucket (restarted next day)": 450,
        "bucket (hours)": 180, "bucket (varies by firm)": 180,
        "bucket (several hours)": 240, "bucket (1 day deferred)": 390,
        "bucket (8 days)": 3840, "bucket (intermittent hours)": 120,
    }
    def impute(row):
        if pd.notna(row["duration_min"]):
            return row["duration_min"]
        prec = str(row.get("duration_precision","")).strip()
        return bucket_map.get(prec, np.nan)

    df["dur_imp"] = df.apply(impute, axis=1)

    # Observation window: 2010–2025 = 15 years
    # Trading hours: 252 days × 6.5 h × 60 min = 98,280 min/yr for exchanges
    # 24/7 for crypto/global
    OBS_WIN_MIN_EXCHANGE = 15 * 252 * 6.5 * 60      # 98,280 min/yr × 15
    OBS_WIN_MIN_BROKERAGE = 15 * 252 * 6.5 * 60     # same for brokerages (trading hours)

    entity_groups = df.groupby("entity").agg(
        incidents=("id", "count"),
        total_downtime=("dur_imp", "sum"),
        sector=("sector", "first"),
    ).reset_index()

    entity_groups["obs_window_min"] = np.where(
        entity_groups["sector"].str.contains("exchange|HFT", case=False, na=False),
        OBS_WIN_MIN_EXCHANGE, OBS_WIN_MIN_BROKERAGE
    )
    entity_groups["hist_avail"] = (
        (entity_groups["obs_window_min"] - entity_groups["total_downtime"].fillna(0))
        / entity_groups["obs_window_min"]
    ).clip(0, 1)

    entity_groups["nines"] = entity_groups["hist_avail"].apply(
        lambda a: f"{-np.log10(1-a):.2f} nines" if a < 1.0 else ">5 nines"
    )

    # Focus: entities with ≥ 2 incidents
    multi = entity_groups[entity_groups["incidents"] >= 1].sort_values("hist_avail")

    print("\n[CTMC-6] Entity historical availability (observed window, trading hours):")
    print(multi[["entity","incidents","total_downtime","hist_avail","nines"]].head(20).to_string(index=False))

    # Plot top/bottom entities
    top15 = multi.head(15)
    fig, ax = plt.subplots(figsize=(9, 5))
    colors_bar = ["#d62728" if a < 0.9999 else "#ff7f0e" if a < 0.99999 else "#2ca02c"
                  for a in top15["hist_avail"]]
    bars = ax.barh(top15["entity"], top15["hist_avail"]*100,
                   color=colors_bar, edgecolor="white")
    ax.axvline(99.9,   color="green",  linestyle="--", linewidth=1, label="99.9% (3 nines)")
    ax.axvline(99.99,  color="orange", linestyle="--", linewidth=1, label="99.99% (4 nines)")
    ax.axvline(99.999, color="purple", linestyle="--", linewidth=1, label="99.999% (5 nines)")
    ax.set_xlabel("Observed Availability (%) — lower bound estimate")
    ax.set_title("Fig. 11 — Entity Historical Availability (worst-case lower bound)")
    ax.legend(fontsize=7)
    # Note: availability near 100% because trading hours only
    ax.set_xlim(99.0, 100.01)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig11_entity_availability.pdf"))
    fig.savefig(os.path.join(FIG_DIR, "fig11_entity_availability.png"))
    plt.close(fig)

    # LaTeX table
    latex = multi[["entity","incidents","total_downtime","hist_avail","nines"]].rename(
        columns={"entity":"Entity","incidents":"Incidents",
                 "total_downtime":"Total Downtime (min)","hist_avail":"Availability","nines":"Nines"}
    ).to_latex(index=False,
        caption="Entity-level observed availability lower bounds (based on recorded incident downtime "
                "over 2010--2025 trading hours; entities with missing durations use imputed midpoints).",
        label="tab:entity_avail", column_format="lcccc", float_format="%.6f")
    with open(os.path.join(TAB_DIR, "tab_entity_availability.tex"), "w") as f:
        f.write(latex)

    return entity_groups


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 65)
    print("Phase 2 — CTMC Availability Model (Section 4)")
    print("=" * 65)

    # 1. Calibrate parameters from dataset
    p = calibrate_from_dataset()
    print("\n[CTMC-1] Calibrated transition rates (per minute):")
    print(f"  λ_d (Op→Degrad)   = {p['lambda_d']:.6e}  "
          f"(MTTD ≈ {1/p['lambda_d']/p['MINS_PER_YEAR']:.1f} yrs)")
    print(f"  λ_f (Op→Failed)   = {p['lambda_f']:.6e}  "
          f"(MTTF ≈ {1/p['lambda_f']/p['MINS_PER_YEAR']:.1f} yrs)")
    print(f"  λ_c (Deg→Failed)  = {p['lambda_c']:.6e}")
    print(f"  μ_s (Deg→Op)      = {p['mu_s']:.6e}  (MTTS ≈ {1/p['mu_s']:.0f} min)")
    print(f"  μ_i (Fail→Recov)  = {p['mu_i']:.6e}  (resp lag ≈ {1/p['mu_i']:.0f} min)")
    print(f"  μ_r (Recov→Op)    = {p['mu_r']:.6e}  (MTTR ≈ {1/p['mu_r']:.0f} min)")

    # 2. Build generator and solve steady-state
    Q  = build_generator(p)
    pi = steady_state(Q)

    # Guards: verify pi really is stationary BEFORE anything downstream uses it.
    # These exist because the original solver imposed the normalisation on the
    # wrong axis and the abs()/sum() cleanup made the bad answer look valid.
    resid = assert_stationary(pi, Q, label="four-state CTMC")
    assert_flow_ratio(pi, 2, 3, p["mu_i"], p["mu_r"], label="Failed->Recovering")
    print(f"\n[CTMC-0] Guards passed: ||pi Q||inf = {resid:.2e}; "
          f"pi_3/pi_2 = {pi[3]/pi[2]:.4f} = mu_i/mu_r")

    A  = compute_availability(pi)
    A_strict = pi[0]   # strict: only fully operational counts

    print("\n[CTMC-2] Steady-state probabilities:")
    for i, (s, prob) in enumerate(zip(
            ["Operational", "Degraded", "Failed", "Recovering"], pi)):
        print(f"  π_{i} ({s:13s}) = {prob:.8f}  ({prob*100:.6f}%)")

    print(f"\n  System Availability  A = π₀ + 0.5·π₁ = {A:.8f}  ({A*100:.6f}%)")
    print(f"  Strict Availability A₀ = π₀             = {A_strict:.8f}  ({A_strict*100:.6f}%)")
    ann_down = (1 - A) * p["MINS_PER_YEAR"]
    print(f"  Annual downtime estimate: {ann_down:,.0f} min = {ann_down/60:.1f} h/yr")

    record("ctmc", {
        "rates_per_minute": {k: float(p[k]) for k in
                             ("lambda_d","lambda_f","lambda_c","mu_s","mu_i","mu_r")},
        "pi": [float(x) for x in pi],
        "pi_residual": float(resid),
        "flow_ratio_pi3_over_pi2": float(pi[3]/pi[2]),
        "A_strict_pi0": float(pi[0]),
        "A_service_weighted": float(A),
        "annual_downtime_min_at_A": float((1-A)*p["MINS_PER_YEAR"]),
        "annual_downtime_min_at_A0": float((1-pi[0])*p["MINS_PER_YEAR"]),
        "MTTF_years": float(1.0/p["lambda_f"]/p["MINS_PER_YEAR"]),
        "MTTR_min": float(1.0/p["mu_i"] + 1.0/p["mu_r"]),
    })

    # 3. MTTF / MTTR
    MTTF, MTTR = compute_mttf_mttr(pi, p)
    print(f"\n[CTMC-3] MTTF ≈ {MTTF/p['MINS_PER_YEAR']:.1f} years per node")
    print(f"         MTTR ≈ {MTTR:.0f} min = {MTTR/60:.1f} h per incident")

    # 4. Nines table
    nines_table()

    # 5. Visualize steady-state
    visualize_steady_state(pi, p, A)
    print("\n[CTMC-5] State diagram and steady-state figure saved.")

    # 6. Sensitivity analysis
    sensitivity_analysis(p)
    print("[CTMC-6] Sensitivity analysis figures saved.")

    # 7. Entity benchmarks
    entity_availability_benchmarks()
    print("[CTMC-7] Entity availability benchmarks saved.")

    # 8. Print LaTeX-ready numbers for manuscript
    print("\n" + "─"*65)
    print("MANUSCRIPT NUMBERS (copy into Section 4.1 / 6):")
    print("─"*65)
    print(f"  Baseline availability (CTMC, representative exchange): {A*100:.5f}%")
    print(f"  MTTF: ≈ {MTTF/p['MINS_PER_YEAR']:.0f} yrs")
    print(f"  MTTR: ≈ {MTTR:.0f} min  ({MTTR/60:.1f} h)")
    print(f"  Annual downtime (single node): {ann_down:,.0f} min ({ann_down/60:.1f} h/yr)")
    print(f"  π₀={pi[0]:.6f}, π₁={pi[1]:.6f}, π₂={pi[2]:.6f}, π₃={pi[3]:.6f}")

    print("\n" + "="*65)
    print(f"CTMC outputs → {FIG_DIR}/  and  {TAB_DIR}/")
    print("="*65)


if __name__ == "__main__":
    main()
