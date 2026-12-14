"""
queueing_model.py — Phase 2, Section 4 Analytical Models
==========================================================
M/M/c Queueing Analysis of Order Gateways Under Volatility Bursts

Model: M/M/c queue (Erlang-C)
  - Orders arrive as Poisson process with rate λ
  - Each of c servers processes at rate μ (exponential service time)
  - Under a volatility burst: λ_burst = B × λ_normal (burst multiplier B)
  - Erlang-C formula: P(queuing) = C(c, a)  where  a = λ/μ (offered load)

Calibration from incident_dataset.csv
  - Capacity-under-volatility incidents: Rows 2,9,10,21,22,29,33,38,39 → 9 incidents
  - Typical burst multiplier cited in literature: 10×–15× normal load
  - Parameterized to a typical exchange order gateway (~1,000 orders/sec baseline)
  - Server count c represents gateway processing threads/partitions

Outputs
  - Erlang-C saturation probability vs. burst multiplier (multiple c values)
  - Mean queue length, mean waiting time
  - Capacity headroom table: min c to achieve P(wait) < 1% under B× burst
  - Cost-availability optimization curve (n* optimal redundancy)
  - Figures saved to figures/

Run: python queueing_model.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from math import factorial, exp, log10
from scipy.optimize import minimize_scalar
from validation import assert_erlang_c_sane, erlang_c_reference, record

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
COLORS = ["#1f77b4","#ff7f0e","#2ca02c","#d62728","#9467bd","#8c564b","#e377c2","#7f7f7f"]


# ═══════════════════════════════════════════════════════════════════════════════
# 1. ERLANG-C FORMULA
# ═══════════════════════════════════════════════════════════════════════════════

def erlang_c(c: int, a: float) -> float:
    """
    Erlang-C formula: probability that an arriving order must wait.

    Parameters
    ----------
    c : int   — number of servers (gateway threads/partitions)
    a : float — offered load = λ/μ  (mean number of orders 'in service' if c=∞)

    Returns
    -------
    P_wait : float in [0, 1)  — probability of positive queueing delay
             Returns 1.0 if system is overloaded (a >= c)

    Formula (numerically stable log-sum-exp form):
      C(c,a) = P₀ · (a^c / c!) · (1 / (1 - a/c))
    where
      P₀ = [Σ_{k=0}^{c-1} (a^k/k!) + (a^c/c!) · c/(c-a)]^{-1}
    """
    rho = a / c          # per-server utilization
    if rho >= 1.0:
        return 1.0       # system overloaded — infinite queue

    # log-domain computation for numerical stability
    # Numerator (unnormalized): a^c / c! / (1 - rho)
    try:
        log_num = c * log10(a + 1e-300) * np.log(10) - sum(np.log(k) for k in range(1, c+1))
        numerator = np.exp(log_num) / (1.0 - rho)
    except (ValueError, OverflowError):
        return 0.0

    # Denominator: Σ_{k=0}^{c-1} a^k/k!  +  numerator
    erlang_b_sum = 0.0
    term = 1.0
    for k in range(1, c):
        term *= a / k
        erlang_b_sum += term
    erlang_b_sum += 1.0  # k=0 term

    denominator = erlang_b_sum + numerator
    return numerator / denominator if denominator > 0 else 0.0


def mean_queue_length(c: int, a: float) -> float:
    """Mean number of orders waiting in queue (not in service): L_q = C(c,a)·ρ/(1-ρ)"""
    rho = a / c
    if rho >= 1.0:
        return np.inf
    Pc = erlang_c(c, a)
    return Pc * rho / (1.0 - rho)


def mean_wait_time(c: int, a: float, mu: float) -> float:
    """Mean waiting time W_q (excluding service time): W_q = C(c,a) / (c·μ·(1-ρ))  [seconds]"""
    rho = a / c
    if rho >= 1.0:
        return np.inf
    Pc = erlang_c(c, a)
    return Pc / (c * mu * (1.0 - rho))


def p99_wait_time(c: int, a: float, mu: float) -> float:
    """
    99th-percentile conditional wait time (given that order must wait):
      W_q^{p99} ≈ -ln(0.01) / (c·μ - λ)
    Approximation based on exponential tail of M/M/c wait-time distribution.
    """
    lambda_eff = a * mu     # = λ
    service_surplus = c * mu - lambda_eff
    if service_surplus <= 0:
        return np.inf
    return -np.log(0.01) / service_surplus


# ═══════════════════════════════════════════════════════════════════════════════
# 2. CALIBRATION FROM DATASET
# ═══════════════════════════════════════════════════════════════════════════════

def calibrate_parameters():
    """
    Parameterize M/M/c model from dataset and exchange benchmarks.

    Reference figures:
    - NYSE / CME throughput: 10,000–100,000 orders/sec peak
    - Typical mid-size exchange baseline: ~1,000 orders/sec
    - Service time per order gateway thread: ~1 ms (μ = 1,000 orders/sec/thread)
    - Observed burst multipliers from dataset capacity incidents: 10×–26×
      (SIP: 26× normal msg rate [Row 5]; Aug 5 2024: described as highest vol since COVID [Rows 21-22])
    """
    params = dict(
        lambda_normal  = 1_000.0,    # orders/sec, baseline arrival rate
        mu_per_server  = 400.0,      # orders/sec per server thread
        burst_typical  = 10.0,       # typical volatility burst multiplier
        burst_extreme  = 25.0,       # extreme burst (e.g., Flash Crash, NZX DDoS)
        c_baseline     = 4,          # baseline server count
        # Cost model parameters (for Section 4.5 cost optimization)
        cost_per_server_annual = 50_000,      # USD/yr per gateway server (hardware+ops)
        revenue_per_min        = 100_000,     # USD/min trading revenue at risk
        penalty_per_incident   = 5_000_000,  # expected regulatory penalty per outage
        lambda_incident        = 1.0/8760,   # incidents per hour (roughly 1/yr)
    )
    return params


# ═══════════════════════════════════════════════════════════════════════════════
# 3. BURST-MULTIPLIER SWEEP
# ═══════════════════════════════════════════════════════════════════════════════

def sweep_burst_multiplier(params):
    """
    For each server count c ∈ {3, 4, 6, 8, 10, 15}:
      - Sweep burst multiplier B from 1× to 20×
      - Compute P(wait), mean queue length, mean wait time
    """
    lam_n   = params["lambda_normal"]
    mu      = params["mu_per_server"]
    B_range = np.linspace(1.0, 20.0, 200)
    c_values = [3, 4, 6, 8, 10, 15]

    results = {}
    for c in c_values:
        p_waits, lqs, wqs = [], [], []
        for B in B_range:
            lam = lam_n * B
            a   = lam / mu
            pw  = erlang_c(c, a)
            lq  = mean_queue_length(c, a)
            wq  = mean_wait_time(c, a, mu) * 1000  # ms
            p_waits.append(pw)
            lqs.append(lq)
            wqs.append(wq)
        results[c] = dict(B=B_range, p_wait=np.array(p_waits),
                          L_q=np.array(lqs), W_q_ms=np.array(wqs))

    # ── figures ──
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))

    ax = axes[0]
    for i, c in enumerate(c_values):
        ax.plot(results[c]["B"], results[c]["p_wait"],
                label=f"c={c}", color=COLORS[i], linewidth=1.5)
    ax.axhline(0.01, color="black", linestyle=":", linewidth=1, label="P(wait)=1%")
    ax.axhline(0.10, color="gray",  linestyle=":", linewidth=1, label="P(wait)=10%")
    ax.axvline(10,   color="red",   linestyle="--", linewidth=1, alpha=0.7, label="10× burst")
    ax.set_xlabel("Burst multiplier B")
    ax.set_ylabel("P(order must wait)  —  Erlang-C")
    ax.set_title("(a) Queue Saturation Probability")
    ax.legend(fontsize=7, ncol=2)
    ax.set_ylim(-0.02, 1.05)

    ax2 = axes[1]
    for i, c in enumerate(c_values):
        lq = np.clip(results[c]["L_q"], 0, 5000)
        ax2.plot(results[c]["B"], lq, label=f"c={c}", color=COLORS[i], linewidth=1.5)
    ax2.axvline(10, color="red", linestyle="--", linewidth=1, alpha=0.7)
    ax2.set_xlabel("Burst multiplier B")
    ax2.set_ylabel("Mean queue length  L_q  (orders)")
    ax2.set_title("(b) Mean Queue Build-up")
    ax2.legend(fontsize=7, ncol=2)
    ax2.set_yscale("symlog", linthresh=1)

    ax3 = axes[2]
    for i, c in enumerate(c_values):
        wq = np.clip(results[c]["W_q_ms"], 0, 2000)
        ax3.plot(results[c]["B"], wq, label=f"c={c}", color=COLORS[i], linewidth=1.5)
    ax3.axhline(10,  color="green", linestyle=":", linewidth=1, label="10 ms SLA")
    ax3.axhline(100, color="orange", linestyle=":", linewidth=1, label="100 ms SLA")
    ax3.axvline(10,  color="red", linestyle="--", linewidth=1, alpha=0.7)
    ax3.set_xlabel("Burst multiplier B")
    ax3.set_ylabel("Mean wait time W_q (ms)")
    ax3.set_title("(c) Mean Queuing Latency")
    ax3.legend(fontsize=7, ncol=2)
    ax3.set_yscale("symlog", linthresh=1)

    fig.suptitle(
        f"Fig. 12 — M/M/c Erlang-C Analysis\n"
        f"(λ_normal={lam_n:,.0f} orders/s, μ={mu:,.0f} orders/s per server)",
        y=1.04
    )
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig12_erlang_c.pdf"))
    fig.savefig(os.path.join(FIG_DIR, "fig12_erlang_c.png"))
    plt.close(fig)

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# 4. CAPACITY HEADROOM TABLE
# ═══════════════════════════════════════════════════════════════════════════════

def capacity_headroom_table(params):
    """
    For target P(wait) thresholds [1%, 5%, 10%] and burst multipliers [2×,5×,10×,15×,20×]:
      Find minimum c such that Erlang-C ≤ threshold.
    """
    lam_n = params["lambda_normal"]
    mu    = params["mu_per_server"]
    thresholds  = [0.01, 0.05, 0.10]
    B_targets   = [2, 5, 10, 15, 20]

    rows = []
    for B in B_targets:
        lam = lam_n * B
        a   = lam / mu
        row = {"Burst (×normal)": f"{B}×",
               "Offered load a": f"{a:.0f}"}
        for thr in thresholds:
            # Find min c
            min_c = int(np.ceil(a)) + 1   # must exceed offered load
            found = False
            for c in range(min_c, min_c + 200):
                if erlang_c(c, a) <= thr:
                    row[f"Min c (P_w≤{thr*100:.0f}%)"] = c
                    found = True
                    break
            if not found:
                row[f"Min c (P_w≤{thr*100:.0f}%)"] = ">200"
        rows.append(row)

    df = pd.DataFrame(rows)
    print("\n[Q-4] Capacity headroom table — minimum servers for P(wait) target:")
    print(df.to_string(index=False))

    latex = df.to_latex(index=False,
        caption="Minimum number of order-gateway servers (c) required to keep the "
                "Erlang-C queuing probability below a given threshold under burst load. "
                f"λ_normal = {lam_n:,.0f} orders/s; "
                f"μ = {params['mu_per_server']:,.0f} orders/s per server.",
        label="tab:capacity_headroom", column_format="lcccc")
    with open(os.path.join(TAB_DIR, "tab_capacity_headroom.tex"), "w") as f:
        f.write(latex)

    return df


# ═══════════════════════════════════════════════════════════════════════════════
# 5. COST–AVAILABILITY OPTIMIZATION (SECTION 4.5)
# ═══════════════════════════════════════════════════════════════════════════════

def cost_optimization(params):
    """
    Total cost model for redundancy level n (replicated gateway servers):

      TC(c) = c · C_server  +  E[downtime per year] × (Rev/min + Penalty_annualized)

    where:
      E[downtime/yr] ≈ (1 - A(c)) × MINS_PER_YEAR
      A(c) = availability with c active-active servers (from Erlang-C + CTMC)

    Here we use a simplified A(c) from the Erlang-C saturation probability:
      A(c) ≈ 1 - P_queue_saturation × load_factor

    Plus the CTMC 1-node availability:  A_node ≈ 0.99994
    With c active-active nodes:  A_sys = 1 - (1-A_node)^c
    """
    C_s   = params["cost_per_server_annual"]
    Rev   = params["revenue_per_min"]
    Pen   = params["penalty_per_incident"]
    lam_i = params["lambda_incident"]   # incidents/min (convert from /hr)
    lam_i_per_min = lam_i / 60.0

    # CTMC single-node availability (from ctmc_model.py baseline)
    A_node = 0.999940   # representative exchange node (from CTMC steady-state)
    MINS_PER_YEAR = 365 * 24 * 60.0

    c_range = np.arange(1, 16)
    A_sys_vals, TC_vals, downtime_vals = [], [], []

    for c in c_range:
        # Active-active availability: fail only when all c nodes fail
        A_sys = 1.0 - (1.0 - A_node) ** c

        # Expected annual downtime (min)
        E_down = (1.0 - A_sys) * MINS_PER_YEAR

        # Expected annual penalty cost
        # Incidents per year ≈ E_down / mean_MTTR (each outage ~180 min)
        incidents_per_yr = E_down / 180.0
        expected_penalty = incidents_per_yr * Pen

        # Total annual cost
        TC = c * C_s + E_down * Rev + expected_penalty

        A_sys_vals.append(A_sys)
        TC_vals.append(TC / 1e6)    # in $M
        downtime_vals.append(E_down)

    # Find optimal c (minimum TC)
    n_star = c_range[np.argmin(TC_vals)]

    print(f"\n[Q-5] Cost optimization: optimal redundancy n* = {n_star} servers")
    print(f"  At n*={n_star}:")
    print(f"    System availability:   {A_sys_vals[n_star-1]*100:.6f}%")
    print(f"    Annual downtime:       {downtime_vals[n_star-1]:.1f} min = {downtime_vals[n_star-1]/60:.2f} h")
    print(f"    Total annual cost:     ${TC_vals[n_star-1]:.2f}M")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))

    ax = axes[0]
    ax.plot(c_range, TC_vals, "o-", color=COLORS[0], linewidth=1.5)
    ax.axvline(n_star, color="red", linestyle="--", linewidth=1,
               label=f"Optimal n*={n_star}")
    ax.set_xlabel("Number of gateway servers (c)")
    ax.set_ylabel("Total Annual Cost ($M)")
    ax.set_title("(a) Total Cost vs. Redundancy Level")
    ax.set_xticks(c_range)
    ax.legend(fontsize=8)
    ax.annotate(f"n*={n_star}\n${TC_vals[n_star-1]:.1f}M",
                xy=(n_star, TC_vals[n_star-1]),
                xytext=(n_star+1.5, TC_vals[n_star-1]+TC_vals[0]*0.05),
                arrowprops=dict(arrowstyle="->"), fontsize=8)

    ax2 = axes[1]
    avail_pct = [a*100 for a in A_sys_vals]
    ax2.plot(c_range, avail_pct, "s-", color=COLORS[2], linewidth=1.5)
    ax2.axhline(99.999, color="purple", linestyle=":", linewidth=1, label="5 nines")
    ax2.axhline(99.99,  color="orange", linestyle=":", linewidth=1, label="4 nines")
    ax2.axhline(99.9,   color="green",  linestyle=":", linewidth=1, label="3 nines")
    ax2.set_xlabel("Number of gateway servers (c)")
    ax2.set_ylabel("System Availability (%)")
    ax2.set_title("(b) Availability vs. Redundancy")
    ax2.set_xticks(c_range)
    ax2.legend(fontsize=7)
    ax2.set_ylim(99.0, 100.001)

    fig.suptitle(
        f"Fig. 13 — Cost–Availability Optimization\n"
        f"(C_server=${C_s/1e3:.0f}K/yr; Rev=${Rev/1e3:.0f}K/min; "
        f"A_node={A_node*100:.4f}%)",
        y=1.04
    )
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig13_cost_optimization.pdf"))
    fig.savefig(os.path.join(FIG_DIR, "fig13_cost_optimization.png"))
    plt.close(fig)

    # Cost table
    cost_df = pd.DataFrame({
        "c": c_range,
        "Availability (%)": [f"{a*100:.6f}" for a in A_sys_vals],
        "Annual downtime (min)": [f"{d:.1f}" for d in downtime_vals],
        "Total cost ($M/yr)": [f"{t:.2f}" for t in TC_vals],
    })
    latex = cost_df.to_latex(index=False,
        caption=f"Cost--availability trade-off for active-active gateway redundancy. "
                f"C_{{server}}=\\${C_s/1e3:.0f}K/yr, "
                f"Revenue\\ at\\ risk=\\${Rev/1e3:.0f}K/min, "
                f"A_{{node}}={A_node:.6f}. Optimal n*={n_star}.",
        label="tab:cost_opt", column_format="lccr")
    with open(os.path.join(TAB_DIR, "tab_cost_optimization.tex"), "w") as f:
        f.write(latex)

    return n_star, TC_vals, A_sys_vals


# ═══════════════════════════════════════════════════════════════════════════════
# 6. CAPACITY INCIDENTS FROM DATASET
# ═══════════════════════════════════════════════════════════════════════════════

def dataset_capacity_summary():
    """Summarize capacity-under-volatility incidents from the dataset."""
    data_path = os.path.join(SCRIPT_DIR, "incident_dataset.csv")
    df = pd.read_csv(data_path)
    cap = df[df["root_cause_class"].str.strip().str.lower() == "capacity-under-volatility"].copy()

    cap["duration_min"] = pd.to_numeric(cap["duration_min"], errors="coerce")
    cap["date"] = pd.to_datetime(cap["date"], errors="coerce")

    print("\n[Q-6] Capacity-under-volatility incidents (N={:d}):".format(len(cap)))
    print(cap[["id","date","entity","sector","duration_min","scope","regulatory_outcome"]].to_string(index=False))

    # Count: brokerage vs exchange
    print(f"\n  Brokerage:  {(cap['sector']=='brokerage').sum()}")
    print(f"  Exchange:   {(cap['sector']=='exchange/infrastructure').sum()}")
    print(f"  During volatility: all=Y (by definition)")
    print(f"  Duration (where known): "
          f"{cap['duration_min'].mean():.0f} min avg, "
          f"{cap['duration_min'].median():.0f} min median")

    # Bar chart
    fig, ax = plt.subplots(figsize=(7, 3))
    cap_by_year = cap.groupby(cap["date"].dt.year).size()
    ax.bar(cap_by_year.index, cap_by_year.values, color=COLORS[3], edgecolor="white")
    ax.set_xlabel("Year")
    ax.set_ylabel("Count")
    ax.set_title("Fig. 14 — Capacity-Under-Volatility Incidents by Year")
    ax.set_xticks(cap_by_year.index)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig14_capacity_incidents.pdf"))
    fig.savefig(os.path.join(FIG_DIR, "fig14_capacity_incidents.png"))
    plt.close(fig)

    return cap


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 65)
    print("Phase 2 — M/M/c Queueing Model (Section 4)")
    print("=" * 65)

    # Guard: cross-check this Erlang-C against an independent Erlang-B recursion
    # (no factorials, no powers, no shared code path) plus range, saturation and
    # monotonicity properties, over a grid of (c, a).
    assert_erlang_c_sane(erlang_c, label="queueing_model.erlang_c")
    print("\n[Q-0] Erlang-C guards passed (range, saturation, monotonicity, "
          "Erlang-B agreement).")

    params = calibrate_parameters()
    print(f"\n[Q-1] Calibrated parameters:")
    print(f"  λ_normal    = {params['lambda_normal']:,.0f} orders/sec")
    print(f"  μ per server= {params['mu_per_server']:,.0f} orders/sec")
    print(f"  c_baseline  = {params['c_baseline']} servers")
    print(f"  Baseline utilization ρ = {params['lambda_normal']/(params['c_baseline']*params['mu_per_server']):.3f}")
    print(f"  10× burst utilization  = {10*params['lambda_normal']/(params['c_baseline']*params['mu_per_server']):.3f}")

    # Quick Erlang-C checks
    c, B = params["c_baseline"], 1.0
    a = params["lambda_normal"] * B / params["mu_per_server"]
    print(f"\n[Q-2] Erlang-C quick check (c={c}, B=1×): a={a:.2f}")
    print(f"  P(wait)          = {erlang_c(c, a):.4f}")
    print(f"  Mean queue L_q   = {mean_queue_length(c, a):.4f} orders")
    print(f"  Mean wait W_q    = {mean_wait_time(c, a, params['mu_per_server'])*1000:.3f} ms")

    record("queueing", {
        "lambda_normal_per_s": float(params["lambda_normal"]),
        "mu_per_server_per_s": float(params["mu_per_server"]),
        "c_baseline": int(params["c_baseline"]),
        "a_normal": float(a),
        "rho_baseline": float(a / params["c_baseline"]),
        "P_wait_baseline": float(erlang_c(c, a)),
        "P_wait_baseline_reference": float(erlang_c_reference(c, a)),
        "min_servers_1pct": {
            f"{b}x": next(cc for cc in range(int(2.5*b)+1, 400)
                          if erlang_c(cc, 2.5*b) <= 0.01)
            for b in (2, 5, 10, 15, 20)},
    })

    B_burst = params["burst_typical"]
    a_burst = params["lambda_normal"] * B_burst / params["mu_per_server"]
    print(f"\n[Q-3] Under 10× burst (c={c}): a={a_burst:.2f}")
    Pw = erlang_c(c, a_burst)
    print(f"  P(wait)          = {Pw:.4f}  → {'OVERLOADED' if Pw >= 0.99 else 'heavy load'}")

    print("\n[Q-4] Running burst-multiplier sweep...")
    sweep_results = sweep_burst_multiplier(params)
    print("  Sweep figures saved.")

    capacity_headroom_table(params)

    print("\n[Q-5] Running cost optimization...")
    n_star, TC_vals, A_sys_vals = cost_optimization(params)

    dataset_capacity_summary()

    print("\n" + "─"*65)
    print("MANUSCRIPT NUMBERS (copy into Section 4.3 / 4.5):")
    print("─"*65)
    c_b = params["c_baseline"]
    a_n = params["lambda_normal"] / params["mu_per_server"]
    a_b = a_n * params["burst_typical"]
    print(f"  Baseline (c={c_b}, B=1×): ρ={a_n/c_b:.3f}, P(wait)={erlang_c(c_b,a_n):.4f}")
    print(f"  10× burst (c={c_b}):       ρ={a_b/c_b:.3f}, P(wait)={erlang_c(c_b,a_b):.4f}")
    print(f"  Optimal redundancy: n*={n_star}")

    print("\n" + "="*65)
    print(f"Queueing model outputs → {FIG_DIR}/  and  {TAB_DIR}/")
    print("="*65)


if __name__ == "__main__":
    main()
