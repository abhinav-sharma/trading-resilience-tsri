"""
simulation.py — Phase 2, Section 7 Discrete-Event Simulation
=============================================================
SimPy Discrete-Event Simulation of an Order Gateway Under Failure Scenarios

Design (per PROJECT_BRIEF.md Section 7)
  - Poisson order arrivals with burst/volatility regime
  - k-of-n active-active gateway replicas
  - Failure injection (rate λ) and recovery (rate μ) via SimPy DES
  - Queue dynamics computed via vectorised NumPy (1-second steps)
  - Multiple replications averaged for statistical reliability

Simulation uses two MTBF scenarios:
  (A) Stress-test MTBF = 4h/node  → demonstrates failover mechanics clearly
      (probability of ≥1 failure in 8h session per node = 86%)
  (B) Long-run MTBF = 11yr/node   → CTMC calibration; availability from theory

The SimPy DES validates queue dynamics and failover behaviour.
Long-run availability is reported from CTMC (analytically exact).

Run: python simulation.py
Deps: simpy numpy pandas matplotlib scipy
"""

import os, warnings, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from validation import record, load_results
warnings.filterwarnings("ignore")

try:
    import simpy
    SIMPY_OK = True
except ImportError:
    SIMPY_OK = False
    print("[FATAL] simpy not installed. Run: pip install simpy")
    import sys; sys.exit(1)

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
# SIMULATION PARAMETERS
# ═══════════════════════════════════════════════════════════════════════════════

class SimParams:
    SIM_SECONDS      = 8 * 3600       # 8-hour trading session per replication
    WARMUP_SECONDS   = 300
    N_REPLICATIONS   = 50             # replications per scenario for CI

    # Order arrival (Poisson)
    LAMBDA_NORMAL    = 1_000          # orders/sec
    LAMBDA_BURST     = 10_000         # 10× burst
    BURST_START      = 2 * 3600      # burst starts at t=2h
    BURST_DURATION   = 1_800         # 30-min burst

    # Service
    MU_SERVER        = 400           # orders/sec per active server
    QUEUE_CAP        = 100_000

    # Failure/recovery for STRESS-TEST scenario (show mechanics clearly)
    # MTBF=4h → P(≥1 failure in 8h) = 86% per node; good for demonstrations
    MTBF_STRESS      = 4 * 3600     # 4-hour MTBF (stress-test)
    MTTR_SEC         = 180 * 60     # 3h MTTR (dataset median)
    FAILOVER_LAG_SEC = 15 * 60      # 15-min detection lag

    # CTMC long-run node availability (from ctmc_model.py)
    # Long-run per-node availability for the CTMC comparison line.
    # Sourced from results.json (written by ctmc_model.py) so this can never
    # drift from the model again; the literal is only a fallback for standalone
    # runs. The old hardcoded 0.99994 matched neither the pre-fix CTMC output
    # (0.99998862) nor the corrected one (0.99997788).
    try:
        A_NODE_CTMC  = float(load_results()["ctmc"]["A_strict_pi0"])
    except Exception:
        A_NODE_CTMC  = 0.99997788

    N_REPLICAS       = [1, 2, 3, 4, 5]


# ═══════════════════════════════════════════════════════════════════════════════
# FAILURE EVENT GENERATOR (SimPy)
# ═══════════════════════════════════════════════════════════════════════════════

def generate_failure_events(n_servers, mtbf, mttr, failover_lag, sim_duration, seed):
    """
    Use SimPy to generate a list of (time, server_id, 'fail'|'recover') events
    for n_servers over sim_duration seconds.

    Returns sorted list of events.
    """
    rng    = np.random.default_rng(seed)
    env    = simpy.Environment()
    events = []
    server_down = [False] * n_servers

    def failure_process(sid, rng_srv):
        """Each server has its own RNG to avoid inter-server coupling."""
        while True:
            ttf = rng_srv.exponential(mtbf)
            yield env.timeout(ttf)
            if server_down[sid]:
                continue
            server_down[sid] = True
            events.append((env.now, sid, "fail"))

            lag = rng_srv.exponential(failover_lag)
            yield env.timeout(lag)
            ttr = rng_srv.exponential(mttr)
            yield env.timeout(ttr)
            server_down[sid] = False
            events.append((env.now, sid, "recover"))

    # Give each server its own RNG (seeded from parent)
    for i in range(n_servers):
        srv_rng = np.random.default_rng(seed * 100 + i)
        env.process(failure_process(i, srv_rng))

    env.run(until=sim_duration)
    return sorted(events, key=lambda e: e[0])


# ═══════════════════════════════════════════════════════════════════════════════
# QUEUE DYNAMICS (vectorised NumPy)
# ═══════════════════════════════════════════════════════════════════════════════

def simulate_queue(n, events, params, seed, enable_burst, enable_failures):
    """
    Given server-failure events, simulate queue dynamics at 1-second resolution.

    Returns: dict with availability, queue trace, throughput, drop stats.
    """
    p     = params
    T     = p.SIM_SECONDS
    steps = T                   # 1-second resolution

    # Build n_up[t] array from failure events
    n_up = np.full(steps, n, dtype=np.float32)
    if enable_failures and events:
        for (ev_t, sid, ev_type) in events:
            t_idx = min(int(ev_t), steps - 1)
            delta = -1 if ev_type == "fail" else +1
            n_up[t_idx:] = np.clip(n_up[t_idx:] + delta, 0, n)

    # Arrival rate per second
    rng = np.random.default_rng(seed + 9999)
    t_arr = np.arange(steps)
    if enable_burst:
        burst_mask = (t_arr >= p.BURST_START) & (t_arr < p.BURST_START + p.BURST_DURATION)
        lam = np.where(burst_mask, p.LAMBDA_BURST, p.LAMBDA_NORMAL)
    else:
        lam = np.full(steps, p.LAMBDA_NORMAL)

    arrivals    = rng.poisson(lam).astype(np.float32)
    service_cap = n_up * p.MU_SERVER                 # orders/sec (capacity)

    # Queue simulation
    queue   = np.zeros(steps + 1)
    served  = np.zeros(steps)
    dropped = np.zeros(steps)

    for t in range(steps):
        q_in = queue[t] + arrivals[t]
        ovfl = max(0.0, q_in - p.QUEUE_CAP)
        dropped[t] = ovfl
        q_net = q_in - ovfl
        can   = min(service_cap[t], q_net)
        served[t]  = can
        queue[t+1] = q_net - can

    # Metrics (exclude warmup)
    ws = p.WARMUP_SECONDS
    down_sec       = float(np.sum(n_up[ws:] < 1))           # seconds with 0 servers
    obs_window     = float(steps - ws)
    availability   = 1.0 - down_sec / obs_window
    total_arrived  = float(arrivals[ws:].sum())
    total_dropped  = float(dropped[ws:].sum())
    drop_rate      = total_dropped / max(total_arrived, 1)

    # Outage event count
    down_flag     = (n_up < 1).astype(int)
    outage_events = int(np.sum(np.diff(down_flag, prepend=0) > 0))

    # Throughput per minute
    if steps >= 60:
        thr_min = served.reshape(-1, 60).sum(axis=1) / 60.0
    else:
        thr_min = served

    return dict(
        n_replicas=n, availability=availability,
        total_downtime_sec=down_sec, drop_rate=drop_rate,
        downtime_events=outage_events,
        times=np.arange(len(thr_min)) * 60.0,
        queue_depths=queue[::60],
        n_up_trace=n_up[::60],
        throughput=thr_min,
        n_total=n,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# MULTI-REPLICATION RUNNER
# ═══════════════════════════════════════════════════════════════════════════════

def run_multi_rep(n, p, n_reps=50, enable_burst=True, enable_failures=True,
                  mtbf=None):
    """Run multiple replications and return mean ± CI of key metrics."""
    if mtbf is None:
        mtbf = p.MTBF_STRESS

    avails, drops, downs, events_list = [], [], [], []
    for seed in range(n_reps):
        if enable_failures:
            evs = generate_failure_events(
                n, mtbf, p.MTTR_SEC, p.FAILOVER_LAG_SEC, p.SIM_SECONDS, seed
            )
        else:
            evs = []
        r = simulate_queue(n, evs, p, seed, enable_burst, enable_failures)
        avails.append(r["availability"])
        drops.append(r["drop_rate"])
        downs.append(r["total_downtime_sec"] / 3600)
        events_list.append(r["downtime_events"])

    ci95 = lambda x: 1.96 * np.std(x) / np.sqrt(len(x))
    return dict(
        n=n,
        avail_mean=np.mean(avails),  avail_ci=ci95(avails),
        drop_mean=np.mean(drops),    drop_ci=ci95(drops),
        down_mean=np.mean(downs),    down_ci=ci95(downs),
        events_mean=np.mean(events_list),
        # Keep last replication's trace for plotting
        last_trace=r,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# SCENARIO RUNS
# ═══════════════════════════════════════════════════════════════════════════════

def run_redundancy_sweep(p):
    print(f"\n[SIM-1] Redundancy sweep (n=1..5, {p.N_REPLICATIONS} replications, MTBF={p.MTBF_STRESS/3600:.0f}h stress-test):")
    results = []
    for n in p.N_REPLICAS:
        t0 = time.time()
        r  = run_multi_rep(n, p, n_reps=p.N_REPLICATIONS)
        elapsed = time.time() - t0
        print(f"  n={n}: A={r['avail_mean']*100:.3f}%±{r['avail_ci']*100:.3f}  "
              f"down={r['down_mean']:.3f}h  drop={r['drop_mean']*100:.2f}%  "
              f"events≈{r['events_mean']:.1f}  [{elapsed:.1f}s]")
        results.append(r)
    return results


def run_burst_traces(p):
    """Single-replication traces for 4 scenarios (n=3, seed=7)."""
    scenarios = [
        ("Normal ops",      False, False),
        ("Burst only",      True,  False),
        ("Failure only",    False, True),
        ("Burst + failure", True,  True),
    ]
    print("\n[SIM-2] Burst scenario traces (n=3, seed=7):")
    traces = {}
    for label, burst, fail in scenarios:
        evs = generate_failure_events(3, p.MTBF_STRESS, p.MTTR_SEC,
                                      p.FAILOVER_LAG_SEC, p.SIM_SECONDS, seed=7) if fail else []
        r = simulate_queue(3, evs, p, seed=7, enable_burst=burst, enable_failures=fail)
        traces[label] = r
        print(f"  {label:<22}: A={r['availability']*100:.3f}%  "
              f"drop={r['drop_rate']*100:.2f}%  events={r['downtime_events']}")
    return traces


def sensitivity_sweep(p):
    print("\n[SIM-3] Sensitivity sweep (n=3, 20 reps):")
    mttr_vals   = [1*3600, 3*3600, 6*3600]
    burst_mults = [5, 10, 20]
    rows = []
    for mttr in mttr_vals:
        for bm in burst_mults:
            pp = SimParams()
            pp.MTTR_SEC     = mttr
            pp.LAMBDA_BURST = pp.LAMBDA_NORMAL * bm
            r = run_multi_rep(3, pp, n_reps=20, mtbf=pp.MTBF_STRESS)
            rows.append({
                "MTTR (h)":          mttr/3600,
                "Burst (×)":         bm,
                "Availability (%)":  f"{r['avail_mean']*100:.3f}",
                "Drop rate (%)":     f"{r['drop_mean']*100:.2f}",
            })
            print(f"  MTTR={mttr/3600:.0f}h, B={bm}×: A={r['avail_mean']*100:.3f}%, "
                  f"drop={r['drop_mean']*100:.2f}%")

    df = pd.DataFrame(rows)
    latex = df.to_latex(index=False,
        caption="Simulation sensitivity: n=3 gateway replicas, varying MTTR and "
                "burst multiplier (mean over 20 replications; MTBF=4h stress-test).",
        label="tab:sim_sensitivity", column_format="cccc")
    with open(os.path.join(TAB_DIR, "tab_sim_sensitivity.tex"), "w") as f:
        f.write(latex)

    # Heatmap
    mat = np.array([[float(rows[i*len(burst_mults)+j]["Availability (%)"])
                     for j in range(len(burst_mults))]
                    for i in range(len(mttr_vals))])
    fig, ax = plt.subplots(figsize=(5, 3))
    im = ax.imshow(mat, cmap="RdYlGn", aspect="auto", vmin=mat.min()-1)
    ax.set_xticks(range(len(burst_mults))); ax.set_xticklabels([f"{b}×" for b in burst_mults])
    ax.set_yticks(range(len(mttr_vals)));   ax.set_yticklabels([f"{m/3600:.0f}h" for m in mttr_vals])
    ax.set_xlabel("Burst multiplier"); ax.set_ylabel("MTTR")
    ax.set_title("Fig. 19 — Availability (%) Sensitivity\n(n=3 replicas, stress-test MTBF=4h)")
    plt.colorbar(im, ax=ax, label="Availability (%)")
    for i in range(len(mttr_vals)):
        for j in range(len(burst_mults)):
            ax.text(j, i, f"{mat[i,j]:.2f}%", ha="center", va="center",
                    fontsize=8, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig19_sim_sensitivity.pdf"))
    fig.savefig(os.path.join(FIG_DIR, "fig19_sim_sensitivity.png"))
    plt.close(fig)
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURES
# ═══════════════════════════════════════════════════════════════════════════════

def fig_availability_vs_n(results, p):
    ns        = [r["n"] for r in results]
    avails    = [r["avail_mean"] for r in results]
    avail_ci  = [r["avail_ci"]   for r in results]
    drops     = [r["drop_mean"]  for r in results]
    downs     = [r["down_mean"]  for r in results]

    # CTMC prediction (long-run, analytical)
    A_node = p.A_NODE_CTMC
    A_ctmc = [1-(1-A_node)**n for n in ns]

    # Stress-test theoretical: single node A = MTBF/(MTBF+MTTR)
    mtbf   = p.MTBF_STRESS
    mttr   = p.MTTR_SEC
    A_node_stress = mtbf / (mtbf + mttr)
    A_stress_theory = [1-(1-A_node_stress)**n for n in ns]

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))

    ax = axes[0]
    ax.errorbar(ns, [a*100 for a in avails], yerr=[c*100 for c in avail_ci],
                fmt="o-", color=COLORS[0], lw=1.5, capsize=3, label="DES (stress MTBF=4h)")
    ax.plot(ns, [a*100 for a in A_stress_theory], "s--", color=COLORS[1], lw=1.2,
            label="Theory (stress MTBF=4h)")
    ax.plot(ns, [a*100 for a in A_ctmc], "^:", color=COLORS[2], lw=1.2,
            label="CTMC long-run (MTBF=11yr)")
    for val, color, label in [(.99999, "purple","99.999%"),
                               (.9999,  "orange","99.99%"),
                               (.999,   "green", "99.9%")]:
        ax.axhline(val*100, color=color, ls=":", lw=0.8, label=label)
    ax.set_xlabel("Replicas (n)"); ax.set_ylabel("Availability (%)")
    ax.set_title("(a) DES vs. Analytical Models")
    ax.set_xticks(ns); ax.legend(fontsize=6, ncol=2); ax.set_ylim(40, 100.5)

    ax2 = axes[1]
    ax2.bar(ns, [d*60 for d in downs], color=COLORS[3], edgecolor="white", alpha=0.8)
    ax2.set_xlabel("Replicas (n)"); ax2.set_ylabel("Mean downtime (min/8h session)")
    ax2.set_title("(b) Mean Downtime per Session\n(stress-test MTBF=4h, 50 reps)")
    ax2.set_xticks(ns)

    ax3 = axes[2]
    ax3.plot(ns, [d*100 for d in drops], "^-", color=COLORS[1], lw=1.5)
    ax3.set_xlabel("Replicas (n)"); ax3.set_ylabel("Mean order drop rate (%)")
    ax3.set_title("(c) Order Drop Rate vs. Redundancy\n(10× burst at t=2h)")
    ax3.set_xticks(ns)

    fig.suptitle(
        f"Fig. 15 — SimPy DES: Availability vs. Redundancy\n"
        f"(λ={p.LAMBDA_NORMAL:,}/s, 10× burst, MTTR=3h; "
        f"error bars = 95% CI over {p.N_REPLICATIONS} replications)",
        y=1.06
    )
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig15_sim_availability.pdf"))
    fig.savefig(os.path.join(FIG_DIR, "fig15_sim_availability.png"))
    plt.close(fig)


def fig_queue_traces(traces, p):
    labels = list(traces.keys())
    fig, axes = plt.subplots(2, 2, figsize=(11, 6))
    axes = axes.flatten()
    for ax, label in zip(axes, labels):
        r   = traces[label]
        ts  = r["times"] / 3600
        qd  = r["queue_depths"]
        mn  = min(len(ts), len(qd))
        ts, qd = ts[:mn], qd[:mn]
        ax.fill_between(ts, qd, alpha=0.55, color=COLORS[labels.index(label)])
        ax.plot(ts, qd, lw=0.8, color=COLORS[labels.index(label)])
        if "burst" in label.lower():
            ax.axvspan(p.BURST_START/3600,
                       (p.BURST_START+p.BURST_DURATION)/3600,
                       alpha=0.12, color="red", label="Burst")
            ax.legend(fontsize=7)
        ax.set_title(label, fontsize=9)
        ax.set_xlabel("Time (h)"); ax.set_ylabel("Queue depth (orders)")
        ax.set_yscale("symlog", linthresh=10)
    fig.suptitle("Fig. 16 — Queue Depth Traces: Four Scenarios (n=3 replicas)", y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig16_queue_traces.pdf"))
    fig.savefig(os.path.join(FIG_DIR, "fig16_queue_traces.png"))
    plt.close(fig)


def fig_throughput(traces, p):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))

    ax = axes[0]
    for i, (label, r) in enumerate(traces.items()):
        ts = r["times"] / 3600
        tp = r["throughput"]
        mn = min(len(ts), len(tp))
        ax.plot(ts[:mn], tp[:mn], lw=1.2, color=COLORS[i], label=label, alpha=0.9)
    ax.axvspan(p.BURST_START/3600, (p.BURST_START+p.BURST_DURATION)/3600,
               alpha=0.1, color="red", label="Burst window")
    ax.set_xlabel("Time (h)"); ax.set_ylabel("Throughput (orders/s)")
    ax.set_title("(a) Throughput Over Time"); ax.legend(fontsize=6, ncol=2)

    ax2 = axes[1]
    r_fail = list(traces.values())[-1]
    ts2  = r_fail["times"] / 3600
    nu   = r_fail["n_up_trace"]
    n_tot= r_fail["n_total"]
    mn   = min(len(ts2), len(nu))
    ax2.fill_between(ts2[:mn], [v/n_tot*100 for v in nu[:mn]],
                     alpha=0.5, color=COLORS[3])
    ax2.plot(ts2[:mn], [v/n_tot*100 for v in nu[:mn]],
             color=COLORS[3], lw=0.8)
    ax2.axvspan(p.BURST_START/3600, (p.BURST_START+p.BURST_DURATION)/3600,
                alpha=0.1, color="red", label="Burst")
    ax2.set_xlabel("Time (h)"); ax2.set_ylabel("Servers operational (%)")
    ax2.set_title("(b) Server Health — Burst+Failure"); ax2.set_ylim(-5, 105)
    ax2.legend(fontsize=7)

    fig.suptitle("Fig. 17 — Throughput & Server Health (n=3 replicas)", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig17_throughput.pdf"))
    fig.savefig(os.path.join(FIG_DIR, "fig17_throughput.png"))
    plt.close(fig)


def fig_validation(results, p):
    """Validate DES against theoretical models."""
    ns     = [r["n"] for r in results]
    avails = [r["avail_mean"] for r in results]

    A_node_stress  = p.MTBF_STRESS / (p.MTBF_STRESS + p.MTTR_SEC)
    A_theory_stress= [1-(1-A_node_stress)**n for n in ns]

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))

    ax = axes[0]
    ax.scatter(A_theory_stress, avails, color=COLORS[0], s=70, zorder=5)
    for i, n in enumerate(ns):
        ax.annotate(f"n={n}", (A_theory_stress[i], avails[i]),
                    textcoords="offset points", xytext=(5, 3), fontsize=7)
    all_vals = A_theory_stress + avails
    lims = [min(all_vals)-0.01, max(all_vals)+0.01]
    ax.plot(lims, lims, "k--", lw=1, label="Perfect agreement")
    r_val, p_val = stats.pearsonr(A_theory_stress, avails)
    ax.set_xlabel("Theory: A = 1-(1-A_node)ⁿ")
    ax.set_ylabel("DES observed availability")
    ax.set_title(f"(a) DES vs. Analytical Theory\nPearson r={r_val:.4f}, p={p_val:.4f}")
    ax.legend(fontsize=7)

    ax2 = axes[1]
    delta_des    = [0.0] + [(avails[i]-avails[i-1])*100 for i in range(1,len(avails))]
    delta_theory = [0.0] + [(A_theory_stress[i]-A_theory_stress[i-1])*100
                            for i in range(1,len(A_theory_stress))]
    ax2.bar([n-0.2 for n in ns], delta_des,     width=0.35, color=COLORS[0], label="DES")
    ax2.bar([n+0.2 for n in ns], delta_theory,  width=0.35, color=COLORS[2],
            label="Theory", alpha=0.8)
    ax2.set_xlabel("Replicas (n→n)")
    ax2.set_ylabel("Marginal availability gain (pp)")
    ax2.set_title("(b) Marginal Benefit of Each Replica")
    ax2.set_xticks(ns); ax2.legend(fontsize=7)

    fig.suptitle("Fig. 18 — DES Validation Against Analytical Models", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig18_validation.pdf"))
    fig.savefig(os.path.join(FIG_DIR, "fig18_validation.png"))
    plt.close(fig)

    return r_val


def build_results_table(results, p):
    A_node_s  = p.MTBF_STRESS / (p.MTBF_STRESS + p.MTTR_SEC)
    A_ctmc    = p.A_NODE_CTMC
    rows = []
    for r in results:
        n = r["n"]
        rows.append({
            "n":                     n,
            "DES A (%, mean±CI)":    f"{r['avail_mean']*100:.3f}±{r['avail_ci']*100:.3f}",
            "Theory A (stress,%)":   f"{(1-(1-A_node_s)**n)*100:.3f}",
            "CTMC A (long-run,%)":   f"{(1-(1-A_ctmc)**n)*100:.5f}",
            "Downtime (min/8h)":     f"{r['down_mean']*60:.2f}±{r['down_ci']*60:.2f}",
            "Drop rate (%)":         f"{r['drop_mean']*100:.2f}",
            "Outage events/session": f"{r['events_mean']:.2f}",
        })
    record("simulation", {
        "A_node_stress": float(A_node_s),
        "A_node_ctmc_longrun": float(A_ctmc),
        "per_n": [{"n": r["n"],
                   "des_availability": float(r["avail_mean"]),
                   "des_ci95": float(r["avail_ci"]),
                   "theory_availability_stress": float(1-(1-A_node_s)**r["n"]),
                   "downtime_min_per_8h": float(r["down_mean"]*60),
                   "drop_rate": float(r["drop_mean"]),
                   "outage_events_per_session": float(r["events_mean"])}
                  for r in results],
    })

    df = pd.DataFrame(rows)
    print("\n[SIM-4] Simulation results table:")
    print(df.to_string(index=False))

    latex = df.to_latex(index=False,
        caption=f"SimPy DES results (mean $\\pm$ 95\\% CI over {p.N_REPLICATIONS} replications). "
                f"Stress-test scenario: MTBF=4h/node; MTTR=3h; 10$\\times$ burst at t=2h for 30 min. "
                f"Long-run CTMC availability uses MTBF$\\approx$11 yr (calibrated from dataset).",
        label="tab:sim_results", column_format="lcccccc")
    with open(os.path.join(TAB_DIR, "tab_simulation_results.tex"), "w") as f:
        f.write(latex)
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("="*65)
    print("Phase 2 — SimPy Discrete-Event Simulation (Section 7)")
    print("="*65)
    print(f"SimPy {simpy.__version__}")

    p = SimParams()
    print(f"\n  SIM_DURATION   = {p.SIM_SECONDS/3600:.0f}h per replication")
    print(f"  N_REPLICATIONS = {p.N_REPLICATIONS}")
    print(f"  MTBF (stress)  = {p.MTBF_STRESS/3600:.0f}h/node")
    print(f"  MTTR           = {p.MTTR_SEC/60:.0f} min")
    print(f"  λ_normal       = {p.LAMBDA_NORMAL:,} orders/s")
    print(f"  λ_burst (10×)  = {p.LAMBDA_BURST:,} orders/s  (at t={p.BURST_START/3600:.0f}h)")

    t0 = time.time()

    results     = run_redundancy_sweep(p)
    burst_traces= run_burst_traces(p)
    sensitivity_sweep(p)

    print("\n[SIM-5] Generating figures...")
    fig_availability_vs_n(results, p)
    fig_queue_traces(burst_traces, p)
    fig_throughput(burst_traces, p)
    r_val = fig_validation(results, p)
    build_results_table(results, p)

    print(f"\n[SIM] Total wall time: {time.time()-t0:.1f}s")

    # Theoretical cross-check
    A_s  = p.MTBF_STRESS / (p.MTBF_STRESS + p.MTTR_SEC)
    print("\n" + "─"*65)
    print("MANUSCRIPT NUMBERS (Section 7):")
    print(f"  Stress-test A_node (MTBF=4h, MTTR=3h): {A_s*100:.3f}%")
    print(f"  DES vs analytical Pearson r: {r_val:.4f}")
    for r in results:
        print(f"  n={r['n']}: DES A={r['avail_mean']*100:.3f}%±{r['avail_ci']*100:.3f}  "
              f"down≈{r['down_mean']*60:.1f}min/session  drop={r['drop_mean']*100:.2f}%")
    print("="*65)
    print(f"Outputs → {FIG_DIR}/  and  {TAB_DIR}/")
    print("="*65)


if __name__ == "__main__":
    main()
