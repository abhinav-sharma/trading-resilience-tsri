"""
run_all.py — Phase 2 Master Runner
====================================
Runs all Phase 2 analysis scripts in dependency order:
  1. analysis.py     — Section 6 descriptive statistics
  2. ctmc_model.py   — Section 4.1 CTMC availability model
  3. queueing_model.py — Section 4.3 M/M/c Erlang-C model
  4. tsri.py         — Section 4.6 TSRI scoring
  5. simulation.py   — Section 7 SimPy DES (run last; longest)

Usage: python run_all.py [--skip-sim]

Outputs: figures/ and tables/ subdirectories relative to this script.
"""

import os, sys, time, subprocess, argparse, json

from validation import init_results, RESULTS_PATH

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = [
    ("analysis.py",       "Section 6  — Descriptive statistics"),
    ("ctmc_model.py",     "Section 4  — CTMC availability model"),
    ("queueing_model.py", "Section 4  — M/M/c Erlang-C queueing model"),
    ("tsri.py",           "Section 4/6— TSRI scoring"),
    ("simulation.py",     "Section 7  — SimPy discrete-event simulation"),
]

def run_script(script_name, label):
    path = os.path.join(SCRIPT_DIR, script_name)
    print(f"\n{'='*65}")
    print(f"Running: {label}")
    print(f"  → {path}")
    print(f"{'='*65}")
    t0 = time.time()
    result = subprocess.run(
        [sys.executable, path],
        capture_output=False,
        text=True,
        cwd=SCRIPT_DIR,
    )
    elapsed = time.time() - t0
    status = "✓ OK" if result.returncode == 0 else f"✗ FAILED (rc={result.returncode})"
    print(f"\n  {status}  [{elapsed:.1f}s]")
    return result.returncode == 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-sim", action="store_true",
                        help="Skip the SimPy simulation (fastest run for stats only)")
    args = parser.parse_args()

    print("\n" + "═"*65)
    print("  Phase 2 — Trading System Resilience Analysis")
    print("  IEEE Access Paper — All Models & Simulations")
    print("═"*65)

    # One machine-written file holds every number the manuscript quotes.
    # Each script merges its own section into it as it runs.
    init_results({"skip_sim": bool(args.skip_sim)})
    print(f"\n  results.json initialised → {RESULTS_PATH}")

    t_total = time.time()
    results = {}
    for script, label in SCRIPTS:
        if args.skip_sim and script == "simulation.py":
            print(f"\n[SKIP] {label} (--skip-sim)")
            continue
        ok = run_script(script, label)
        results[script] = ok
        if not ok:
            print(f"\n[WARN] {script} failed — continuing with remaining scripts")

    elapsed = time.time() - t_total
    print("\n" + "═"*65)
    print("  Phase 2 Complete")
    print("═"*65)
    print(f"  Total time: {elapsed:.0f}s\n")
    for script, ok in results.items():
        status = "✓" if ok else "✗"
        print(f"  {status} {script}")

    fig_dir = os.path.join(SCRIPT_DIR, "figures")
    tab_dir = os.path.join(SCRIPT_DIR, "tables")
    figs = len([f for f in os.listdir(fig_dir) if f.endswith(".png")]) if os.path.exists(fig_dir) else 0
    tabs = len([f for f in os.listdir(tab_dir) if f.endswith(".tex")]) if os.path.exists(tab_dir) else 0
    print(f"\n  Figures generated: {figs}  → {fig_dir}/")
    print(f"  LaTeX tables:      {tabs}  → {tab_dir}/")

    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH) as f:
            doc = json.load(f)
        sections = [k for k in doc if not k.startswith("_")]
        print(f"\n  results.json:      {len(sections)} sections → {RESULTS_PATH}")
        for s in sorted(sections):
            print(f"      {s:22s} {len(doc[s])} values")
        print("\n  Every number quoted in the manuscript should trace to this file.")
        print("  Re-run after any change and diff it to see exactly what moved.")
    else:
        print("\n  [WARN] results.json was not written — no script recorded anything.")
    print()


if __name__ == "__main__":
    main()
