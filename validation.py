"""
validation.py — correctness guards and the results recorder.

Two jobs.

1. Assertions that test a computed answer against a property it MUST satisfy,
   independently of how it was computed. This matters because the failure mode
   that cost this project three months was not a crash: `steady_state()` solved
   the wrong linear system, the follow-up `np.abs()/sum()` renormalised the
   result so it still looked like a probability vector, and every downstream
   number was plausible but wrong. `assert_stationary()` below rejects that
   vector in microseconds. A guard that re-runs your solver proves nothing; a
   guard that interrogates the answer against physics catches solver bugs.

2. A single machine-written results.json holding every number the manuscript
   quotes, so the paper and the code cannot drift apart silently.

Usage:
    from validation import assert_stationary, assert_erlang_c_sane, record

    pi = steady_state(Q)
    assert_stationary(pi, Q, label="four-state CTMC")
    record("ctmc", {"A_strict": float(pi[0])})
"""

import datetime
import json
import os
import subprocess

import numpy as np

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
RESULTS_PATH = os.path.join(SCRIPT_DIR, "results.json")


# ═══════════════════════════════════════════════════════════════════════════════
# CTMC GUARDS
# ═══════════════════════════════════════════════════════════════════════════════

def ctmc_residual(pi, Q):
    """max |pi Q|. A true stationary distribution drives this to machine zero."""
    return float(np.max(np.abs(np.asarray(pi, float) @ np.asarray(Q, float))))


def assert_stationary(pi, Q, rtol=1e-6, label="CTMC"):
    """
    Verify that pi really is the stationary distribution of generator Q.

    Three checks, cheapest first:

      1. pi is a probability vector (non-negative, sums to 1).

      2. Residual: pi Q must be the zero vector. The tolerance is RELATIVE to the
         characteristic flow magnitude max_j(pi_j * -Q[j,j]), not absolute. This
         matters: in the calibrated trading model the rates are ~1e-8/min, so the
         real probability flows are ~1e-8. The buggy solver's residual of 1.27e-07
         "looks small" but is an order of magnitude LARGER than the quantity being
         conserved. An absolute tolerance of, say, 1e-6 would have waved it through.

      3. Flow balance, per state: in steady state probability is incompressible,
         so for every state j,  sum_i!=j pi_i Q[i,j]  ==  pi_j * -Q[j,j].
         The residual check tells you SOMETHING is wrong; this tells you WHICH
         state is wrong, which is what lets you find the bug rather than just
         detect it.

    Raises AssertionError with the offending numbers. Returns the residual.
    """
    pi = np.asarray(pi, float)
    Q  = np.asarray(Q, float)
    n  = len(pi)

    assert np.all(pi >= -1e-12), f"[{label}] negative probabilities: {pi}"
    assert abs(pi.sum() - 1.0) < 1e-9, f"[{label}] pi sums to {pi.sum():.12f}, not 1"

    outflow = pi * -np.diag(Q)
    scale   = float(np.max(outflow))
    assert scale > 0, f"[{label}] degenerate generator: all outflows zero"
    tol = rtol * scale

    resid = ctmc_residual(pi, Q)
    assert resid <= tol, (
        f"[{label}] pi is NOT stationary: ||pi Q||inf = {resid:.3e} "
        f"exceeds {tol:.3e} (= {rtol:g} x characteristic flow {scale:.3e}). "
        f"The solver did not solve pi Q = 0."
    )

    for j in range(n):
        inflow = float(sum(pi[i] * Q[i, j] for i in range(n) if i != j))
        out_j  = float(outflow[j])
        assert abs(inflow - out_j) <= tol, (
            f"[{label}] flow imbalance at state {j}: "
            f"in={inflow:.6e} out={out_j:.6e} diff={inflow-out_j:.3e} (tol {tol:.3e}). "
            f"Probability is not conserved, so pi cannot be stationary."
        )

    return resid


def assert_flow_ratio(pi, i, j, rate_in, rate_out, rtol=1e-9, label=""):
    """
    Closed-form check for a state fed by exactly one transition and drained by
    exactly one: pi_j / pi_i must equal rate_in / rate_out.

    In this model, Recovering (3) is fed only from Failed (2) at mu_i and drains
    only to Operational (0) at mu_r, so pi_3/pi_2 must be mu_i/mu_r = 12.0.
    The shipped solver returned 0.022. This is the single cheapest test that
    catches the bug, and is worth keeping precisely because it needs no linear
    algebra to understand.
    """
    got  = float(pi[j]) / float(pi[i])
    want = float(rate_in) / float(rate_out)
    assert abs(got - want) <= rtol * want, (
        f"[{label}] flow ratio pi_{j}/pi_{i} = {got:.6f}, expected {want:.6f}"
    )
    return got


# ═══════════════════════════════════════════════════════════════════════════════
# ERLANG-C GUARDS
# ═══════════════════════════════════════════════════════════════════════════════

def _erlang_b(c, a):
    """
    Erlang-B by the standard recursion B(0,a)=1, B(k,a)=a B(k-1,a)/(k + a B(k-1,a)).
    No factorials and no powers, so it is numerically stable at every c and shares
    no code path with a factorial-based Erlang-C. That independence is the point.
    """
    b = 1.0
    for k in range(1, int(c) + 1):
        b = a * b / (k + a * b)
    return b


def erlang_c_reference(c, a):
    """Erlang-C derived from Erlang-B: C = B / (1 - rho(1 - B)), rho = a/c."""
    c = int(c)
    if a >= c:
        return 1.0
    b   = _erlang_b(c, a)
    rho = a / c
    return b / (1.0 - rho * (1.0 - b))


def assert_erlang_c_sane(fn, rtol=1e-9, label="Erlang-C"):
    """
    Check an Erlang-C implementation against properties and an independent
    computation path.

      1. Range: 0 <= C <= 1 everywhere.
      2. Saturation: C == 1 when offered load a >= servers c.
      3. Monotonicity: C is non-increasing in c for fixed a (adding a server
         cannot make waiting more likely).
      4. Agreement with the Erlang-B recursion to rtol, across a grid.

    Raises AssertionError naming the (c, a) pair that failed.
    """
    grid = [(c, a) for c in range(1, 60) for a in (0.5, 2.5, 5.0, 12.5, 25.0, 37.5, 50.0)]
    for c, a in grid:
        got = float(fn(c, a))
        assert 0.0 - 1e-12 <= got <= 1.0 + 1e-12, \
            f"[{label}] C({c},{a}) = {got} outside [0,1]"
        if a >= c:
            assert abs(got - 1.0) < 1e-9, \
                f"[{label}] C({c},{a}) = {got}, must saturate to 1 when a >= c"
            continue
        want = erlang_c_reference(c, a)
        assert abs(got - want) <= rtol * max(want, 1e-12), (
            f"[{label}] C({c},{a}) = {got:.12f} disagrees with the Erlang-B "
            f"recursion {want:.12f} (diff {abs(got-want):.3e})"
        )

    for a in (2.5, 25.0):
        prev = 1.0
        for c in range(1, 60):
            cur = float(fn(c, a))
            assert cur <= prev + 1e-12, \
                f"[{label}] C is not monotone in c: C({c},{a})={cur} > C({c-1},{a})={prev}"
            prev = cur
    return True


# ═══════════════════════════════════════════════════════════════════════════════
# RESULTS RECORDER
# ═══════════════════════════════════════════════════════════════════════════════

def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_jsonable(v) for v in o.tolist()]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, float) and np.isnan(o):
        return None
    return o


def _git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=SCRIPT_DIR,
            stderr=subprocess.DEVNULL, timeout=5).decode().strip()
    except Exception:
        return None


def _environment():
    """Record the interpreter and package versions this run actually used.

    Without this, a results.json can never be reproduced exactly: the numbers
    are there but the environment that produced them is not.
    """
    import platform, importlib
    env = {"python": platform.python_version(),
           "platform": platform.platform()}
    for mod in ("pandas", "numpy", "scipy", "statsmodels",
                "lifelines", "matplotlib", "simpy"):
        try:
            env[mod] = getattr(importlib.import_module(mod), "__version__", "unknown")
        except Exception:
            env[mod] = "not installed"
    return env


def init_results(extra=None):
    """Start a fresh results.json. Called once by run_all.py before any script."""
    doc = {
        "_meta": {
            "generated":  datetime.datetime.now().isoformat(timespec="seconds"),
            "git_commit": _git_commit(),
            "environment": _environment(),
            "note": ("Machine-generated. Every number quoted in the manuscript should "
                     "trace to this file. Do not edit by hand."),
        }
    }
    if extra:
        doc["_meta"].update(_jsonable(extra))
    with open(RESULTS_PATH, "w") as f:
        json.dump(doc, f, indent=2, sort_keys=True)
    return doc


def record(section, values):
    """Merge `values` into results.json under `section`. Safe to call repeatedly."""
    doc = {}
    if os.path.exists(RESULTS_PATH):
        try:
            with open(RESULTS_PATH) as f:
                doc = json.load(f)
        except Exception:
            doc = {}
    doc.setdefault(section, {})
    doc[section].update(_jsonable(values))
    with open(RESULTS_PATH, "w") as f:
        json.dump(doc, f, indent=2, sort_keys=True)
    return doc[section]


def load_results():
    with open(RESULTS_PATH) as f:
        return json.load(f)
