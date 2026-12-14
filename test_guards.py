"""Does the guard catch the bug it was written for?"""
import numpy as np
from scipy.linalg import solve
from validation import assert_stationary, assert_flow_ratio, assert_erlang_c_sane, erlang_c_reference
import ctmc_model as C
import queueing_model as QM

p = C.calibrate_from_dataset()
Q = C.build_generator(p)

def buggy_steady_state(Q):
    A = Q.T.copy(); A[:, -1] = 1.0          # the original defect
    b = np.zeros(4); b[-1] = 1.0
    pi = solve(A, b); pi = np.abs(pi); pi /= pi.sum()
    return pi

def good_steady_state(Q):
    A = Q.T.copy(); A[-1, :] = 1.0
    b = np.zeros(4); b[-1] = 1.0
    pi = solve(A, b); pi = np.abs(pi); pi /= pi.sum()
    return pi

print("TEST 1 — guard must REJECT the original buggy solver")
try:
    assert_stationary(buggy_steady_state(Q), Q, label="buggy")
    print("  FAIL: guard passed a non-stationary vector\n")
except AssertionError as e:
    print("  PASS — rejected:", str(e)[:150], "\n")

print("TEST 2 — guard must ACCEPT the corrected solver")
try:
    r = assert_stationary(good_steady_state(Q), Q, label="corrected")
    print(f"  PASS — accepted, residual {r:.2e}\n")
except AssertionError as e:
    print("  FAIL:", e, "\n")

print("TEST 3 — flow-ratio check pi_3/pi_2 == mu_i/mu_r == 12")
for tag, fn in (("buggy", buggy_steady_state), ("corrected", good_steady_state)):
    pi = fn(Q)
    try:
        got = assert_flow_ratio(pi, 2, 3, p["mu_i"], p["mu_r"], label=tag)
        print(f"  {tag:10s} ratio {got:.4f}  -> PASS")
    except AssertionError as e:
        print(f"  {tag:10s} -> REJECTED: {str(e)[:90]}")
print()

print("TEST 4 — guard must catch a subtly perturbed pi (0.01% nudge)")
pi = good_steady_state(Q); pi[1] *= 1.0001; pi /= pi.sum()
try:
    assert_stationary(pi, Q, label="perturbed"); print("  FAIL: perturbation slipped through\n")
except AssertionError as e:
    print("  PASS — rejected:", str(e)[:120], "\n")

print("TEST 5 — Erlang-C implementation vs independent Erlang-B recursion")
try:
    assert_erlang_c_sane(QM.erlang_c, label="queueing_model.erlang_c")
    print(f"  PASS — agrees across 413 (c,a) pairs; C(4,2.5)={QM.erlang_c(4,2.5):.6f} "
          f"ref={erlang_c_reference(4,2.5):.6f}\n")
except AssertionError as e:
    print("  FAIL:", e, "\n")

print("TEST 6 — Erlang-C guard must reject a deliberately wrong implementation")
try:
    assert_erlang_c_sane(lambda c,a: min(1.0, QM.erlang_c(c,a)*1.01), label="sabotaged")
    print("  FAIL: guard passed a wrong implementation")
except AssertionError as e:
    print("  PASS — rejected:", str(e)[:110])
