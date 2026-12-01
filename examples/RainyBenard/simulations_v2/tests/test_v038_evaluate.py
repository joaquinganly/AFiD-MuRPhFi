"""Tests of "v038 evaluate.py" (plain script, no pytest; CPU).

A. single_kappa: c* = sum kappa^-1 / sum kappa^-2 is where d/dc (1/n) sum (c/kappa_r - 1)^2 = 0, and no c on a fine
   grid gives a smaller value.
B. sums / metrics: for p = c psi with psi = y / kappa, e = |c/kappa - 1| and kappa^ = c to round-off; for p = y,
   e = 0 and kappa^/kappa = 1; accumulating in two chunks equals one pass.
C. reference_records: e_r = |c*/kappa_r - 1| and kappa^ = c* for every run; training runs get train and val rows,
   test runs one test row.
D. plot: runs on synthetic records and writes a PNG (smoke test, temporary folder).
Usage (from simulations_v2/): python tests/test_v038_evaluate.py
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import importlib.util
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

SIM = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("v038_evaluate", SIM / "v038 evaluate.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
T = E.T
rng = np.random.default_rng(1)
failures = []


def check(cond, msg):
    print(("ok    " if cond else "FAIL  ") + msg, flush=True)
    if not cond:
        failures.append(msg)


# A
ras = np.array([1e6, 5e6, 7.5e6, 1e7, 1.75e7, 2.5e7, 5e7, 1e8])
kap = ras ** -0.5
c = E.single_kappa(kap)
grad = np.mean(2.0 * (c / kap - 1.0) / kap)
check(abs(grad) < 1e-9 * np.mean(1.0 / kap ** 2) * c, f"A: derivative of the loss at c* = {c:.6e} is zero ({grad:.2e})")
grid = np.linspace(0.5 * c, 1.5 * c, 20001)
loss = np.mean((grid[:, None] / kap[None, :] - 1.0) ** 2, axis=1)
check(np.mean((c / kap - 1.0) ** 2) <= loss.min() + 1e-15, "A: no c on a fine grid gives a smaller loss")
check(math.isclose(c, np.sum(np.sqrt(ras)) / np.sum(ras), rel_tol=1e-14), "A: c* = sum sqrt(Ra) / sum Ra at Pr = 1")

# B
k = 3.1e-4
y = rng.normal(0.0, 1e-3, (4, 16, 32))
psi = y / k
for cc in (1e-4, 3.1e-4, 7e-4):
    m = E.metrics(E.sums(cc * psi, y, k), k)
    check(math.isclose(m["rel_rmse"], abs(cc / k - 1.0), rel_tol=1e-10, abs_tol=1e-12)
          and math.isclose(m["kappa_hat"], cc, rel_tol=1e-12), f"B: p = {cc:g} psi gives e = |c/kappa - 1| and kappa^ = c")
m = E.metrics(E.sums(y, y, k), k)
check(m["rel_rmse"] == 0.0 and math.isclose(m["kappa_ratio"], 1.0, rel_tol=1e-12), "B: p = y gives e = 0, kappa^/kappa = 1")
p = y + rng.normal(0.0, 1e-4, y.shape)
check(np.allclose(E.sums(p[:2], y[:2], k) + E.sums(p[2:], y[2:], k), E.sums(p, y, k), rtol=1e-12),
      "B: chunked accumulation equals one pass")

# C
recs = [{"run": l, "ra": r, "kappa": r ** -0.5} for l, r in zip(T.TRAIN_RUNS, ras)]
recs += [{"run": "Ra_8.7e6_Pr_1", "ra": 8.7e6, "kappa": 8.7e6 ** -0.5}, {"run": "Ra_1.5e8_Pr_1", "ra": 1.5e8, "kappa": 1.5e8 ** -0.5}]
c2, ref = E.reference_records(recs)
check(math.isclose(c2, c, rel_tol=1e-14), "C: c* from the training runs only")
check(all(math.isclose(r["rel_rmse"], abs(c / r["kappa"] - 1.0), rel_tol=1e-14) and r["kappa_hat"] == c for r in ref),
      "C: e_r = |c*/kappa_r - 1|, kappa^ = c*")
check(sorted((r["run"], r["set"]) for r in ref if r["run"] == "Ra_1e6_Pr_1") == [("Ra_1e6_Pr_1", "train"), ("Ra_1e6_Pr_1", "val")]
      and [r["set"] for r in ref if r["run"] == "Ra_1.5e8_Pr_1"] == ["test"], "C: sets per run")

# D
syn = []
for n in ("Q_d_noRa", "Q_d_RaPr", "Q_d_a"):
    for s in (42, 43, 44):
        for r in recs:
            st = "test" if r["run"] in T.TEST_RUNS else "val"
            syn.append({"config": n, "seed": s, "run": r["run"], "set": st, "ra": r["ra"],
                        "rel_rmse": float(rng.uniform(0.01, 0.5)), "kappa_ratio": float(rng.uniform(0.5, 2.0))})
syn += ref
with tempfile.TemporaryDirectory() as d:
    path = Path(d) / "Qd_kappa.png"
    E.plot(syn, path)
    check(path.is_file() and path.stat().st_size > 10_000, "D: plot writes a PNG")

print(f"\n{len(failures)} failure(s)")
sys.exit(1 if failures else 0)
