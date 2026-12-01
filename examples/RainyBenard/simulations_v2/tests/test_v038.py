"""Tests of "v038 stencil CNN.py" (TensorFlow on the CPU; plain script, no pytest).

A. Settings: VERSION, OUT_DIR, CONFIGS, WHITEN_CONFIGS and the new channel "Pr" are v038's; every training
   setting is still v034's (literal values of "v034 stencil CNN.py"); the wrappers are installed in the
   v034 module; a second import of the wrapper in one process is refused.
B. Pr: add_pr copies bou.in's Pr into params; fit_input_norm gives b and log10_Ra exactly as v034 does and
   (0, 1) for Pr; after apply_input_norm the batch generator passes Pr = 1 everywhere and log10_Ra z-scored.
C. Model for (b, log10_Ra, Pr): the fixed float64 layer whitens the b patch (outputs 0..8 = W (x - xbar) at
   an interior cell) and passes the centre values of log10_Ra and Pr (outputs 9, 10); it is not trainable;
   trainable parameters 6721 (Q_d_RaPr) and 6657 (Q_d_noRa); receptive field exactly 3 x 3 (periodic in y).
Usage (from simulations_v2/): python tests/test_v038.py
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""          # exact-equality tests on the CPU
import importlib.util
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

SIM = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("v038", SIM / "v038 stencil CNN.py")
v38 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v38)
m = v38.m
rng = np.random.default_rng(0)
failures = []


def check(cond, msg):
    print(("ok    " if cond else "FAIL  ") + msg, flush=True)
    if not cond:
        failures.append(msg)


# ------------------------------------------------------------------ A
check(m.VERSION == "v038" and m.OUT_DIR == SIM / "v038", "A: VERSION and OUT_DIR")
check(m.CONFIGS == {"Q_d_noRa": {"inputs": ("b",), "target": "Q_d"},
                    "Q_d_RaPr": {"inputs": ("b", "log10_Ra", "Pr"), "target": "Q_d"}}, "A: CONFIGS")
check(m.WHITEN_CONFIGS == ("Q_d_noRa", "Q_d_RaPr"), "A: both configurations whitened")
check(m.CHANNELS["Pr"] == {"source": "param", "wall": None}, "A: channel Pr")
v034_settings = {
    "SEEDS": (42, 43, 44), "TRAIN_FRAMES": (25, 750), "VAL_FRAMES": (811, 1000), "STRIDE": 3, "GAP_MIN": 60,
    "B_NEG_TOL": 0.01, "RUN_WEIGHTING": True, "STENCIL_FILTERS": 32, "POINTWISE_FILTERS": (64, 64),
    "ACTIVATION": "relu", "BATCH_SIZE": 2, "EPOCHS": 150, "LEARNING_RATE": 1e-3, "CLIPNORM": 1.0,
    "LR_PLATEAU": {"factor": 0.5, "patience": 5, "min_lr": 1e-7}, "EARLY_STOP_PATIENCE": 12,
    "CONSTANT_LR_EPOCHS": 50, "WHITEN_CELLS": 250_000, "WHITEN_SEED": 42, "USE_TF32": False,
    "NZ": 128, "NY": 2048, "ALPHA": 3.0, "BETA": 2.0,
    "TRAIN_RUNS": ["Ra_1e6_Pr_1", "Ra_5e6_Pr_1", "Ra_7.5e6_Pr_1", "Ra_1e7_Pr_1",
                   "Ra_1.75e7_Pr_1", "Ra_2.5e7_Pr_1", "Ra_5e7_Pr_1", "Ra_1e8_Pr_1"],
    "TEST_RUNS": ["Ra_8.7e6_Pr_1", "Ra_1.5e8_Pr_1"],
}
for k, v in v034_settings.items():
    check(getattr(m, k) == v, f"A: {k} = {v!r} (as v034)")
check(m.load_run is v38.load_run and m.fit_input_norm is v38.fit_input_norm
      and m.write_or_check_config_files is v38.write_or_check_config_files, "A: wrappers installed in the v034 module")
try:
    spec2 = importlib.util.spec_from_file_location("v038_again", SIM / "v038 stencil CNN.py")
    spec2.loader.exec_module(importlib.util.module_from_spec(spec2))
    check(False, "A: second import refused")
except RuntimeError:
    check(True, "A: second import refused")

# ------------------------------------------------------------------ B
m.select_config("Q_d_RaPr")
NZ, NY, n = m.NZ, m.NY, 3
runs = []
for label, ra in (("A", 1e6), ("B", 1e8)):
    runs.append(v38.add_pr({
        "label": label, "fields": rng.normal(0.6, 0.3, (n, NZ, NY, 1)).astype(np.float32),
        "y": rng.normal(0.0, 1e-3, (n, NZ, NY)).astype(np.float32), "xm": (np.arange(NZ) + 0.5) / NZ,
        "params": {"log10_Ra": float(np.log10(ra))}, "ra": ra, "pr": 1.0, "kappa": ra ** -0.5,
        "parts": {"train": slice(0, 2), "val": slice(2, 3)}, "frames": {"train": [25, 28], "val": [811]}}))
check(all(r["params"]["Pr"] == 1.0 for r in runs), "B: add_pr sets params['Pr'] = 1.0")
norm = m.fit_input_norm(runs)
ref = v38._fit_input_norm(runs)
check(norm["b"] == ref["b"] and norm["log10_Ra"] == ref["log10_Ra"], "B: b and log10_Ra normalised as v034")
check(ref["Pr"] == (1.0, 1.0) and norm["Pr"] == (0.0, 1.0),
      f"B: v034 would give Pr {ref['Pr']} (channel 0 after the z-score); v038 gives {norm['Pr']}")
for r in runs:
    m.apply_input_norm(r, norm)
check(all(r["params_norm"]["Pr"] == np.float32(1.0) for r in runs), "B: normalised Pr = 1")
gen = m.RunSnapshots(runs, "train", (0.0, 1.0), 2, shuffle=False, seed=0)
X, _ = gen[0]
mu, sd = norm["log10_Ra"]
check(np.all(X[..., 2] == 1.0), "B: generator channel 2 (Pr) = 1 everywhere")
check(np.allclose(X[..., 1], np.float32((6.0 - mu) / sd)), "B: generator channel 1 = z-scored log10_Ra")

# ------------------------------------------------------------------ C
pad = m.padding_args(norm)
A = rng.normal(size=(9, 9))
cov = A @ A.T + 1e-3 * np.eye(9)
lam, V = np.linalg.eigh(cov)
whiten = {"W": (V / np.sqrt(lam)).T, "xbar": rng.normal(size=9), "eigenvalues": lam[::-1]}
model = m.build_stencil_cnn(pad, "test_RaPr", 42, whiten=whiten)
ntrain = int(sum(np.prod(v.shape) for v in model.trainable_variables))
check(ntrain == 6721, f"C: Q_d_RaPr trainable parameters {ntrain} (expected 11*32+32 + 32*64+64 + 64*64+64 + 64+1 = 6721)")
wl = model.get_layer("whiten")
check(not wl.trainable and wl.dtype == "float64", "C: whitening layer fixed and float64")
sub = tf.keras.Model(model.inputs, wl.output)
Xs = X[:1].astype(np.float32)
out = np.asarray(sub(Xs, training=False))
i0, j0 = 40, 1000
patch = np.array([Xs[0, i0 + di, j0 + dj, 0] for di in (-1, 0, 1) for dj in (-1, 0, 1)], dtype=np.float64)
check(np.allclose(out[0, i0, j0, :9], whiten["W"] @ (patch - whiten["xbar"]), rtol=1e-10, atol=1e-10),
      "C: outputs 0..8 = W (x - xbar) at an interior cell")
check(np.allclose(out[0, ..., 9], Xs[0, ..., 1]) and np.allclose(out[0, ..., 10], Xs[0, ..., 2]),
      "C: outputs 9, 10 = centre values of log10_Ra and Pr")
y0 = np.asarray(model(Xs, training=False))
Xp = Xs.copy()
Xp[0, i0, NY - 1, 0] += 1.0
dy = np.abs(np.asarray(model(Xp, training=False)) - y0)[0, ..., 0]
rows, cols = np.nonzero(dy > 0)
check(rows.size > 0 and set(rows) <= {i0 - 1, i0, i0 + 1} and set(cols) <= {NY - 2, NY - 1, 0},
      "C: receptive field 3 x 3, periodic in y")
m.select_config("Q_d_noRa")
pad1 = m.padding_args({"b": norm["b"]})
model1 = m.build_stencil_cnn(pad1, "test_noRa", 42, whiten=whiten)
n1 = int(sum(np.prod(v.shape) for v in model1.trainable_variables))
check(n1 == 6657, f"C: Q_d_noRa trainable parameters {n1} (expected 6657, as v034 Q_d_b)")

print(f"\n{len(failures)} failure(s)")
sys.exit(1 if failures else 0)
