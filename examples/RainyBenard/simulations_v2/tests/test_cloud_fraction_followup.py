"""Tests for diagnostics/cloud_fraction_followup.py (TensorFlow on the CPU; plain script, no pytest).
A. centre_derivative: for a v034 stencil CNN (ReLU, random weights) on an 8 x 16 grid, the own-cell derivative equals
   the centre entry of the reverse-mode gradient of each sampled interior cell's output, and J_sum - J_c equals the sum
   of its 8 neighbour entries (including cells on the periodic seam).
B. value_split on hand-made arrays: cell fractions, shares w_X, eps_X and c_X.
C. slope_split: an exact network (J_c + J_n = (gamma/tau) D) gives g = 1, split as constructed; no closure gives 0.
D. block_indices: shape, consecutive blocks inside the range; with L = n every resample is the full series, so
   resampled_ratio equals the full-sample ratio; bootstrap point values equal direct formulas; resamples without a
   partly saturated cell are counted and left out of the intervals.
E. main refuses to overwrite.
Usage (from simulations_v2/): python tests/test_cloud_fraction_followup.py
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import importlib.util
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import tensorflow as tf

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
_spec = importlib.util.spec_from_file_location("cloud_fraction_followup", HERE / "diagnostics" / "cloud_fraction_followup.py")
F = importlib.util.module_from_spec(_spec)
sys.modules["cloud_fraction_followup"] = F
_spec.loader.exec_module(F)
m = F.m


def test_centre_derivative():
    m.select_config("Pi_cond")
    old = (m.NZ, m.NY)
    m.NZ, m.NY = 8, 16
    try:
        rng = np.random.default_rng(0)
        model = m.build_stencil_cnn(m.padding_args({"b": (0.5, 0.2), "q_minus_qs": (0.0, 0.3)}), "test", seed=5)
        X = rng.normal(size=(2, 8, 16, 2)).astype(np.float32)
        inv = np.float32(1.0 / 0.3)
        Jc = F.centre_derivative(model, X, 1, inv, batch=1)
        _, Js = F.P.predict_and_shift_derivative(model, X, 1, inv, batch=2)
        Xt = tf.constant(X)
        for f, i, j in ((0, 1, 0), (0, 3, 15), (1, 6, 7), (1, 4, 12), (0, 2, 3)):
            with tf.GradientTape() as tape:
                tape.watch(Xt)
                out = model(Xt)[f, i, j, 0]
            g = tape.gradient(out, Xt).numpy()[f, ..., 1].astype(np.float64)
            patch = g[np.ix_([i - 1, i, i + 1], [(j + d) % 16 for d in (-1, 0, 1)])] * inv
            assert abs(Jc[f, i, j] - patch[1, 1]) <= 1e-5 * max(1.0, abs(patch[1, 1])), (f, i, j)
            nb = patch.sum() - patch[1, 1]
            assert abs((Js[f, i, j] - Jc[f, i, j]) - nb) <= 1e-5 * max(1.0, abs(nb)), (f, i, j)
        try:
            F.centre_derivative(model, X[:, :, :15], 1, inv)
        except ValueError:
            pass
        else:
            raise AssertionError("NY not a multiple of 4 was accepted")
    finally:
        m.NZ, m.NY = old


def test_value_split():
    f_sat = np.array([[0.0, 0.0, 0.5, 1.0]])
    pi = np.array([[1.0, 0.0, 2.0, -1.0]])
    preds = {"a": np.array([[0.0, 0.0, 2.0, -1.0]]), "b": np.array([[1.0, 1.0, 0.0, 0.0]])}
    v = F.value_split(pi, preds, f_sat)
    assert v["n"] == {"C": 0.5, "P": 0.25, "S": 0.25}
    assert v["w"] == {"C": 1 / 6, "P": 4 / 6, "S": 1 / 6}
    assert v["eps"]["C"]["a"] == 1.0 and v["eps"]["P"]["a"] == 0.0 and v["eps"]["S"]["a"] == 0.0
    assert math.isclose(v["eps"]["C"]["b"], 1.0) and math.isclose(v["eps"]["P"]["b"], 1.0)
    assert v["c"]["C"]["a"] == 1.0 and math.isclose(v["c"]["P"]["b"], 4 / 6) and math.isclose(v["c"]["C"]["b"], 1 / 6)


def test_slope_split():
    f_sat = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    s_hat = np.array([-1.0, -1.0, 1.0, 1.0, 1.0])
    gt = 20.0
    D = f_sat - (s_hat > 0)
    q = F.slope_split(0.25 * gt * D, 0.75 * gt * D, f_sat, s_hat, gt)
    assert math.isclose(q["g"], 1.0) and math.isclose(q["g_c"], 0.25) and math.isclose(q["g_n"], 0.75)
    assert math.isclose(q["rms_D"], math.sqrt((0.25 ** 2 + 0.5 ** 2 + 0.25 ** 2) / 3))
    z = F.slope_split(np.zeros(5), np.zeros(5), f_sat, s_hat, gt)
    assert z["g"] == 0.0


def test_bootstrap():
    rng = np.random.default_rng(3)
    idx = F.block_indices(64, 7, 50, rng)
    assert idx.shape == (50, 64) and idx.min() >= 0 and idx.max() <= 63
    blocks = idx[:, :63].reshape(50, 9, 7)
    assert np.all(np.diff(blocks, axis=2) == 1)
    full = F.block_indices(20, 20, 5, rng)
    assert np.all(full == np.arange(20)[None, :])
    num, den = rng.random((2, 20)), rng.random(20) + 0.5
    np.testing.assert_allclose(F.resampled_ratio(num, den, full), (num.sum(axis=1) / den.sum())[None, :].repeat(5, 0))
    n, nz, N = 6, 3, 4
    f_sat = rng.choice([0.0, 0.25, 0.5, 1.0], size=(n, nz, N))
    s_hat = rng.normal(size=(n, nz, N))
    a0 = (s_hat > 0).astype(float)
    preds = {"no_closure": a0, "net_1": a0 + 0.1}
    D = f_sat - a0
    b = F.bootstrap(f_sat, preds, D, {1: 0.5 * D}, F.block_indices(n, 2, 30, rng))
    sel = (f_sat > 0) & (f_sat < 1)
    assert math.isclose(b["e_P"]["no_closure"][0], math.sqrt(np.mean((a0[sel] - f_sat[sel]) ** 2)))
    assert math.isclose(b["g"][1][0], 0.5) and b["g"][1][1] <= 0.5 + 1e-12 <= b["g"][1][2] + 2e-12
    assert math.isclose(b["gap"][1][0], b["e_P"]["no_closure"][0] - b["e_P"]["net_1"][0]) and b["n_empty"] == 0
    f2 = f_sat.copy()
    f2[:3] = 0.0                                               # frames 0-2: no partly saturated cell
    f2[3:, 0, 0] = 0.5                                         # frames 3-5: at least one
    b2 = F.bootstrap(f2, {"no_closure": a0, "net_1": a0 + 0.1}, f2 - a0, {1: 0.5 * (f2 - a0)},
                     F.block_indices(n, 1, 2000, np.random.default_rng(5)))
    assert b2["n_empty"] > 0, "no empty resample drawn"
    assert all(np.isfinite(b2["e_P"]["no_closure"])) and all(np.isfinite(b2["g"][1])), b2


def test_refuses_overwrite():
    tmp = Path(tempfile.mkdtemp())
    old = F.T.OUT_ROOT
    F.T.OUT_ROOT = tmp
    try:
        (tmp / "r8" / F.OUT_NAME).mkdir(parents=True)
        try:
            F.main()
        except SystemExit:
            return
        raise AssertionError("existing output was not refused")
    finally:
        F.T.OUT_ROOT = old


if __name__ == "__main__":
    tests = [("A centre_derivative", test_centre_derivative), ("B value_split", test_value_split),
             ("C slope_split", test_slope_split), ("D bootstrap", test_bootstrap),
             ("E refuses overwrite", test_refuses_overwrite)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}", flush=True)
        except Exception as e:
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}", flush=True)
    print("ALL TESTS PASSED" if not failed else f"{failed} FAILED", flush=True)
    sys.exit(1 if failed else 0)
