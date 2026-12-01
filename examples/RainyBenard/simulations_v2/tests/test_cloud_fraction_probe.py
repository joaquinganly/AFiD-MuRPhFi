"""Tests for diagnostics/cloud_fraction_probe.py (TensorFlow on the CPU; plain script, no pytest).
A. predict_and_shift_derivative: for a v034 stencil CNN (ReLU, random weights, Dirichlet ghost padding) the forward-mode
   derivative along a uniform shift of one channel equals, at interior cells, the sum over the 3 x 3 patch of the
   reverse-mode gradient of that cell's output, and the gradient has nothing outside the patch; for a fixed linear
   3 x 3 convolution it equals the kernel sum in the interior and (sum of rows p = 0, 1) - (row p = -1) on the bottom
   wall row (the ghost value 2 wall - edge moves by -delta), which is why the wall rows are excluded.
B. The derivative identities of the docstring by central differences in float64: d/ddelta W[(s+delta) H(s+delta)] =
   f_sat; d/ddelta G(mu + delta, sigma) = Phi(mu/sigma); implied_fractions gives H(mu) for sigma = 0.
C. fine_frame_stats on a two-value cell (s = +a, -a alternating in y): mu = 0, sigma = a, f_sat = 1/2; s_hat as
   coarse_grain.
D. analyse on hand-made arrays: wall rows dropped, the set P, e_P and e_F (no closure, an exact network), bin counts
   and means.
E. main refuses to overwrite.
Usage (from simulations_v2/): python tests/test_cloud_fraction_probe.py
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
from scipy.special import ndtr

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tests"))
import coarse_gauss as cgs  # noqa: E402
import coarse_grain as cg  # noqa: E402
import postprocess as pp  # noqa: E402
import test_coarse_grain as tcg  # noqa: E402  (grid and humid.in parameters of the synthetic runs)

_spec = importlib.util.spec_from_file_location("cloud_fraction_probe", HERE / "diagnostics" / "cloud_fraction_probe.py")
P = importlib.util.module_from_spec(_spec)
sys.modules["cloud_fraction_probe"] = P
_spec.loader.exec_module(P)
m = P.m
H = tcg.H


def test_derivative():
    m.select_config("Pi_cond")
    old = (m.NZ, m.NY)
    m.NZ, m.NY = 8, 16
    try:
        rng = np.random.default_rng(0)
        pad = m.padding_args({"b": (0.5, 0.2), "q_minus_qs": (0.0, 0.3)})
        model = m.build_stencil_cnn(pad, "test", seed=3)
        X = rng.normal(size=(2, 8, 16, 2)).astype(np.float32)
        inv = np.float32(1.0 / 0.3)
        y, J = P.predict_and_shift_derivative(model, X, 1, inv, batch=1)
        np.testing.assert_allclose(y, model(tf.constant(X)).numpy()[..., 0], rtol=0, atol=1e-6)
        Xt = tf.constant(X)
        for f, i, j in ((0, 1, 0), (0, 3, 7), (1, 6, 15), (1, 4, 3)):
            with tf.GradientTape() as tape:
                tape.watch(Xt)
                out = model(Xt)[f, i, j, 0]
            g = tape.gradient(out, Xt).numpy()[f, ..., 1].astype(np.float64)
            ref = g[np.ix_([i - 1, i, i + 1], [(j + d) % 16 for d in (-1, 0, 1)])].sum() * inv
            assert abs(J[f, i, j] - ref) <= 1e-5 * max(1.0, abs(ref)), (f, i, j, J[f, i, j], ref)
            assert abs(g.sum() * inv - ref) <= 1e-5 * max(1.0, abs(ref)), "gradient outside the 3 x 3 patch"
        inp = tf.keras.layers.Input((8, 16, 2))
        conv = tf.keras.layers.Conv2D(1, 3, padding="valid")
        lin = tf.keras.Model(inp, conv(m.StencilPad(**pad)(inp)))
        k = rng.normal(size=(3, 3, 2, 1)).astype(np.float32)
        conv.set_weights([k, np.zeros(1, np.float32)])
        _, JL = P.predict_and_shift_derivative(lin, X, 1, inv, batch=2)
        kq = k[:, :, 1, 0].astype(np.float64)
        np.testing.assert_allclose(JL[:, 1:-1], kq.sum() * inv, rtol=1e-5)
        np.testing.assert_allclose(JL[:, 0], (kq[1:].sum() - kq[0].sum()) * inv, rtol=1e-5)
    finally:
        m.NZ, m.NY = old


def test_identities():
    rng = np.random.default_rng(1)
    s, r, h = rng.normal(size=(4, 16)), 4, 1e-7
    wc = lambda d: cg.box((s + d) * ((s + d) > 0), r)  # noqa: E731
    np.testing.assert_allclose((wc(h) - wc(-h)) / (2 * h), cg.box((s > 0).astype(np.float64), r), rtol=0, atol=1e-6)
    h = 1e-6
    for mu, sig in ((0.3, 0.2), (-0.5, 0.3), (0.0, 1.0), (1e-3, 5.0), (2.0, 0.1)):
        fd = (float(cgs.gauss_ramp(mu + h, sig)) - float(cgs.gauss_ramp(mu - h, sig))) / (2 * h)
        assert abs(fd - ndtr(mu / sig)) <= 1e-7, (mu, sig, fd, ndtr(mu / sig))
    a0, aG, an = P.implied_fractions(np.array([0.2, -0.1, 0.3]), np.array([0.5, -0.5, 0.0]),
                                     np.array([0.0, 0.0, 2.0]), {1: np.array([20.0, 0.0, -2.0])}, 20.0)
    np.testing.assert_array_equal(a0, [1.0, 0.0, 1.0])
    np.testing.assert_allclose(aG, [1.0, 0.0, 0.5], rtol=0, atol=1e-15)
    np.testing.assert_allclose(an[1], [2.0, 0.0, 0.9], rtol=0, atol=1e-15)


def test_fine_frame_stats():
    nz, ny, r, a = 8, 32, 4, 0.05
    zc, dz, dy = tcg.grid(nz, ny)
    b = np.repeat(np.linspace(0.1, 0.9, nz)[:, None], ny, axis=1)
    q = pp.saturation(b, zc, H["alpha"], H["beta"]) + a * (-1.0) ** np.arange(ny)[None, :]
    mu, sd, fs, sh = P.fine_frame_stats(b, q, zc, H, r)
    assert np.max(np.abs(mu)) <= 1e-12 and np.max(np.abs(sd - a)) <= 1e-12
    np.testing.assert_array_equal(fs, 0.5)
    np.testing.assert_array_equal(sh, cg.box(q, r) - pp.saturation(cg.box(b, r), zc, H["alpha"], H["beta"]))


def test_analyse():
    n, nz, N = 2, 4, 3
    f_sat = np.zeros((n, nz, N))
    f_sat[:, 1] = [0.5, 0.0, 0.0]
    f_sat[:, 2] = [0.0, 1.0, 0.25]
    f_sat[:, 0] = 0.5                                          # wall rows: must be dropped
    f_sat[:, 3] = 0.5
    s_hat = np.zeros((n, nz, N))
    s_hat[:, 1] = [1.0, -1.0, -1.0]
    s_hat[:, 2] = [-1.0, 1.0, 1.0]
    sigma = np.ones((n, nz, N))
    mu = np.zeros((n, nz, N))
    mu[:, 1] = [0.0, -2.0, -2.0]
    mu[:, 2] = [-2.0, 2.0, 0.5]
    a0 = (s_hat > 0).astype(np.float64)
    J = {1: np.zeros((n, nz, N)), 2: 20.0 * (f_sat - a0)}         # seed 2: the exact network
    res = P.analyse(s_hat, mu, sigma, f_sat, J, 20.0)
    assert res["n_cells"] == 12 and math.isclose(res["frac_P"], 4 / 12)
    assert math.isclose(res["e_P"]["no_closure"], math.sqrt((0.5 ** 2 + 0.75 ** 2) / 2))
    assert res["e_F"]["no_closure"] == 0.0 and res["e_P"]["net_1"] == res["e_P"]["no_closure"]
    assert res["e_P"]["net_2"] <= 1e-15 and res["e_F"]["net_2"] <= 1e-15
    inner = (slice(None), slice(1, -1))
    P_ = (f_sat[inner] > 0) & (f_sat[inner] < 1)
    aG = ndtr(mu[inner])
    assert math.isclose(res["e_P"]["gauss"], math.sqrt(np.mean((aG[P_] - f_sat[inner][P_]) ** 2)))
    k = {x: int(np.argmin(np.abs(P.CENTRES - x))) for x in (0.0, -2.0, 2.0, 0.5)}
    assert P.CENTRES[k[0.0]] == 0.0 and P.CENTRES[k[-2.0]] == -2.0 and P.CENTRES[k[0.5]] == 0.5
    assert [int(res["count"][k[x]]) for x in (0.0, -2.0, 2.0, 0.5)] == [2, 6, 2, 2] and int(res["count"].sum()) == 12
    for x, want in ((0.0, 0.5), (-2.0, 0.0), (2.0, 1.0), (0.5, 0.25)):
        assert math.isclose(res["means"]["dns"][k[x]], want) and math.isclose(res["means"]["net_2"][k[x]], want)
    assert np.isnan(res["means"]["dns"][0])


def test_refuses_overwrite():
    tmp = Path(tempfile.mkdtemp())
    old = P.T.OUT_ROOT
    P.T.OUT_ROOT = tmp
    try:
        (tmp / "r8" / "Pi_cond_cloud_fraction").mkdir(parents=True)
        try:
            P.main(8)
        except SystemExit:
            return
        raise AssertionError("existing output was not refused")
    finally:
        P.T.OUT_ROOT = old


if __name__ == "__main__":
    tests = [("A derivative", test_derivative), ("B identities", test_identities),
             ("C fine_frame_stats", test_fine_frame_stats), ("D analyse", test_analyse),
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
