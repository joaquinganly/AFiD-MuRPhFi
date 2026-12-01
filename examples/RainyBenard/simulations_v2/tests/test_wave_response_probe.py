"""Tests for diagnostics/wave_response_probe.py (TensorFlow on the CPU; plain script, no pytest).
A. exact_response is the closure of coarse_grain.py: for random fine fields (b, q, w with zero wall faces, v) and a
   wave db, [coarse_frame(b + db) - coarse_frame(b)] gives Pi_adv and Pi_diff / kappa equal to exact_response (the
   closure is affine in b at fixed velocity).
B. Single mode: the exact Pi_diff / kappa response equals (lambda_h - lambda_H) db_bar with the three-point eigenvalues.
C. reference_response is the linear part of coarse_models: pi_adv_gradient(.., b_bar + db_bar) - pi_adv_gradient(..,
   b_bar), and pi_diff_taylor(db_bar).
D. network_response along an arbitrary tangent equals the 3 x 3 patch sum of the reverse-mode gradient times the
   tangent at interior cells, for a plain (Pi_adv inputs b, w, v) and a whitened (Pi_diff, float64 layer) v034 network.
E. score: exact response gives eps 0, g 1; zero gives eps 1, g 0; half gives eps 0.5, g 0.5. wave is periodic.
F. main refuses to overwrite and rejects an unknown configuration.
Usage (from simulations_v2/): python tests/test_wave_response_probe.py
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
sys.path.insert(0, str(HERE / "tests"))
import coarse_grain as cg  # noqa: E402
import coarse_models as cm  # noqa: E402
import test_coarse_grain as tcg  # noqa: E402  (grid and humid.in parameters of the synthetic runs)

_spec = importlib.util.spec_from_file_location("wave_response_probe", HERE / "diagnostics" / "wave_response_probe.py")
W = importlib.util.module_from_spec(_spec)
sys.modules["wave_response_probe"] = W
_spec.loader.exec_module(W)
m = W.m
H = tcg.H


def fields(nz, ny, rng):
    zc, dz, dy = tcg.grid(nz, ny)
    b = rng.random((nz, ny))
    q = rng.random((nz, ny))
    w = rng.normal(size=(nz + 1, ny))
    w[[0, -1]] = 0.0
    v = rng.normal(size=(nz, ny))
    return b, q, w, v, zc, dz, dy


def rel(a, b):
    return float(np.max(np.abs(a - b))) / max(float(np.max(np.abs(b))), 1e-300)


def test_exact_is_closure():
    rng = np.random.default_rng(0)
    nz, ny, r, kappa = 8, 64, 8, 1e-3
    b, q, w, v, zc, dz, dy = fields(nz, ny, rng)
    ly = ny * dy
    for mode, phase in ((2, "cos"), (3, "sin"), (5, "cos")):
        db = np.broadcast_to(W.wave(ny, dy, ly, mode, phase)[None, :], (nz, ny)).copy()
        c0, _, _ = cg.coarse_frame(b, q, w, v, zc, dz, dy, kappa, H, r)
        c1, _, _ = cg.coarse_frame(b + db, q, w, v, zc, dz, dy, kappa, H, r)
        flow = {"w": w, "v": v}
        assert rel(W.exact_response("Pi_adv", db, flow, r, dz, dy), c1["Pi_adv"] - c0["Pi_adv"]) <= 1e-9
        assert rel(W.exact_response("Pi_diff", db, flow, r, dz, dy), (c1["Pi_diff"] - c0["Pi_diff"]) / kappa) <= 1e-9


def test_single_mode():
    nz, ny, r = 6, 128, 8
    zc, dz, dy = tcg.grid(nz, ny)
    ly = ny * dy
    for mode in (1, 3, 6):
        k = 2 * math.pi * mode / ly
        db = np.broadcast_to(W.wave(ny, dy, ly, mode, "cos")[None, :], (nz, ny)).copy()
        lam_h = -(4 / dy ** 2) * math.sin(k * dy / 2) ** 2
        lam_H = -(4 / (r * dy) ** 2) * math.sin(k * r * dy / 2) ** 2
        got = W.exact_response("Pi_diff", db, None, r, dz, dy)
        assert rel(got, (lam_h - lam_H) * cg.box(db, r)) <= 1e-9, mode


def test_reference_linear():
    rng = np.random.default_rng(1)
    nz, ny, r = 8, 64, 8
    b, q, w, v, zc, dz, dy = fields(nz, ny, rng)
    db = np.broadcast_to(W.wave(ny, dy, ny * dy, 3, "sin")[None, :], (nz, ny)).copy()
    bb, dbb, wb, vH = cg.box(b, r), cg.box(db, r), cg.box(w, r), cg.faces(v, r)
    flow = {"w": w, "v": v}
    want = cm.pi_adv_gradient(wb, vH, bb + dbb, r, dz, dy) - cm.pi_adv_gradient(wb, vH, bb, r, dz, dy)
    assert rel(W.reference_response("Pi_adv", dbb, flow, r, dz, dy), want) <= 1e-10
    assert rel(W.reference_response("Pi_diff", dbb, flow, r, dz, dy), cm.pi_diff_taylor(dbb, r, dy)) <= 1e-14


def _check_network(config, norm, whiten):
    m.select_config(config)
    rng = np.random.default_rng(2)
    model = m.build_stencil_cnn(m.padding_args(norm), "test", seed=7, whiten=whiten)
    nin = len(m.INPUTS)
    X = rng.normal(size=(2, m.NZ, m.NY, nin)).astype(np.float32)
    tan = rng.normal(size=(m.NZ, m.NY)).astype(np.float32)
    R_ = W.network_response(model, X, 0, tan, batch=1)
    Xt = tf.constant(X)
    for f, i, j in ((0, 1, 0), (1, 4, 15), (0, 6, 9)):
        with tf.GradientTape() as tape:
            tape.watch(Xt)
            out = model(Xt)[f, i, j, 0]
        g = tape.gradient(out, Xt).numpy()[f, ..., 0].astype(np.float64)
        rows, cols = [i - 1, i, i + 1], [(j + d) % m.NY for d in (-1, 0, 1)]
        ref = float(np.sum(g[np.ix_(rows, cols)] * tan[np.ix_(rows, cols)]))
        assert abs(R_[f, i, j] - ref) <= 1e-5 * max(1.0, abs(ref)), (config, f, i, j, R_[f, i, j], ref)


def test_network_response():
    old = (m.NZ, m.NY)
    m.NZ, m.NY = 8, 16
    try:
        _check_network("Pi_adv", {"b": (0.5, 0.2), "w": (0.0, 0.1), "v": (0.0, 0.1)}, None)
        rng = np.random.default_rng(4)
        Wm = rng.normal(size=(9, 9)) + 3.0 * np.eye(9)
        _check_network("Pi_diff", {"b": (0.5, 0.2)}, {"W": Wm, "xbar": rng.normal(size=9),
                                                       "eigenvalues": np.ones(9)})
    finally:
        m.NZ, m.NY = old


def test_score_and_wave():
    assert W.score(4.0, 0.0, 4.0) == (0.0, 1.0)
    assert W.score(4.0, 4.0, 0.0) == (1.0, 0.0)
    assert W.score(4.0, 1.0, 2.0) == (0.5, 0.5)
    w = W.wave(32, 0.5, 16.0, 3, "sin")
    w2 = W.wave(64, 0.5, 16.0, 3, "sin")[32:]                  # the next box length
    np.testing.assert_allclose(w, w2, atol=1e-12)


def test_main_refusals():
    try:
        W.main("Pi_cond")
    except SystemExit:
        pass
    else:
        raise AssertionError("Pi_cond was accepted")
    tmp = Path(tempfile.mkdtemp())
    old = W.T.OUT_ROOT
    W.T.OUT_ROOT = tmp
    try:
        (tmp / "r8" / "Pi_adv_wave_response").mkdir(parents=True)
        try:
            W.main("Pi_adv")
        except SystemExit:
            return
        raise AssertionError("existing output was not refused")
    finally:
        W.T.OUT_ROOT = old


if __name__ == "__main__":
    tests = [("A exact is the closure", test_exact_is_closure), ("B single mode", test_single_mode),
             ("C reference linear", test_reference_linear), ("D network response", test_network_response),
             ("E score and wave", test_score_and_wave), ("F main refusals", test_main_refusals)]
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
