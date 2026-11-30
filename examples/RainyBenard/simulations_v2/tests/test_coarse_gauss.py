"""Tests for simulations_v2/coarse_gauss.py.  Run:  python simulations_v2/tests/test_coarse_gauss.py
1. gauss_ramp(mu, sigma) = E[s H(s)], s ~ N(mu, sigma^2), against numerical quadrature; sigma = 0 gives mu H(mu).
2. Two-point cell: b constant in y and s = +-a alternating in y (mu = 0, sigma = a): Pi_G = (gamma/tau) a phi(0)
   = (gamma/tau) a / sqrt(2 pi), while the exact closure is (gamma/tau) a / 2 (coarse_grain test 6).
3. Fields constant in y: sigma = 0 and Pi_G = Pi_cond = 0 to round-off.
4. process() end to end on a synthetic run folder after coarse_grain.process(): arrays equal gauss_frame() on the
   fine fields, the recomputed Pi_cond equals the stored one, provenance, refusals (existing output, missing
   coarse.txt).
"""
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.integrate import quad

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tests"))
import coarse_gauss as cgs  # noqa: E402
import coarse_grain as cg  # noqa: E402
import postprocess as pp  # noqa: E402
import test_coarse_grain as tcg  # noqa: E402  (synthetic run folders)

H = tcg.H


def test_gauss_ramp():
    for mu, sigma in ((0.3, 0.2), (-0.5, 0.3), (0.0, 1.0), (2.0, 0.01), (-2.0, 0.01), (1e-3, 5.0)):
        ref = quad(lambda s: s * math.exp(-0.5 * ((s - mu) / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi)),
                   0.0, mu + 40 * sigma if mu > 0 else 40 * sigma, epsabs=0, epsrel=1e-12, limit=200,
                   points=[mu] if mu > 0 else None)[0]
        got = float(cgs.gauss_ramp(mu, sigma))
        assert abs(got - ref) <= 1e-10 * max(abs(ref), 1e-300) + 1e-300, (mu, sigma, got, ref)
    np.testing.assert_array_equal(cgs.gauss_ramp(np.array([2.0, -1.0, 0.0]), np.zeros(3)), [2.0, 0.0, 0.0])
    assert cgs.gauss_ramp(np.zeros((2, 3)), 1.0).shape == (2, 3)


def test_two_point_cell():
    nz, ny, r, a = 8, 32, 4, 0.05
    zc, dz, dy = tcg.grid(nz, ny)
    b = np.repeat(np.linspace(0.1, 0.9, nz)[:, None], ny, axis=1)
    q = pp.saturation(b, zc, H["alpha"], H["beta"]) + a * (-1.0) ** np.arange(ny)[None, :]
    mu, sigma, pi_g, pi_exact = cgs.gauss_frame(b, q, zc, H, r)
    gt = H["gamma"] / H["tau"]
    assert np.max(np.abs(mu)) <= 1e-12 and np.max(np.abs(sigma - a)) <= 1e-12
    assert np.max(np.abs(pi_g - gt * a / math.sqrt(2 * math.pi))) <= 1e-10
    assert np.max(np.abs(pi_exact - gt * a / 2)) <= 1e-10


def test_y_constant():
    rng = np.random.default_rng(1)
    nz, ny, r = 16, 64, 8
    zc, dz, dy = tcg.grid(nz, ny)
    b = np.repeat(rng.uniform(0.0, 1.0, (nz, 1)), ny, axis=1)
    q = pp.saturation(b, zc, H["alpha"], H["beta"]) * np.repeat(1.0 + rng.normal(0.0, 0.2, (nz, 1)), ny, axis=1)
    mu, sigma, pi_g, pi_exact = cgs.gauss_frame(b, q, zc, H, r)
    scale = H["gamma"] / H["tau"] * np.max(np.abs(q))
    assert np.max(sigma) <= 1e-13 * np.max(np.abs(q))
    assert np.max(np.abs(pi_g)) <= 1e-12 * scale and np.max(np.abs(pi_exact)) <= 1e-12 * scale


def test_process(tmp):
    nz, ny, label, frames = 8, 32, "Ra_1e6_Pr_1", [0, 2, 3]
    fine, (zc, dz, dy), _ = tcg.make_run(tmp / "runs", label, nz, ny, 2.0, 4, np.random.default_rng(4))
    coarse = tmp / "coarse"
    try:
        cgs.process(label, runs_dir=tmp / "runs", coarse_root=coarse, r=4)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("missing coarse.txt was not refused")
    cg.process(label, runs_dir=tmp / "runs", out_root=coarse, ratios=(4,), frames=frames)
    chk = cgs.process(label, runs_dir=tmp / "runs", coarse_root=coarse, r=4)
    assert chk <= 1e-6, chk
    out = coarse / label
    with np.load(out / "gauss_r4.npz") as d:
        assert set(d.files) == {"mu", "sigma", "Pi_cond_G", "frames", "r", "chk_same"}
        np.testing.assert_array_equal(d["frames"], frames)
        for m_, fr in enumerate(frames):
            b, q, _, _ = fine[fr]
            mu, sigma, pi_g, _ = cgs.gauss_frame(b, q, zc, H, 4)
            for key, ref in (("mu", mu), ("sigma", sigma), ("Pi_cond_G", pi_g)):
                assert d[key].dtype == np.float32 and d[key].shape == (len(frames), nz, ny // 4)
                np.testing.assert_array_equal(d[key][m_], ref.astype(np.float32))
        assert float(d["r"]) == 4 and float(d["chk_same"]) == chk
    assert "check" in (out / "gauss_r4.txt").read_text() and not list(out.glob("*.partial"))
    assert cgs.process(label, runs_dir=tmp / "runs", coarse_root=coarse, r=4) is None
    (out / "gauss_r4.txt").unlink()
    try:
        cgs.process(label, runs_dir=tmp / "runs", coarse_root=coarse, r=4)
    except FileExistsError:
        pass
    else:
        raise AssertionError("incomplete output was not refused")


if __name__ == "__main__":
    tests = [("test_gauss_ramp", test_gauss_ramp), ("test_two_point_cell", test_two_point_cell),
             ("test_y_constant", test_y_constant), ("test_process", lambda: test_process(Path(tempfile.mkdtemp())))]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}", flush=True)
        except Exception as e:
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}", flush=True)
    sys.exit(1 if failed else 0)
