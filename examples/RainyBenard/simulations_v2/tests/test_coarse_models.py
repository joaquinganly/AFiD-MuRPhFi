"""Tests for simulations_v2/coarse_models.py.  Run:  python simulations_v2/tests/test_coarse_models.py
The closed-form references must approach the exact closure terms of coarse_grain.py (coarse_frame) on smooth fields,
with a relative error that falls as the square of the coarse wavenumber (second order: halving theta divides the
error by about 4), and vanish for r = 1.
1. tau^z: w and b sinusoidal in y (w zero on the walls); gradient model vs the exact cov_j(w, b^f).
2. tau^y: v and b sinusoidal in y; -2 sigma2 v^H D_yy b_bar vs the exact face difference.
3. Pi_adv: the gradient model's divergence equals -div of the two fluxes; on the smooth fields of 1-2 it approaches
   the exact Pi_adv.
4. Pi_diff / kappa: -sigma2 D_y^4 b_bar vs the exact (lambda_h - lambda_H) b_bar' of a Fourier mode.
5. r = 1: sigma2 = 0, every reference is 0.
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import coarse_grain as cg  # noqa: E402
import coarse_models as cm  # noqa: E402

H = {"alpha": 3.0, "beta": 2.0, "gamma": 2.0, "tau": 0.1}
KAPPA = 1e-3
NZ, NY, R = 16, 1024, 4
DZ, DY = 1.0 / NZ, 16.0 / NY
ZC = ((np.arange(NZ) + 0.5) * DZ)[:, None]
ZF = np.arange(NZ + 1) * DZ                      # face heights


def fields(n):
    """Smooth fields with y-wavenumber index n (theta = 2 pi n / NY)."""
    th = 2 * np.pi * n / NY
    j = np.arange(NY)
    b = 0.8 * ZC + 0.1 * np.sin(np.pi * ZC) * np.sin(th * j + 0.3)[None, :] + 0.05
    w = (np.sin(np.pi * ZF)[:, None]) * (0.4 * np.cos(th * j + 1.1)[None, :])          # zero on both walls
    v = 0.3 * np.cos(np.pi * ZC) * np.sin(th * (j - 0.5) + 0.7)[None, :]               # at the y-faces j - 1/2
    q = np.zeros((NZ, NY))
    return b, q, w, v, th


def rel(a, ref):
    return float(np.max(np.abs(a - ref)) / np.max(np.abs(ref)))


def errors(n):
    b, q, w, v, th = fields(n)
    c, _, _ = cg.coarse_frame(b, q, w, v, ZC, DZ, DY, KAPPA, H, R)
    e_z = rel(cm.tau_z_gradient(c["w"], c["b"], R, DY), c["tau_z"])
    e_y = rel(cm.tau_y_gradient(c["v"], c["b"], R, DY), c["tau_y"])
    e_a = rel(cm.pi_adv_gradient(c["w"], c["v"], c["b"], R, DZ, DY), c["Pi_adv"])
    e_d = rel(cm.pi_diff_taylor(c["b"], R, DY), c["Pi_diff"] / KAPPA)
    return {"tau_z": e_z, "tau_y": e_y, "Pi_adv": e_a, "Pi_diff": e_d}, R * th


def test_second_order():
    e1, rt1 = errors(4)
    e2, rt2 = errors(2)
    assert rt1 < 0.11, rt1
    for key in e1:
        assert e1[key] < 0.02, (key, e1[key])
        ratio = e1[key] / e2[key]
        assert 3.0 < ratio < 5.0, (key, e1[key], e2[key], ratio)


def test_flux_divergence():
    rng = np.random.default_rng(0)
    wb, vb, bb = rng.normal(size=(NZ + 1, 32)), rng.normal(size=(NZ, 32)), rng.normal(size=(NZ, 32))
    wb[[0, -1]] = 0.0
    tz, ty = cm.tau_z_gradient(wb, bb, R, DY), cm.tau_y_gradient(vb, bb, R, DY)
    direct = -((tz[1:] - tz[:-1]) / DZ + (np.roll(ty, -1, axis=1) - ty) / (R * DY))
    np.testing.assert_allclose(cm.pi_adv_gradient(wb, vb, bb, R, DZ, DY), direct, rtol=0, atol=1e-12 * np.abs(direct).max())
    assert np.max(np.abs(tz[[0, -1]])) == 0.0                     # no flux through the walls
    stack = cm.pi_adv_gradient(np.stack([wb, 2 * wb]), np.stack([vb, vb]), np.stack([bb, bb]), R, DZ, DY)
    np.testing.assert_allclose(stack[0], direct, rtol=0, atol=1e-12 * np.abs(direct).max())   # frames on axis 0


def test_r1_zero():
    b, q, w, v, _ = fields(8)
    assert cm.sigma2(1, DY) == 0.0
    assert not np.any(cm.tau_z_gradient(w, b, 1, DY)) and not np.any(cm.tau_y_gradient(v, b, 1, DY))
    assert not np.any(cm.pi_diff_taylor(b, 1, DY))
    assert math.isclose(cm.sigma2(8, 0.5), 63 * 0.25 / 12)


if __name__ == "__main__":
    failed = 0
    for name, fn in (("test_second_order", test_second_order), ("test_flux_divergence", test_flux_divergence),
                     ("test_r1_zero", test_r1_zero)):
        try:
            fn()
            print(f"PASS {name}", flush=True)
        except Exception as e:
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}", flush=True)
    e, rt = errors(4)
    print("relative errors at r theta = %.3f: " % rt + ", ".join(f"{k} {v:.2e}" for k, v in e.items()))
    sys.exit(1 if failed else 0)
