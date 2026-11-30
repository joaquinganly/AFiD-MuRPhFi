"""Test of diagnostics/fourier_probe.py (TensorFlow on the CPU; plain script, no pytest). On a small grid
(NZ = 16, NY = 128, so that every theta of THETAS is periodic in y), synthetic fields and hand-built float64
models:
 1. wave_list: 24 waves, integer n_y; a grid on which a wave would not be periodic is refused;
 2. the eigenvalue: the numpy five-point Laplacian of every wave equals lambda w at the interior rows;
 3. the exact Laplacian (StencilPad + fixed 3 x 3 convolution, float64, normalised units, as Q_d_b): G = 1,
    R = 0, G_0 = 1 for every wave and amplitude;
 4. kappa times the exact Laplacian with the factor kappa lambda (as Q_d_a): G = G_0 = 1;
 5. a nonlinear float64 ReLU network: G at a = 1e-7 equals the reverse-mode G_0 (the linearised gain);
    lin_numerator equals w . (J w) from the full Jacobian of a tiny network; one and several frames per chunk agree;
 6. exact Q_c = (gamma/tau) max(s, 0) (float64): G_wet = 1, R = 0, D_dry = 0, wet and dry cell counts;
 7. distance_unit: vertical theta = pi with W = I gives 3, W = 2I gives 6; horizontal theta = pi/2 gives sqrt(4.5);
 8. e_at_cells: a prediction 1.1 x DNS gives e = 0.1;
 9. summary_text, save_data / load_data round trip, both figures, main(--replot) and the refusal to overwrite.
Usage (from simulations_v2/): python tests/test_fourier_probe.py diagnostics/fourier_probe.py
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""          # exact-equality tests on the CPU
import importlib.util
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import tensorflow as tf

script = Path(sys.argv[1]).resolve()
spec = importlib.util.spec_from_file_location("fourier_probe", script)
fp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fp)
ja, T = fp.ja, fp.T
rng = np.random.default_rng(11)
NZ, NY = 16, 128
dz = 1.0 / NZ
T.NZ, T.NY = NZ, NY
WAVES = fp.wave_list(NY)
L3 = ja.L3


def smooth(n, scale=0.05):
    return np.linspace(0, 1, NZ)[None, :, None] + scale * rng.normal(size=(n, NZ, NY))


def lap_periodic(w):
    """Five-point Laplacian of a (NZ, NY) field at the interior rows, periodic in y."""
    return (w[2:] + w[:-2] + np.roll(w, 1, 1)[1:-1] + np.roll(w, -1, 1)[1:-1] - 4 * w[1:-1]) / dz ** 2


class Net64(tf.keras.Model):
    """A float64 stencil network built from tf.nn ops (a Keras Conv2D with dtype float64 was found to round to
    float32 in this image): training padding (StencilPad, float64), a 3 x 3 convolution, then optional ReLU and
    1 x 1 layers; output (B, NZ, NY, 1)."""

    def __init__(self, kernels, biases):
        super().__init__(dtype="float64")
        self.pad = T.StencilPad(wall_bottom=[0.0], wall_top=[1.0], dirichlet=[1.0], dtype="float64")
        self.k = [tf.constant(np.asarray(k, np.float64)) for k in kernels]
        self.b = [tf.constant(np.asarray(c, np.float64)) for c in biases]

    def call(self, x, training=False):
        h = tf.nn.conv2d(self.pad(tf.cast(x, tf.float64)), self.k[0], 1, "VALID") + self.b[0]
        for k, c in zip(self.k[1:], self.b[1:]):
            h = tf.nn.conv2d(tf.nn.relu(h), k, 1, "VALID") + c
        return h


def exact_lap_model(sb, my, sy, kappa=1.0):
    return Net64([(kappa * L3 * sb / (dz ** 2 * sy))[:, :, None, None]], [np.array([-my / sy])])


def random_net(c_in, width, seed):
    g = np.random.default_rng(seed)
    return Net64([g.normal(scale=0.5, size=(3, 3, c_in, width)), g.normal(scale=0.5, size=(1, 1, width, width)),
                  g.normal(scale=0.5, size=(1, 1, width, 1))],
                 [g.uniform(-0.3, 0.3, width), g.uniform(-0.3, 0.3, width), g.uniform(-0.3, 0.3, 1)])


class ExactQc64(tf.keras.Model):
    """(gamma/tau) max(s, 0) in float64; inputs [b_n, s_n], s = ms + ss s_n; output (Q_c - my) / sy."""

    def __init__(self, ms, ss, my, sy, gt):
        super().__init__(dtype="float64")
        self.ms, self.ss, self.my, self.sy, self.gt = ms, ss, my, sy, gt

    def call(self, x, training=False):
        s = self.ms + self.ss * x[..., 1:2]
        return (self.gt * tf.maximum(s, tf.constant(0.0, tf.float64)) - self.my) / self.sy


# ---------- 1. waves ----------
assert len(WAVES) == 24 and all(isinstance(w["n_y"], int) for w in WAVES)
assert [w["n_y"] for w in WAVES if w["family"] == "horizontal"] == [1, 2, 4, 8, 16, 32, 48, 64]
assert all(w["n_y"] == 0 for w in WAVES if w["family"] == "vertical")
assert fp.wave_list(2048)[-1]["n_y"] == 1024
try:
    fp.wave_list(100)
    raise AssertionError("a non-periodic wave was accepted")
except ValueError:
    pass
print("1. wave_list: 24 waves, integer n_y (2048 cells: n_y = 1024 at theta = pi); non-periodic grid refused: OK")

# ---------- 2. eigenvalue ----------
worst = 0.0
for wv in WAVES:
    w = fp.wave(NZ, NY, wv["theta_z"], wv["n_y"])
    lam = fp.lap_eigenvalue(wv["theta_z"], fp.theta_y_of(wv, NY), dz)
    worst = max(worst, float(np.max(np.abs(lap_periodic(w) - lam * w[1:-1]))) / (4 * 2 / dz ** 2))
assert worst < 1e-12, worst
print(f"2. five-point Laplacian of every wave = lambda w at interior rows (max relative deviation {worst:.1e}): OK")

# ---------- 3. exact Laplacian, normalised units ----------
mb, sb, my, sy = 0.6, 0.3, -2.0, 12.0
b = smooth(2)
X0 = ((b - mb) / sb)[..., None]
m_lap = exact_lap_model(sb, my, sy)
assert np.allclose(fp.predict(m_lap, X0)[:, 1:-1] * sy + my, np.stack([lap_periodic(f) for f in b]), atol=1e-9)
fac = lambda wv: fp.exact_factor("Q_d_b", wv, NY, dz, 1.0, 20.0)
r3, _ = fp.probe_model(m_lap, X0, 0, WAVES, fac, sb, sy)
assert np.allclose(r3["G"], 1.0, atol=1e-9) and np.nanmax(r3["R"]) < 1e-8 and np.allclose(r3["G0"], 1.0, atol=1e-9), \
    (np.nanmax(np.abs(r3["G"] - 1)), np.nanmax(r3["R"]), np.nanmax(np.abs(r3["G0"] - 1)))
assert np.all(r3["n_main"] == 2 * (NZ - 2) * NY) and np.all(np.isnan(r3["D"]))
print(f"3. exact Laplacian: G = 1 ({np.nanmax(np.abs(r3['G'] - 1)):.1e}), R = 0 ({np.nanmax(r3['R']):.1e}), G_0 = 1, "
      f"every wave and amplitude: OK")

# ---------- 4. kappa x Laplacian with the factor kappa lambda ----------
kap = 3e-4
m_ka = exact_lap_model(sb, 1e-4, 4e-3, kappa=kap)
fac_a = lambda wv: fp.exact_factor("Q_d_a", wv, NY, dz, kap, 20.0)
r4, _ = fp.probe_model(m_ka, X0, 0, WAVES, fac_a, sb, 4e-3)
assert np.allclose(r4["G"], 1.0, atol=1e-9) and np.allclose(r4["G0"], 1.0, atol=1e-9)
print("4. kappa Lap b with the factor kappa lambda (Q_d_a): G = G_0 = 1: OK")

# ---------- 5. nonlinear network: G at a -> 0 equals G_0 ----------
nl = random_net(1, 8, 21)
r5, _ = fp.probe_model(nl, X0, 0, WAVES, fac, sb, sy, amps=(1e-7, 1e-2))
d5 = np.abs(r5["G"][:, 0] - r5["G0"][:, 0]) / np.maximum(1.0, np.abs(r5["G0"][:, 0]))
assert np.max(d5) < 1e-5, np.max(d5)
assert np.max(np.abs(r5["G"][:, 1] - r5["G0"][:, 1])) > 1e-6       # nonlinear: finite a departs from G_0
X3 = ((smooth(3) - mb) / sb)[..., None]                           # 3 frames: several chunks with chunk = 1
ra_, _ = fp.probe_model(nl, X3, 0, WAVES[::5], fac, sb, sy, chunk=1)
rb_, _ = fp.probe_model(nl, X3, 0, WAVES[::5], fac, sb, sy, chunk=4)
assert all(np.allclose(ra_[k], rb_[k], rtol=1e-12, atol=1e-14, equal_nan=True) for k in ("G", "R", "G0"))
# lin_numerator against the full Jacobian of a tiny network (NZ = 4, NY = 6)
tiny = random_net(1, 4, 22)
xs = rng.normal(size=(1, 4, 6, 1))
xt = tf.constant(xs)
with tf.GradientTape() as tape:
    tape.watch(xt)
    ys = tiny(xt)
Jfull = tape.jacobian(ys, xt).numpy().reshape(24, 24)            # d y_c / d x_m
ws = rng.normal(size=(4, 6))
mask = np.zeros((1, 4, 6), bool)
mask[0, 1:3] = True
ref = float((mask[0] * ws).ravel() @ Jfull @ ws.ravel())
assert math.isclose(fp.lin_numerator(tiny, xs, 0, ws, mask), ref, rel_tol=1e-10, abs_tol=1e-12)
print(f"5. nonlinear network: G(a = 1e-7) = G_0 (max relative deviation {np.max(d5):.1e}); lin_numerator = w.(J w) "
      "from the full Jacobian; chunk = 1 and chunk = 4 agree: OK")

# ---------- 6. exact Q_c ----------
ms, ss, myc, syc, gt = -0.05, 0.04, 6e-4, 8e-3, 20.0
s_raw = 0.03 * rng.normal(size=(2, NZ, NY))
Xc = np.stack([X0[..., 0], (s_raw - ms) / ss], axis=-1)
qc = ExactQc64(ms, ss, myc, syc, gt)
assert np.allclose(fp.predict(qc, Xc) * syc + myc, gt * np.maximum(s_raw, 0.0), atol=1e-12)
r6, _ = fp.probe_model(qc, Xc, 1, WAVES, lambda wv: fp.exact_factor("Q_c_C4", wv, NY, dz, 1.0, gt), ss, syc, s_raw=s_raw)
inner = np.zeros(s_raw.shape, bool)
inner[:, 1:-1] = True
for ia, a in enumerate(fp.AMPS):
    assert r6["n_main"][ia] == np.sum(inner & (s_raw > a * ss)) and r6["n_dry"][ia] == np.sum(inner & (s_raw < -a * ss))
ok = r6["n_main"] > 0
assert np.allclose(r6["G"][:, ok], 1.0, atol=1e-9) and np.nanmax(r6["R"]) < 1e-8 and np.nanmax(r6["D"]) < 1e-12, \
    (np.nanmax(np.abs(r6["G"] - 1)), np.nanmax(r6["R"]), np.nanmax(r6["D"]))
assert np.allclose(r6["G0"][:, ok], 1.0, atol=1e-9)
print(f"6. exact Q_c: G_wet = G_0 = 1, R = 0, D_dry = 0 ({np.nanmax(r6['D']):.1e}); wet/dry counts "
      f"{list(r6['n_main'])} / {list(r6['n_dry'])}: OK")

# ---------- 7. distance ----------
assert math.isclose(fp.distance_unit(np.eye(9), NZ, NY, np.pi, 0), 3.0, rel_tol=1e-12)
assert math.isclose(fp.distance_unit(2 * np.eye(9), NZ, NY, np.pi, 0), 6.0, rel_tol=1e-12)
assert math.isclose(fp.distance_unit(np.eye(9), NZ, NY, 0.0, NY // 4), math.sqrt(4.5), rel_tol=1e-12)
print("7. distance_unit: vertical theta = pi -> 3 (W = I), 6 (W = 2I); horizontal theta = pi/2 -> sqrt(4.5): OK")

# ---------- 8. e at the sampled cells ----------
yd = rng.normal(size=(2, NZ, NY))
assert math.isclose(fp.e_at_cells((1.1 * yd - 0.3) / 2.0, 0.3, 2.0, yd), 0.1, rel_tol=1e-12)
print("8. e_at_cells: prediction 1.1 x DNS -> e = 0.1: OK")

# ---------- 9. summary, data file, figures, replot ----------
labels = T.TRAIN_RUNS + T.TEST_RUNS
runs = {l: {"ra": float(l.split("_")[1]), "frames": [811, 838]} for l in labels}
base = {"Q_d_b": r3, "Q_d_a": r4, "Q_c_C4": r6}
res = {}
for v, n in fp.MODELS:
    for s in (42, 43):
        for l in labels:
            r = {k: np.array(x, copy=True) for k, x in (r5 if v == "v033" else base[n]).items()}
            if r["G"].shape[1] != len(fp.AMPS):
                r = {k: np.array(x, copy=True) for k, x in base[n].items()}
            res[(v, n, s, l)] = dict(r, e=0.1, e_ref=0.1)
for n in fp.EXACT_OF:
    for l in labels:
        res[("exact", n, 0, l)] = dict({k: np.array(x, copy=True) for k, x in base[n].items()}, e=1e-4, e_ref=1e-4)
d1 = np.linspace(1.0, 1e5, len(WAVES))
text = fp.summary_text(res, WAVES, d1, runs, {"elapsed": 60.0})
assert "=== v034 Q_d_b" in text and "=== exact Q_c_C4" in text and "Checks" in text and "D_dry" in text
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    fp.save_data(res, WAVES, d1, runs, tmp / "d.npz")
    res2, waves2, d12, runs2 = fp.load_data(tmp / "d.npz")
    assert res2.keys() == res.keys() and waves2 == WAVES and np.allclose(d12, d1) and runs2.keys() == runs.keys()
    k = ("v034", "Q_c_C4", 43, "Ra_1e8_Pr_1")
    assert np.allclose(res2[k]["G"], res[k]["G"], equal_nan=True) and res2[k]["e"] == 0.1
    fp.plot_gain(res, WAVES, tmp / "g.png")
    fp.plot_departure(res, WAVES, d1, tmp / "dep.png")
    assert (tmp / "g.png").stat().st_size > 20_000 and (tmp / "dep.png").stat().st_size > 20_000
    fp.main(["--replot", str(tmp / "d.npz"), "--out", str(tmp / "replot")])
    assert all((tmp / "replot" / f).exists() for f in ("summary.txt", "fourier_gain.png", "fourier_departure.png"))
    try:
        fp.main(["--replot", str(tmp / "d.npz"), "--out", str(tmp / "replot")])
        raise AssertionError("a non-empty output folder was overwritten")
    except SystemExit:
        pass
print("9. summary, data file round trip, both figures, --replot, refusal to overwrite: OK")
print("ALL FOURIER-PROBE TESTS PASSED")
