"""Tests of "v037 coarse stencil CNN.py" and "v037 evaluate.py" (TensorFlow on the CPU; plain script, no pytest).
A. Settings: v034's network, protocol and split unchanged; configurations Pi_cond (as v036), Pi_diff (coarse Q_d_b:
   b_bar whitened, target Pi_diff / kappa), Pi_adv (b_bar, w_c, v_c); only Pi_diff whitened; velocity walls 0;
   configure(r) sets the grid width and output folder; importing a second v034 modifier is refused.
B. load_run on synthetic coarse files (two ratios, frames stored in reverse order with extra frames): w_c, v_c are the
   centred face values, Pi_diff / kappa uses kappa from bou.in; refusals (wrong r, missing frame).
C. main() smoke tests (2 epochs, one seed): Pi_adv and Pi_diff at r = 8 (Pi_diff stores a whitening), Pi_cond at
   r = 4, and a Pi_cond r = 8 model written where the v036 models live; config.json has the coarse entry.
D. Evaluation: zero gives eps = 1; the references are the Gaussian file (Pi_cond), the gradient model (Pi_adv) and the
   Taylor model (Pi_diff) of coarse_models.py on the stored coarse fields; network scores as computed here; Pi_cond at
   r = 8 uses the v036 folder and reports the difference to v036/evaluation (0 for identical records); refuses to
   overwrite.
E. Scaling: the slope of log RMS(Pi) against log sigma2 is 1 for RMS proportional to sigma2; tables and figure written.
Usage (from simulations_v2/): python tests/test_v037.py
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import csv
import importlib.util
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np
import tensorflow as tf

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import coarse_models as cm  # noqa: E402


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def expect(exc, fn, *args):
    try:
        fn(*args)
    except exc:
        return
    raise AssertionError(f"expected {exc.__name__} from {fn.__name__}{args}")


T = load("v037", "v037 coarse stencil CNN.py")
E = load("v037_evaluate", "v037 evaluate.py")
m = T.m
rng = np.random.default_rng(0)

# ---------- A. settings ----------
expect(RuntimeError, load, "v037_again", "v037 coarse stencil CNN.py")
assert E.T is T and m.VERSION == "v037" and T.RATIOS == (4, 8, 16) and T.NY_FINE == 2048
assert m.CONFIGS == {"Pi_cond": {"inputs": ("b", "q_minus_qs"), "target": "Pi_cond"},
                     "Pi_adv": {"inputs": ("b", "w", "v"), "target": "Pi_adv"},
                     "Pi_diff": {"inputs": ("b",), "target": "Pi_diff_over_kappa"}}
assert m.WHITEN_CONFIGS == ("Pi_diff",)
assert m.CHANNELS["w"]["wall"] == (0.0, 0.0) and m.CHANNELS["v"]["wall"] == (0.0, 0.0)
assert m.CHANNELS["b"]["wall"] == m.B_WALL and m.CHANNELS["q_minus_qs"]["source"] == ("coarse", "s_hat")
assert (m.STENCIL_FILTERS, m.POINTWISE_FILTERS, m.EPOCHS, m.LEARNING_RATE, m.CONSTANT_LR_EPOCHS, m.SEEDS,
        m.BATCH_SIZE, m.TRAIN_FRAMES, m.VAL_FRAMES, m.STRIDE) == (32, (64, 64), 150, 1e-3, 50, (42, 43, 44), 2,
                                                                  (25, 750), (811, 1000), 3)
for r in T.RATIOS:
    T.configure(r)
    assert m.NY == 2048 // r and m.OUT_DIR == T.OUT_ROOT / f"r{r}"
expect(ValueError, T.configure, 2)
print("A. Settings as v034; three configurations; configure(r); second modifier refused")

# ---------- synthetic runs ----------
humid_src = HERE / "runs" / "Ra_1e6_Pr_1" / "humid.in"
NYF = 32
m.NZ, T.NY_FINE = 8, NYF
m.TRAIN_FRAMES, m.VAL_FRAMES, m.STRIDE, m.GAP_MIN = (2, 11), (17, 26), 3, 5
m.EPOCHS, m.SEEDS, m.BATCH_SIZE, m.CONSTANT_LR_EPOCHS, m.WHITEN_CELLS = 2, (1, 2), 2, 1, 2000
tmp = Path(tempfile.mkdtemp())
m.RUNS_DIR, T.COARSE_DIR, T.OUT_ROOT, E.V036_DIR = tmp / "runs", tmp / "coarse", tmp / "v037", tmp / "v036"
TR, VA = [2, 5, 8, 11], [17, 20, 23, 26]
train = {"Ra_1e6_Pr_1": 1e6, "Ra_1e7_Pr_1": 1e7, "Ra_1e8_Pr_1": 1e8}
m.TRAIN_RUNS, m.TEST_RUNS, m.EXCLUDED_RUNS = list(train), ["Ra_8.7e6_Pr_1"], {"Ra_2e8_Pr_1": "synthetic"}
LY, DZ = NYF / m.NZ, 1.0 / m.NZ
DYF = LY / NYF
raw = {}


def make_run(label, ra, set_name, ratios=(4, 8), stored=np.arange(30)[::-1], bad_r=None):
    d = m.RUNS_DIR / label
    (d / "outputdir").mkdir(parents=True)
    (d / "bou.in").write_text("NXM     NYM     NZM     NSST\n"
                              f"{m.NZ}       {NYF}      1       3\n"
                              "TOUT    TFRAME  SAVE_3D\n1.0     1.0     6000.0\n"
                              f"ALX3   YLEN   ZLEN\n1.0    {LY}   0.01\n"
                              f"RAYT    PRAT    RAYS    PRAS    FFscaleS\n{ra:g}     1.0     1e7     1.0     0\n")
    shutil.copy(humid_src, d / "humid.in")
    (d / "setup.txt").write_text(f"set: {set_name}\n")
    (d / "postprocess.txt").write_text("synthetic\n")
    xm = (np.arange(m.NZ) + 0.5) / m.NZ
    with h5py.File(d / "outputdir" / "cordin_info.h5", "w") as f:
        f["xc"], f["xm"], f["ym"] = np.arange(m.NZ + 1) / m.NZ, xm, (np.arange(NYF) + 0.5) * DYF
    c = T.COARSE_DIR / label
    c.mkdir(parents=True)
    st = [int(f) for f in stored]
    raw[label] = {"pos": [st.index(f) for f in TR + VA] if set(TR + VA) <= set(st) else None, "ra": ra}
    for r in ratios:
        n, N = len(st), NYF // r
        w = rng.normal(size=(n, m.NZ + 1, N)).astype(np.float32)
        w[:, [0, -1]] = 0.0
        a = {"b": (rng.random((n, m.NZ, N)) + 0.01).astype(np.float32),
             "s_hat": rng.normal(size=(n, m.NZ, N)).astype(np.float32), "w": w,
             "v": rng.normal(size=(n, m.NZ, N)).astype(np.float32),
             **{k: (rng.normal(size=(n, m.NZ, N)) + 0.3).astype(np.float32) for k in ("Pi_cond", "Pi_adv", "Pi_diff")}}
        sig = cm.sigma2(r, DYF)
        np.savez(c / f"coarse_r{r}.npz", **a, frames=np.asarray(st, np.float64), r=np.float64(bad_r or r),
                 ra=np.float64(ra), z=xm, dy_coarse=np.float64(r * DYF), rms_WF=np.float64(1.0),
                 rms_Pi_cond=np.float64(2.0 * sig), rms_Pi_adv=np.float64(3.0 * sig), rms_Pi_diff=np.float64(5.0 * sig))
        g = (a["Pi_cond"] + 0.2 * rng.normal(size=a["Pi_cond"].shape)).astype(np.float32)
        np.savez(c / f"gauss_r{r}.npz", Pi_cond_G=g, mu=g, sigma=g, frames=np.asarray(st, np.float64), r=np.float64(r))
        raw[label][r] = dict(a, G=g)
    (c / "coarse.txt").write_text("synthetic\n")


for label, ra in train.items():
    make_run(label, ra, "train")
make_run("Ra_8.7e6_Pr_1", 8.7e6, "test")
make_run("Ra_5e6_Pr_1", 5e6, "train", ratios=(8,), bad_r=4)
make_run("Ra_7e6_Pr_1", 7e6, "train", ratios=(8,), stored=[f for f in range(30) if f != 20])

# ---------- B. load_run ----------
T.configure(8)
m.select_config("Pi_adv")
r_ = T.load_run("Ra_1e7_Pr_1")
pos, d8 = raw["Ra_1e7_Pr_1"]["pos"], raw["Ra_1e7_Pr_1"][8]
assert pos == [29 - f for f in TR + VA] and r_["frames"] == {"train": TR, "val": VA}
assert r_["fields"].shape == (8, m.NZ, NYF // 8, 3) and math.isclose(r_["ly"], LY)
np.testing.assert_array_equal(r_["fields"][..., 0], d8["b"][pos])
np.testing.assert_allclose(r_["fields"][..., 1], 0.5 * (d8["w"][pos][:, :-1] + d8["w"][pos][:, 1:]), rtol=1e-6)
np.testing.assert_allclose(r_["fields"][..., 2], 0.5 * (d8["v"][pos] + np.roll(d8["v"][pos], -1, axis=2)), rtol=1e-6)
np.testing.assert_array_equal(r_["y"], d8["Pi_adv"][pos])
m.select_config("Pi_diff")
r_ = T.load_run("Ra_1e8_Pr_1")
np.testing.assert_allclose(r_["y"], raw["Ra_1e8_Pr_1"][8]["Pi_diff"][pos] * 1e4, rtol=1e-6)
T.configure(4)
m.select_config("Pi_cond")
r_ = T.load_run("Ra_1e6_Pr_1")
assert r_["fields"].shape == (8, m.NZ, NYF // 4, 2)
np.testing.assert_array_equal(r_["fields"][..., 1], raw["Ra_1e6_Pr_1"][4]["s_hat"][pos])
T.configure(8)
for bad in ("Ra_5e6_Pr_1", "Ra_7e6_Pr_1"):
    expect(ValueError, T.load_run, bad)
print("B. load_run: centred velocities, Pi_diff / kappa, frames by number; wrong r and missing frame refused")

# ---------- C. training smoke tests ----------
T.main(["Pi_adv", "8", "1"])
T.main(["Pi_diff", "8", "1"])
T.main(["Pi_cond", "4", "1"])
T.configure(8)
m.OUT_DIR = E.V036_DIR                                   # a Pi_cond r = 8 model where the v036 models live
m.main(["Pi_cond", "1"])
for config, r in (("Pi_adv", 8), ("Pi_diff", 8), ("Pi_cond", 4)):
    cfg = json.loads((T.OUT_ROOT / f"r{r}" / config / "config.json").read_text())
    assert cfg["version"] == "v037" and cfg["coarse"]["ratio"] == r and cfg["grid"] == [m.NZ, NYF // r]
    assert cfg["inputs"] == list(m.CONFIGS[config]["inputs"]) and (cfg["whitening"] is not None) == (config == "Pi_diff")
    assert (T.OUT_ROOT / f"r{r}" / config / "seed_1" / "model.keras").is_file()
nd = np.load(T.OUT_ROOT / "r8" / "Pi_diff" / "normalization_constants.npz")
assert "whiten_W" in nd.files and nd["whiten_W"].shape == (9, 9)
expect(SystemExit, T.main, ["Pi_adv", "8", "1"])
print("C. Training: Pi_adv, Pi_diff (whitened), Pi_cond at r = 4 and a stand-in v036 model; no overwrite")

# ---------- D. evaluation ----------


def check(config, r, recs, model_path):
    T.configure(r)
    m.select_config(config)
    with np.load(model_path / "normalization_constants.npz") as f:
        mean, std, tm, ts = f["input_mean"], f["input_std"], float(f["target_mean"]), float(f["target_std"])
    model = tf.keras.models.load_model(model_path / "seed_1" / "model.keras", compile=False)
    ref = E.REF_NAME[config]
    for rec in recs:
        run = T.load_run(rec["run"])
        sl = run["parts"][rec["block"]]
        y = run["y"][sl].astype(np.float64)
        frames = (run["frames"]["train"] + run["frames"]["val"])[sl]
        d = raw[rec["run"]][r]
        rows = [29 - f for f in frames]
        if rec["predictor"] == "zero":
            assert math.isclose(rec["eps"], 1.0)
            continue
        if rec["predictor"] == ref:
            if config == "Pi_cond":
                p = d["G"][rows].astype(np.float64)
            elif config == "Pi_adv":
                p = cm.pi_adv_gradient(d["w"][rows].astype(np.float64), d["v"][rows].astype(np.float64),
                                       d["b"][rows].astype(np.float64), r, DZ, DYF)
            else:
                p = cm.pi_diff_taylor(d["b"][rows].astype(np.float64), r, DYF)
            tol = 1e-12
        elif rec["predictor"] == "net_1":
            X = ((run["fields"][sl] - mean) / std).astype(np.float32)
            p = model(X).numpy()[..., 0].astype(np.float64) * ts + tm
            tol = 1e-5
        else:
            continue
        assert math.isclose(rec["eps"], math.sqrt(np.sum((p - y) ** 2) / np.sum(y * y)), rel_tol=tol), rec
        assert math.isclose(rec["share"], np.sum(p) / np.sum(y), rel_tol=tol, abs_tol=tol), rec


for config, r in (("Pi_adv", 8), ("Pi_diff", 8), ("Pi_cond", 4)):
    recs = E.evaluate(config, r)
    out = T.OUT_ROOT / f"r{r}" / f"{config}_evaluation"
    for fname in ("summary.txt", "per_run_errors.csv", "errors.png", "maps.png", "profiles.png"):
        assert (out / fname).is_file(), (config, fname)
    assert len(recs) == 4 * 2 * 4                                  # runs x blocks x (zero, profile, ref, net_1)
    check(config, r, recs, T.OUT_ROOT / f"r{r}" / config)
    expect(SystemExit, E.evaluate, config, r)
recs = E.evaluate("Pi_cond", 8)                                     # v036 folder, no v036 evaluation yet
check("Pi_cond", 8, recs, E.V036_DIR / "Pi_cond")
out8 = T.OUT_ROOT / "r8" / "Pi_cond_evaluation"
assert "Check against v036" not in (out8 / "summary.txt").read_text()
(E.V036_DIR / "evaluation").mkdir()
shutil.copy(out8 / "per_run_errors.csv", E.V036_DIR / "evaluation" / "per_run_errors.csv")
shutil.rmtree(out8)
E.evaluate("Pi_cond", 8)
assert "max |eps difference| 0.00e+00" in (out8 / "summary.txt").read_text()
print("D. Evaluation: references (Gaussian, gradient, Taylor) and network scores as computed here; v036 check; "
      "no overwrite")

# ---------- E. scaling ----------
text = E.scaling()
for config in ("Pi_cond", "Pi_adv", "Pi_diff"):
    assert f"--- {config} ---" in text
line = next(l for l in text.splitlines() if l.startswith("Ra_1e7_Pr_1") and "-" not in l.split()[1])
assert abs(float(line.split()[-1]) - 1.0) < 1e-9, line                  # RMS proportional to sigma2: slope 1
assert (T.OUT_ROOT / "scaling" / "scaling.png").stat().st_size > 0
expect(SystemExit, E.scaling)
shutil.rmtree(tmp)
print("E. Scaling: slope 1 for RMS proportional to sigma2; outputs written; no overwrite")
print("ALL v037 TESTS PASSED")
