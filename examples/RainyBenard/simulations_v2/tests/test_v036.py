"""Tests of "v036 coarse stencil CNN.py" and "v036 evaluate.py" (TensorFlow on the CPU; plain script, no pytest).
A. Settings: v034's architecture, split, seeds, loss and schedule are unchanged; one configuration Pi_cond with the
   coarse versions of the v034 Q_c_C4 inputs (b_bar, s_hat), not whitened, v034's wall values; grid 128 x 256.
B. load_run on synthetic coarse files: frames are picked by their DNS frame number (stored in reverse order, with
   extra frames); fields and target are the stored arrays; refusals: a missing frame, a wrong r, a wrong Ra.
C. main() smoke test (2 epochs, seeds 1 and 2 in separate calls): v034's outputs, config.json with the coarse entry
   and grid [nz, ny / r], test and excluded runs never read, refuses to overwrite.
D. Evaluation end to end: zero gives eps = 1 and share 0; profile gives share 1; Gaussian and network scores equal
   those computed here from the stored arrays and the saved models; tables and figures written; refuses to
   overwrite.
Usage (from simulations_v2/): python tests/test_v036.py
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
import coarse_grain as cg  # noqa: E402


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


V = load("v036", "v036 coarse stencil CNN.py")
E = load("v036_evaluate", "v036 evaluate.py")
m = V.m
rng = np.random.default_rng(0)

# ---------- A. settings ----------
expect(RuntimeError, load, "v036_again", "v036 coarse stencil CNN.py")   # v034 is modified only once
assert E.T is V and m.VERSION == "v036" and m.OUT_DIR.name == "v036" and V.R == 8 and (m.NZ, m.NY) == (128, 256)
assert m.CONFIGS == {"Pi_cond": {"inputs": ("b", "q_minus_qs"), "target": "Pi_cond"}} and m.INPUTS == ("b", "q_minus_qs")
assert m.CHANNELS["b"] == {"source": ("coarse", "b"), "wall": m.B_WALL}
assert m.CHANNELS["q_minus_qs"]["source"] == ("coarse", "s_hat")
assert m.CHANNELS["q_minus_qs"]["wall"] == (m.Q_WALL[0] - m.QS_WALL[0], m.Q_WALL[1] - m.QS_WALL[1])
assert "Pi_cond" not in m.WHITEN_CONFIGS
assert (m.STENCIL_FILTERS, m.POINTWISE_FILTERS, m.ACTIVATION, m.EPOCHS, m.LEARNING_RATE, m.CLIPNORM,
        m.CONSTANT_LR_EPOCHS, m.SEEDS, m.BATCH_SIZE, m.RUN_WEIGHTING) == (32, (64, 64), "relu", 150, 1e-3, 1.0, 50,
                                                                        (42, 43, 44), 2, True)
assert m.TRAIN_FRAMES == (25, 750) and m.VAL_FRAMES == (811, 1000) and m.STRIDE == 3
assert m.TRAIN_RUNS == cg.TRAIN_RUNS and m.TEST_RUNS == cg.TEST_RUNS
print("A. Settings: v034 unchanged apart from the data source, the grid width and the configuration")

# ---------- B. load_run on synthetic coarse files ----------
humid_src = HERE / "runs" / "Ra_1e6_Pr_1" / "humid.in"
m.NZ, m.NY = 8, 4                                     # fine grid 8 x 32
m.TRAIN_FRAMES, m.VAL_FRAMES, m.STRIDE, m.GAP_MIN = (2, 11), (17, 26), 3, 5
m.EPOCHS, m.SEEDS, m.BATCH_SIZE, m.CONSTANT_LR_EPOCHS = 2, (1, 2), 2, 1
tmp = Path(tempfile.mkdtemp())
m.RUNS_DIR, m.OUT_DIR, V.COARSE_DIR = tmp / "runs", tmp / "v036", tmp / "coarse"
TR, VA = [2, 5, 8, 11], [17, 20, 23, 26]
train = {"Ra_1e6_Pr_1": 1e6, "Ra_1e7_Pr_1": 1e7, "Ra_1e8_Pr_1": 1e8}
m.TRAIN_RUNS, m.TEST_RUNS, m.EXCLUDED_RUNS = list(train), ["Ra_8.7e6_Pr_1"], {"Ra_2e8_Pr_1": "synthetic"}
raw = {}


def make_run(label, ra, set_name, r=8, ra_npz=None, stored=np.arange(30)[::-1]):
    d = m.RUNS_DIR / label
    (d / "outputdir").mkdir(parents=True)
    ny = m.NY * 8
    (d / "bou.in").write_text("NXM     NYM     NZM     NSST\n"
                              f"{m.NZ}       {ny}      1       3\n"
                              "TOUT    TFRAME  SAVE_3D\n1.0     1.0     6000.0\n"
                              f"ALX3   YLEN   ZLEN\n1.0    {ny / m.NZ}   0.01\n"
                              f"RAYT    PRAT    RAYS    PRAS    FFscaleS\n{ra:g}     1.0     1e7     1.0     0\n")
    shutil.copy(humid_src, d / "humid.in")
    (d / "setup.txt").write_text(f"set: {set_name}\n")
    (d / "postprocess.txt").write_text("synthetic\n")
    xm = (np.arange(m.NZ) + 0.5) / m.NZ
    with h5py.File(d / "outputdir" / "cordin_info.h5", "w") as f:
        f["xc"], f["xm"], f["ym"] = np.arange(m.NZ + 1) / m.NZ, xm, (np.arange(ny) + 0.5) / m.NZ
    c = V.COARSE_DIR / label
    c.mkdir(parents=True)
    n = len(stored)
    a = {"b": (rng.random((n, m.NZ, m.NY)) + 0.01).astype(np.float32),
         "s_hat": rng.normal(size=(n, m.NZ, m.NY)).astype(np.float32),
         "Pi_cond": (rng.normal(size=(n, m.NZ, m.NY)) + 0.3).astype(np.float32)}
    g = (a["Pi_cond"] + 0.2 * rng.normal(size=a["Pi_cond"].shape)).astype(np.float32)
    np.savez(c / "coarse_r8.npz", **a, frames=np.asarray(stored, np.float64), r=np.float64(r),
             ra=np.float64(ra if ra_npz is None else ra_npz), z=xm)
    np.savez(c / "gauss_r8.npz", Pi_cond_G=g, mu=g, sigma=g, frames=np.asarray(stored, np.float64), r=np.float64(8))
    (c / "coarse.txt").write_text("synthetic\n")
    st = [int(f) for f in stored]
    raw[label] = dict(a, G=g, pos=[st.index(f) for f in TR + VA] if set(TR + VA) <= set(st) else None, ra=ra)


for label, ra in train.items():
    make_run(label, ra, "train")
make_run("Ra_8.7e6_Pr_1", 8.7e6, "test")
make_run("Ra_2e8_Pr_1", 2e8, "test")
make_run("Ra_5e6_Pr_1", 5e6, "train", r=4)
make_run("Ra_6e6_Pr_1", 6e6, "train", ra_npz=7e6)
make_run("Ra_7e6_Pr_1", 7e6, "train", stored=[f for f in range(30) if f != 20])

r = V.load_run("Ra_1e7_Pr_1")
pos = raw["Ra_1e7_Pr_1"]["pos"]
assert pos == [29 - f for f in TR + VA]
assert r["frames"] == {"train": TR, "val": VA} and r["parts"] == {"train": slice(0, 4), "val": slice(4, 8)}
assert r["fields"].shape == (8, m.NZ, m.NY, 2) and r["fields"].dtype == np.float32
np.testing.assert_array_equal(r["fields"][..., 0], raw["Ra_1e7_Pr_1"]["b"][pos])
np.testing.assert_array_equal(r["fields"][..., 1], raw["Ra_1e7_Pr_1"]["s_hat"][pos])
np.testing.assert_array_equal(r["y"], raw["Ra_1e7_Pr_1"]["Pi_cond"][pos])
assert math.isclose(r["kappa"], 1e7 ** -0.5) and np.allclose(r["xm"], (np.arange(m.NZ) + 0.5) / m.NZ)
for bad in ("Ra_5e6_Pr_1", "Ra_6e6_Pr_1", "Ra_7e6_Pr_1"):
    expect(ValueError, V.load_run, bad)
print("B. load_run: frames by number, stored fields and target; wrong r, Ra or a missing frame refused")

# ---------- C. main() smoke test ----------
loaded, _orig = [], np.load


def spy(path, *a, **k):
    loaded.append(str(path))
    return _orig(path, *a, **k)


np.load = spy
V.main(["Pi_cond", "1"])
V.main(["Pi_cond", "2"])
np.load = _orig
for never in ("Ra_8.7e6_Pr_1", "Ra_2e8_Pr_1", "Ra_5e6_Pr_1", "Ra_6e6_Pr_1", "Ra_7e6_Pr_1"):
    assert not any(never in p for p in loaded), f"{never} was read"
cfg_dir = m.OUT_DIR / "Pi_cond"
cfg = json.loads((cfg_dir / "config.json").read_text())
assert cfg["version"] == "v036" and cfg["inputs"] == ["b", "q_minus_qs"] and cfg["target"] == "Pi_cond"
assert cfg["grid"] == [8, 4] and cfg["coarse"]["ratio"] == 8 and cfg["coarse"]["grid"] == [8, 4]
assert cfg["whitening"] is None and cfg["frames_used"]["Ra_1e8_Pr_1"] == {"train": TR, "val": VA}
ally = np.concatenate([raw[l]["Pi_cond"][raw[l]["pos"][:4]].astype(np.float64).ravel() for l in train])
assert np.isclose(cfg["target_norm"][0], ally.mean(), rtol=1e-6) and np.isclose(cfg["target_norm"][1], ally.std(), rtol=1e-5)
assert [s["seed"] for s in json.loads((cfg_dir / "summary.json").read_text())] == [1, 2]
for s in (1, 2):
    for fname in ("model.keras", "history.json", "history.csv", "loss_LOG.png", "loss_LinearScale.png"):
        assert (cfg_dir / f"seed_{s}" / fname).is_file(), fname
expect(SystemExit, V.main, ["Pi_cond", "1"])
print("C. main(): v034 outputs with the coarse entry; test and excluded runs never read; no overwrite")

# ---------- D. evaluation ----------
recs = E.main()
ev = m.OUT_DIR / "evaluation"
for fname in ("summary.txt", "per_run_errors.csv", "errors.png", "maps.png", "profiles.png"):
    assert (ev / fname).is_file() and (ev / fname).stat().st_size > 0, fname
rows = list(csv.DictReader(open(ev / "per_run_errors.csv")))
assert len(rows) == len(recs) == 4 * 2 * (3 + 2)                 # runs x blocks x predictors
with np.load(cfg_dir / "normalization_constants.npz") as f:
    mean, std, tm, ts = f["input_mean"], f["input_std"], float(f["target_mean"]), float(f["target_std"])
models = {s: tf.keras.models.load_model(cfg_dir / f"seed_{s}" / "model.keras", compile=False) for s in (1, 2)}
for rec in rows:
    d = raw[rec["run"]]
    pos = d["pos"][:4] if rec["block"] == "train" else d["pos"][4:]
    y = d["Pi_cond"][pos].astype(np.float64)
    eps, share = float(rec["eps"]), float(rec["share"])
    assert math.isclose(float(rec["cond"]), np.sum(y) / np.sum(np.abs(y)), rel_tol=1e-12), rec
    if rec["predictor"] == "zero":
        assert math.isclose(eps, 1.0) and share == 0.0
        continue
    if rec["predictor"] == "profile":
        assert math.isclose(share, 1.0, rel_tol=1e-12)
        p = np.broadcast_to(y.mean(axis=(0, 2))[None, :, None], y.shape)
    elif rec["predictor"] == "gauss":
        p = d["G"][pos].astype(np.float64)
    else:
        s = int(rec["predictor"].split("_")[1])
        X = ((np.stack([d["b"][pos], d["s_hat"][pos]], -1) - mean) / std).astype(np.float32)
        p = models[s](X).numpy()[..., 0].astype(np.float64) * ts + tm
    ref_eps = math.sqrt(np.sum((p - y) ** 2) / np.sum(y * y))
    ref_share = np.sum(p) / np.sum(y)
    tol = 1e-12 if rec["predictor"] in ("profile", "gauss") else 1e-5
    assert math.isclose(eps, ref_eps, rel_tol=tol) and math.isclose(share, ref_share, rel_tol=tol, abs_tol=tol), rec
assert {r["set"] for r in rows if r["run"] == "Ra_8.7e6_Pr_1"} == {"test"}
assert "Ra_8.7e6_Pr_1*" in (ev / "summary.txt").read_text()
expect(SystemExit, E.main)
shutil.rmtree(tmp)
print("D. Evaluation: zero, profile, Gaussian and network scores as computed here; outputs written; no overwrite")
print("ALL v036 TESTS PASSED")
