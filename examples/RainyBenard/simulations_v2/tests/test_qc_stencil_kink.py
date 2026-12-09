"""Tests of diagnostics/qc_stencil_kink.py (plain script, no pytest; CPU).

A. sample_cells: interior rows 0 and 1 mod 3, columns 0 mod 3 (the last dropped if within 3 of column 0).
B. patches / centre: entry [p + 1, q + 1, ch] = X[b, i + p, (j + q) mod NY, ch] (periodic in y); centre in the same order.
C. predict_and_grad on a linear model with the v039 whitening layer (StencilPad -> fixed whitening of b and s ->
   1x1 linear layer u): the gradient with respect to the normalised patch equals W_k^T u_k for both channels, in the
   order m = 3 (p + 1) + (q + 1); the patch model's prediction equals the full model's at the same cells; the same
   for a ReLU network built by build_stencil_cnn (prediction only).
D. bin_means: counts and means equal a direct loop; empty bins nan; values outside the edges ignored.
E. main() end to end on synthetic run folders (tiny v039 Q_c_wbs and v034-path Q_c_C4 models, 2 seeds each): outputs
   written; the exact and DNS columns of the kink table equal bin means computed independently from the raw files;
   stored check nan (no stored file); a second call refuses to overwrite.
   Named models (added 2026-12-09): v034/Q_c_C4 v039/Q_c_wbs v034/Q_c_C3 (a (b, q) model, v034 code path) into
   v039/qc_stencil_kink_Q_c_C4_Q_c_wbs_Q_c_C3/: the C3 bin means of Q^_c equal those of the full model's prediction
   from the raw b and q files, computed independently; DNS and exact columns as in the default call.
Usage (from simulations_v2/): python tests/test_qc_stencil_kink.py
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np
import tensorflow as tf

SIM = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("qc_stencil_kink", SIM / "diagnostics" / "qc_stencil_kink.py")
K = importlib.util.module_from_spec(spec)
spec.loader.exec_module(K)
V, T = K.V, K.T
rng = np.random.default_rng(5)
failures = []


def check(cond, msg):
    print(("ok    " if cond else "FAIL  ") + msg, flush=True)
    if not cond:
        failures.append(msg)


# A
rows, cols = K.sample_cells(128, 2048)
check(list(rows[:4]) == [1, 3, 4, 6] and rows[-1] == 126 and set(rows % 3) <= {0, 1} and rows.min() >= 1
      and rows.max() <= 126 and cols[0] == 0 and cols[-1] == 2043 and np.all(np.diff(cols) == 3),
      "A: interior rows 0, 1 mod 3; columns 0 mod 3, last one dropped (2046 is within 3 of 0)")

# B
X = rng.normal(size=(2, 8, 16, 2))
r, c = np.array([1, 4, 6]), np.array([0, 9, 15])
P = K.patches(X, r, c)
ok = P.shape == (2 * 3 * 3, 3, 3, 2)
n = 0
for b in range(2):
    for i in r:
        for j in c:
            for p in (-1, 0, 1):
                for q in (-1, 0, 1):
                    ok = ok and np.array_equal(P[n, p + 1, q + 1], X[b, i + p, (j + q) % 16])
            n += 1
ok = ok and np.array_equal(K.centre(X[..., 1], r, c), P[:, 1, 1, 1])
check(bool(ok), "B: patch entry [p+1, q+1, ch] = X[i+p, (j+q) mod NY, ch]; centre in the same order")

# C
T.select_config("Q_c_wbs")
T.NZ, T.NY, T.WHITEN_CELLS = 8, 16, 500
fields = np.stack([rng.normal(size=(6, 8, 16)), 0.5 * rng.normal(size=(6, 8, 16))], -1).astype(np.float32)
w = V.fit_whitening([{"label": "A", "fields": fields, "parts": {"train": slice(0, 6)}}])
pad = T.padding_args({"b": (0.5, 0.2), "q_minus_qs": (-0.01, 0.02)})
inp = tf.keras.layers.Input((8, 16, 2))
x = T.StencilPad(**pad, dtype="float64")(inp)
wl = tf.keras.layers.Conv2D(18, 3, padding="valid", trainable=False, dtype="float64", name="whiten")
x = wl(x)
wl.set_weights(list(V.whitening_weights(w)))
ol = tf.keras.layers.Conv2D(1, 1, name="output")
y = ol(x)
u = rng.normal(size=18)
ol.set_weights([u.reshape(1, 1, 18, 1).astype(np.float32), np.array([0.3], np.float32)])
lin = tf.keras.Model(inp, y)
Xs = rng.normal(size=(3, 8, 16, 2)).astype(np.float32)
rr, cc = K.sample_cells(8, 16)
Pl = K.patches(Xs, rr, cc)
yn, g = K.predict_and_grad(K.patch_model(lin), Pl)
want = np.stack([w["W"][k].T @ u[9 * k:9 * k + 9] for k in range(2)])
scale = np.max(np.abs(want))
check(g.shape == (len(Pl), 2, 9) and np.max(np.abs(g - want[None])) < 1e-4 * scale,
      f"C: linear whitened model: gradient = W_k^T u_k for b and s (largest error {np.max(np.abs(g - want[None])) / scale:.1e})")
full = np.asarray(lin(Xs))[..., 0]
check(np.allclose(yn, K.centre(full, rr, cc), rtol=1e-5, atol=1e-5), "C: patch-model prediction = full model's")
relu = T.build_stencil_cnn(pad, "relu_test", 42, whiten=w)
yr, _ = K.predict_and_grad(K.patch_model(relu), Pl)
check(np.allclose(yr, K.centre(np.asarray(relu(Xs))[..., 0], rr, cc), rtol=1e-5, atol=1e-5),
      "C: ReLU network: patch-model prediction = full model's")

# D
s = rng.normal(size=1000)
v = rng.normal(size=1000)
edges = np.linspace(-1.0, 1.0, 9)
cnt, means = K.bin_means(s, {"v": v}, edges)
ok = True
for b in range(8):
    m = (s >= edges[b]) & ((s < edges[b + 1]) if b < 7 else (s <= edges[b + 1]))
    ok = ok and cnt[b] == m.sum() and np.isclose(means["v"][b], v[m].mean())
cnt2, means2 = K.bin_means(np.array([5.0, 0.1]), {"v": np.array([1.0, 2.0])}, edges)
ok = ok and cnt2.sum() == 1 and np.isnan(means2["v"][0]) and means2["v"][4] == 2.0
check(bool(ok), "D: bin counts and means as a direct loop; empty bins nan; values outside the edges ignored")

# E
humid_src = SIM / "runs" / "Ra_1e6_Pr_1" / "humid.in"
T.TRAIN_FRAMES, T.VAL_FRAMES, T.STRIDE, T.GAP_MIN = (2, 11), (17, 26), 3, 5
T.EPOCHS, T.SEEDS, T.BATCH_SIZE, T.CONSTANT_LR_EPOCHS, T.WHITEN_CELLS = 2, (1, 2), 2, 1, 2000
VA = [17, 20, 23, 26]
tmp = Path(tempfile.mkdtemp())
K.ROOT = tmp
T.RUNS_DIR, T.OUT_DIR = tmp / "runs", tmp / "v039"
NT = 30
train = {"Ra_1e6_Pr_1": 1e6, "Ra_1e7_Pr_1": 1e7, "Ra_1e8_Pr_1": 1e8}
T.TRAIN_RUNS, T.TEST_RUNS, T.EXCLUDED_RUNS = list(train), ["Ra_8.7e6_Pr_1"], {"Ra_2e8_Pr_1": "synthetic"}
raw = {}


def make_run(label, ra, set_name):
    d = T.RUNS_DIR / label
    (d / "outputdir").mkdir(parents=True)
    (d / "bou.in").write_text(
        "NXM     NYM     NZM     NSST\n"
        f"{T.NZ}       {T.NY}      1       3\n"
        "TOUT    TFRAME  SAVE_3D\n1.0     1.0     6000.0\n"
        "ALX3   YLEN   ZLEN\n"
        f"1.0    {T.NY / T.NZ}   0.01\n"
        "RAYT    PRAT    RAYS    PRAS    FFscaleS\n"
        f"{ra:g}     1.0     1e7     1.0     0\n")
    shutil.copy(humid_src, d / "humid.in")
    (d / "setup.txt").write_text(f"set: {set_name}\n")
    (d / "postprocess.txt").write_text("synthetic\n")
    with h5py.File(d / "outputdir" / "cordin_info.h5", "w") as f:
        f["xc"] = np.arange(T.NZ + 1) / T.NZ
        f["xm"] = (np.arange(T.NZ) + 0.5) / T.NZ
        f["ym"] = (np.arange(T.NY) + 0.5) / T.NZ
    theta = rng.random((T.NZ, T.NY, NT)) + 0.01
    relq = 1e-3 * rng.normal(size=(T.NZ, T.NY, NT))
    qc = 20.0 * np.maximum(relq, 0.0)
    np.savez(d / f"{label}_fields_Q.npz", theta=theta, rel_q=relq)
    qf = rng.random((T.NZ, T.NY, NT))
    np.savez(d / f"{label}_q.npz", q=qf)
    np.savez_compressed(d / "Q_d_c.npz", Q_d=rng.normal(size=(T.NZ, T.NY, NT)), Q_c=qc)
    raw[label] = {"s": relq, "Q_c": qc, "b": theta, "q": qf}


for label, ra in train.items():
    make_run(label, ra, "train")
make_run("Ra_8.7e6_Pr_1", 8.7e6, "test")
V.main(["Q_c_wbs"])
T.CONFIGS["Q_c_C4"] = {"inputs": ("b", "q_minus_qs"), "target": "Q_c"}          # baseline through v034's code path
_wc = T.write_or_check_config_files
T.write_or_check_config_files, T.VERSION, T.OUT_DIR = V._write_or_check, "v034", tmp / "v034"
T.main(["Q_c_C4"])
T.CONFIGS["Q_c_C3"] = {"inputs": ("b", "q"), "target": "Q_c"}
T.main(["Q_c_C3"])
T.write_or_check_config_files, T.VERSION, T.OUT_DIR = _wc, "v039", tmp / "v039"
del T.CONFIGS["Q_c_C4"], T.CONFIGS["Q_c_C3"]
check(json.loads((tmp / "v034" / "Q_c_C4" / "config.json").read_text())["whitening"] is None,
      "E: synthetic C4 trained without whitening")

K.main()
out = tmp / "v039" / "qc_stencil_kink"
check(all((out / f).is_file() for f in ("summary.txt", "stencil_kink.npz", "Qc_stencil_kink.png")), "E: outputs written")
rs, cs = K.sample_cells(T.NZ, T.NY)
S = np.concatenate([raw[l]["s"][:, :, VA][rs][:, cs].transpose(2, 0, 1).reshape(-1) for l in train])
Y = np.concatenate([raw[l]["Q_c"][:, :, VA][rs][:, cs].transpose(2, 0, 1).reshape(-1) for l in train])
with np.load(out / "stencil_kink.npz") as z:
    e = z["edges"]
    ok = float(z["gamma_tau"]) == 20.0 and z["median__Q_c_C4__1"].shape == (2, 9) and z["median__Q_c_wbs__2"].shape == (2, 9)
    ok = ok and np.isclose(e[-1], np.percentile(S[Y > 0], 99)) and np.isclose(e[0], -e[-1])
    for b in range(len(e) - 1):
        m = (S >= e[b]) & ((S < e[b + 1]) if b < len(e) - 2 else (S <= e[b + 1]))
        if m.any():
            ok = ok and np.isclose(z["bin__exact"][b], (20.0 * np.maximum(S[m], 0)).mean(), rtol=1e-5) \
                and np.isclose(z["bin__dns"][b], Y[m].mean(), rtol=1e-5)
check(bool(ok), "E: kink table: exact and DNS bin means equal an independent computation from the raw files")
check("largest |difference| / max|stored| = nan" in (out / "summary.txt").read_text(), "E: stored check nan without the file")
try:
    K.main([])
    check(False, "E: second call refuses to overwrite")
except SystemExit:
    check(True, "E: second call refuses to overwrite")

K.main(["v034/Q_c_C4", "v039/Q_c_wbs", "v034/Q_c_C3"])
out3 = tmp / "v039" / "qc_stencil_kink_Q_c_C4_Q_c_wbs_Q_c_C3"
d3 = tmp / "v034" / "Q_c_C3"
with np.load(d3 / "normalization_constants.npz") as f:
    mu, sd = dict(zip(f["inputs"], f["input_mean"])), dict(zip(f["inputs"], f["input_std"]))
    tm, ts = float(f["target_mean"]), float(f["target_std"])
mdl = tf.keras.models.load_model(d3 / "seed_1" / "model.keras", compile=False)
qhat = []
for l in train:
    Xr = np.stack([np.moveaxis((raw[l][c][:, :, VA] - mu[c]) / sd[c], -1, 0) for c in ("b", "q")], -1).astype(np.float32)
    qhat.append(K.centre(np.asarray(mdl(Xr, training=False))[..., 0].astype(np.float64) * ts + tm, rs, cs))
qhat = np.concatenate(qhat)
with np.load(out3 / "stencil_kink.npz") as z3, np.load(out / "stencil_kink.npz") as z1:
    _, ref = K.bin_means(S, {"q": qhat}, z3["edges"])
    ok = np.allclose(z3["bin__q__Q_c_C3__1"], ref["q"], rtol=1e-4, atol=1e-6, equal_nan=True)
    ok = ok and np.allclose(z3["bin__dns"], z1["bin__dns"], equal_nan=True) and np.allclose(z3["bin__exact"], z1["bin__exact"], equal_nan=True)
    ok = ok and z3["median__Q_c_C3__2"].shape == (2, 9)
check(bool(ok) and (out3 / "Qc_stencil_kink.png").is_file(),
      "E: named models incl. (b, q) C3: Q^_c bin means = full model on the raw b, q files; DNS and exact columns unchanged")
shutil.rmtree(tmp)

print(f"\n{len(failures)} failure(s)")
sys.exit(1 if failures else 0)
