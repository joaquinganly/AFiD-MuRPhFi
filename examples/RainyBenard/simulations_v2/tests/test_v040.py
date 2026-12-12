"""Tests of "v040 stencil CNN.py" (TensorFlow on the CPU; plain script, no pytest).

A. Settings: VERSION, OUT_DIR, CONFIGS (Q_raw, Q_wb, Q_wbq, Q_wbqqs: inputs b, q, q_s; target Q), WHITEN_CONFIGS and
   v039's WHITENED; CHANNELS["q_s"] (derived; walls (1, exp(-3))); every training setting is still v034's; the wrappers
   are installed in the v034 module; needed_kinds = fields, q, qdc; a second import is refused.
B. fit_whitening on in-memory runs with smooth, ill-conditioned b, q, q_s: for each whitened channel W_k S_k W_k^T = I
   on the sampled patches and xbar_k their mean; a raw channel W = I, xbar = 0; eigenvalues descending; the b
   transform equals v034's own fit_whitening exactly; Q_wbq's b and q transforms equal Q_wbqqs's exactly.
C. Model, each configuration: trainable parameters 7233; Q_raw has a trainable 3 x 3 first layer and no fixed layer;
   the whitened ones a fixed float64 first layer giving W_k (x_k - xbar_k) for b, q, q_s at an interior cell and at
   both wall rows (ghost 2 wall - edge, periodic in y); receptive field exactly 3 x 3 for every channel.
D. main() end to end on synthetic run folders: load_run's q_s channel equals float32(exp(alpha (b - beta z))) from
   the stored b and xm, and the b, q channels equal v034's loader; Q_raw: config.json has no whitening and has
   q_s_definition, the saved model has the 3 x 3 layer; Q_wbqqs: normalization_constants.npz holds whiten_W (3, 9, 9),
   whitened_channels ['b', 'q', 'q_s'], the second seed loads the identical whitening, the reloaded first layer equals
   the stored transform; an existing seed is not overwritten.
E. Real data, run Ra_1e6_Pr_1 (all frames load_run uses): the computed q_s plus the stored rel_q (= q - q_s of
   postprocess.py) equals the stored q to float32 rounding of q_s.
Usage (from simulations_v2/): python tests/test_v040.py
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""          # exact-equality tests on the CPU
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

SIM = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("v040", SIM / "v040 stencil CNN.py")
v40 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v40)
v39, m = v40.v39, v40.m
rng = np.random.default_rng(0)
failures = []
CONFIG_NAMES = ("Q_raw", "Q_wb", "Q_wbq", "Q_wbqqs")
WHITENED = {"Q_wb": ("b",), "Q_wbq": ("b", "q"), "Q_wbqqs": ("b", "q", "q_s")}


def check(cond, msg):
    print(("ok    " if cond else "FAIL  ") + msg, flush=True)
    if not cond:
        failures.append(msg)


def expect_exit(fn, *args):
    try:
        fn(*args)
    except SystemExit:
        return True
    return False


# ------------------------------------------------------------------ A. settings
check(m.VERSION == "v040" and m.OUT_DIR == SIM / "v040", "A: VERSION and OUT_DIR")
check(m.CONFIGS == {c: {"inputs": ("b", "q", "q_s"), "target": "Q"} for c in CONFIG_NAMES}, "A: CONFIGS")
check(v39.WHITENED == WHITENED and m.WHITEN_CONFIGS == ("Q_wb", "Q_wbq", "Q_wbqqs"), "A: WHITENED, WHITEN_CONFIGS")
check(m.CHANNELS["q_s"]["source"] == ("derived", "q_s")
      and np.allclose(m.CHANNELS["q_s"]["wall"], (1.0, math.exp(-3.0)), rtol=1e-15, atol=0),
      "A: q_s channel derived, walls (1, exp(-3))")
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
check(m.load_run is v40.load_run and m.needed_kinds is v40.needed_kinds
      and m.write_or_check_config_files is v40.write_or_check_config_files
      and m.fit_whitening is v39.fit_whitening and m.whitening_weights is v39.whitening_weights,
      "A: wrappers installed in the v034 module")
m.select_config("Q_raw")
check(m.needed_kinds() == ["fields", "q", "qdc"] and m.field_channels() == ["b", "q", "q_s"],
      "A: needed_kinds fields, q, qdc; field channels b, q, q_s")
try:
    spec2 = importlib.util.spec_from_file_location("v040_again", SIM / "v040 stencil CNN.py")
    spec2.loader.exec_module(importlib.util.module_from_spec(spec2))
    check(False, "A: second import refused")
except RuntimeError:
    check(True, "A: second import refused")

# ------------------------------------------------------------------ B. fit_whitening
NZ0, NY0 = m.NZ, m.NY
m.NZ, m.NY, m.WHITEN_CELLS = 16, 64, 3000
y = np.arange(m.NY) * 2 * np.pi / m.NY
z = (np.arange(m.NZ) + 0.5) / m.NZ


def smooth(n):
    """Smooth fields (4 x 4 low modes in z and y), so the 3 x 3 patch covariance is ill-conditioned."""
    a = rng.normal(size=(n, 4, 4))
    return sum(a[:, p, s, None, None] * np.cos((p + 1) * np.pi * z)[None, :, None] * np.cos((s + 1) * y)[None, None, :]
               for p in range(4) for s in range(4))


runs = []
for label in ("A", "B"):
    f = np.stack([smooth(6) + 0.5, 0.3 * smooth(6) + 0.1 * rng.normal(size=(6, m.NZ, m.NY)),
                  0.2 * smooth(6) + 1.0], -1).astype(np.float32)
    runs.append({"label": label, "fields": f, "parts": {"train": slice(0, 4), "val": slice(4, 6)}})


def sampled_patches(ch):
    """The 9 patch values of channel ch at the cells v034's fit_whitening draws (independent re-implementation)."""
    r = np.random.default_rng(m.WHITEN_SEED)
    out = []
    for run in runs:
        x = run["fields"][run["parts"]["train"]]
        t = r.integers(0, x.shape[0], m.WHITEN_CELLS)
        i = r.integers(1, m.NZ - 1, m.WHITEN_CELLS)
        j = r.integers(0, m.NY, m.WHITEN_CELLS)
        out.append(np.stack([x[t, i + di, (j + dj) % m.NY, ch] for di in (-1, 0, 1) for dj in (-1, 0, 1)], 1))
    return np.concatenate(out).astype(np.float64)


fitted = {}
for name in WHITENED:
    m.select_config(name)
    w = v39.fit_whitening(runs)
    fitted[name] = w
    ok = (w["W"].shape == (3, 9, 9) and w["xbar"].shape == (3, 9) and w["channels"] == WHITENED[name]
          and w["eigenvalues"].shape == (9 * len(WHITENED[name]),))
    for k, c in enumerate(m.field_channels()):
        if c in WHITENED[name]:
            P = sampled_patches(k)
            ok = ok and np.allclose(w["W"][k] @ np.cov(P, rowvar=False) @ w["W"][k].T, np.eye(9), rtol=0, atol=1e-8)
            ok = ok and np.allclose(w["xbar"][k], P.mean(0), rtol=0, atol=1e-12)
        else:
            ok = ok and np.array_equal(w["W"][k], np.eye(9)) and np.array_equal(w["xbar"][k], np.zeros(9))
    ok = ok and bool(np.all(np.diff(w["eigenvalues"].reshape(-1, 9), axis=1) <= 0))
    check(bool(ok), f"B: {name}: W S W^T = I and xbar for {WHITENED[name]}, identity for raw channels, "
                    "eigenvalues descending")
check(all(np.array_equal(fitted["Q_wbq"][k][:2], fitted["Q_wbqqs"][k][:2]) for k in ("W", "xbar"))
      and np.array_equal(fitted["Q_wbq"]["eigenvalues"], fitted["Q_wbqqs"]["eigenvalues"][:18]),
      "B: Q_wbq's b and q transforms equal Q_wbqqs's (same cells)")
src = (SIM / "v034 stencil CNN.py").read_text()
ns = {}
exec(compile(src[src.index("def fit_whitening(runs):"):src.index("\ndef load_whitening(path):")],
             "v034 fit_whitening", "exec"), m.__dict__, ns)
m.select_config("Q_wb")
ref_b = ns["fit_whitening"](runs)
check(np.array_equal(ref_b["W"], fitted["Q_wb"]["W"][0]) and np.array_equal(ref_b["xbar"], fitted["Q_wb"]["xbar"][0]),
      "B: b transform identical to v034's fit_whitening")

# ------------------------------------------------------------------ C. model
norm = {"b": (0.5, 0.2), "q": (0.4, 0.3), "q_s": (1.0, 0.25)}
X = rng.normal(size=(1, m.NZ, m.NY, 3)).astype(np.float32)


def ghost(f, wb, wt):
    """(NZ, NY) -> (NZ + 2, NY + 2): ghost rows 2 wall - edge, periodic in y (StencilPad, independently)."""
    g = np.concatenate([2 * wb - f[:1], f, 2 * wt - f[-1:]], axis=0)
    return np.concatenate([g[:, -1:], g, g[:, :1]], axis=1)


for name in CONFIG_NAMES:
    m.select_config(name)
    w = fitted.get(name)
    pad = m.padding_args(norm)
    model = m.build_stencil_cnn(pad, f"test_{name}", 42, whiten=w)
    ntrain = int(sum(np.prod(v.shape) for v in model.trainable_variables))
    check(ntrain == 7233, f"C: {name}: trainable parameters {ntrain} (expected 7233)")
    names = [l.name for l in model.layers]
    if w is None:
        check("stencil_3x3" in names and "whiten" not in names, f"C: {name}: trainable 3 x 3 first layer, no fixed layer")
    else:
        wl = model.get_layer("whiten")
        check(not wl.trainable and wl.dtype == "float64" and len(wl.trainable_weights) == 0,
              f"C: {name}: first layer fixed and float64")
        out = np.asarray(tf.keras.Model(model.inputs, wl.output)(X, training=False))
        ok = out.shape == (1, m.NZ, m.NY, 27)
        for k in range(3):
            g = ghost(X[0, ..., k].astype(np.float64), pad["wall_bottom"][k], pad["wall_top"][k])
            for i0, j0 in ((5, 30), (0, 0), (m.NZ - 1, m.NY - 1)):
                p = np.array([g[1 + i0 + di, 1 + j0 + dj] for di in (-1, 0, 1) for dj in (-1, 0, 1)])
                ok = ok and np.allclose(out[0, i0, j0, 9 * k:9 * k + 9], w["W"][k] @ (p - w["xbar"][k]),
                                        rtol=1e-9, atol=1e-9)
        check(bool(ok), f"C: {name}: outputs 9k..9k+8 = W_k (x_k - xbar_k) for b, q, q_s, interior and both wall rows")
    y0 = np.asarray(model(X, training=False))[0, ..., 0]
    ok = True
    for ch in range(3):
        Xp = X.copy()
        Xp[0, 7, m.NY - 1, ch] += 1.0
        rows, cols = np.nonzero(np.asarray(model(Xp, training=False))[0, ..., 0] != y0)
        ok = ok and rows.size > 0 and set(rows) <= {6, 7, 8} and set(cols) <= {m.NY - 2, m.NY - 1, 0}
    check(bool(ok), f"C: {name}: receptive field 3 x 3 for b, q, q_s, periodic in y")

# ------------------------------------------------------------------ D. main() end to end
humid_src = SIM / "runs" / "Ra_1e6_Pr_1" / "humid.in"
saved = {k: getattr(m, k) for k in ("TRAIN_FRAMES", "VAL_FRAMES", "STRIDE", "GAP_MIN", "EPOCHS", "SEEDS", "BATCH_SIZE",
                                    "CONSTANT_LR_EPOCHS", "WHITEN_CELLS", "RUNS_DIR", "OUT_DIR", "TRAIN_RUNS",
                                    "TEST_RUNS", "EXCLUDED_RUNS")}
m.NZ, m.NY = 8, 16
m.TRAIN_FRAMES, m.VAL_FRAMES, m.STRIDE, m.GAP_MIN = (2, 11), (17, 26), 3, 5
m.EPOCHS, m.SEEDS, m.BATCH_SIZE, m.CONSTANT_LR_EPOCHS, m.WHITEN_CELLS = 2, (1, 2), 2, 1, 2000
tmp = Path(tempfile.mkdtemp())
m.RUNS_DIR, m.OUT_DIR = tmp / "runs", tmp / "v040"
NT = 30
train = {"Ra_1e6_Pr_1": 1e6, "Ra_1e7_Pr_1": 1e7, "Ra_1e8_Pr_1": 1e8}
m.TRAIN_RUNS, m.TEST_RUNS, m.EXCLUDED_RUNS = list(train), ["Ra_8.7e6_Pr_1"], {"Ra_2e8_Pr_1": "synthetic"}


def make_run(label, ra, set_name):
    """Synthetic run folder (as tests/test_v039.py)."""
    d = m.RUNS_DIR / label
    (d / "outputdir").mkdir(parents=True)
    (d / "bou.in").write_text(
        "NXM     NYM     NZM     NSST\n"
        f"{m.NZ}       {m.NY}      1       3\n"
        "TOUT    TFRAME  SAVE_3D\n1.0     1.0     6000.0\n"
        "ALX3   YLEN   ZLEN\n"
        f"1.0    {m.NY / m.NZ}   0.01\n"
        "RAYT    PRAT    RAYS    PRAS    FFscaleS\n"
        f"{ra:g}     1.0     1e7     1.0     0\n")
    shutil.copy(humid_src, d / "humid.in")
    (d / "setup.txt").write_text(f"set: {set_name}\n")
    (d / "postprocess.txt").write_text("synthetic\n")
    with h5py.File(d / "outputdir" / "cordin_info.h5", "w") as f:
        f["xc"] = np.arange(m.NZ + 1) / m.NZ
        f["xm"] = (np.arange(m.NZ) + 0.5) / m.NZ
        f["ym"] = (np.arange(m.NY) + 0.5) / m.NZ
    theta = rng.random((m.NZ, m.NY, NT)) + 0.01
    np.savez(d / f"{label}_fields_Q.npz", theta=theta, rel_q=rng.normal(size=(m.NZ, m.NY, NT)))
    np.savez(d / f"{label}_q.npz", q=rng.random((m.NZ, m.NY, NT)))
    np.savez_compressed(d / "Q_d_c.npz", Q_d=rng.normal(size=(m.NZ, m.NY, NT)), Q_c=rng.random((m.NZ, m.NY, NT)))


for label, ra in train.items():
    make_run(label, ra, "train")
make_run("Ra_8.7e6_Pr_1", 8.7e6, "test")

m.select_config("Q_raw")
r = m.load_run("Ra_1e7_Pr_1")
d = m.RUNS_DIR / "Ra_1e7_Pr_1"
used = np.concatenate([r["frames"]["train"], r["frames"]["val"]])
with np.load(d / "Ra_1e7_Pr_1_fields_Q.npz") as f:
    th = f["theta"][:, :, used]
with np.load(d / "Ra_1e7_Pr_1_q.npz") as f:
    qq = f["q"][:, :, used]
xm = (np.arange(m.NZ) + 0.5) / m.NZ
qs_ref = np.moveaxis(np.exp(3.0 * (th - 2.0 * xm[:, None, None])), -1, 0).astype(np.float32)
check(r["fields"].shape[-1] == 3 and np.array_equal(r["fields"][..., 2], qs_ref)
      and np.array_equal(r["fields"][..., 0], np.moveaxis(th, -1, 0).astype(np.float32))
      and np.array_equal(r["fields"][..., 1], np.moveaxis(qq, -1, 0).astype(np.float32)),
      "D: load_run: q_s = float32(exp(alpha (b - beta z))); b and q channels as v034's loader")

v40.main(["Q_raw", "1"])
rdir = m.OUT_DIR / "Q_raw"
cfg = json.loads((rdir / "config.json").read_text())
names = [l.name for l in tf.keras.models.load_model(rdir / "seed_1" / "model.keras", compile=False).layers]
check(cfg["version"] == "v040" and cfg["inputs"] == ["b", "q", "q_s"] and cfg["target"] == "Q"
      and cfg["whitening"] is None and cfg["q_s_definition"] == v40.Q_S_DEFINITION
      and "stencil_3x3" in names and "whiten" not in names,
      "D: Q_raw: config.json (no whitening, q_s_definition), saved model with the 3 x 3 first layer")

v40.main(["Q_wbqqs", "1"])
cdir = m.OUT_DIR / "Q_wbqqs"
with np.load(cdir / "normalization_constants.npz") as f:
    W1, xb1 = f["whiten_W"], f["whiten_xbar"]
    wc1 = [str(c) for c in f["whitened_channels"]]
cfg = json.loads((cdir / "config.json").read_text())
check(W1.shape == (3, 9, 9) and wc1 == ["b", "q", "q_s"] and not any(np.array_equal(W1[k], np.eye(9)) for k in range(3))
      and cfg["whitening"]["whitened_channels"] == ["b", "q", "q_s"] and cfg["q_s_definition"] == v40.Q_S_DEFINITION,
      "D: Q_wbqqs: whiten_W (3, 9, 9), all three whitened, config.json names them and q_s_definition")
v40.main(["Q_wbqqs", "2"])
with np.load(cdir / "normalization_constants.npz") as f:
    check(np.array_equal(f["whiten_W"], W1) and np.array_equal(f["whiten_xbar"], xb1),
          "D: second seed: the same whitening (loaded, not refitted)")
m.select_config("Q_wbqqs")
kref, bref = v39.whitening_weights({"W": W1, "xbar": xb1})
ok = True
for s_ in (1, 2):
    kern, bias = tf.keras.models.load_model(cdir / f"seed_{s_}" / "model.keras", compile=False).get_layer(
        "whiten").get_weights()
    ok = ok and kern.shape == (3, 3, 3, 27) and np.array_equal(kern, kref) and np.array_equal(bias, bref)
check(bool(ok), "D: both reloaded models' first layer = the stored transform")
check(expect_exit(v40.main, ["Q_wbqqs", "1"]), "D: existing seed not overwritten")
shutil.rmtree(tmp)

# ------------------------------------------------------------------ E. real data: q_s + rel_q = q
for k, v in saved.items():
    setattr(m, k, v)
m.NZ, m.NY = NZ0, NY0
m.select_config("Q_raw")
r = m.load_run("Ra_1e6_Pr_1")
paths = m.run_paths("Ra_1e6_Pr_1")
used = np.concatenate([r["frames"]["train"], r["frames"]["val"]])
with np.load(paths["fields"]) as f:
    rel = f["rel_q"][:, :, used]
with np.load(paths["q"]) as f:
    qq = f["q"][:, :, used]
qs = np.moveaxis(r["fields"][..., 2].astype(np.float64), 0, -1)
err = np.abs(qs + rel - qq)
bound = 2.0 ** -24 * np.abs(qs) + 1e-14 * np.abs(qq) + 1e-15     # float32 rounding of q_s, float64 sums
check(bool(np.all(err <= bound)), f"E: Ra_1e6_Pr_1, {used.size} frames: |q_s + rel_q - q| <= float32 rounding of q_s "
                                  f"(max {err.max():.2e}; q_s {qs.min():.3e} to {qs.max():.3e})")

print(f"\n{len(failures)} failure(s)")
sys.exit(1 if failures else 0)
