"""Tests of "v041 stencil CNN.py" (TensorFlow on the CPU; plain script, no pytest).

A. Settings: VERSION, OUT_DIR, CONFIGS (Q_raw, Q_wb, Q_wbq, Q_wbqqs: inputs b, q, q_s, log10_Ra; target Q); v039's
   WHITENED as v040's; CENTRE_CHANNELS z, log10_Ra; field, patch and centre channels; needed_kinds; wrappers; v034's
   training settings unchanged; a second import is refused.
B. Whitening: fit_whitening with log10_Ra among the inputs gives exactly the transforms of the same configuration
   without it (v040), on in-memory runs.
C. Model, each configuration: trainable parameters (Q_raw 7521, the others 7265); Q_raw a trainable 3 x 3 layer over
   the 4 channels; the whitened ones a fixed float64 layer with 28 outputs: 0..26 = W_k (x_k - xbar_k) for b, q, q_s
   (interior and both wall rows), 27 = the centre value of log10 Ra; receptive field 3 x 3 for b, q, q_s, and for
   log10 Ra 3 x 3 (Q_raw) or the centre cell only (whitened).
D. Data and main() on synthetic run folders: load_run gives the fields b, q, q_s and the parameter log10 Ra; the batch
   generator's X holds b, q, q_s, log10 Ra in that order; main(): config.json lists the four inputs, their
   normalisation and q_s_definition; Q_raw: 3 x 3 kernel (3, 3, 4, 32); Q_wbqqs: whiten_W (3, 9, 9), the reloaded first
   layer (3, 3, 4, 28) equals the stored transform with the log10 Ra centre pass-through.
Usage (from simulations_v2/): python tests/test_v041.py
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
spec = importlib.util.spec_from_file_location("v041", SIM / "v041 stencil CNN.py")
v41 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v41)
v40, v39, m = v41.v40, v41.v39, v41.m
rng = np.random.default_rng(0)
failures = []
NAMES = ("Q_raw", "Q_wb", "Q_wbq", "Q_wbqqs")
INPUTS = ("b", "q", "q_s", "log10_Ra")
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
check(m.VERSION == "v041" and m.OUT_DIR == SIM / "v041", "A: VERSION and OUT_DIR")
check(m.CONFIGS == {c: {"inputs": INPUTS, "target": "Q"} for c in NAMES}, "A: CONFIGS (log10_Ra appended)")
check(v39.WHITENED == WHITENED and v40.WHITENED == WHITENED and m.WHITEN_CONFIGS == ("Q_wb", "Q_wbq", "Q_wbqqs"),
      "A: WHITENED, WHITEN_CONFIGS as v040")
check(v39.CENTRE_CHANNELS == ("z", "log10_Ra"), "A: CENTRE_CHANNELS z, log10_Ra")
m.select_config("Q_wbqqs")
check(m.field_channels() == ["b", "q", "q_s"] and v39.patch_channels() == ["b", "q", "q_s"]
      and v39.centre_channels() == ["log10_Ra"] and m.needed_kinds() == ["fields", "q", "qdc"],
      "A: field and patch channels b, q, q_s; centre channel log10_Ra; needed_kinds fields, q, qdc")
check(m._modified_by == "v041" and m.load_run is v40.load_run and m.needed_kinds is v40.needed_kinds
      and m.write_or_check_config_files is v40.write_or_check_config_files and m.fit_whitening is v39.fit_whitening
      and m.whitening_weights is v39.whitening_weights, "A: v040 and v039 wrappers installed")
v034_settings = {
    "SEEDS": (42, 43, 44), "TRAIN_FRAMES": (25, 750), "VAL_FRAMES": (811, 1000), "STRIDE": 3, "GAP_MIN": 60,
    "RUN_WEIGHTING": True, "STENCIL_FILTERS": 32, "POINTWISE_FILTERS": (64, 64), "ACTIVATION": "relu",
    "BATCH_SIZE": 2, "EPOCHS": 150, "LEARNING_RATE": 1e-3, "CLIPNORM": 1.0,
    "LR_PLATEAU": {"factor": 0.5, "patience": 5, "min_lr": 1e-7}, "EARLY_STOP_PATIENCE": 12,
    "CONSTANT_LR_EPOCHS": 50, "WHITEN_CELLS": 250_000, "WHITEN_SEED": 42, "USE_TF32": False, "NZ": 128, "NY": 2048,
    "TRAIN_RUNS": ["Ra_1e6_Pr_1", "Ra_5e6_Pr_1", "Ra_7.5e6_Pr_1", "Ra_1e7_Pr_1",
                   "Ra_1.75e7_Pr_1", "Ra_2.5e7_Pr_1", "Ra_5e7_Pr_1", "Ra_1e8_Pr_1"],
    "TEST_RUNS": ["Ra_8.7e6_Pr_1", "Ra_1.5e8_Pr_1"],
}
check(all(getattr(m, k) == v for k, v in v034_settings.items()), "A: v034 training settings unchanged")
try:
    spec2 = importlib.util.spec_from_file_location("v041_again", SIM / "v041 stencil CNN.py")
    spec2.loader.exec_module(importlib.util.module_from_spec(spec2))
    check(False, "A: second import refused")
except RuntimeError:
    check(True, "A: second import refused")

# ------------------------------------------------------------------ B. whitening with and without log10_Ra
NZ0, NY0 = m.NZ, m.NY
m.NZ, m.NY, m.WHITEN_CELLS = 16, 64, 3000
runs = []
for label in ("A", "B"):
    f = np.cumsum(rng.normal(size=(6, m.NZ, m.NY, 3)), axis=2) * 0.1 + 0.05 * rng.normal(size=(6, m.NZ, m.NY, 3))
    runs.append({"label": label, "fields": f.astype(np.float32), "parts": {"train": slice(0, 4), "val": slice(4, 6)}})
fitted, ok = {}, True
for name in WHITENED:
    m.select_config(name)
    w41 = v39.fit_whitening(runs)
    m.INPUTS = ("b", "q", "q_s")
    try:
        w40 = v39.fit_whitening(runs)
    finally:
        m.select_config(name)
    fitted[name] = w41
    ok = ok and w41["channels"] == w40["channels"] == WHITENED[name] and all(
        np.array_equal(w41[k], w40[k]) for k in ("W", "xbar", "eigenvalues")) and w41["W"].shape == (3, 9, 9)
check(bool(ok), "B: per-channel transforms identical with and without log10_Ra (shape (3, 9, 9))")

# ------------------------------------------------------------------ C. model
norm = {"b": (0.5, 0.2), "q": (0.4, 0.3), "q_s": (1.0, 0.25), "log10_Ra": (7.1, 0.58)}
X = rng.normal(size=(1, m.NZ, m.NY, 4)).astype(np.float32)
X[..., 3] = 0.37                                  # the log10 Ra map is constant over a run


def ghost(f, wb, wt):
    """(NZ, NY) -> (NZ + 2, NY + 2): ghost rows 2 wall - edge, periodic in y (StencilPad, independently)."""
    g = np.concatenate([2 * wb - f[:1], f, 2 * wt - f[-1:]], axis=0)
    return np.concatenate([g[:, -1:], g, g[:, :1]], axis=1)


for name in NAMES:
    m.select_config(name)
    w = fitted.get(name)
    pad = m.padding_args(norm)
    model = m.build_stencil_cnn(pad, f"test_{name}", 42, whiten=w)
    ntrain = int(sum(np.prod(v.shape) for v in model.trainable_variables))
    expected = 7521 if w is None else 7265
    check(ntrain == expected, f"C: {name}: trainable parameters {ntrain} (expected {expected})")
    names = [l.name for l in model.layers]
    if w is None:
        kern = model.get_layer("stencil_3x3").get_weights()[0]
        check(kern.shape == (3, 3, 4, 32) and "whiten" not in names, f"C: {name}: trainable 3 x 3 layer over 4 channels")
    else:
        wl = model.get_layer("whiten")
        out = np.asarray(tf.keras.Model(model.inputs, wl.output)(X, training=False))
        ok = out.shape == (1, m.NZ, m.NY, 28) and not wl.trainable and wl.dtype == "float64"
        for k in range(3):
            g = ghost(X[0, ..., k].astype(np.float64), pad["wall_bottom"][k], pad["wall_top"][k])
            for i0, j0 in ((5, 30), (0, 0), (m.NZ - 1, m.NY - 1)):
                p = np.array([g[1 + i0 + di, 1 + j0 + dj] for di in (-1, 0, 1) for dj in (-1, 0, 1)])
                ok = ok and np.allclose(out[0, i0, j0, 9 * k:9 * k + 9], w["W"][k] @ (p - w["xbar"][k]),
                                        rtol=1e-9, atol=1e-9)
        ok = ok and np.allclose(out[0, ..., 27], X[0, ..., 3], rtol=0, atol=1e-6)
        check(bool(ok), f"C: {name}: fixed float64 layer, outputs 0..26 = W_k (x_k - xbar_k), 27 = log10 Ra centre")
    y0 = np.asarray(model(X, training=False))[0, ..., 0]
    ok = True
    for ch in range(4):
        Xp = X.copy()
        Xp[0, 7, m.NY - 1, ch] += 1.0
        rows, cols = np.nonzero(np.asarray(model(Xp, training=False))[0, ..., 0] != y0)
        if ch == 3 and w is not None:
            ok = ok and rows.size > 0 and set(rows) == {7} and set(cols) == {m.NY - 1}
        else:
            ok = ok and rows.size > 0 and set(rows) <= {6, 7, 8} and set(cols) <= {m.NY - 2, m.NY - 1, 0}
    check(bool(ok), f"C: {name}: receptive field 3 x 3 for b, q, q_s; log10 Ra "
                    + ("3 x 3" if w is None else "centre cell only"))

# ------------------------------------------------------------------ D. data and main() end to end
humid_src = SIM / "runs" / "Ra_1e6_Pr_1" / "humid.in"
m.NZ, m.NY = 8, 16
m.TRAIN_FRAMES, m.VAL_FRAMES, m.STRIDE, m.GAP_MIN = (2, 11), (17, 26), 3, 5
m.EPOCHS, m.SEEDS, m.BATCH_SIZE, m.CONSTANT_LR_EPOCHS, m.WHITEN_CELLS = 2, (1, 2), 2, 1, 2000
tmp = Path(tempfile.mkdtemp())
m.RUNS_DIR, m.OUT_DIR = tmp / "runs", tmp / "v041"
NT = 30
train = {"Ra_1e6_Pr_1": 1e6, "Ra_1e7_Pr_1": 1e7, "Ra_1e8_Pr_1": 1e8}
m.TRAIN_RUNS, m.TEST_RUNS, m.EXCLUDED_RUNS = list(train), ["Ra_8.7e6_Pr_1"], {"Ra_2e8_Pr_1": "synthetic"}


def make_run(label, ra, set_name):
    """Synthetic run folder (as tests/test_v040.py)."""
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
    np.savez(d / f"{label}_fields_Q.npz", theta=rng.random((m.NZ, m.NY, NT)) + 0.01,
             rel_q=rng.normal(size=(m.NZ, m.NY, NT)))
    np.savez(d / f"{label}_q.npz", q=rng.random((m.NZ, m.NY, NT)))
    np.savez_compressed(d / "Q_d_c.npz", Q_d=rng.normal(size=(m.NZ, m.NY, NT)), Q_c=rng.random((m.NZ, m.NY, NT)))


for label, ra in train.items():
    make_run(label, ra, "train")
make_run("Ra_8.7e6_Pr_1", 8.7e6, "test")

m.select_config("Q_wbqqs")
r = m.load_run("Ra_1e7_Pr_1")
check(r["fields"].shape[-1] == 3 and math.isclose(r["params"]["log10_Ra"], 7.0, rel_tol=0, abs_tol=1e-12),
      "D: load_run: fields b, q, q_s; parameter log10 Ra = 7")
nrm = m.fit_input_norm([r])
m.apply_input_norm(r, nrm)
gen = m.RunSnapshots([r], "train", (0.0, 1.0), 2, False, 0)
Xb = np.asarray(gen[0][0])
check(Xb.shape == (2, m.NZ, m.NY, 4) and np.array_equal(Xb[..., :3], r["fields"][0:2])
      and np.allclose(Xb[..., 3], r["params_norm"]["log10_Ra"], rtol=0, atol=0),
      "D: generator X = b, q, q_s (normalised fields) then the log10 Ra map, in INPUTS order")

v41.main(["Q_raw", "1"])
rdir = m.OUT_DIR / "Q_raw"
cfg = json.loads((rdir / "config.json").read_text())
kern = tf.keras.models.load_model(rdir / "seed_1" / "model.keras", compile=False).get_layer("stencil_3x3").get_weights()[0]
check(cfg["version"] == "v041" and cfg["inputs"] == list(INPUTS) and set(cfg["input_norm"]) == set(INPUTS)
      and cfg["whitening"] is None and cfg["q_s_definition"] == v40.Q_S_DEFINITION and kern.shape == (3, 3, 4, 32),
      "D: Q_raw: config.json (four inputs and their normalisation, no whitening, q_s_definition); kernel (3, 3, 4, 32)")

v41.main(["Q_wbqqs", "1"])
cdir = m.OUT_DIR / "Q_wbqqs"
cfg = json.loads((cdir / "config.json").read_text())
with np.load(cdir / "normalization_constants.npz") as f:
    W1, xb1 = f["whiten_W"], f["whiten_xbar"]
    wc1 = [str(c) for c in f["whitened_channels"]]
m.select_config("Q_wbqqs")
kref, bref = v39.whitening_weights({"W": W1, "xbar": xb1})
kern, bias = tf.keras.models.load_model(cdir / "seed_1" / "model.keras", compile=False).get_layer("whiten").get_weights()
check(W1.shape == (3, 9, 9) and wc1 == ["b", "q", "q_s"] and cfg["inputs"] == list(INPUTS)
      and "log10_Ra" in cfg["architecture"]["first_layer"] and cfg["q_s_definition"] == v40.Q_S_DEFINITION
      and kern.shape == (3, 3, 4, 28) and np.array_equal(kern, kref) and np.array_equal(bias, bref)
      and kern[1, 1, 3, 27] == 1.0 and float(np.abs(kern[:, :, 3, :]).sum()) == 1.0,
      "D: Q_wbqqs: whiten_W (3, 9, 9); reloaded first layer (3, 3, 4, 28) = stored transform + log10 Ra centre")
check(expect_exit(v41.main, ["Q_wbqqs", "1"]), "D: existing seed not overwritten")
shutil.rmtree(tmp)

print(f"\n{len(failures)} failure(s)")
sys.exit(1 if failures else 0)
