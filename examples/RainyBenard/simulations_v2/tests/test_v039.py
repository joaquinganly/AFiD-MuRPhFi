"""Tests of "v039 stencil CNN.py" (TensorFlow on the CPU; plain script, no pytest).

A. Settings: VERSION, OUT_DIR, CONFIGS (Q_c_wbq, Q_c_wb, Q_c_wq: inputs b, q; Q_c_wbqz: inputs b, q, z; target Q_c),
   WHITENED, WHITEN_CONFIGS; every training setting is still v034's; the wrappers are installed in the v034 module; a
   second import is refused.
B. fit_whitening on in-memory runs with smooth, ill-conditioned b and q: for each whitened channel W_k S_k W_k^T = I on
   the sampled patches (S_k their covariance) and xbar_k their mean; a raw channel gets W = I, xbar = 0; eigenvalues
   9 per whitened channel, descending; the b transform equals v034's own fit_whitening exactly (same cells);
   Q_c_wbqz's transforms equal Q_c_wbq's exactly (z has no patch).
C. Model, each configuration: the fixed float64 first layer gives W_k (x_k - xbar_k) for b and q at an interior cell
   and at both wall rows (ghost 2 wall - edge, periodic in y), and for Q_c_wbqz the centre value of z as output 18; it
   is not trainable; trainable parameters 6945 (as v034 Q_c_C3), 6977 for Q_c_wbqz; receptive field exactly 3 x 3 for
   b and q (periodic in y), the centre cell only for z.
D. main() end to end on synthetic run folders (Q_c_wq, one seed per call): normalization_constants.npz holds
   whiten_W (2, 9, 9) with W_b = I, whitened_channels ['q']; config.json names the whitened channels (and no centre
   channel); the second seed loads the identical whitening; the saved model reloads and its first layer equals the
   stored transform; a stored whitening of another configuration is refused; an existing seed is not overwritten.
   Q_c_wbqz: inputs b, q, z; whitened_channels ['b', 'q']; config.json names z as centre value only; the reloaded
   model's first layer equals the stored transform.
Q_c_wbs (b, s -> Q_c, s = q - q_s; added 2026-12-09) runs through A, B and C as the others (its field channels b,
q_minus_qs; the second synthetic field plays s).
Usage (from simulations_v2/): python tests/test_v039.py
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""          # exact-equality tests on the CPU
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
spec = importlib.util.spec_from_file_location("v039", SIM / "v039 stencil CNN.py")
v39 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v39)
m = v39.m
rng = np.random.default_rng(0)
failures = []
CONFIG_NAMES = ("Q_c_wbq", "Q_c_wb", "Q_c_wq", "Q_c_wbqz", "Q_c_wbs")
INPUTS_EXPECTED = {"Q_c_wbqz": ("b", "q", "z"), "Q_c_wbs": ("b", "q_minus_qs")}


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
check(m.VERSION == "v039" and m.OUT_DIR == SIM / "v039", "A: VERSION and OUT_DIR")
check(m.CONFIGS == {c: {"inputs": INPUTS_EXPECTED.get(c, ("b", "q")), "target": "Q_c"} for c in CONFIG_NAMES},
      "A: CONFIGS")
check(v39.WHITENED == {"Q_c_wbq": ("b", "q"), "Q_c_wb": ("b",), "Q_c_wq": ("q",), "Q_c_wbqz": ("b", "q"),
                       "Q_c_wbs": ("b", "q_minus_qs")}, "A: WHITENED")
check(m.WHITEN_CONFIGS == CONFIG_NAMES, "A: all five use the fixed first layer")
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
check(m.CHANNELS["b"]["source"] == ("fields", "theta") and m.CHANNELS["q"]["source"] == ("q", "q")
      and m.CHANNELS["z"]["source"] == "grid" and m.CHANNELS["z"]["wall"] == (0.0, 1.0),
      "A: b, q and z read as in v034 Q_c_C3 / Q_c_C1")
check(m.fit_whitening is v39.fit_whitening and m.load_whitening is v39.load_whitening
      and m.whitening_weights is v39.whitening_weights and m.select_config is v39.select_config
      and m.write_or_check_config_files is v39.write_or_check_config_files, "A: wrappers installed in the v034 module")
try:
    spec2 = importlib.util.spec_from_file_location("v039_again", SIM / "v039 stencil CNN.py")
    spec2.loader.exec_module(importlib.util.module_from_spec(spec2))
    check(False, "A: second import refused")
except RuntimeError:
    check(True, "A: second import refused")

# ------------------------------------------------------------------ B. fit_whitening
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
    f = np.stack([smooth(6) + 0.5, 0.3 * smooth(6) + 0.1 * rng.normal(size=(6, m.NZ, m.NY))], -1).astype(np.float32)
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
for name in CONFIG_NAMES:
    m.select_config(name)
    w = v39.fit_whitening(runs)
    fitted[name] = w
    ok = (w["W"].shape == (2, 9, 9) and w["xbar"].shape == (2, 9) and w["channels"] == v39.WHITENED[name]
          and w["eigenvalues"].shape == (9 * len(v39.WHITENED[name]),))
    for k, c in enumerate(m.field_channels()):
        if c in v39.WHITENED[name]:
            P = sampled_patches(k)
            ok = ok and np.allclose(w["W"][k] @ np.cov(P, rowvar=False) @ w["W"][k].T, np.eye(9), rtol=0, atol=1e-8)
            ok = ok and np.allclose(w["xbar"][k], P.mean(0), rtol=0, atol=1e-12)
        else:
            ok = ok and np.array_equal(w["W"][k], np.eye(9)) and np.array_equal(w["xbar"][k], np.zeros(9))
    ok = ok and bool(np.all(np.diff(w["eigenvalues"].reshape(-1, 9), axis=1) <= 0))
    check(bool(ok), f"B: {name}: W S W^T = I and xbar for {v39.WHITENED[name]}, identity for a raw channel, "
                    "eigenvalues descending")
check(all(np.array_equal(fitted["Q_c_wbqz"][k], fitted["Q_c_wbq"][k]) for k in ("W", "xbar", "eigenvalues")),
      "B: Q_c_wbqz's transforms equal Q_c_wbq's (z has no patch)")

# v034's own fit_whitening (its source, executed in the v034 module's namespace; v039 replaced the module attribute)
src = (SIM / "v034 stencil CNN.py").read_text()
ns = {}
exec(compile(src[src.index("def fit_whitening(runs):"):src.index("\ndef load_whitening(path):")],
             "v034 fit_whitening", "exec"), m.__dict__, ns)
m.select_config("Q_c_wbq")
ref_b = ns["fit_whitening"](runs)
w = v39.fit_whitening(runs)
check(np.array_equal(ref_b["W"], w["W"][0]) and np.array_equal(ref_b["xbar"], w["xbar"][0])
      and np.array_equal(ref_b["eigenvalues"], w["eigenvalues"][:9]),
      f"B: b transform identical to v034's fit_whitening (eigenvalue ratio {ref_b['eigenvalues'][0] / ref_b['eigenvalues'][-1]:.1e})")

# ------------------------------------------------------------------ C. model
norm = {"b": (0.5, 0.2), "q": (0.4, 0.3), "z": (0.5, 0.29), "q_minus_qs": (-0.02, 0.05)}
X3 = rng.normal(size=(1, m.NZ, m.NY, 3)).astype(np.float32)


def ghost(f, wb, wt):
    """(NZ, NY) -> (NZ + 2, NY + 2): ghost rows 2 wall - edge, periodic in y (StencilPad, independently)."""
    g = np.concatenate([2 * wb - f[:1], f, 2 * wt - f[-1:]], axis=0)
    return np.concatenate([g[:, -1:], g, g[:, :1]], axis=1)


for name in CONFIG_NAMES:
    m.select_config(name)
    nin = len(m.INPUTS)
    X = X3[..., :nin]
    w = v39.fit_whitening(runs)
    pad = m.padding_args(norm)
    model = m.build_stencil_cnn(pad, f"test_{name}", 42, whiten=w)
    ntrain = int(sum(np.prod(v.shape) for v in model.trainable_variables))
    want = 6977 if name == "Q_c_wbqz" else 6945
    check(ntrain == want, f"C: {name}: trainable parameters {ntrain} (expected {want})")
    wl = model.get_layer("whiten")
    check(not wl.trainable and wl.dtype == "float64" and len(wl.trainable_weights) == 0,
          f"C: {name}: first layer fixed and float64")
    out = np.asarray(tf.keras.Model(model.inputs, wl.output)(X, training=False))
    ok = out.shape == (1, m.NZ, m.NY, 18 + (nin - 2))
    for k in range(2):
        g = ghost(X[0, ..., k].astype(np.float64), pad["wall_bottom"][k], pad["wall_top"][k])
        for i0, j0 in ((5, 30), (0, 0), (m.NZ - 1, m.NY - 1)):
            p = np.array([g[1 + i0 + di, 1 + j0 + dj] for di in (-1, 0, 1) for dj in (-1, 0, 1)])
            ok = ok and np.allclose(out[0, i0, j0, 9 * k:9 * k + 9], w["W"][k] @ (p - w["xbar"][k]),
                                    rtol=1e-9, atol=1e-9)
    if nin == 3:
        ok = ok and np.allclose(out[0, ..., 18], X[0, ..., 2].astype(np.float64), rtol=0, atol=1e-12)
    check(bool(ok), f"C: {name}: outputs 9k..9k+8 = W_k (x_k - xbar_k) for b and q, interior and both wall rows"
                    + (", output 18 = z (centre)" if nin == 3 else ""))
    y0 = np.asarray(model(X, training=False))[0, ..., 0]
    ok = True
    for ch in range(nin):
        Xp = X.copy()
        Xp[0, 7, m.NY - 1, ch] += 1.0
        rows, cols = np.nonzero(np.asarray(model(Xp, training=False))[0, ..., 0] != y0)
        if ch < 2:
            ok = ok and rows.size > 0 and set(rows) <= {6, 7, 8} and set(cols) <= {m.NY - 2, m.NY - 1, 0}
        else:
            ok = ok and rows.size > 0 and set(rows) == {7} and set(cols) == {m.NY - 1}
    check(bool(ok), f"C: {name}: receptive field 3 x 3 for b and q, periodic in y"
                    + ("; centre cell only for z" if nin == 3 else ""))

# ------------------------------------------------------------------ D. main() end to end
humid_src = SIM / "runs" / "Ra_1e6_Pr_1" / "humid.in"
m.NZ, m.NY = 8, 16
m.TRAIN_FRAMES, m.VAL_FRAMES, m.STRIDE, m.GAP_MIN = (2, 11), (17, 26), 3, 5
m.EPOCHS, m.SEEDS, m.BATCH_SIZE, m.CONSTANT_LR_EPOCHS, m.WHITEN_CELLS = 2, (1, 2), 2, 1, 2000
tmp = Path(tempfile.mkdtemp())
m.RUNS_DIR, m.OUT_DIR = tmp / "runs", tmp / "v039"
NT = 30
train = {"Ra_1e6_Pr_1": 1e6, "Ra_1e7_Pr_1": 1e7, "Ra_1e8_Pr_1": 1e8}
m.TRAIN_RUNS, m.TEST_RUNS, m.EXCLUDED_RUNS = list(train), ["Ra_8.7e6_Pr_1"], {"Ra_2e8_Pr_1": "synthetic"}


def make_run(label, ra, set_name):
    """Synthetic run folder (as tests/test_v035_stencil_cnn.py)."""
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

v39.main(["Q_c_wq", "1"])
cdir = m.OUT_DIR / "Q_c_wq"
with np.load(cdir / "normalization_constants.npz") as f:
    W1, xb1 = f["whiten_W"], f["whiten_xbar"]
    wc1 = [str(c) for c in f["whitened_channels"]]
check(W1.shape == (2, 9, 9) and np.array_equal(W1[0], np.eye(9)) and np.array_equal(xb1[0], np.zeros(9))
      and not np.array_equal(W1[1], np.eye(9)) and wc1 == ["q"],
      "D: npz: whiten_W (2, 9, 9), b identity, q whitened, whitened_channels ['q']")
cfg = json.loads((cdir / "config.json").read_text())
check(cfg["version"] == "v039" and cfg["inputs"] == ["b", "q"] and cfg["target"] == "Q_c"
      and cfg["whitening"]["whitened_channels"] == ["q"]
      and "whitened for ['q']" in cfg["architecture"]["first_layer"]
      and "centre value" not in cfg["architecture"]["first_layer"] + cfg["whitening"]["construction"],
      "D: config.json names the whitened channels (no centre channel)")
v39.main(["Q_c_wq", "2"])
with np.load(cdir / "normalization_constants.npz") as f:
    check(np.array_equal(f["whiten_W"], W1) and np.array_equal(f["whiten_xbar"], xb1),
          "D: second seed: the same whitening (loaded, not refitted)")
summ = json.loads((cdir / "summary.json").read_text())
check(sorted(s["seed"] for s in summ) == [1, 2], "D: summary.json has both seeds")
kref, bref = v39.whitening_weights({"W": W1, "xbar": xb1})
ok = True
for s_ in (1, 2):
    mdl = tf.keras.models.load_model(cdir / f"seed_{s_}" / "model.keras", compile=False)
    kern, bias = mdl.get_layer("whiten").get_weights()
    ok = ok and np.array_equal(kern, kref) and np.array_equal(bias, bref)
check(bool(ok), "D: both reloaded models' first layer = the stored transform")

v39.main(["Q_c_wbqz", "1"])
zdir = m.OUT_DIR / "Q_c_wbqz"
with np.load(zdir / "normalization_constants.npz") as f:
    Wz, xbz = f["whiten_W"], f["whiten_xbar"]
    ok = (Wz.shape == (2, 9, 9) and [str(c) for c in f["whitened_channels"]] == ["b", "q"]
          and [str(c) for c in f["inputs"]] == ["b", "q", "z"])
cfgz = json.loads((zdir / "config.json").read_text())
ok = ok and cfgz["inputs"] == ["b", "q", "z"] and "centre value only (no patch) for ['z']" in cfgz["architecture"]["first_layer"]
m.select_config("Q_c_wbqz")
kz, bz = v39.whitening_weights({"W": Wz, "xbar": xbz})
kern, bias = tf.keras.models.load_model(zdir / "seed_1" / "model.keras", compile=False).get_layer("whiten").get_weights()
ok = ok and kern.shape == (3, 3, 3, 19) and np.array_equal(kern, kz) and np.array_equal(bias, bz)
check(bool(ok), "D: Q_c_wbqz: inputs b, q, z; b and q whitened; z centre only; reloaded first layer = stored transform")

m.select_config("Q_c_wbq")
check(expect_exit(v39.load_whitening, cdir / "normalization_constants.npz"),
      "D: a stored whitening of another configuration is refused")
check(expect_exit(v39.main, ["Q_c_wq", "1"]), "D: existing seed not overwritten")
shutil.rmtree(tmp)

print(f"\n{len(failures)} failure(s)")
sys.exit(1 if failures else 0)
