"""Tests of diagnostics/v040_q_analysis.py (TensorFlow on the CPU; plain script, no pytest).

A. Inputs: model_inputs(read_frames(...)) equals, bit for bit, the X of the training pipeline (v041 load_run,
   fit_input_norm, apply_input_norm, RunSnapshots) for v041 Q_wbqqs (b, q, q_s, log10 Ra) on a synthetic run; for the
   channels of v035 Q_a, q_minus_qs equals the stored rel_q.
B. Exact stand-ins (Keras models computing the exact Q = kappa Lap b + (gamma/tau) max(q - q_s, 0), or max(s, 0), from
   their normalised inputs with the training padding) on synthetic runs whose Q_d, Q_c follow the same formulas:
   per cell Jt_b = L, Jt_b|| = L - (dz^2/kappa) alpha q_s (gamma/tau) H(s) at the centre, J_q = (gamma/tau) H(s) and
   J_q_s = -(gamma/tau) H(s) at the centre (0 elsewhere), J_s likewise for the Q_a channels; r_Ra = 1; operator
   coefficients c_20, c_02, c_22 = 1, 1, -2/3 on dry cells; kink: bin mean of the centre slope = (gamma/tau) x the
   fraction of s > 0 in the bin.
C. The parts through main() with in-memory stand-ins and synthetic stored references: eval (e < 1e-4 and |beta| < 1e-4
   for the exact model, e = 1 and beta = beta_0 for Q^ = 0), jac, dns (e < 1e-4), the stored-value checks against
   files built from the outputs (differences 0), figs (every figure written), and refusal to overwrite.
   Added 2026-12-18: figs with names saves only those (the others untouched); Q_kink slope rows with y limits
   KINK_YLIM, the Q row free; no dagger in the Q_test_errors_bar tick labels; no legend title in Q_errors_by_run;
   an existing or unknown figure name, and names after another part, are refused.
Usage (from simulations_v2/): python tests/test_v040_q_analysis.py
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

SIM = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("v040_q_analysis", SIM / "diagnostics" / "v040_q_analysis.py")
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)
T, QK, pp = A.T, A.QK, A.pp
rng = np.random.default_rng(1)
failures = []


def check(cond, msg):
    print(("ok    " if cond else "FAIL  ") + msg, flush=True)
    if not cond:
        failures.append(msg)


# ------------------------------------------------------------------ synthetic runs
T.NZ, T.NY = 8, 16
T.TRAIN_FRAMES, T.VAL_FRAMES, T.STRIDE, T.GAP_MIN = (2, 11), (17, 26), 3, 5
tmp = Path(tempfile.mkdtemp())
T.RUNS_DIR = tmp / "runs"
TRAIN = ["Ra_1e6_Pr_1", "Ra_1e7_Pr_1", "Ra_1e8_Pr_1"]
TEST = ["Ra_8.7e6_Pr_1", "Ra_1.5e8_Pr_1"]
T.TRAIN_RUNS, T.TEST_RUNS, T.EXCLUDED_RUNS = list(TRAIN), list(TEST), {"Ra_2e8_Pr_1": "synthetic"}
RA = 1e7                                           # one Ra for every synthetic run (the stand-ins without Ra use it)
KAPPA = RA ** -0.5
NT = 30
DZ = 1.0 / T.NZ
h = pp.read_humid(SIM / "runs" / "Ra_1e6_Pr_1" / "humid.in")
GT, ALPHA, BETA = h["gamma"] / h["tau"], h["alpha"], h["beta"]
XM = (np.arange(T.NZ) + 0.5) / T.NZ


def lap_pad(b):
    """5-point Laplacian with StencilPad's ghosts (2 wall - edge in z, periodic in y), b (NZ, NY, nt)."""
    g = np.concatenate([2 * T.B_WALL[0] - b[:1], b, 2 * T.B_WALL[1] - b[-1:]], axis=0)
    g = np.concatenate([g[:, -1:], g, g[:, :1]], axis=1)
    return (g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4 * g[1:-1, 1:-1]) / DZ ** 2


def make_run(label, set_name):
    d = T.RUNS_DIR / label
    (d / "outputdir").mkdir(parents=True)
    (d / "bou.in").write_text(
        "NXM     NYM     NZM     NSST\n"
        f"{T.NZ}       {T.NY}      1       3\n"
        "TOUT    TFRAME  SAVE_3D\n1.0     1.0     6000.0\n"
        "ALX3   YLEN   ZLEN\n"
        f"1.0    {T.NY / T.NZ}   0.01\n"
        "RAYT    PRAT    RAYS    PRAS    FFscaleS\n"
        f"{RA:g}     1.0     1e7     1.0     0\n")
    shutil.copy(SIM / "runs" / "Ra_1e6_Pr_1" / "humid.in", d / "humid.in")
    (d / "setup.txt").write_text(f"set: {set_name}\n")
    (d / "postprocess.txt").write_text("synthetic\n")
    with h5py.File(d / "outputdir" / "cordin_info.h5", "w") as f:
        f["xc"] = np.arange(T.NZ + 1) / T.NZ
        f["xm"] = XM
        f["ym"] = (np.arange(T.NY) + 0.5) / T.NZ
    theta = rng.random((T.NZ, T.NY, NT)) * 0.9 + 0.05
    q = rng.random((T.NZ, T.NY, NT)) * 1.5
    qs = np.exp(ALPHA * (theta - BETA * XM[:, None, None]))
    s = q - qs
    np.savez(d / f"{label}_fields_Q.npz", theta=theta, rel_q=s)
    np.savez(d / f"{label}_q.npz", q=q)
    np.savez_compressed(d / "Q_d_c.npz", Q_d=KAPPA * lap_pad(theta), Q_c=GT * np.maximum(s, 0.0))


for label in TRAIN:
    make_run(label, "train")
for label in TEST:
    make_run(label, "test")
print(f"wet fraction of the synthetic data: {float(np.mean(np.load(T.RUNS_DIR / TRAIN[0] / 'Q_d_c.npz')['Q_c'] > 0)):.2f}")

# ------------------------------------------------------------------ A. inputs equal the training pipeline's
T.select_config("Q_wbqqs")
r = T.load_run(TRAIN[1])
norm = T.fit_input_norm([r])
T.apply_input_norm(r, norm)
Xg = np.asarray(T.RunSnapshots([r], "train", (0.0, 1.0), 2, False, 0)[0][0])
run = A.read_frames(TRAIN[1], r["frames"]["train"][:2], ["b", "q", "q_s"])
Xm = A.model_inputs({"inputs": tuple(T.INPUTS), "input_norm": norm}, run)
check(Xm.shape == Xg.shape == (2, T.NZ, T.NY, 4) and np.array_equal(Xm, Xg),
      "A: model_inputs = training pipeline X (b, q, q_s, log10 Ra), bit for bit")
run2 = A.read_frames(TRAIN[1], [3, 5], ["q_minus_qs"])
with np.load(T.RUNS_DIR / TRAIN[1] / f"{TRAIN[1]}_fields_Q.npz") as f:
    rel = np.moveaxis(f["rel_q"][:, :, [3, 5]], -1, 0).astype(np.float32)
check(np.array_equal(run2["fields"]["q_minus_qs"], rel) and np.array_equal(run2["s"], rel),
      "A: q_minus_qs channel and DNS s = stored rel_q")

# ------------------------------------------------------------------ exact stand-ins
L3 = np.array([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])


class ExactQ(tf.keras.layers.Layer):
    def __init__(self, inputs, input_norm, target_norm, zero=False, **kw):
        super().__init__(dtype="float64", **kw)
        self.inp, self.nrm, self.zero = list(inputs), dict(input_norm), zero
        self.my, self.sy = target_norm
        self.kernel = tf.constant(L3[:, :, None, None], tf.float64)

    def raw(self, x, c, centre=True):
        k = self.inp.index(c)
        m, s = self.nrm[c]
        v = x[..., k:k + 1]
        return m + s * (v[:, 1:-1, 1:-1] if centre else v)

    def call(self, x):
        x = tf.cast(x, tf.float64)
        lap = tf.nn.conv2d(self.raw(x, "b", False), self.kernel, 1, "VALID") / DZ ** 2
        kappa = tf.pow(tf.constant(10.0, tf.float64), -0.5 * self.raw(x, "log10_Ra")) if "log10_Ra" in self.inp else KAPPA
        s = self.raw(x, "q_minus_qs") if "q_minus_qs" in self.inp else self.raw(x, "q") - self.raw(x, "q_s")
        q = kappa * lap + GT * tf.maximum(s, tf.constant(0.0, tf.float64))
        if self.zero:
            q = 0.0 * q
        return tf.cast((q - self.my) / self.sy, tf.float32)


def stand_in(key, inputs, seeds=(42,), zero=False, bvl=1e-3):
    T.INPUTS = tuple(inputs)
    input_norm = {c: (float(0.3 + 0.1 * k), float(0.5 + 0.2 * k)) for k, c in enumerate(inputs)}
    target_norm = (0.0, 1.0) if zero else (0.02, 0.7)
    inp = tf.keras.layers.Input((T.NZ, T.NY, len(inputs)))
    x = T.StencilPad(**T.padding_args(input_norm), dtype="float64", name="stencil_pad")(inp)
    out = ExactQ(inputs, input_norm, target_norm, zero=zero, name="exact_q")(x)
    model = tf.keras.Model(inp, out, name=key.replace("/", "_"))
    v, n = key.split("/")
    summ = {s: {"seed": s, "best_val_loss": bvl, "epochs_run": 3, "best_epoch": 2} for s in seeds}
    hist = {s: {"loss": [0.3, 0.2, 0.1], "val_loss": [0.4, 0.2, 0.3], "lr": [1e-3] * 3} for s in seeds}
    return {"key": key, "version": v, "name": n, "inputs": tuple(inputs), "input_norm": input_norm,
            "target_norm": target_norm, "seeds": list(seeds), "summary": summ, "models": {s: model for s in seeds},
            "hist": hist}


IN40, IN41 = ("b", "q", "q_s"), ("b", "q", "q_s", "log10_Ra")
setups = [stand_in(f"v040/{n}", IN40, bvl=(0.01 if n == "Q_wb" else 0.02)) for n in A.NAMES]
setups += [stand_in(f"v041/{n}", IN41, bvl=(0.005 if n == "Q_wb" else 0.02)) for n in A.NAMES]
setups[2] = stand_in("v040/Q_wbq", IN40, zero=True, bvl=0.02)        # Q^ = 0 stand-in
qa = stand_in("v035/Q_a", ("b", "q_minus_qs", "log10_Ra"), seeds=(42, 43, 44))
T.select_config("Q_raw")

# ------------------------------------------------------------------ B. per-cell Jacobians and kink
data, rows, cols = A.jac_data(A.field_chans(setups + [qa]))
ok = {"b": True, "p": True, "q": True, "qs": True, "s": True}
for label, run in data.items():
    s_c = run["c_s"]
    clear = np.abs(s_c) > 1e-5
    H = (s_c > 0).astype(float)
    qs_c = run["qs_patch"][:, 4]
    f = DZ ** 2 / run["kappa"]
    for su in (setups[1], setups[5], qa):
        P = QK.patches(A.model_inputs(su, run), rows, cols)
        yn, g = QK.predict_and_grad(QK.patch_model(su["models"][42]), P)
        sc = np.array([su["target_norm"][1] / su["input_norm"][c][1] for c in su["inputs"]])[None, :, None]
        q = A.per_cell(su, g * sc, run, run["qs_patch"], run["c_qd"])
        e_c = np.zeros(9)
        e_c[4] = 1.0
        ok["b"] &= bool(np.allclose(q["Jb"], A.L9, rtol=0, atol=2e-3))
        if "Jp" in q:
            ex = A.L9[None] - (f * ALPHA * qs_c * GT * H)[:, None] * e_c[None]
            ok["p"] &= bool(np.allclose(q["Jp"][clear], ex[clear], rtol=0, atol=2e-3 * np.abs(ex).max()))
            ok["qs"] &= bool(np.allclose(q["Jqs"][clear], (-GT * H)[clear, None] * e_c, rtol=0, atol=1e-3))
            ok["q"] &= bool(np.allclose(q["J2"][clear], (GT * H)[clear, None] * e_c, rtol=0, atol=1e-3))
        else:
            ok["s"] &= bool(np.allclose(q["J2"][clear], (GT * H)[clear, None] * e_c, rtol=0, atol=1e-3))
check(ok["b"], "B: Jt_b = L in every cell (v040, v041, Q_a stand-ins)")
check(ok["p"], "B: Jt_b|| = L - (dz^2/kappa) alpha q_s (gamma/tau) H(s) at the centre")
check(ok["q"] and ok["qs"], "B: J_q = (gamma/tau) H(s), J_q_s = -(gamma/tau) H(s), at the centre only")
check(ok["s"], "B: J_s = (gamma/tau) H(s) at the centre only (Q_a channels)")
S = np.concatenate([run["c_s"] for run in data.values()])
wet = np.concatenate([run["c_qc"] for run in data.values()]) > 0
edges = np.linspace(-float(np.percentile(S[wet], 99)), float(np.percentile(S[wet], 99)), A.N_BINS + 1)
stats, kn, ks = A.jac_model(setups[5], 42, data, rows, cols, edges)
dry = stats[("train", "dry")]
coef = [dry["JpT"][1][A.TEMPLATE_ORDER.index(ab)] / A.OPS[ab][0] for ab in ((2, 0), (0, 2), (2, 2))]
check(np.allclose(coef, [1.0, 1.0, -2.0 / 3.0], rtol=0, atol=2e-3) and np.allclose(
      [A.OPS[ab][1] for ab in ((2, 0), (0, 2), (2, 2))], [1.0, 1.0, -2.0 / 3.0], rtol=0, atol=1e-12),
      f"B: operator coefficients on dry cells {np.round(coef, 4)} (exact 1, 1, -2/3)")
check(abs(stats[("train", "all")]["r_ra"] - 1.0) < 1e-3 and all(abs(stats[(l, "dry")]["r_ra"] - 1.0) < 1e-3
                                                                 for l in TRAIN), "B: r_Ra = 1 (pooled and per run)")
n_pos, fr = A.bin_sums(S, {"pos": (S > 0).astype(float)}, edges)
jc = np.where(kn > 0, ks["jc"] / np.maximum(kn, 1), np.nan)
expect = np.where(n_pos > 0, GT * fr["pos"] / np.maximum(n_pos, 1), np.nan)
check(np.array_equal(kn, n_pos) and np.allclose(jc[kn > 0], expect[kn > 0], rtol=0, atol=1e-3),
      "B: kink: bin mean of the centre slope = (gamma/tau) x fraction of s > 0")
del data

# ------------------------------------------------------------------ C. parts through main()
A.ROOT = tmp
A.OUT_DIR = tmp / "v040" / "analysis"
A.REF = {k: tmp / "ref" / Path(v).name for k, v in A.REF.items()}
(tmp / "ref").mkdir()
A.load_all = lambda with_qa=True: (setups, qa if with_qa else None)
for su in setups:
    d = tmp / su["version"] / su["name"]
    (d / "seed_42").mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps([su["summary"][42]]))
    (d / "seed_42" / "history.json").write_text(json.dumps(su["hist"][42]))
with open(A.REF["errors"], "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["model", "seed", "run", "set", "ra", "e_all", "e_wet", "e_dry", "beta"])
    w.writeheader()
    for m in ("Q_a", "sum"):
        for s in (42, 43, 44):
            for l in TRAIN + TEST:
                for st in (("train", "val") if l in TRAIN else ("test",)):
                    w.writerow({"model": m, "seed": s, "run": l, "set": st, "ra": RA, "e_all": 0.1 + 0.01 * s % 3,
                                "e_wet": 0.2, "e_dry": 0.3, "beta": 0.0})

check(A.main(["eval"]) == 0, "C: part eval runs")
recs = list(csv.DictReader(open(A.OUT_DIR / "per_run_errors.csv")))
ex = [r for r in recs if r["model"] == "v041/Q_wb"]
zr = [r for r in recs if r["model"] == "v040/Q_wbq"]
check(len(ex) == 2 * len(TRAIN) + len(TEST) and all(float(r[f"e_{c}"]) < 1e-4 for r in ex for c in A.CLASSES)
      and all(abs(float(r["beta"])) < 1e-4 for r in ex), "C: eval: exact stand-in e < 1e-4 (all, wet, dry), |beta| < 1e-4")
check(all(abs(float(r[f"e_{c}"]) - 1.0) < 1e-12 for r in zr for c in A.CLASSES)
      and all(abs(float(r["beta"]) - float(r["beta_zero"])) < 1e-12 for r in zr), "C: eval: Q^ = 0 gives e = 1, beta = beta_0")
check("v035/Q_a" in {r["model"] for r in recs} and "recomputed vs stored" in (A.OUT_DIR / "summary_eval.txt").read_text(),
      "C: eval: Q_a seed 42 recomputed and compared with the stored file")

check(A.main(["jac"]) == 0, "C: part jac runs (stored references absent: checks skipped)")
with np.load(A.OUT_DIR / "jacobian.npz") as jz:
    ref = {}
    for k in jz.files:
        t, rest = k.split("__", 1)
        if t == "v035_Q_a":
            k2 = "Q_a__" + rest.replace("__J2", "__Js").replace("__r_ra", "__r_rho")
            ref[k2] = jz[k]
            ref[k2.replace("Q_a__", "sum__", 1)] = jz[k]
    for c in A.CLASSES:
        ref[f"exact__0__train__{c}__Jb"] = np.tile(A.L9, (3, 1))
    np.savez(A.REF["jac"], **ref)
st = {}
with np.load(A.OUT_DIR / "jacobian.npz") as jz:
    for l in TRAIN:
        for c in A.CLASSES:
            st[(l, c)] = {q: jz[f"v035_Q_a__42__{l}__{c}__{q}"] for q in ("JbT", "Jb", "J2", "Jr")}
            st[(l, c)]["n"] = int(jz[f"v035_Q_a__42__{l}__{c}__n"])
msg = A.stored_jac_check(st, A.REF["jac"])
check("JbT 0.0e+00" in msg and "J2 0.0e+00" in msg and "cell counts differ" not in msg, f"C: stored_jac_check: {msg[-70:]}")
with np.load(A.OUT_DIR / "kink.npz") as kz:
    np.savez(A.REF["kink"], edges=kz["edges"], **{f"bin__{nm}__Q_c_C4__{s}": kz[f"bin__{nm}__v035_Q_a__{s}"]
                                                 for nm in ("jc", "js") for s in (42, 43, 44)})

check(A.main(["dns"]) == 0, "C: part dns runs")
with np.load(A.OUT_DIR / "dns.npz") as dz:
    e = [math.sqrt(dz[f"{l}__v041_Q_wb__sse"].sum() / dz[f"{l}__v041_Q_wb__sy2"].sum()) for l in TEST]
    best = [str(x) for x in dz["best"]]
    refd = {}
    for l in TEST:
        for k in ("dm", "dm_c", "prof", "frames"):
            refd[f"{l}__{k}"] = dz[f"{l}__{k}"]
        for t in ("Q_a", "sum"):
            for s in (42, 43, 44):
                for k in ("dm", "prof"):
                    refd[f"{l}__{t}__{s}__{k}"] = dz[f"{l}__v041_Q_wb__{k}"]
            refd[f"{l}__{t}__joint"] = dz[f"{l}__v041_Q_wb__joint"]
            for w in ("t_star", "t_quiet"):
                refd[f"{l}__{t}__snap_{w}"] = dz[f"{l}__v041_Q_wb__snap_{w}"]
    np.savez(A.REF["dns"], **refd)
check(max(e) < 1e-4 and best == ["v040/Q_wb", "v041/Q_wb"], f"C: dns: exact stand-in e {max(e):.1e}; best {best}")

rc = A.main(["figs"])
written = [n for n in A.PART_OUT["figs"] if (A.OUT_DIR / n).is_file()]
check(len(written) == len(A.PART_OUT["figs"]), f"C: figs: {len(written)} of {len(A.PART_OUT['figs'])} figures written "
      f"(layout issues on synthetic data: {A.ISSUES})")
caught = {}
_save = A.save


def capture(fig, name, dpi=200):
    if A.SAVE_ONLY is None or name in A.SAVE_ONLY:
        caught[name] = {"ylim": [ax.get_ylim() for ax in fig.axes],
                        "xticks": [t_.get_text() for t_ in fig.axes[0].get_xticklabels()],
                        "legend_title": [lg.get_title().get_text() for lg in fig.legends]}
    _save(fig, name, dpi)


A.save = capture
others = {n: (A.OUT_DIR / n).stat().st_mtime_ns for n in A.PART_OUT["figs"] if n != "Q_kink.png"}
(A.OUT_DIR / "Q_kink.png").rename(tmp / "Q_kink_old.png")
for n in ("Q_test_errors_bar.png", "Q_errors_by_run.png"):
    (A.OUT_DIR / n).rename(tmp / n)
    del others[n]
A.main(["figs", "Q_kink", "Q_test_errors_bar", "Q_errors_by_run"])
A.save = _save
check(sorted(caught) == ["Q_errors_by_run", "Q_kink", "Q_test_errors_bar"]
      and all((A.OUT_DIR / f"{n}.png").is_file() for n in caught)
      and all((A.OUT_DIR / n).stat().st_mtime_ns == m for n, m in others.items()),
      "C: figs with names: only the named figures saved, the others untouched")
yl = caught["Q_kink"]["ylim"]
check(all(tuple(yl[k]) == A.KINK_YLIM for k in (0, 1, 2, 3)) and tuple(yl[4]) != A.KINK_YLIM,
      f"C: Q_kink: slope rows (axes 0-3) y limits {A.KINK_YLIM}, Q row free ({tuple(round(v, 3) for v in yl[4])})")
check(not any("dagger" in s for s in caught["Q_test_errors_bar"]["xticks"]) and len(caught["Q_test_errors_bar"]["xticks"]) == 10,
      "C: Q_test_errors_bar: no dagger in the 10 tick labels")
check(caught["Q_errors_by_run"]["legend_title"] == [""], "C: Q_errors_by_run: no legend title")
for args in (["figs", "Q_kink"], ["figs", "Q_nonexistent"], ["eval", "Q_kink"]):
    try:
        A.main(args)
        check(False, f"C: {args} refused")
    except SystemExit:
        check(True, f"C: {args} refused")
try:
    A.main(["eval"])
    check(False, "C: second eval refused")
except SystemExit:
    check(True, "C: second eval refused (outputs exist)")
shutil.rmtree(tmp)

print(f"\n{len(failures)} failure(s)")
sys.exit(1 if failures else 0)
