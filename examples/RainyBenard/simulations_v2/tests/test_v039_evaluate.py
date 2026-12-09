"""Tests of "v039 evaluate.py" (plain script, no pytest; CPU).

A. sums / metrics: p = y gives e = 0; p = 0 gives e = 1; p = c y gives e = |c - 1|; accumulating in two chunks equals
   one pass.
B. End to end on synthetic run folders in a temporary ROOT: tiny models trained with "v039 stencil CNN.py"
   (Q_c_wq, Q_c_wb, Q_c_wbq) and a raw-input baseline v034/Q_c_C3 (v034's own code path: no whitening, v034's
   write_or_check_config_files), 2 seeds each; then main():
   - per_run_errors.csv: one row per configuration, seed, run and set (train and val for the training runs, test for
     the test run);
   - e of one model recomputed independently (z-score from the stored constants, model call, sums) on a validation
     block and on the test run (both blocks);
   - (1/n_runs) sum_r e_r^2 over the validation blocks equals the Keras val_loss at the best epoch;
   - the best seed in summary.txt is the one with the lowest best_val_loss in summary.json;
   - v034_check: nan without the stored file, 0 against a file with the same values, 0.01 after a 1 % change;
   - fig_errors receives the four panels in order and the CSV values of every seed; the PNG exists;
   - a second call refuses to overwrite.
   Named configurations (added 2026-12-09): Q_c_wbqz (b, q, z -> Q_c) trained, then main(["Q_c_wbqz"]): one row per
   seed, run and set in v039/evaluation_Q_c_wbqz/per_run_errors.csv, no figure, e recomputed independently with z.
   Q_c_wbs (b, s -> Q_c) together with Q_c_wbq in one call: each gets its own field channels (s from rel_q, q from
   the q file); e recomputed independently for both.
Usage (from simulations_v2/): python tests/test_v039_evaluate.py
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
spec = importlib.util.spec_from_file_location("v039_evaluate", SIM / "v039 evaluate.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
V, T = E.V, E.T
rng = np.random.default_rng(3)
failures = []


def check(cond, msg):
    print(("ok    " if cond else "FAIL  ") + msg, flush=True)
    if not cond:
        failures.append(msg)


# ------------------------------------------------------------------ A. formulas
y = rng.normal(0.0, 1e-3, (4, 8, 16))
check(E.metrics(E.sums(y, y))["rel_rmse"] == 0.0, "A: p = y gives e = 0")
check(math.isclose(E.metrics(E.sums(np.zeros_like(y), y))["rel_rmse"], 1.0, rel_tol=1e-14), "A: p = 0 gives e = 1")
check(all(math.isclose(E.metrics(E.sums(c * y, y))["rel_rmse"], abs(c - 1.0), rel_tol=1e-12) for c in (0.3, 1.7)),
      "A: p = c y gives e = |c - 1|")
p = y + rng.normal(0.0, 1e-4, y.shape)
check(np.allclose(E.sums(p[:2], y[:2]) + E.sums(p[2:], y[2:]), E.sums(p, y), rtol=1e-12),
      "A: chunked accumulation equals one pass")

# ------------------------------------------------------------------ B. end to end
humid_src = SIM / "runs" / "Ra_1e6_Pr_1" / "humid.in"
T.NZ, T.NY = 8, 16
T.TRAIN_FRAMES, T.VAL_FRAMES, T.STRIDE, T.GAP_MIN = (2, 11), (17, 26), 3, 5
T.EPOCHS, T.SEEDS, T.BATCH_SIZE, T.CONSTANT_LR_EPOCHS, T.WHITEN_CELLS = 2, (1, 2), 2, 1, 2000
TR, VA = [2, 5, 8, 11], [17, 20, 23, 26]
tmp = Path(tempfile.mkdtemp())
E.ROOT = tmp
T.RUNS_DIR, T.OUT_DIR = tmp / "runs", tmp / "v039"
NT = 30
train = {"Ra_1e6_Pr_1": 1e6, "Ra_1e7_Pr_1": 1e7, "Ra_1e8_Pr_1": 1e8}
T.TRAIN_RUNS, T.TEST_RUNS, T.EXCLUDED_RUNS = list(train), ["Ra_8.7e6_Pr_1"], {"Ra_2e8_Pr_1": "synthetic"}
raw = {}


def make_run(label, ra, set_name):
    """Synthetic run folder (as tests/test_v035_stencil_cnn.py)."""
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
    q = rng.random((T.NZ, T.NY, NT))
    qc = rng.random((T.NZ, T.NY, NT))
    relq = rng.normal(size=(T.NZ, T.NY, NT))
    np.savez(d / f"{label}_fields_Q.npz", theta=theta, rel_q=relq)
    np.savez(d / f"{label}_q.npz", q=q)
    np.savez_compressed(d / "Q_d_c.npz", Q_d=rng.normal(size=(T.NZ, T.NY, NT)), Q_c=qc)
    raw[label] = {"b": theta, "q": q, "Q_c": qc, "q_minus_qs": relq,
                  "z": np.broadcast_to(((np.arange(T.NZ) + 0.5) / T.NZ)[:, None, None], (T.NZ, T.NY, NT))}


for label, ra in train.items():
    make_run(label, ra, "train")
make_run("Ra_8.7e6_Pr_1", 8.7e6, "test")

for name in ("Q_c_wq", "Q_c_wb", "Q_c_wbq"):
    V.main([name])
T.CONFIGS["Q_c_C3"] = {"inputs": ("b", "q"), "target": "Q_c"}          # baseline through v034's code path
_wc = T.write_or_check_config_files
T.write_or_check_config_files, T.VERSION, T.OUT_DIR = V._write_or_check, "v034", tmp / "v034"
T.main(["Q_c_C3"])
T.write_or_check_config_files, T.VERSION, T.OUT_DIR = _wc, "v039", tmp / "v039"
del T.CONFIGS["Q_c_C3"]
cfg_c3 = json.loads((tmp / "v034" / "Q_c_C3" / "config.json").read_text())
check(cfg_c3["version"] == "v034" and cfg_c3["whitening"] is None, "B: synthetic baseline trained without whitening")

captured = []
_fig = E.PF.fig_errors


def spy_fig(data, panels, path, **kw):
    captured.append((data, panels, path))
    return _fig(data, panels, path, **kw)


E.PF.fig_errors = spy_fig
E.main()
out = tmp / "v039" / "evaluation"
with open(out / "per_run_errors.csv") as f:
    rows = list(csv.DictReader(f))
keys = sorted((r["config"], r["seed"], r["run"], r["set"]) for r in rows)
expected = sorted((c, str(s), run, st) for c in ("Q_c_C3", "Q_c_wq", "Q_c_wb", "Q_c_wbq") for s in (1, 2)
                  for run, sts in list((l, ("train", "val")) for l in train) + [("Ra_8.7e6_Pr_1", ("test",))]
                  for st in sts)
check(keys == expected and len(rows) == 56, f"B: CSV has one row per configuration, seed, run and set ({len(rows)})")


def e_independent(config, version, seed, run, frames):
    d = tmp / version / config
    with np.load(d / "normalization_constants.npz") as z:
        mu, sd = dict(zip(z["inputs"], z["input_mean"])), dict(zip(z["inputs"], z["input_std"]))
        tm, ts = float(z["target_mean"]), float(z["target_std"])
        inputs = [str(c) for c in z["inputs"]]
    X = np.stack([np.moveaxis((raw[run][c][:, :, frames] - mu[c]) / sd[c], -1, 0) for c in inputs], -1)
    mdl = tf.keras.models.load_model(d / f"seed_{seed}" / "model.keras", compile=False)
    p = np.asarray(mdl(X.astype(np.float32), training=False))[..., 0].astype(np.float64) * ts + tm
    yy = np.moveaxis(raw[run]["Q_c"][:, :, frames], -1, 0)
    return math.sqrt(np.sum((p - yy) ** 2) / np.sum(yy ** 2))


csv_e = {(r["config"], r["seed"], r["run"], r["set"]): float(r["rel_rmse"]) for r in rows}
ok = True
for config, version in (("Q_c_wbq", "v039"), ("Q_c_C3", "v034")):
    a = e_independent(config, version, 2, "Ra_1e7_Pr_1", VA)
    b = e_independent(config, version, 2, "Ra_8.7e6_Pr_1", TR + VA)
    ok = ok and math.isclose(a, csv_e[(config, "2", "Ra_1e7_Pr_1", "val")], rel_tol=1e-5) \
        and math.isclose(b, csv_e[(config, "2", "Ra_8.7e6_Pr_1", "test")], rel_tol=1e-5)
check(ok, "B: e recomputed independently (validation block; test run, both blocks) for Q_c_wbq and Q_c_C3")

ok, worst = True, 0.0
for config, version in (("Q_c_C3", "v034"), ("Q_c_wq", "v039"), ("Q_c_wb", "v039"), ("Q_c_wbq", "v039")):
    summ = {s["seed"]: s for s in json.loads((tmp / version / config / "summary.json").read_text())}
    for s in (1, 2):
        rec = np.mean([float(r["rel_mse"]) for r in rows if r["config"] == config and r["seed"] == str(s)
                       and r["set"] == "val"])
        hist = json.loads((tmp / version / config / f"seed_{s}" / "history.json").read_text())
        ker = hist["val_loss"][summ[s]["best_epoch"] - 1]
        worst = max(worst, abs(rec - ker) / ker)
check(worst < 1e-4, f"B: (1/n) sum_r e_r^2 on the validation blocks = Keras val_loss at the best epoch "
                    f"(largest relative difference {worst:.1e})")

text = (out / "summary.txt").read_text().splitlines()
k = next(i for i, line in enumerate(text) if line.startswith("2. Best seed"))
best_txt = {line.split()[0]: int(line.split()[1]) for line in text[k + 2:k + 6]}
best_ref = {}
for config, version in (("Q_c_C3", "v034"), ("Q_c_wq", "v039"), ("Q_c_wb", "v039"), ("Q_c_wbq", "v039")):
    summ = json.loads((tmp / version / config / "summary.json").read_text())
    best_ref[config] = min(summ, key=lambda s: s["best_val_loss"])["seed"]
check(best_txt == best_ref, f"B: best seed = lowest best_val_loss of training {best_ref}")

recs = [{"config": r["config"], "seed": int(r["seed"]), "run": r["run"], "set": r["set"],
         "rel_rmse": float(r["rel_rmse"])} for r in rows]
d0 = E.v034_check(recs)
stored_dir = tmp / "v034" / "evaluation"
stored_dir.mkdir()
stored = [dict(r) for r in rows if r["config"] == "Q_c_C3"]
with open(stored_dir / "per_run_errors.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["config", "seed", "run", "set", "rel_rmse"])
    w.writeheader()
    for r in stored:
        w.writerow({k_: r[k_] for k_ in ("config", "seed", "run", "set", "rel_rmse")})
d1 = E.v034_check(recs)
stored[0]["rel_rmse"] = repr(float(stored[0]["rel_rmse"]) * 1.01)
with open(stored_dir / "per_run_errors.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["config", "seed", "run", "set", "rel_rmse"])
    w.writeheader()
    for r in stored:
        w.writerow({k_: r[k_] for k_ in ("config", "seed", "run", "set", "rel_rmse")})
d2 = E.v034_check(recs)
check(math.isnan(d0[0]) and d0[1] == 0 and d1 == (0.0, 14) and math.isclose(d2[0], 0.01 / 1.01, rel_tol=1e-9),
      f"B: v034_check: nan without the file, 0 for equal values, 1 % change found ({d0}, {d1}, {d2[0]:.4e})")

ok = len(captured) == 1 and captured[0][1] == E.PANELS and captured[0][2] == out / "Qc_whitening_errors.png"
data = captured[0][0] if captured else {}
for c, _ in E.PANELS:
    for st in ("train", "val", "test"):
        for run, v in data.get(c, {}).get(st, {}).items():
            ok = ok and v["e"] == [csv_e[(c, str(s), run, st)] for s in (1, 2)]
check(ok and set(data) == {c for c, _ in E.PANELS}, "B: fig_errors gets the four panels in order and every seed's e")
check((out / "Qc_whitening_errors.png").is_file() and (out / "Qc_whitening_errors.png").stat().st_size > 10_000,
      "B: Qc_whitening_errors.png written")
try:
    E.main()
    check(False, "B: second call refuses to overwrite")
except SystemExit:
    check(True, "B: second call refuses to overwrite")

V.main(["Q_c_wbqz"])
E.main(["Q_c_wbqz"])
zout = tmp / "v039" / "evaluation_Q_c_wbqz"
with open(zout / "per_run_errors.csv") as f:
    zrows = list(csv.DictReader(f))
ze = {(r["seed"], r["run"], r["set"]): float(r["rel_rmse"]) for r in zrows}
a = e_independent("Q_c_wbqz", "v039", 2, "Ra_1e7_Pr_1", VA)
b = e_independent("Q_c_wbqz", "v039", 2, "Ra_8.7e6_Pr_1", TR + VA)
check(len(zrows) == 14 and {r["config"] for r in zrows} == {"Q_c_wbqz"} and len(captured) == 1
      and not any(zout.glob("*.png")) and math.isclose(a, ze[("2", "Ra_1e7_Pr_1", "val")], rel_tol=1e-5)
      and math.isclose(b, ze[("2", "Ra_8.7e6_Pr_1", "test")], rel_tol=1e-5),
      "B: named configuration Q_c_wbqz: own folder, 14 rows, no figure, e recomputed independently with z")

V.main(["Q_c_wbs"])
E.main(["Q_c_wbs", "Q_c_wbq"])
sout = tmp / "v039" / "evaluation_Q_c_wbs_Q_c_wbq"
with open(sout / "per_run_errors.csv") as f:
    srows = list(csv.DictReader(f))
se = {(r["config"], r["seed"], r["run"], r["set"]): float(r["rel_rmse"]) for r in srows}
ok = len(srows) == 28
for config in ("Q_c_wbs", "Q_c_wbq"):
    a = e_independent(config, "v039", 1, "Ra_1e8_Pr_1", VA)
    b = e_independent(config, "v039", 1, "Ra_8.7e6_Pr_1", TR + VA)
    ok = ok and math.isclose(a, se[(config, "1", "Ra_1e8_Pr_1", "val")], rel_tol=1e-5) \
        and math.isclose(b, se[(config, "1", "Ra_8.7e6_Pr_1", "test")], rel_tol=1e-5)
check(ok, "B: Q_c_wbs (b, s) and Q_c_wbq (b, q) in one call: each its own field channels; e recomputed independently")
shutil.rmtree(tmp)

print(f"\n{len(failures)} failure(s)")
sys.exit(1 if failures else 0)
