"""v039 - evaluation of (b, q) -> Q_c with whitened 3 x 3 patches against the raw-input baseline v034 Q_c_C3
(agreed with the user 2026-12-09; changelog.txt).

Models [model output]: v034 Q_c_C3 (raw b, raw q; the baseline: v039 imports v034's training code unchanged, so the
  two differ only in the fixed whitening layer), v039 Q_c_wq (q whitened), Q_c_wb (b whitened), Q_c_wbq (both); every
  seed. Data [DNS]: the 8 training runs (training block, frames 25..748, and validation block, frames 811..1000, every
  3rd frame, separately) and the 2 test runs (both blocks together), as v034 evaluate.py.
Per model, seed, run and set [model vs DNS]:
  e = sqrt(sum_i (Q^_c,i - Q_c,i)^2 / sum_i Q_c,i^2), i = grid cell of the set's frames: relative RMS error;
      e = 0 for a perfect prediction, e = 1 for predicting 0 (the metric of v034 evaluate.py and of figure C01b).
Best seed of each configuration: the lowest validation loss of training (summary.json), not the lowest test error,
  so that the test runs play no part in the choice.
Checks: (1) the validation loss recomputed from the saved models, (1/8) sum_r e_r^2 over the validation blocks of the
  training runs, against the Keras history at the best epoch (the run weights sigma^2 / mean(Q_c^2) make the loss this
  mean; v034 stencil CNN.py, run_weights); (2) the recomputed v034 Q_c_C3 errors against
  v034/evaluation/per_run_errors.csv.
Output: simulations_v2/v039/evaluation/ (refuses to overwrite): per_run_errors.csv, summary.txt and
  Qc_whitening_errors.png (one row of 4 panels, drawn by fig_errors of diagnostics/presentation_figures.py, the
  function that drew C01b: e of each seed per run against log10 Ra; training block, validation block, test runs;
  dotted e = 1).
Added 2026-12-09: with configuration names as arguments, only those v039 configurations are evaluated (e.g. Q_c_wbqz:
  b, q, z -> Q_c), into simulations_v2/v039/evaluation_<names>/ (per_run_errors.csv and summary.txt; no figure).
  Each run is loaded once per set of field channels (e.g. b, q or b, q - q_s), so models with different file inputs
  can be evaluated together.
Usage : python "v039 evaluate.py" [v039 config ...]   (from simulations_v2/, inside the Docker container)
"""
import csv
import gc
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR                          # folder holding v034/ and v039/ (tests point it elsewhere)
V = sys.modules.get("v039")
if V is None:
    _spec = importlib.util.spec_from_file_location("v039", SCRIPT_DIR / "v039 stencil CNN.py")
    V = importlib.util.module_from_spec(_spec)
    sys.modules["v039"] = V
    _spec.loader.exec_module(V)
T = V.m                                    # the v034 module as modified by v039 (loader, generator, StencilPad)
_pf_spec = importlib.util.spec_from_file_location("presentation_figures",
                                                  SCRIPT_DIR / "diagnostics" / "presentation_figures.py")
PF = importlib.util.module_from_spec(_pf_spec)
_pf_spec.loader.exec_module(PF)

BATCH = 8
MODELS = (("v034", "Q_c_C3"), ("v039", "Q_c_wq"), ("v039", "Q_c_wb"), ("v039", "Q_c_wbq"))
PANELS = (("Q_c_C3", r"$(b,\,q)\to Q_c$, raw"), ("Q_c_wq", r"$(b,\,q)\to Q_c$, $q$ whitened"),
          ("Q_c_wb", r"$(b,\,q)\to Q_c$, $b$ whitened"), ("Q_c_wbq", r"$(b,\,q)\to Q_c$, $b$ and $q$ whitened"))
INPUTS = ("b", "q")                        # of v034 Q_c_C3; a v039 configuration's own inputs from its CONFIGS entry
TARGET = "Q_c"


# ============================================================
# 1. Formulas (tested in tests/test_v039_evaluate.py)
# ============================================================

def sums(p, y):
    """(sum (p - y)^2, sum y^2); float64."""
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return np.array([np.sum((p - y) ** 2), np.sum(y ** 2)])


def metrics(acc):
    """e^2 and e from accumulated sums."""
    rel_mse = acc[0] / acc[1]
    return {"rel_mse": rel_mse, "rel_rmse": math.sqrt(rel_mse)}


# ============================================================
# 2. Models and runs
# ============================================================

def select(version, name):
    """Inputs and target of a model in the loader (v034 Q_c_C3 has the inputs and target of v039 Q_c_wbq)."""
    T.select_config(name if version == "v039" else "Q_c_wbq")


def load_setup(version, name):
    """Configuration, normalisation, models and summaries of one trained configuration."""
    d = ROOT / version / name
    if not (d / "summary.json").is_file():
        sys.exit(f"{d}/summary.json missing")
    cfg = json.loads((d / "config.json").read_text())
    inputs = tuple(T.CONFIGS[name]["inputs"]) if version == "v039" else INPUTS
    if tuple(cfg["inputs"]) != inputs or cfg["target"] != TARGET or cfg["train_runs"] != T.TRAIN_RUNS \
            or cfg["blocks"] != {"train_frames": list(T.TRAIN_FRAMES), "val_frames": list(T.VAL_FRAMES),
                                 "stride": T.STRIDE, "gap_min": T.GAP_MIN}:
        sys.exit(f"{d}/config.json does not match the expected inputs, target, runs or blocks")
    with np.load(d / "normalization_constants.npz") as f:
        input_norm = {str(c): (float(mu), float(sd)) for c, mu, sd in zip(f["inputs"], f["input_mean"], f["input_std"])}
        target_norm = (float(f["target_mean"]), float(f["target_std"]))
    if not (T._same(json.loads(json.dumps(input_norm)), cfg["input_norm"]) and T._same(list(target_norm), cfg["target_norm"])):
        sys.exit(f"{d}: normalization_constants.npz differs from config.json")
    summary = {s["seed"]: s for s in json.loads((d / "summary.json").read_text())}
    seeds = sorted(summary)
    models = {s: tf.keras.models.load_model(d / f"seed_{s}" / "model.keras", compile=False) for s in seeds}
    hist = {s: json.loads((d / f"seed_{s}" / "history.json").read_text()) for s in seeds}
    return {"version": version, "name": name, "input_norm": input_norm, "target_norm": target_norm,
            "summary": summary, "seeds": seeds, "models": models, "hist": hist}


def evaluate_run(label, setups):
    """Every model on one run: list of records (one per model, seed and set)."""
    sets = {"train": ["train"], "val": ["val"]} if label in T.TRAIN_RUNS else {"test": ["train", "val"]}
    bases, recs = {}, []
    for su in setups:
        select(su["version"], su["name"])         # z, if an input, is built per batch from xm by the generator
        key = tuple(T.field_channels())
        if key not in bases:                      # raw field channels of this model (INPUTS order) and the target Q_c
            bases[key] = T.load_run(label)
        base = bases[key]
        run = dict(base, fields=base["fields"].copy())
        T.apply_input_norm(run, su["input_norm"])
        mean, std = su["target_norm"]
        for st, parts in sets.items():
            acc = {s: np.zeros(2) for s in su["seeds"]}
            for part in parts:
                gen = T.RunSnapshots([run], part, su["target_norm"], BATCH, shuffle=False, seed=0)
                t0 = run["parts"][part].start
                for i in range(len(gen)):
                    X, _ = gen[i]
                    y = run["y"][t0 + i * BATCH: t0 + i * BATCH + len(X)]
                    for s, model in su["models"].items():
                        p = np.asarray(model.predict_on_batch(X))[..., 0].astype(np.float64) * std + mean
                        acc[s] += sums(p, y)
            for s, a in acc.items():
                recs.append({"version": su["version"], "config": su["name"], "seed": s, "run": label, "set": st,
                             "ra": base["ra"], **metrics(a)})
        del run
        gc.collect()
    print(f"  {label:<15} done", flush=True)
    del bases, base
    gc.collect()
    return recs


# ============================================================
# 3. Checks, best seeds, summary and figure
# ============================================================

def loss_checks(setups, records):
    """(config, seed, recomputed (1/n) sum_r e_r^2 over the validation blocks, Keras val_loss at the best epoch)."""
    out = []
    for su in setups:
        for s in su["seeds"]:
            v = [r["rel_mse"] for r in records if r["config"] == su["name"] and r["seed"] == s and r["set"] == "val"]
            b = su["summary"][s]["best_epoch"]
            out.append((su["name"], s, float(np.mean(v)), su["hist"][s]["val_loss"][b - 1]))
    return out


def v034_check(records):
    """Largest relative difference between the recomputed v034 Q_c_C3 errors and v034/evaluation/per_run_errors.csv
    (nan if that file is absent or no Q_c_C3 record is given), and the number of rows compared."""
    path = ROOT / "v034" / "evaluation" / "per_run_errors.csv"
    if not path.is_file():
        return float("nan"), 0
    with open(path) as f:
        stored = {(r["seed"], r["run"], r["set"]): float(r["rel_rmse"]) for r in csv.DictReader(f)
                  if r["config"] == "Q_c_C3"}
    d = [abs(r["rel_rmse"] - stored[k]) / stored[k] for r in records if r["config"] == "Q_c_C3"
         for k in [(str(r["seed"]), r["run"], r["set"])] if k in stored]
    return (max(d) if d else float("nan")), len(d)


def best_seeds(setups):
    """{config: seed with the lowest best validation loss of training (summary.json)}."""
    return {su["name"]: min(su["seeds"], key=lambda s: su["summary"][s]["best_val_loss"]) for su in setups}


def errors_by_run(records, configs, seeds):
    """{config: {set: {run: {"ra": Ra, "e": [e per seed]}}}} (the data format of presentation_figures.fig_errors)."""
    out = {}
    for c in configs:
        out[c] = {}
        for st, runs in (("train", T.TRAIN_RUNS), ("val", T.TRAIN_RUNS), ("test", T.TEST_RUNS)):
            out[c][st] = {}
            for run in runs:
                rec = {r["seed"]: r for r in records if r["config"] == c and r["run"] == run and r["set"] == st}
                if sorted(rec) != sorted(seeds[c]):
                    raise ValueError(f"{c} {run} {st}: seeds {sorted(rec)}, expected {sorted(seeds[c])}")
                out[c][st][run] = {"ra": rec[seeds[c][0]]["ra"], "e": [rec[s]["rel_rmse"] for s in seeds[c]]}
    return out


def summary_text(records, setups, checks, v034_diff, best):
    configs = [su["name"] for su in setups]
    models = ", ".join(su["version"] + " " + su["name"] for su in setups)
    L = [f"v039 evaluation of {models} (Q_c).",
         "e = sqrt(sum_i (Q^_c,i - Q_c,i)^2 / sum_i Q_c,i^2), i = grid cell of the set's frames [model vs DNS];",
         "e = 0: perfect prediction, e = 1: predicting 0. Sets: training block (train) and validation block (val) of",
         "the training runs; test runs: both blocks (test).", "",
         "1. Checks",
         f"   v034 Q_c_C3 recomputed vs v034/evaluation/per_run_errors.csv: largest relative difference "
         f"{v034_diff[0]:.2e} over {v034_diff[1]} rows",
         "   validation loss (1/8) sum_r e_r^2 recomputed vs Keras history at the best epoch:"]
    for n, s, a, b in checks:
        L.append(f"   {n:<8} seed {s}: {a:.4e} vs {b:.4e} (relative difference {abs(a - b) / b:.1e})")
    L += ["", "2. Best seed per configuration (lowest validation loss of training; the test runs play no part):",
          f"   {'config':<8} {'seed':>4} {'val loss':>10}   e on the test runs"]
    for su in setups:
        s = best[su["name"]]
        e = {r["run"]: r["rel_rmse"] for r in records if r["config"] == su["name"] and r["seed"] == s and r["set"] == "test"}
        L.append(f"   {su['name']:<8} {s:>4} {su['summary'][s]['best_val_loss']:>10.4e}   "
                 + "   ".join(f"{run}: {e[run]:.4f}" for run in T.TEST_RUNS))
    L += ["", "3. e per run and set: mean over the seeds [min, max]"]
    L.append(f"   {'run':<15} {'set':<5} " + " ".join(f"{n:>30}" for n in configs))
    for run in T.TRAIN_RUNS + T.TEST_RUNS:
        for st in ("train", "val", "test"):
            cells = []
            for n in configs:
                v = [r["rel_rmse"] for r in records if r["config"] == n and r["run"] == run and r["set"] == st]
                cells.append(f"{np.mean(v):.4f} [{min(v):.4f}, {max(v):.4f}]".rjust(30) if v else " " * 30)
            if any(c.strip() for c in cells):
                L.append(f"   {run:<15} {st:<5} " + " ".join(cells))
    return "\n".join(L) + "\n"


def main(argv=None):
    t0 = time.time()
    names = list(sys.argv[1:] if argv is None else argv)
    unknown = [n for n in names if n not in T.CONFIGS]
    if unknown:
        sys.exit(f"unknown v039 configurations {unknown}; choose from {list(T.CONFIGS)}")
    models = tuple(("v039", n) for n in names) if names else MODELS
    out = ROOT / "v039" / ("evaluation_" + "_".join(names) if names else "evaluation")
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} exists and is not empty; refusing to overwrite.")
    T.configure_gpu()                                          # TF32 off (v034 USE_TF32 = False)
    setups = [load_setup(v, n) for v, n in models]
    print("models: " + ", ".join(f"{s['version']} {s['name']} seeds {s['seeds']}" for s in setups), flush=True)
    records = []
    for label in T.TRAIN_RUNS + T.TEST_RUNS:
        records += evaluate_run(label, setups)
    checks = loss_checks(setups, records)
    best = best_seeds(setups)
    out.mkdir(parents=True, exist_ok=True)
    keys = ["version", "config", "seed", "run", "set", "ra", "rel_mse", "rel_rmse"]
    with open(out / "per_run_errors.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in records:
            w.writerow({k: r[k] for k in keys})
    text = summary_text(records, setups, checks, v034_check(records), best)
    (out / "summary.txt").write_text(text)
    print("\n" + text)
    if not names:
        E = errors_by_run(records, [c for c, _ in PANELS], {su["name"]: su["seeds"] for su in setups})
        PF.fig_errors(E, PANELS, out / "Qc_whitening_errors.png")
    print(f"Elapsed: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
