"""v038 - evaluation of the two extra Q_d configurations against v034 Q_d_a and a single-kappa reference
(agreed with the user 2026-12-01; changelog.txt).

Models [model output]: v038 Q_d_noRa (b -> Q_d), v038 Q_d_RaPr (b, log10 Ra, Pr -> Q_d), and the baseline v034
  Q_d_a (b, log10 Ra -> Q_d); every seed. Data [DNS]: the 8 training runs (training block, frames 25..748, and
  validation block, frames 811..1000, every 3rd frame, separately) and the 2 test runs (both blocks together).
Per model, seed, run and set [model vs DNS]:
  e      = sqrt(sum_i (Q^_i - Q_i)^2 / sum_i Q_i^2), Q = Q_d, i = grid cell: relative RMS error; 0 perfect, 1 = predicting zero.
  kappa^ = sum_i Q^_i psi_i / sum_i psi_i^2, psi = Q_d / kappa = Lap b [DNS]: the least-squares amplitude of the
           prediction along the exact Laplacian, i.e. the diffusivity the network applies on average over the
           cells. kappa^ / kappa = 1 for the exact operator.
Single-kappa reference [no network]: Q^ = c Lap b with the same c in every run. Then Q^ - Q = (c - kappa_r) Lap b,
  so e_r = |c / kappa_r - 1| exactly and kappa^ = c; the training loss (1/8) sum_r e_r^2 is smallest for
  c* = sum_r kappa_r^(-1) / sum_r kappa_r^(-2) over the 8 training runs (set its derivative in c to zero).
  A model without Ra information that beats it on a run uses information about kappa contained in the b field.
Checks: the validation loss recomputed from the saved v038 models (mean over the training runs of e^2 on the
  validation block) against the Keras history at the best epoch; the recomputed v034 Q_d_a errors against
  v034/evaluation/per_run_errors.csv.
Output: simulations_v2/v038/evaluation/ (refuses to overwrite): summary.txt, per_run_errors.csv, Qd_kappa.png.
Usage : python "v038 evaluate.py"   (from simulations_v2/, inside the Docker container)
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
V = sys.modules.get("v038")
if V is None:
    _spec = importlib.util.spec_from_file_location("v038", SCRIPT_DIR / "v038 stencil CNN.py")
    V = importlib.util.module_from_spec(_spec)
    sys.modules["v038"] = V
    _spec.loader.exec_module(V)
T = V.m                                   # the v034 module as modified by v038 (loader, generator, StencilPad)

BATCH = 8
MODELS = (("v038", "Q_d_noRa"), ("v038", "Q_d_RaPr"), ("v034", "Q_d_a"))
INPUTS = {"Q_d_noRa": ("b",), "Q_d_RaPr": ("b", "log10_Ra", "Pr"), "Q_d_a": ("b", "log10_Ra")}
TEX = {"Q_d_noRa": r"$b\to Q_d$", "Q_d_RaPr": r"$(b,\log_{10}\mathrm{Ra},\mathrm{Pr})\to Q_d$",
       "Q_d_a": r"$(b,\log_{10}\mathrm{Ra})\to Q_d$"}
STYLE = {"Q_d_noRa": ("o", "tab:blue", 7), "Q_d_RaPr": ("s", "tab:orange", 9), "Q_d_a": ("D", "tab:green", 5)}


# ============================================================
# 1. Formulas (tested in tests/test_v038_evaluate.py)
# ============================================================

def single_kappa(kappas):
    """c* = sum kappa^-1 / sum kappa^-2: minimises (1/n) sum (c / kappa_r - 1)^2."""
    k = np.asarray(kappas, dtype=np.float64)
    return float(np.sum(1.0 / k) / np.sum(1.0 / k ** 2))


def sums(p, y, kappa):
    """(sum (p - y)^2, sum y^2, sum p psi, sum psi^2) with psi = y / kappa; float64."""
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    psi = y / kappa
    return np.array([np.sum((p - y) ** 2), np.sum(y ** 2), np.sum(p * psi), np.sum(psi ** 2)])


def metrics(acc, kappa):
    """e, e^2 and kappa^ / kappa from accumulated sums."""
    rel_mse = acc[0] / acc[1]
    kappa_hat = acc[2] / acc[3]
    return {"rel_mse": rel_mse, "rel_rmse": math.sqrt(rel_mse), "kappa_hat": kappa_hat,
            "kappa_ratio": kappa_hat / kappa}


# ============================================================
# 2. Models and runs
# ============================================================

def load_setup(version, name):
    """Configuration, normalisation, models and histories of one trained configuration; None if absent."""
    d = SCRIPT_DIR / version / name
    if not (d / "summary.json").is_file():
        return None
    cfg = json.loads((d / "config.json").read_text())
    if tuple(cfg["inputs"]) != INPUTS[name] or cfg["target"] != "Q_d" or cfg["train_runs"] != T.TRAIN_RUNS \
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
    return {"version": version, "name": name, "cfg": cfg, "input_norm": input_norm, "target_norm": target_norm,
            "summary": summary, "seeds": seeds, "models": models, "hist": hist}


def evaluate_run(label, setups):
    """Every model on one run: list of records (one per model, seed and set)."""
    T.select_config("Q_d_noRa")                   # loader: raw b and target Q_d (params include log10_Ra and Pr)
    base = T.load_run(label)
    kappa = base["kappa"]
    sets = {"train": ["train"], "val": ["val"]} if label in T.TRAIN_RUNS else {"test": ["train", "val"]}
    recs = []
    for su in setups:
        T.select_config(su["name"])
        run = dict(base, fields=base["fields"].copy(), params=dict(base["params"]))
        T.apply_input_norm(run, su["input_norm"])
        mean, std = su["target_norm"]
        for st, parts in sets.items():
            acc = {s: np.zeros(4) for s in su["seeds"]}
            for part in parts:
                gen = T.RunSnapshots([run], part, su["target_norm"], BATCH, shuffle=False, seed=0)
                t0 = run["parts"][part].start
                for i in range(len(gen)):
                    X, _ = gen[i]
                    y = run["y"][t0 + i * BATCH: t0 + i * BATCH + len(X)]
                    for s, model in su["models"].items():
                        p = np.asarray(model.predict_on_batch(X))[..., 0].astype(np.float64) * std + mean
                        acc[s] += sums(p, y, kappa)
            for s, a in acc.items():
                recs.append({"version": su["version"], "config": su["name"], "seed": s, "run": label, "set": st,
                             "ra": base["ra"], "kappa": kappa, **metrics(a, kappa)})
        del run
        gc.collect()
    print(f"  {label:<15} done", flush=True)
    del base
    gc.collect()
    return recs


def reference_records(records):
    kap = {r["run"]: (r["ra"], r["kappa"]) for r in records}
    c = single_kappa([kap[l][1] for l in T.TRAIN_RUNS])
    out = []
    for label, (ra, k) in kap.items():
        for st in (("train", "val") if label in T.TRAIN_RUNS else ("test",)):
            e = abs(c / k - 1.0)
            out.append({"version": "reference", "config": "single_kappa", "seed": "", "run": label, "set": st,
                        "ra": ra, "kappa": k, "rel_mse": e ** 2, "rel_rmse": e, "kappa_hat": c, "kappa_ratio": c / k})
    return c, out


# ============================================================
# 3. Checks, summary and figure
# ============================================================

def loss_checks(setups, records):
    out = []
    for su in setups:
        if su["version"] != "v038":
            continue
        for s in su["seeds"]:
            v = [r["rel_mse"] for r in records if r["config"] == su["name"] and r["seed"] == s and r["set"] == "val"]
            b = su["summary"][s]["best_epoch"]
            out.append((su["name"], s, float(np.mean(v)), su["hist"][s]["val_loss"][b - 1]))
    return out


def v034_check(records):
    """Largest relative difference between the recomputed v034 Q_d_a errors and v034/evaluation/per_run_errors.csv."""
    path = SCRIPT_DIR / "v034" / "evaluation" / "per_run_errors.csv"
    if not path.is_file():
        return float("nan")
    with open(path) as f:
        stored = {(r["seed"], r["run"], r["set"]): float(r["rel_rmse"]) for r in csv.DictReader(f) if r["config"] == "Q_d_a"}
    d = [abs(r["rel_rmse"] - stored[(str(r["seed"]), r["run"], r["set"])]) / stored[(str(r["seed"]), r["run"], r["set"])]
         for r in records if r["config"] == "Q_d_a" and (str(r["seed"]), r["run"], r["set"]) in stored]
    return max(d) if d else float("nan")


def training_info(su):
    out = {}
    for s in su["seeds"]:
        h = su["hist"][s]
        lr = h.get("lr", h.get("learning_rate", []))
        loss = h["loss"]
        n = len(loss)
        out[s] = {"epochs": n, "best_epoch": su["summary"][s]["best_epoch"],
                  "stopped": "epoch limit" if n >= su["cfg"]["epochs"] else "early stopping",
                  "final_lr": lr[-1] if lr else float("nan"),
                  "train_change_last10": (loss[-1] - loss[-11]) / loss[-11] if n > 10 else float("nan"),
                  "best_val_loss": su["summary"][s]["best_val_loss"]}
    return out


def summary_text(records, c_star, checks, v034_diff, train):
    L = ["v038 evaluation: Q_d without Ra (Q_d_noRa) and with log10 Ra and Pr (Q_d_RaPr), against v034 Q_d_a and the",
         "single-kappa reference. e = sqrt(sum (Q^ - Q)^2 / sum Q^2) [model vs DNS]; kappa^ = sum Q^ psi / sum psi^2,",
         "psi = Q_d / kappa = Lap b [DNS]; kappa^/kappa = 1 for the exact operator. Sets: training block (train),",
         "validation block (val) of the training runs; test runs: both blocks (test).", "",
         f"Single-kappa reference: c* = sum kappa^-1 / sum kappa^-2 = {c_star:.6e} over the 8 training runs "
         f"(= kappa at Ra {c_star ** -2:.4e}); e_r = |c*/kappa_r - 1|.", "",
         "1. Checks",
         f"   v034 Q_d_a recomputed vs v034/evaluation/per_run_errors.csv: largest relative difference {v034_diff:.2e}",
         "   v038 validation loss recomputed vs Keras history at the best epoch:"]
    for n, s, a, b in checks:
        L.append(f"   {n:<9} seed {s}: {a:.4e} vs {b:.4e} (relative difference {abs(a - b) / b:.1e})")
    L += ["", "2. Training (per seed): epochs, best epoch, stop, final learning rate, training-loss change over the last 10 epochs, best validation loss"]
    for n, info in train.items():
        for s, v in info.items():
            L.append(f"   {n:<9} {s} {v['epochs']:>4} {v['best_epoch']:>4} {v['stopped']:<14} {v['final_lr']:.2e} "
                     f"{v['train_change_last10']:+.4f} {v['best_val_loss']:.4e}")
    L += ["", "3. Per run and set: e and kappa^/kappa, mean over the seeds [min, max]"]
    configs = [n for _, n in MODELS if any(r["config"] == n for r in records)] + ["single_kappa"]
    head = f"   {'run':<15} {'set':<5} " + " ".join(f"{n:>34}" for n in configs)
    for key, lab in (("rel_rmse", "e"), ("kappa_ratio", "kappa^/kappa")):
        L += ["", f"   {lab}", head]
        for run in T.TRAIN_RUNS + T.TEST_RUNS:
            for st in ("train", "val", "test"):
                cells = []
                for n in configs:
                    v = [r[key] for r in records if r["config"] == n and r["run"] == run and r["set"] == st]
                    if not v:
                        cells.append(f"{'':>34}")
                    elif len(v) == 1:
                        cells.append(f"{v[0]:>34.4e}")
                    else:
                        cells.append(f"{np.mean(v):>12.4e} [{min(v):.3e}, {max(v):.3e}]".rjust(34))
                if any(c.strip() for c in cells):
                    L.append(f"   {run:<15} {st:<5} " + " ".join(cells))
    return "\n".join(L) + "\n"


def run_pr(run):
    """Pr of a run label Ra_<Ra>_Pr_<Pr>."""
    return float(run.split("_Pr_")[1])


def plot(records, path):
    """Left: e per run. Right: kappa^ per run (kappa^ = (kappa^/kappa) kappa_r, kappa_r = (Ra Pr)^(-1/2)) and the
    exact kappa(Ra). Marker: mean over the seeds; bar: min-max over the seeds; filled: validation block of a
    training run; open: test run (not written in the legend, at the user's request, 2026-12-02)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), layout="constrained")
    value = {0: lambda r: r["rel_rmse"], 1: lambda r: r["kappa_ratio"] * (r["ra"] * run_pr(r["run"])) ** -0.5}
    for n, (mk, col, ms) in STYLE.items():
        rec = [r for r in records if r["config"] == n and r["set"] in ("val", "test")]
        if not rec:
            continue
        for a, ax in enumerate(axes):
            for st, fill in (("val", col), ("test", "none")):
                runs = sorted({r["run"] for r in rec if r["set"] == st}, key=lambda l: next(r["ra"] for r in rec if r["run"] == l))
                if not runs:
                    continue
                x, m, lo, hi = [], [], [], []
                for l in runs:
                    v = [value[a](r) for r in rec if r["run"] == l and r["set"] == st]
                    x.append(np.log10(next(r["ra"] for r in rec if r["run"] == l)))
                    m.append(np.mean(v)); lo.append(np.mean(v) - min(v)); hi.append(max(v) - np.mean(v))
                ax.errorbar(x, m, yerr=[lo, hi], fmt=mk, color=col, mfc=fill, capsize=3, markersize=ms,
                            label=TEX[n] if st == "val" else None)
    prs = {run_pr(r["run"]) for r in records}
    if len(prs) != 1:
        raise ValueError(f"one Pr expected for the exact kappa line, found {sorted(prs)}")
    pr = prs.pop()
    lra = np.log10([r["ra"] for r in records])
    xr = np.linspace(lra.min(), lra.max(), 50)
    axes[1].plot(xr, (10.0 ** xr * pr) ** -0.5, "k-", linewidth=1, label=r"exact $\kappa=(\mathrm{Ra\,Pr})^{-1/2}$")
    axes[0].set_ylabel(r"$e=\sqrt{\sum_i(\hat Q_{d,i}-Q_{d,i})^2/\sum_i Q_{d,i}^2}$")
    axes[1].set_ylabel(r"$\hat\kappa=\sum_i\hat Q_{d,i}\,\psi_i\,/\sum_i\psi_i^2,\quad\psi=\nabla^2 b$")
    for ax in axes:
        ax.set_yscale("log")
        ax.set_xlabel(r"$\log_{10}\mathrm{Ra}$")
        ax.grid(True, which="both", linestyle=":", alpha=0.5)
    axes[0].legend(fontsize=10, loc="lower right")
    axes[1].legend(fontsize=10, loc="lower left")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    t0 = time.time()
    out = SCRIPT_DIR / "v038" / "evaluation"
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} exists and is not empty; refusing to overwrite.")
    T.configure_gpu()
    T.CONFIGS["Q_d_a"] = {"inputs": INPUTS["Q_d_a"], "target": "Q_d"}     # evaluation only (select_config)
    setups = [s for s in (load_setup(v, n) for v, n in MODELS) if s is not None]
    print("models: " + ", ".join(f"{s['version']} {s['name']} seeds {s['seeds']}" for s in setups), flush=True)
    records = []
    for label in T.TRAIN_RUNS + T.TEST_RUNS:
        records += evaluate_run(label, setups)
    c_star, ref = reference_records(records)
    records += ref
    checks = loss_checks(setups, records)
    train = {s["name"]: training_info(s) for s in setups if s["version"] == "v038"}
    out.mkdir(parents=True, exist_ok=True)
    keys = ["version", "config", "seed", "run", "set", "ra", "kappa", "rel_mse", "rel_rmse", "kappa_hat", "kappa_ratio"]
    with open(out / "per_run_errors.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in records:
            w.writerow({k: r[k] for k in keys})
    text = summary_text(records, c_star, checks, v034_check(records), train)
    (out / "summary.txt").write_text(text)
    print("\n" + text)
    plot(records, out / "Qd_kappa.png")
    print(f"Elapsed: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
