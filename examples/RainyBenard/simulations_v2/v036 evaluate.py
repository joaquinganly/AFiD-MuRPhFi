"""v036 - evaluation of the Pi_cond stencil CNNs (Step 2a; agreed with the user 2026-11-30; changelog.txt).

Predictors of Pi_cond on the coarse grid (r = 8; "v036 coarse stencil CNN.py", which is imported for the data,
inputs and normalisation):
  zero     Pi_hat = 0: no closure, the coarse equation as it is [model]
  profile  in-sample oracle: the run's own mean profile of Pi_cond over the same frames it is scored on (mean over
           coarse columns J and frames). It uses the target, so no coarse model could use it; it is the reference of
           v034 evaluate.py: a model that does not beat it has learned no more than a height profile
           (strong-baseline practice, McGreivy & Hakim 2024)
  gauss    the Gaussian reference Pi_G of coarse_gauss.py [model using the DNS mean mu and spread sigma of
           s = q - q_s inside each coarse cell; not available to a coarse model]
  net_<s>  the v036 network, seed s [model]
Scores per run and block (training block = frames 25..748, validation block = 811..1000, every 3rd; for the test runs
Ra 8.7e6 and 1.5e8 both blocks are unseen), Pi = Pi_cond [from DNS]:
  eps   = sqrt( sum (Pi_hat - Pi)^2 / sum Pi^2 )   relative RMS error, as v034 evaluate.py (zero gives 1)
  share = sum Pi_hat / sum Pi                       share of the missing latent heating recovered (zero gives 0;
                                                    profile gives 1 by construction)
  cond  = sum Pi / sum |Pi|                         same for every predictor: share is unreliable when cond is
                                                    near 0 (positive and negative Pi cancel in the sum)
Figures (validation block): errors.png (eps and share against Ra), maps.png (Ra 1e7, 1e8, 1.5e8: the validation frame
with the largest sum Pi; WINDOW coarse columns centred on the column with the largest sum over z; DNS, network seed
min(SEEDS), Gaussian side by side on one colour scale), profiles.png (mean and RMS over J and frames against z).
Output: simulations_v2/v036/evaluation/ (refuses to overwrite): summary.txt, per_run_errors.csv, the three figures.
Usage : python "v036 evaluate.py"   (inside the Docker container)
"""
import csv
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
T = sys.modules.get("v036")
if T is None:
    _spec = importlib.util.spec_from_file_location("v036", SCRIPT_DIR / "v036 coarse stencil CNN.py")
    T = importlib.util.module_from_spec(_spec)
    sys.modules["v036"] = T
    _spec.loader.exec_module(T)
m = T.m

BATCH = 8
BLOCKS = ("train", "val")
FIG_RUNS = ("Ra_1e7_Pr_1", "Ra_1e8_Pr_1", "Ra_1.5e8_Pr_1")
WINDOW = 32                  # coarse columns in the maps (2 length units at r = 8, Delta_Y = 1/16)


def load_setup():
    cfg_dir = m.OUT_DIR / T.CONFIG
    cfg = json.loads((cfg_dir / "config.json").read_text())
    if cfg["inputs"] != list(m.INPUTS) or cfg["target"] != m.TARGET or cfg["coarse"]["ratio"] != T.R:
        sys.exit(f"{cfg_dir / 'config.json'}: inputs {cfg['inputs']}, target {cfg['target']}, r "
                 f"{cfg['coarse']['ratio']} differ from the training script")
    with np.load(cfg_dir / "normalization_constants.npz") as f:
        if [str(c) for c in f["inputs"]] != list(m.INPUTS):
            sys.exit(f"{cfg_dir}: normalisation inputs {list(f['inputs'])} differ from {list(m.INPUTS)}")
        norm = {"in_mean": f["input_mean"].astype(np.float32), "in_std": f["input_std"].astype(np.float32),
                "t_mean": float(f["target_mean"]), "t_std": float(f["target_std"])}
    seeds = sorted(s["seed"] for s in json.loads((cfg_dir / "summary.json").read_text()))
    models = {s: tf.keras.models.load_model(cfg_dir / f"seed_{s}" / "model.keras", compile=False) for s in seeds}
    return cfg, norm, models


def gauss_for(label, frames):
    path = T.COARSE_DIR / label / f"gauss_r{T.R}.npz"
    with np.load(path) as g:
        pos = {int(f): k for k, f in enumerate(g["frames"].astype(np.int64))}
        missing = [f for f in frames if f not in pos]
        if missing:
            raise ValueError(f"{path}: frames {missing[:5]} not stored")
        return np.asarray(g["Pi_cond_G"][[pos[f] for f in frames]], dtype=np.float64)


def predict(model, X):
    out = np.empty(X.shape[:3], np.float32)
    for i in range(0, len(X), BATCH):
        out[i:i + BATCH] = model(tf.constant(X[i:i + BATCH]), training=False).numpy()[..., 0]
    return out


def scores(p, y):
    """eps = sqrt(sum (p - y)^2 / sum y^2), share = sum p / sum y (float64 sums)."""
    p, y = np.asarray(p, np.float64), np.asarray(y, np.float64)
    syy, sy = float(np.sum(y * y)), float(np.sum(y))
    eps = math.sqrt(float(np.sum((p - y) ** 2)) / syy) if syy > 0 else math.nan
    share = float(np.sum(p)) / sy if sy != 0 else math.nan
    return eps, share


def fig_data(label, run, preds, seeds):
    sl = run["parts"]["val"]
    y = run["y"][sl].astype(np.float64)
    p = m.pp.read_bou(T.run_paths(label)["bou"])
    dyc = p["ly"] / m.NY
    k = int(np.argmax(y.sum(axis=(1, 2))))
    jc = int(np.argmax(y[k].sum(axis=0)))
    w = min(WINDOW, m.NY)
    cols = (jc + np.arange(-(w // 2), w - w // 2)) % m.NY
    net0 = preds[f"net_{seeds[0]}"][sl][k]
    prof = {"dns": y, "gauss": preds["gauss"][sl]}
    out = {"ra": run["ra"], "frame": run["frames"]["val"][k], "seed": seeds[0], "z": run["xm"],
           "y0": (jc - w // 2) * dyc, "y1": (jc - w // 2 + w) * dyc,
           "maps": {"dns": y[k][:, cols], "net": net0[:, cols], "gauss": preds["gauss"][sl][k][:, cols]},
           "mean": {}, "rms": {}}
    for key, a in prof.items():
        out["mean"][key] = a.mean(axis=(0, 2))
        out["rms"][key] = np.sqrt((a * a).mean(axis=(0, 2)))
    out["mean"]["net"] = np.mean([preds[f"net_{s}"][sl].mean(axis=(0, 2)) for s in seeds], axis=0)
    out["rms"]["net"] = np.mean([np.sqrt((preds[f"net_{s}"][sl] ** 2).mean(axis=(0, 2))) for s in seeds], axis=0)
    return out


def ra_tex(ra):
    mant, ex = f"{ra:.2e}".split("e")
    mant = float(mant)
    return rf"10^{{{int(ex)}}}" if abs(mant - 1) < 1e-9 else rf"{mant:g}\times10^{{{int(ex)}}}"


def plot_errors(records, seeds, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    style = {"profile": ("s", "0.4", r"$\langle\Pi_{cond}\rangle_{J,t}(z)$"), "gauss": ("^", "tab:green", r"$\Pi^G_{cond}$")}
    style.update({f"net_{s}": ("o", "tab:red", r"$\hat\Pi_{cond}$ (network)" if s == seeds[0] else None) for s in seeds})
    val = [r for r in records if r["block"] == "val"]
    for ax, key in zip(axes, ("eps", "share")):
        for name, (mk, col, lab) in style.items():
            if key == "share" and name == "profile":
                continue
            for test in (False, True):
                rs = [r for r in val if r["predictor"] == name and (r["set"] == "test") == test]
                if rs:
                    ax.plot([r["ra"] for r in rs], [r[key] for r in rs], mk, color=col, ms=7, ls="none",
                            mfc="none" if test else col, label=lab if not test else None)
        ax.axhline(1.0, color="k", lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_xlabel(r"$\mathrm{Ra}$", fontsize=12)
        ax.grid(True, ls=":", alpha=0.5)
    axes[0].set_ylabel(r"$\varepsilon=\sqrt{\sum(\hat\Pi-\Pi)^2/\sum\Pi^2}$", fontsize=12)
    axes[1].set_ylabel(r"$\sum\hat\Pi/\sum\Pi$", fontsize=12)
    axes[0].legend(fontsize=10)
    fig.suptitle(r"$r=8$, frames $811$-$1000$; open: test runs; dashed: $\hat\Pi=0$ ($\varepsilon=1$) / all heating "
                 r"recovered", fontsize=11)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_maps(figdata, path):
    labels = list(figdata)
    fig, axes = plt.subplots(len(labels), 3, figsize=(13, 2.9 * len(labels) + 0.6), squeeze=False,
                             constrained_layout=True)
    titles = (r"$\Pi_{cond}$ [from DNS]", r"$\hat\Pi_{cond}$ [network]", r"$\Pi^G_{cond}$ [Gaussian, DNS $\mu,\sigma$]")
    for i, label in enumerate(labels):
        d = figdata[label]
        v = float(np.max(np.abs(d["maps"]["dns"]))) or 1.0
        for j, key in enumerate(("dns", "net", "gauss")):
            ax = axes[i][j]
            im = ax.imshow(d["maps"][key], origin="lower", cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto",
                           extent=[d["y0"], d["y1"], 0.0, 1.0])
            ax.set_title((titles[j] if i == 0 else "") + ("\n" if i == 0 else "")
                         + rf"$\mathrm{{Ra}}={ra_tex(d['ra'])},\ t={d['frame']}$", fontsize=10)
            ax.set_xlabel(r"$y$")
            if j == 0:
                ax.set_ylabel(r"$z$")
        fig.colorbar(im, ax=axes[i].tolist(), shrink=0.9)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_profiles(figdata, path):
    labels = list(figdata)
    fig, axes = plt.subplots(len(labels), 2, figsize=(10, 3.4 * len(labels) + 0.6), squeeze=False,
                             constrained_layout=True)
    style = {"dns": ("k", "-", r"$\Pi_{cond}$ [from DNS]"), "net": ("tab:red", "-", r"$\hat\Pi_{cond}$ [network]"),
             "gauss": ("tab:green", "--", r"$\Pi^G_{cond}$")}
    for i, label in enumerate(labels):
        d = figdata[label]
        for j, (key, xl) in enumerate((("mean", r"$\langle X\rangle_{J,t}$"), ("rms", r"$\sqrt{\langle X^2\rangle_{J,t}}$"))):
            ax = axes[i][j]
            for name, (col, ls, lab) in style.items():
                ax.plot(d[key][name], d["z"], color=col, ls=ls, lw=1.5, label=lab)
            ax.set_title(rf"$\mathrm{{Ra}}={ra_tex(d['ra'])}$, frames $811$-$1000$", fontsize=10)
            ax.set_xlabel(xl, fontsize=11)
            ax.set_ylabel(r"$z$", fontsize=11)
            ax.grid(True, ls=":", alpha=0.5)
    axes[0][0].legend(fontsize=9)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def summary_text(records, seeds, cfg):
    names = ["zero", "profile", "gauss"] + [f"net_{s}" for s in seeds]
    get = {(r["predictor"], r["run"], r["block"]): r for r in records}
    runs = sorted({(r["ra"], r["run"], r["set"]) for r in records})
    L = ["v036 Pi_cond (r = 8): relative RMS error eps = sqrt(sum (Pi_hat - Pi)^2 / sum Pi^2) and share of the missing "
         "latent heating recovered, share = sum Pi_hat / sum Pi, per run and block (definitions: v036 evaluate.py).",
         "profile = in-sample oracle (the block's own mean profile of the target); cond = sum Pi / sum |Pi| "
         "(share unreliable near 0).",
         f"Inputs {cfg['inputs']} (coarse versions of v034 Q_c_C4's), seeds {seeds}. Test runs marked *.", ""]
    for block in BLOCKS:
        L.append(f"--- {block} block ({'frames 25..748' if block == 'train' else 'frames 811..1000'}) ---")
        L.append(f"{'run':<16} " + " ".join(f"{n:>9}" for n in names) + f" {'net med':>8} | "
                 + " ".join(f"{'sh ' + n:>11}" for n in ["gauss"] + [f"net_{s}" for s in seeds]) + f" {'cond':>7}")
        for ra, label, st in runs:
            row = [get[(n, label, block)] for n in names]
            med = float(np.median([get[(f"net_{s}", label, block)]["eps"] for s in seeds]))
            L.append(f"{label + ('*' if st == 'test' else ''):<16} " + " ".join(f"{r['eps']:>9.4f}" for r in row)
                     + f" {med:>8.4f} | " + " ".join(f"{get[(n, label, block)]['share']:>11.4f}"
                                                   for n in ["gauss"] + [f"net_{s}" for s in seeds])
                     + f" {get[('zero', label, block)]['cond']:>7.3f}")
        for st in ("train", "test"):
            sel = [label for _, label, s in runs if s == st]
            if sel:
                L.append(f"{'mean ' + st + ' runs':<16} " + " ".join(
                    f"{np.mean([get[(n, l, block)]['eps'] for l in sel]):>9.4f}" for n in names))
        L.append("")
    return "\n".join(L) + "\n"


def main():
    out = m.OUT_DIR / "evaluation"
    if out.exists():
        sys.exit(f"{out} exists; refusing to overwrite.")
    cfg, norm, models = load_setup()
    seeds = sorted(models)
    labels = list(m.TRAIN_RUNS) + list(m.TEST_RUNS)
    records, figdata = [], {}
    for label in labels:
        run = T.load_run(label)
        frames = run["frames"]["train"] + run["frames"]["val"]
        X = (run["fields"] - norm["in_mean"]) / norm["in_std"]
        preds = {"gauss": gauss_for(label, frames)}
        for s in seeds:
            preds[f"net_{s}"] = predict(models[s], X).astype(np.float64) * norm["t_std"] + norm["t_mean"]
        for block in BLOCKS:
            sl = run["parts"][block]
            y = run["y"][sl].astype(np.float64)
            cond = float(np.sum(y)) / float(np.sum(np.abs(y)))
            cand = {"zero": np.zeros_like(y), "profile": np.broadcast_to(y.mean(axis=(0, 2))[None, :, None], y.shape),
                    "gauss": preds["gauss"][sl], **{f"net_{s}": preds[f"net_{s}"][sl] for s in seeds}}
            for name, p in cand.items():
                eps, share = scores(p, y)
                records.append({"predictor": name, "run": label, "set": "test" if label in m.TEST_RUNS else "train",
                                "block": block, "ra": run["ra"], "eps": eps, "share": share, "cond": cond})
        if label in FIG_RUNS:
            figdata[label] = fig_data(label, run, preds, seeds)
        del run, preds, X
    if not figdata:
        sys.exit(f"none of {FIG_RUNS} evaluated; no figures")
    out.mkdir(parents=True)
    with open(out / "per_run_errors.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["predictor", "run", "set", "block", "ra", "eps", "share", "cond"])
        wr.writeheader()
        wr.writerows(records)
    text = summary_text(records, seeds, cfg)
    (out / "summary.txt").write_text(text)
    print(text, flush=True)
    plot_errors(records, seeds, out / "errors.png")
    plot_maps(figdata, out / "maps.png")
    plot_profiles(figdata, out / "profiles.png")
    return records


if __name__ == "__main__":
    main()
