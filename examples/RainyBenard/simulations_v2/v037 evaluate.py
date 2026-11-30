"""v037 - evaluation of the coarse closure networks (Steps 2b, 2c, 2d; user's go 2026-11-30; changelog.txt).
Generalises "v036 evaluate.py" to the three closure terms and the ratios r = 4, 8, 16, with the same predictors,
scores, blocks and figures ("comparable to baseline", user 2026-11-30).

Predictors of the target y (Pi_cond, Pi_adv or Pi_diff / kappa on the coarse grid; [from DNS]):
  zero     y_hat = 0: no closure, the coarse equation as it is [model]
  profile  in-sample oracle: the run's own mean profile of y over the same frames it is scored on (mean over coarse
           columns J and frames). It uses the target, so no coarse model could use it; a model that does not beat it
           has learned no more than a height profile (reference of v034 evaluate.py; McGreivy & Hakim 2024)
  ref      Pi_cond: the Gaussian reference of coarse_gauss.py [model using the DNS mean and spread of s in each cell];
           Pi_adv: the gradient model, Pi_diff: the Taylor model of coarse_models.py [closed models: coarse fields only]
  net_<s>  the network, seed s [model]; models in v037/r<r>/<config>/, except Pi_cond at r = 8: the v036 models
           (v036/Pi_cond/), whose data path v037 reproduces (checked: the scores equal those of v036/evaluation/)
Scores per run and block (training block = frames 25..748, validation block = 811..1000, every 3rd; test runs Ra 8.7e6
and 1.5e8 unseen in both):
  eps   = sqrt( sum (y_hat - y)^2 / sum y^2 )   relative RMS error (zero gives 1)
  share = sum y_hat / sum y                     share of the domain total recovered (profile gives 1)
  cond  = sum y / sum |y|                       share is unreliable when cond is near 0
Figures (validation block): errors.png, maps.png (Ra 1e7, 1e8, 1.5e8; frame with the largest sum |y|; WINDOW coarse
columns around the column with the largest sum |y| over z), profiles.png (mean and RMS over J and frames against z).
Scaling (Step 2d): eps of the networks and references against r, and the size of each closure term against
sigma2 = (r^2 - 1) dy^2 / 12 (the box-filter variance of coarse_models.py; the Taylor models scale as sigma2 for smooth
fields), from the Step 1 statistics in coarse/<run>/coarse_r<r>.npz.
Usage : python "v037 evaluate.py" <config> <r>     -> simulations_v2/v037/r<r>/<config>_evaluation/
        python "v037 evaluate.py" scaling          -> simulations_v2/v037/scaling/
        (both refuse to overwrite)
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
sys.path.insert(0, str(SCRIPT_DIR))
import coarse_models as cm  # noqa: E402

T = sys.modules.get("v037")
if T is None:
    _spec = importlib.util.spec_from_file_location("v037", SCRIPT_DIR / "v037 coarse stencil CNN.py")
    T = importlib.util.module_from_spec(_spec)
    sys.modules["v037"] = T
    _spec.loader.exec_module(T)
m = T.m

BATCH = 8
BLOCKS = ("train", "val")
FIG_RUNS = ("Ra_1e7_Pr_1", "Ra_1e8_Pr_1", "Ra_1.5e8_Pr_1")
WINDOW = 32
V036_DIR = SCRIPT_DIR / "v036"
REF_NAME = {"Pi_cond": "gauss", "Pi_adv": "gradient", "Pi_diff": "taylor"}
TEX = {"Pi_cond": (r"\Pi_{cond}", r"\Pi^G_{cond}", "Gaussian, DNS $\\mu,\\sigma$"),
       "Pi_adv": (r"\Pi_{adv}", r"\Pi^{GM}_{adv}", "gradient model"),
       "Pi_diff": (r"\Pi_{diff}/\kappa", r"\Pi^{T}_{diff}/\kappa", "Taylor model")}


def model_dir(config, r):
    return V036_DIR / "Pi_cond" if (config, r) == ("Pi_cond", 8) else m.OUT_DIR / config


def load_setup(config, r):
    d = model_dir(config, r)
    cfg = json.loads((d / "config.json").read_text())
    if cfg["inputs"] != list(m.CONFIGS[config]["inputs"]) or cfg["target"] != m.CONFIGS[config]["target"] \
            or cfg["coarse"]["ratio"] != r:
        sys.exit(f"{d / 'config.json'}: inputs {cfg['inputs']}, target {cfg['target']}, r {cfg['coarse']['ratio']} "
                 f"differ from {config}, r = {r}")
    with np.load(d / "normalization_constants.npz") as f:
        if [str(c) for c in f["inputs"]] != list(m.CONFIGS[config]["inputs"]):
            sys.exit(f"{d}: normalisation inputs {list(f['inputs'])} differ")
        norm = {"in_mean": f["input_mean"].astype(np.float32), "in_std": f["input_std"].astype(np.float32),
                "t_mean": float(f["target_mean"]), "t_std": float(f["target_std"])}
    seeds = sorted(s["seed"] for s in json.loads((d / "summary.json").read_text()))
    models = {s: tf.keras.models.load_model(d / f"seed_{s}" / "model.keras", compile=False) for s in seeds}
    return cfg, norm, models


def rows_for(stored_frames, frames, path):
    pos = {int(f): k for k, f in enumerate(np.asarray(stored_frames).astype(np.int64))}
    missing = [f for f in frames if f not in pos]
    if missing:
        raise ValueError(f"{path}: frames {missing[:5]} not stored")
    return np.array([pos[f] for f in frames])


def reference(config, label, run, frames):
    """The reference prediction of the target for the given frames (float64, (n, NZ, NY))."""
    if config == "Pi_cond":
        path = T.COARSE_DIR / label / f"gauss_r{T.R}.npz"
        with np.load(path) as g:
            return np.asarray(g["Pi_cond_G"][rows_for(g["frames"], frames, path)], dtype=np.float64)
    path = T.COARSE_DIR / label / f"coarse_r{T.R}.npz"
    dz, dy = 1.0 / m.NZ, run["ly"] / (m.NY * T.R)
    with np.load(path) as z:
        sel = rows_for(z["frames"], frames, path)
        b = z["b"][sel].astype(np.float64)
        if config == "Pi_diff":
            return cm.pi_diff_taylor(b, T.R, dy)
        return cm.pi_adv_gradient(z["w"][sel].astype(np.float64), z["v"][sel].astype(np.float64), b, T.R, dz, dy)


def predict(model, X):
    out = np.empty(X.shape[:3], np.float32)
    for i in range(0, len(X), BATCH):
        out[i:i + BATCH] = model(tf.constant(X[i:i + BATCH]), training=False).numpy()[..., 0]
    return out


def scores(p, y):
    p, y = np.asarray(p, np.float64), np.asarray(y, np.float64)
    syy, sy = float(np.sum(y * y)), float(np.sum(y))
    eps = math.sqrt(float(np.sum((p - y) ** 2)) / syy) if syy > 0 else math.nan
    share = float(np.sum(p)) / sy if sy != 0 else math.nan
    return eps, share


def fig_data(run, preds, seeds, ref):
    sl = run["parts"]["val"]
    y = run["y"][sl].astype(np.float64)
    dyc = run["ly"] / m.NY
    k = int(np.argmax(np.abs(y).sum(axis=(1, 2))))
    jc = int(np.argmax(np.abs(y[k]).sum(axis=0)))
    w = min(WINDOW, m.NY)
    cols = (jc + np.arange(-(w // 2), w - w // 2)) % m.NY
    out = {"ra": run["ra"], "frame": run["frames"]["val"][k], "z": run["xm"],
           "y0": (jc - w // 2) * dyc, "y1": (jc - w // 2 + w) * dyc,
           "maps": {"dns": y[k][:, cols], "net": preds[f"net_{seeds[0]}"][sl][k][:, cols],
                    "ref": preds[ref][sl][k][:, cols]}, "mean": {}, "rms": {}}
    for key, a in (("dns", y), ("ref", preds[ref][sl])):
        out["mean"][key] = a.mean(axis=(0, 2))
        out["rms"][key] = np.sqrt((a * a).mean(axis=(0, 2)))
    out["mean"]["net"] = np.mean([preds[f"net_{s}"][sl].mean(axis=(0, 2)) for s in seeds], axis=0)
    out["rms"]["net"] = np.mean([np.sqrt((preds[f"net_{s}"][sl] ** 2).mean(axis=(0, 2))) for s in seeds], axis=0)
    return out


def ra_tex(ra):
    mant, ex = f"{ra:.2e}".split("e")
    mant = float(mant)
    return rf"10^{{{int(ex)}}}" if abs(mant - 1) < 1e-9 else rf"{mant:g}\times10^{{{int(ex)}}}"


def plot_errors(records, seeds, config, r, path):
    y_t, ref_t, _ = TEX[config]
    ref = REF_NAME[config]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    style = {"profile": ("s", "0.4", rf"$\langle {y_t}\rangle_{{J,t}}(z)$"), ref: ("^", "tab:green", rf"${ref_t}$")}
    style.update({f"net_{s}": ("o", "tab:red", rf"$\hat{{{y_t}}}$ (network)" if s == seeds[0] else None) for s in seeds})
    val = [x for x in records if x["block"] == "val"]
    for ax, key in zip(axes, ("eps", "share")):
        for name, (mk, col, lab) in style.items():
            if key == "share" and name == "profile":
                continue
            for test in (False, True):
                rs = [x for x in val if x["predictor"] == name and (x["set"] == "test") == test]
                if rs:
                    ax.plot([x["ra"] for x in rs], [x[key] for x in rs], mk, color=col, ms=7, ls="none",
                            mfc="none" if test else col, label=None if test else lab)
        ax.axhline(1.0, color="k", lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_xlabel(r"$\mathrm{Ra}$", fontsize=12)
        ax.grid(True, ls=":", alpha=0.5)
    axes[0].set_ylabel(r"$\varepsilon=\sqrt{\sum(\hat y-y)^2/\sum y^2}$", fontsize=12)
    axes[1].set_ylabel(r"$\sum\hat y/\sum y$", fontsize=12)
    axes[0].legend(fontsize=10)
    fig.suptitle(rf"$y={y_t}$, $r={r}$, frames $811$-$1000$; open: test runs", fontsize=11)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_maps(figdata, config, path):
    y_t, ref_t, ref_lab = TEX[config]
    labels = list(figdata)
    fig, axes = plt.subplots(len(labels), 3, figsize=(13, 2.9 * len(labels) + 0.6), squeeze=False,
                             constrained_layout=True)
    titles = (rf"${y_t}$ [from DNS]", rf"$\hat{{{y_t}}}$ [network]", rf"${ref_t}$ [{ref_lab}]")
    for i, label in enumerate(labels):
        d = figdata[label]
        v = float(np.max(np.abs(d["maps"]["dns"]))) or 1.0
        for j, key in enumerate(("dns", "net", "ref")):
            ax = axes[i][j]
            im = ax.imshow(d["maps"][key], origin="lower", cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto",
                           extent=[d["y0"], d["y1"], 0.0, 1.0])
            ax.set_title((titles[j] + "\n" if i == 0 else "") + rf"$\mathrm{{Ra}}={ra_tex(d['ra'])},\ t={d['frame']}$",
                         fontsize=10)
            ax.set_xlabel(r"$y$")
            if j == 0:
                ax.set_ylabel(r"$z$")
        fig.colorbar(im, ax=axes[i].tolist(), shrink=0.9)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_profiles(figdata, config, path):
    y_t, ref_t, _ = TEX[config]
    labels = list(figdata)
    fig, axes = plt.subplots(len(labels), 2, figsize=(10, 3.4 * len(labels) + 0.6), squeeze=False,
                             constrained_layout=True)
    style = {"dns": ("k", "-", rf"${y_t}$ [from DNS]"), "net": ("tab:red", "-", rf"$\hat{{{y_t}}}$ [network]"),
             "ref": ("tab:green", "--", rf"${ref_t}$")}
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


def summary_text(records, seeds, config, r, cfg, v036_check):
    ref = REF_NAME[config]
    names = ["zero", "profile", ref] + [f"net_{s}" for s in seeds]
    get = {(x["predictor"], x["run"], x["block"]): x for x in records}
    runs = sorted({(x["ra"], x["run"], x["set"]) for x in records})
    L = [f"v037 {config} (r = {r}): relative RMS error eps = sqrt(sum (y_hat - y)^2 / sum y^2), share = sum y_hat / sum y, "
         f"cond = sum y / sum |y|, per run and block (definitions: v037 evaluate.py).",
         f"Target {cfg['target']}, inputs {cfg['inputs']}, seeds {seeds}; models {model_dir(config, r)}; "
         f"profile = in-sample oracle; {ref} = reference ({TEX[config][2]}). Test runs marked *."]
    if v036_check is not None:
        L.append(f"Check against v036/evaluation (same models and data): max |eps difference| {v036_check:.2e}")
    L.append("")
    for block in BLOCKS:
        L.append(f"--- {block} block ({'frames 25..748' if block == 'train' else 'frames 811..1000'}) ---")
        L.append(f"{'run':<16} " + " ".join(f"{n:>9}" for n in names) + f" {'net med':>8} | "
                 + " ".join(f"{'sh ' + n:>11}" for n in [ref] + [f"net_{s}" for s in seeds]) + f" {'cond':>7}")
        for ra, label, st in runs:
            row = [get[(n, label, block)] for n in names]
            med = float(np.median([get[(f"net_{s}", label, block)]["eps"] for s in seeds]))
            L.append(f"{label + ('*' if st == 'test' else ''):<16} " + " ".join(f"{x['eps']:>9.4f}" for x in row)
                     + f" {med:>8.4f} | " + " ".join(f"{get[(n, label, block)]['share']:>11.4f}"
                                                   for n in [ref] + [f"net_{s}" for s in seeds])
                     + f" {get[('zero', label, block)]['cond']:>7.3f}")
        for st in ("train", "test"):
            sel = [label for _, label, s in runs if s == st]
            if sel:
                L.append(f"{'mean ' + st + ' runs':<16} " + " ".join(
                    f"{np.mean([get[(n, l, block)]['eps'] for l in sel]):>9.4f}" for n in names))
        L.append("")
    return "\n".join(L) + "\n"


def v036_difference(records):
    path = V036_DIR / "evaluation" / "per_run_errors.csv"
    if not path.exists():
        return None
    old = {(x["predictor"], x["run"], x["block"]): float(x["eps"])
           for x in csv.DictReader(open(path))}
    diffs = [abs(x["eps"] - old[(x["predictor"], x["run"], x["block"])]) for x in records
             if (x["predictor"], x["run"], x["block"]) in old]
    if len(diffs) != len(records):
        raise RuntimeError(f"{path}: {len(records) - len(diffs)} records have no v036 counterpart")
    return max(diffs)


def evaluate(config, r):
    T.configure(r)
    m.select_config(config)
    out = m.OUT_DIR / f"{config}_evaluation"
    if out.exists():
        sys.exit(f"{out} exists; refusing to overwrite.")
    cfg, norm, models = load_setup(config, r)
    seeds = sorted(models)
    ref = REF_NAME[config]
    labels = list(m.TRAIN_RUNS) + list(m.TEST_RUNS)
    records, figdata = [], {}
    for label in labels:
        run = T.load_run(label)
        frames = run["frames"]["train"] + run["frames"]["val"]
        X = (run["fields"] - norm["in_mean"]) / norm["in_std"]
        preds = {ref: reference(config, label, run, frames)}
        for s in seeds:
            preds[f"net_{s}"] = predict(models[s], X).astype(np.float64) * norm["t_std"] + norm["t_mean"]
        for block in BLOCKS:
            sl = run["parts"][block]
            y = run["y"][sl].astype(np.float64)
            cond = float(np.sum(y)) / float(np.sum(np.abs(y)))
            cand = {"zero": np.zeros_like(y), "profile": np.broadcast_to(y.mean(axis=(0, 2))[None, :, None], y.shape),
                    ref: preds[ref][sl], **{f"net_{s}": preds[f"net_{s}"][sl] for s in seeds}}
            for name, p in cand.items():
                eps, share = scores(p, y)
                records.append({"predictor": name, "run": label, "set": "test" if label in m.TEST_RUNS else "train",
                                "block": block, "ra": run["ra"], "eps": eps, "share": share, "cond": cond})
        if label in FIG_RUNS:
            figdata[label] = fig_data(run, preds, seeds, ref)
        del run, preds, X
    if not figdata:
        sys.exit(f"none of {FIG_RUNS} evaluated; no figures")
    check = v036_difference(records) if (config, r) == ("Pi_cond", 8) else None
    out.mkdir(parents=True)
    with open(out / "per_run_errors.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["predictor", "run", "set", "block", "ra", "eps", "share", "cond"])
        wr.writeheader()
        wr.writerows(records)
    text = summary_text(records, seeds, config, r, cfg, check)
    (out / "summary.txt").write_text(text)
    print(text, flush=True)
    plot_errors(records, seeds, config, r, out / "errors.png")
    plot_maps(figdata, config, out / "maps.png")
    plot_profiles(figdata, config, out / "profiles.png")
    return records


# ---------------------------------------------------------------- Step 2d: scaling with r
STEP1_KEY = {"Pi_cond": "rms_Pi_cond", "Pi_adv": "rms_Pi_adv", "Pi_diff": "rms_Pi_diff"}


def scaling():
    root = T.OUT_ROOT
    out = root / "scaling"
    if out.exists():
        sys.exit(f"{out} exists; refusing to overwrite.")
    eps = {}                                           # (config, r, run) -> (net median, ref, set, ra)
    for config in m.CONFIGS:
        for r in T.RATIOS:
            path = root / f"r{r}" / f"{config}_evaluation" / "per_run_errors.csv"
            if not path.exists():
                continue
            rows = [x for x in csv.DictReader(open(path)) if x["block"] == "val"]
            for label in sorted({x["run"] for x in rows}):
                rr = [x for x in rows if x["run"] == label]
                net = float(np.median([float(x["eps"]) for x in rr if x["predictor"].startswith("net_")]))
                refv = float(next(x["eps"] for x in rr if x["predictor"] == REF_NAME[config]))
                eps[(config, r, label)] = (net, refv, rr[0]["set"], float(rr[0]["ra"]))
    if not eps:
        sys.exit("no evaluations found")
    labels = sorted({k[2] for k in eps}, key=lambda l: next(v[3] for k, v in eps.items() if k[2] == l))
    size = {}                                          # (config, r, run) -> (rms_Pi / rms_WF, rms_Pi, sigma2)
    for label in labels:
        for r in T.RATIOS:
            path = T.COARSE_DIR / label / f"coarse_r{r}.npz"
            if not path.exists():
                continue
            with np.load(path) as z:
                dy = float(z["dy_coarse"]) / r
                for config, key in STEP1_KEY.items():
                    size[(config, r, label)] = (float(z[key]) / float(z["rms_WF"]), float(z[key]), cm.sigma2(r, dy))
    L = ["v037 Step 2d: scaling with the coarse-graining ratio r (validation block, frames 811..1000).",
         "eps_net = median over seeds of the network's relative RMS error; eps_ref = the reference's (Pi_cond: "
         "Gaussian with DNS mu, sigma; Pi_adv: gradient model; Pi_diff: Taylor model).",
         "rho = RMS(Pi) / RMS(W F_h) from Step 1 (coarse_grain.py); slope = least-squares slope of log RMS(Pi) against "
         "log sigma2, sigma2 = (r^2 - 1) dy^2 / 12 (Taylor models: slope 1 for smooth fields). Test runs marked *.", ""]
    for config in m.CONFIGS:
        L.append(f"--- {config} ---")
        L.append(f"{'run':<16} " + " ".join(f"{'eps_net r' + str(r):>12} {'eps_ref r' + str(r):>12}" for r in T.RATIOS)
                 + " " + " ".join(f"{'rho r' + str(r):>8}" for r in T.RATIOS) + f" {'slope':>6}")
        for label in labels:
            cells = []
            for r in T.RATIOS:
                e = eps.get((config, r, label))
                cells.append(f"{e[0]:>12.4f} {e[1]:>12.4f}" if e else f"{'-':>12} {'-':>12}")
            pts = [size[(config, r, label)] for r in T.RATIOS if (config, r, label) in size]
            rho = " ".join(f"{size[(config, r, label)][0]:>8.3f}" if (config, r, label) in size else f"{'-':>8}"
                           for r in T.RATIOS)
            slope = (np.polyfit(np.log([p[2] for p in pts]), np.log([p[1] for p in pts]), 1)[0]
                     if len(pts) >= 2 and all(p[1] > 0 for p in pts) else math.nan)
            st = next((v[2] for k, v in eps.items() if k[2] == label), "train")
            L.append(f"{label + ('*' if st == 'test' else ''):<16} " + " ".join(cells) + " " + rho + f" {slope:>6.2f}")
        L.append("")
    text = "\n".join(L) + "\n"
    out.mkdir(parents=True)
    (out / "summary.txt").write_text(text)
    print(text, flush=True)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True)
    cmap = plt.get_cmap("viridis")
    lra = [math.log10(next(v[3] for k, v in eps.items() if k[2] == l)) for l in labels]
    for j, config in enumerate(m.CONFIGS):
        y_t, ref_t, _ = TEX[config]
        for i, label in enumerate(labels):
            col = cmap((lra[i] - min(lra)) / (max(lra) - min(lra) or 1.0))
            rs = [r for r in T.RATIOS if (config, r, label) in eps]
            if rs:
                axes[0][j].plot(rs, [eps[(config, r, label)][0] for r in rs], "o-", color=col, lw=1.2)
                axes[0][j].plot(rs, [eps[(config, r, label)][1] for r in rs], "^--", color=col, lw=1.0, mfc="none")
            ps = [size[(config, r, label)] for r in T.RATIOS if (config, r, label) in size]
            if ps:
                axes[1][j].plot([p[2] for p in ps], [p[1] for p in ps], "o-", color=col, lw=1.2,
                                label=rf"$\mathrm{{Ra}}={ra_tex(10 ** lra[i])}$")
        axes[0][j].set_xscale("log", base=2)
        axes[0][j].set_xticks(list(T.RATIOS), [str(r) for r in T.RATIOS])
        axes[0][j].set_xlabel(r"$r$")
        axes[0][j].set_ylabel(r"$\varepsilon$")
        axes[0][j].set_title(rf"${y_t}$: network (solid), ${ref_t}$ (dashed)", fontsize=11)
        axes[0][j].grid(True, ls=":", alpha=0.5)
        axes[1][j].set_xscale("log")
        axes[1][j].set_yscale("log")
        axes[1][j].set_xlabel(r"$\sigma^2_\Delta=(r^2-1)\Delta y^2/12$")
        axes[1][j].set_ylabel(rf"$\mathrm{{RMS}}({y_t.split('/')[0]})$ [from DNS]")
        axes[1][j].grid(True, which="both", ls=":", alpha=0.5)
    axes[1][0].legend(fontsize=8)
    fig.savefig(out / "scaling.png", dpi=200)
    plt.close(fig)
    return text


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["scaling"]:
        scaling()
    elif len(args) == 2 and args[0] in m.CONFIGS:
        evaluate(args[0], int(args[1]))
    else:
        sys.exit(f"usage: <config> <r> | scaling; configs {list(m.CONFIGS)}, r in {T.RATIOS}")
