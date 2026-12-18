"""Joint analysis of the v040 (b, q, q_s -> Q) and v041 (b, q, q_s, log10 Ra -> Q) networks (asked by the user,
2026-12-12/13; changelog.txt): the analyses of v035 Q_a (diagnostics/v035_q_analysis.py) and of the Q_c networks
(diagnostics/qc_stencil_kink.py) applied to them. The user's question: can a network form s = q - q_s when given q and
q_s separately, raw or whitened?

Notation (Vallis, Parker & Tobias 2019): Q = Q_d + Q_c, Q_d = kappa Lap b, Q_c = (gamma/tau) max(s, 0), s = q - q_s,
q_s = exp(alpha (b - beta z)), kappa = (Ra Pr)^(-1/2), Pr = 1. Q^: a network's prediction in raw units. Wet cells: DNS
Q_c > 0; dry cells: the rest (Q = Q_d there). e = sqrt(sum (Q^ - Q)^2 / sum Q^2) over a set of cells (e = 1: Q^ = 0).
beta = (sum Q^ - sum Q) / sum Q_c (bias of the box-integrated source term as a fraction of the latent heating).
Networks: v040 and v041 Q_raw, Q_wb, Q_wbq, Q_wbqqs, seed 42 (* = whitened 3 x 3 patch); "best" of a version: the
lowest validation loss of training. References, read from stored files (nothing retrained): v035 Q_a (b*, s, log10 Ra
-> Q; seeds 42-44) and "sum" = v034 Q_d_a + v034 Q_c_C4 paired by seed (v035/analysis_2: per_run_errors.csv,
jacobian.npz, dns_vs_cnn.npz); v034 C4 (b, s -> Q_c) for the kink (v039/qc_stencil_kink_Q_c_C4_Q_c_wbs_Q_c_C3/
stencil_kink.npz). Every model is loaded through the v041 training module (which imports v040, v039 and v034, as
qc_stencil_kink.py loads through v039) and v035's own module; xai_attribution.py cannot be imported alongside (it loads
the v034 script a second time, changelog 2026-12-09), so the explained cells and frames are rebuilt here and checked
against the stored v035 values.

Parts (python diagnostics/v040_q_analysis.py <part>, from simulations_v2/ inside the Docker container; outputs in
simulations_v2/v040/analysis/; refuses to overwrite):
  eval  e per run and set (training and validation blocks of the 8 training runs; both blocks of the 2 test runs) on
        all, wet and dry cells, beta, for the 8 networks; the validation loss recomputed, (1/8) sum_r e_r^2 over the
        validation blocks (= the training loss with the run weights sigma^2 / mean(Q^2)), against summary.json.
        Check of this code: v035 Q_a seed 42 recomputed against the stored per_run_errors.csv.
  jac   At v035's explained cells (8 evenly spaced validation-block frames of each training run; interior rows 0 and 1
        mod 3, columns 0 mod 3): J_x,pq = d Q^(i, j) / d x(i + p, j + q) in raw units by reverse-mode automatic
        differentiation (Baydin et al. 2018) of each network on its 3 x 3 patches (qc_stencil_kink.py functions).
        Jt_b = (dz^2 / kappa) J_b (Laplacian units). For networks with input q_s, J_b alone is not fixed by the
        training data, where q_s is a function of b and z (a second model can match the data and differ there: Anders
        et al. 2020); the slope along the data, b changed at one patch cell with q_s following it (z, q fixed), is
        Jt_b|| = (dz^2 / kappa) (J_b + alpha q_s J_q_s). Exact on dry cells: Jt_b = Jt_b|| = L (5-point Laplacian),
        operator coefficients c_ab = Jt . u_ab / |v_ab| (u_ab = v_ab / |v_ab|, v_ab = D_a (x) D_b, D_0 = (1, 1, 1)/3,
        D_2 = (1, -2, 1); Haralick 1984): c_20 = c_02 = 1, c_22 = -2/3. Condensation slope J_2 = J_q (J_s for Q_a):
        exact (gamma/tau) H(s) at the centre cell, 0 elsewhere (q varies independently of b and q_s in the data, so
        J_q is fixed by it). r_Ra (inputs with log10 Ra) = sum J_rho J_rho^ex / sum (J_rho^ex)^2, J_rho =
        sum_pq d Q^ / d log10 Ra(i + p, j + q), J_rho^ex = -(ln 10 / 2) Q_d (1 for the exact Q). Percentiles 5, 50, 95
        per run and class; pooled over the training runs with every wet cell and every DRY_STRIDE-th dry cell (as v035;
        the dry subsample differs from v035's in cell order only). Kink (as qc_stencil_kink.py): per bin of the DNS
        centre s (N_BINS bins on [-s_w, s_w], s_w = 99th percentile of s over the wet cells), the means over all cells
        of J_2,00, sum_pq J_2,pq, Q^ and the DNS Q. Networks: the 8 and v035 Q_a seeds 42-44.
        Checks: Q_a seed 42 per-run medians against the stored jacobian.npz; the s bins against the stored kink file.
  dns   As v035 part dns, every frame 0..1000 of the 2 test runs, for the 8 networks: domain means <Q>(t), time-mean
        profiles (t >= SPIN), e on frames 0..SPIN-1, SPIN..1000 and all, beta (frames >= SPIN); joint histograms of
        (Q, Q^) and snapshots at t* = argmax <Q_c>(t), t_q = argmin (t >= SPIN) for the best network of each version.
        Check: the DNS series and frames against the stored dns_vs_cnn.npz.
  figs [NAME ...]  From the outputs above and the stored references (only the named figures are saved, if names
        are given; added 2026-12-18): Q_test_errors_bar (e on the test runs, every network,
        ordered by error; as figures/presentation_extra/presentation_physics_given_all.png), Q_errors_by_run,
        Q_training_curves, Q_jacobian_stencils, Q_jacobian_by_run, Q_kink, Q_timeseries, Q_profiles, Q_joint,
        Q_snapshots; a layout check of every figure (text inside the canvas, no overlaps).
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
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

SIM = Path(__file__).resolve().parents[1]
ROOT = SIM                                         # folder holding v034/ .. v041/ (tests point it elsewhere)


def _load(name, path):
    mod = sys.modules.get(name)
    if mod is None:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return mod


V41 = _load("v041", SIM / "v041 stencil CNN.py")
T = V41.m                                          # the v034 module as modified by v039, v040, v041 (loader, layers)
pp = T.pp
V35 = _load("v035_train", SIM / "v035 stencil CNN.py")   # registers v035's layers (package "v035") for Q_a
QK = _load("qc_stencil_kink", SIM / "diagnostics" / "qc_stencil_kink.py")

OUT_DIR = SIM / "v040" / "analysis"
REF = {"errors": SIM / "v035" / "analysis_2" / "per_run_errors.csv",
       "jac": SIM / "v035" / "analysis_2" / "jacobian.npz",
       "dns": SIM / "v035" / "analysis_2" / "dns_vs_cnn.npz",
       "kink": SIM / "v039" / "qc_stencil_kink_Q_c_C4_Q_c_wbs_Q_c_C3" / "stencil_kink.npz"}
NAMES = ("Q_raw", "Q_wb", "Q_wbq", "Q_wbqqs")
NETS = tuple((v, n) for v in ("v040", "v041") for n in NAMES)
SEED = 42
QA, QA_SEEDS = ("v035", "Q_a"), (42, 43, 44)
CLASSES = ("all", "wet", "dry")
PCT = (5, 50, 95)
DRY_STRIDE = 8
BATCH = 8
SPIN = 25
NBIN = 240
N_BINS = QK.N_BINS
TEMPLATE_ORDER = ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (2, 1), (1, 2), (2, 2))   # jacobian_attribution.py
_D = {0: np.ones(3) / 3.0, 1: np.array([-1.0, 0.0, 1.0]) / 2.0, 2: np.array([1.0, -2.0, 1.0])}
_V = {ab: np.outer(_D[ab[0]], _D[ab[1]]).ravel() for ab in TEMPLATE_ORDER}   # z along rows (first index), y columns
U = np.stack([_V[ab] / np.linalg.norm(_V[ab]) for ab in TEMPLATE_ORDER], axis=1)
L9 = np.array([0.0, 1.0, 0.0, 1.0, -4.0, 1.0, 0.0, 1.0, 0.0])
OPS = {ab: (float(np.linalg.norm(_V[ab])), float(L9 @ _V[ab]) / float(np.linalg.norm(_V[ab])) ** 2)
       for ab in ((2, 0), (0, 2), (2, 2))}          # (|v_ab|, exact coefficient c_ab of L): 1, 1, -2/3
RA = r"\log_{10}\mathrm{Ra}"
IN_TEX = {"Q_raw": "b,q,q_s", "Q_wb": "b^*,q,q_s", "Q_wbq": "b^*,q^*,q_s", "Q_wbqqs": "b^*,q^*,q_s^*"}
NAME_COL = {"Q_raw": "tab:orange", "Q_wb": "tab:green", "Q_wbq": "tab:purple", "Q_wbqqs": "tab:brown"}
REF_COL = {"Q_a": "tab:red", "sum": "tab:blue", "C4": "tab:olive"}
VSTYLE = {"v040": ("--", "white"), "v041": ("-", None)}   # line style, marker face (None: filled)
PART_OUT = {"eval": ("per_run_errors.csv", "summary_eval.txt"),
            "jac": ("jacobian.npz", "kink.npz", "summary_jacobian.txt"),
            "dns": ("dns.npz", "summary_dns.txt"),
            "figs": tuple(f"{n}.png" for n in ("Q_test_errors_bar", "Q_errors_by_run", "Q_training_curves",
                                               "Q_jacobian_stencils", "Q_jacobian_by_run", "Q_kink", "Q_timeseries",
                                               "Q_profiles", "Q_joint", "Q_snapshots"))}
FIG_NAMES = tuple(n[:-4] for n in PART_OUT["figs"])
KINK_YLIM = (-0.1, 22.0)                           # y limits of the two slope rows of Q_kink (user's request, 2026-12-18)
CHECKS, ISSUES = [], []
SAVE_ONLY = None                                   # figs part: names of the figures to save (None: all)


def tag(key):
    return key.replace("/", "_")


def tex(key):
    if key == "v035/Q_a":
        return rf"$\hat Q(b^*,s,{RA})$"
    if key == "sum":
        return rf"$\hat Q_d(b^*,{RA})+\hat Q_c(b,s)$"
    if key == "C4":
        return r"$\hat Q_c(b,s)$"
    version, name = key.split("/")
    return rf"$\hat Q({IN_TEX[name]}" + (f",{RA}" if version == "v041" else "") + r")$"


def whisker(v):
    """Mean and non-negative error-bar lengths (mean - min, max - mean) of the values v."""
    m = float(np.mean(v))
    return m, [[max(m - float(np.min(v)), 0.0)], [max(float(np.max(v)) - m, 0.0)]]


def bar_label(key):
    """Two-line tick label of the test-error bar chart."""
    if key == "sum":
        return rf"$\hat Q_d(b^*,{RA})$" + "\n" + r"$+\hat Q_c(b,s)$"
    if key == "v035/Q_a":
        return r"$\hat Q(b^*,s,$" + "\n" + rf"${RA})$"
    v, n = key.split("/")
    return (rf"$\hat Q({IN_TEX[n]},$" + "\n" + rf"${RA})$") if v == "v041" else (rf"$\hat Q({IN_TEX[n]})$" + "\n ")


def refuse(paths):
    old = [str(p) for p in paths if Path(p).exists()]
    if old:
        sys.exit("refusing to overwrite: " + ", ".join(old))


# ============================================================
# 1. Models and data
# ============================================================

def load_setup(version, name):
    d = ROOT / version / name
    cfg = json.loads((d / "config.json").read_text())
    if cfg["target"] != "Q" or cfg["train_runs"] != T.TRAIN_RUNS or cfg["grid"] != [T.NZ, T.NY]:
        sys.exit(f"{d}/config.json: target {cfg['target']}, runs {cfg['train_runs']}, grid {cfg['grid']}")
    with np.load(d / "normalization_constants.npz") as f:
        input_norm = {str(c): (float(m), float(s)) for c, m, s in zip(f["inputs"], f["input_mean"], f["input_std"])}
        target_norm = (float(f["target_mean"]), float(f["target_std"]))
    summary = {s["seed"]: s for s in json.loads((d / "summary.json").read_text())}
    seeds = sorted(summary)
    models = {s: tf.keras.models.load_model(d / f"seed_{s}" / "model.keras", compile=False) for s in seeds}
    hist = {s: json.loads((d / f"seed_{s}" / "history.json").read_text()) for s in seeds}
    return {"key": f"{version}/{name}", "version": version, "name": name, "inputs": tuple(cfg["inputs"]),
            "input_norm": input_norm, "target_norm": target_norm, "seeds": seeds, "summary": summary,
            "models": models, "hist": hist}


def load_all(with_qa=True):
    """The 8 networks (seed 42 used) and, for the checks and the kink, v035 Q_a."""
    setups = [load_setup(v, n) for v, n in NETS]
    for su in setups:
        if SEED not in su["seeds"]:
            sys.exit(f"{su['key']}: seed {SEED} not trained")
    qa = load_setup(*QA) if with_qa else None
    if qa is not None and qa["seeds"] != list(QA_SEEDS):
        sys.exit(f"v035/Q_a seeds {qa['seeds']}, expected {QA_SEEDS}")
    return setups, qa


def best_keys(setups):
    """Per version, the network with the lowest validation loss of training (seed 42); test runs play no part."""
    out = {}
    for su in setups:
        v = su["summary"][SEED]["best_val_loss"]
        if su["version"] not in out or v < out[su["version"]][1]:
            out[su["version"]] = (su["key"], v)
    return {k: v[0] for k, v in out.items()}


def read_frames(label, frames, chans, need_s=True):
    """Raw fields of one run at `frames`: dict of (n, NZ, NY) float32 arrays for the channels in chans (b, q, q_s,
    q_minus_qs; q_s = exp(alpha (b - beta z)) from the stored float64 b, as v040's load_run), the DNS s (float32), Q_d,
    Q_c (float64), and the run constants."""
    p = T.run_paths(label)
    bou, h = pp.read_bou(p["bou"]), pp.read_humid(p["humid"])
    if bou["nz"] != T.NZ or bou["ny"] != T.NY or abs(bou["ly"] / bou["ny"] - 1.0 / bou["nz"]) > 1e-12 / bou["nz"]:
        sys.exit(f"{label}: grid {bou['nz']} x {bou['ny']}, ly {bou['ly']}; dz = dy = 1/NZ is assumed")
    if bou["pr"] != 1.0 or h["alpha"] != T.ALPHA or h["beta"] != T.BETA:
        sys.exit(f"{label}: Pr {bou['pr']}, alpha {h['alpha']}, beta {h['beta']}")
    zc, _, _ = pp.read_grid(p["grid"], bou["nz"], bou["ny"], bou["ly"])
    frames = [int(f) for f in frames]

    def get(kind, key):
        with np.load(p[kind]) as f:
            arr = f[key]
        if arr.ndim != 3 or arr.shape[:2] != (T.NZ, T.NY) or arr.shape[2] <= max(frames):
            raise ValueError(f"{label}: {key} has shape {arr.shape}")
        out = np.ascontiguousarray(np.moveaxis(arr[:, :, frames], -1, 0))
        del arr
        return out

    F = {}
    b = get("fields", "theta")
    if "q_s" in chans:
        F["q_s"] = pp.saturation(b, zc[None], h["alpha"], h["beta"]).astype(np.float32)
    if "b" in chans:
        F["b"] = b.astype(np.float32)
    del b
    if "q" in chans:
        F["q"] = get("q", "q").astype(np.float32)
    run = {"label": label, "ra": bou["ra"], "kappa": bou["ra"] ** -0.5, "gt": h["gamma"] / h["tau"],
           "alpha": h["alpha"], "ly": bou["ly"], "frames": frames, "fields": F}
    if need_s or "q_minus_qs" in chans:
        s = get("fields", "rel_q").astype(np.float32)
        if "q_minus_qs" in chans:
            F["q_minus_qs"] = s
        if need_s:
            run["s"] = s
    run["Qd"], run["Qc"] = get("qdc", "Q_d"), get("qdc", "Q_c")
    return run


def field_chans(setups):
    return sorted({c for su in setups if su for c in su["inputs"] if c != "log10_Ra"})


def model_inputs(su, run, idx=slice(None)):
    """Normalised inputs (n, NZ, NY, C) in the network's INPUTS order, as the training pipeline builds them
    (apply_input_norm in float32; the log10 Ra map from the float64 z-score cast to float32)."""
    n = len(next(iter(run["fields"].values()))[idx])
    X = np.empty((n, T.NZ, T.NY, len(su["inputs"])), np.float32)
    for k, c in enumerate(su["inputs"]):
        mean, std = su["input_norm"][c]
        if c == "log10_Ra":
            X[..., k] = np.float32((math.log10(run["ra"]) - mean) / std)
        else:
            x = run["fields"][c][idx].astype(np.float32, copy=True)
            x -= np.float32(mean)
            x /= np.float32(std)
            X[..., k] = x
    return X


def predict(su, seed, X):
    my, sy = su["target_norm"]
    out = [np.asarray(su["models"][seed](X[i:i + BATCH], training=False))[..., 0] for i in range(0, len(X), BATCH)]
    return my + sy * np.concatenate(out).astype(np.float64)


def beta(sum_pred, sum_dns, sum_qc):
    """(sum Q^ - sum Q) / sum Q_c (v035_q_analysis.py beta)."""
    if not sum_qc > 0:
        raise ValueError(f"sum Q_c = {sum_qc}: beta is undefined")
    return (sum_pred - sum_dns) / sum_qc


# ============================================================
# 2. Part eval
# ============================================================

def eval_run(evals, label):
    """evals: list of (setup, seeds). Records per (model, seed, set) of one run."""
    tr, va = list(T.frame_indices(T.TRAIN_FRAMES)), list(T.frame_indices(T.VAL_FRAMES))
    run = read_frames(label, tr + va, field_chans([su for su, _ in evals]), need_s=False)
    Q = run["Qd"] + run["Qc"]
    wet_all = run["Qc"] > 0
    sets = ({"train": np.arange(len(tr)), "val": np.arange(len(tr), len(tr) + len(va))} if label in T.TRAIN_RUNS
            else {"test": np.arange(len(tr) + len(va))})
    rec = []
    for st, idx in sets.items():
        acc = {}
        for b0 in range(0, len(idx), BATCH):
            ii = idx[b0:b0 + BATCH]
            y, wet = Q[ii], wet_all[ii]
            masks = {"all": np.ones_like(wet), "wet": wet, "dry": ~wet}
            for su, seeds in evals:
                X = model_inputs(su, run, ii)
                for s in seeds:
                    p = predict(su, s, X)
                    a = acc.setdefault((su["key"], s), {c: [0.0, 0.0] for c in CLASSES} | {"sp": 0.0, "sy": 0.0,
                                                                                            "sc": 0.0})
                    e2 = (p - y) ** 2
                    for c, m in masks.items():
                        a[c][0] += float(e2[m].sum())
                        a[c][1] += float(np.sum(y[m] ** 2))
                    a["sp"] += float(p.sum())
                    a["sy"] += float(y.sum())
                    a["sc"] += float(run["Qc"][ii].sum())
        for (key, s), a in acc.items():
            r = {"model": key, "seed": s, "run": label, "set": st, "ra": run["ra"], "kappa": run["kappa"],
                 "frac_wet": float(wet_all[idx].mean()), "beta": beta(a["sp"], a["sy"], a["sc"]),
                 "beta_zero": beta(0.0, a["sy"], a["sc"])}
            for c in CLASSES:
                r[f"rel_mse_{c}"] = a[c][0] / a[c][1]
                r[f"e_{c}"] = math.sqrt(a[c][0] / a[c][1])
            rec.append(r)
    del run, Q
    gc.collect()
    print(f"  eval {label} done", flush=True)
    return rec


def stored_rows(path, model, seed):
    if not Path(path).is_file():
        return {}
    return {(r["run"], r["set"]): r for r in csv.DictReader(open(path)) if r["model"] == model and int(r["seed"]) == seed}


def eval_checks(records, setups):
    """Validation loss recomputed vs summary.json; recomputed Q_a seed 42 vs the stored v035 errors."""
    out = []
    for su in setups:
        v = [r["rel_mse_all"] for r in records if r["model"] == su["key"] and r["set"] == "val"]
        if len(v) != len(T.TRAIN_RUNS):
            raise ValueError(f"{su['key']}: {len(v)} validation blocks")
        a, b = float(np.mean(v)), float(su["summary"][SEED]["best_val_loss"])
        out.append(f"{su['key']} seed {SEED}: validation loss recomputed {a:.6e} vs training {b:.6e} "
                   f"(relative difference {abs(a - b) / b:.1e})")
    st = stored_rows(REF["errors"], "Q_a", SEED)
    mine = [r for r in records if r["model"] == "v035/Q_a"]
    if mine and st:
        de = max(abs(r[f"e_{c}"] - float(st[(r["run"], r["set"])][f"e_{c}"])) / float(st[(r["run"], r["set"])][f"e_{c}"])
                 for r in mine for c in CLASSES)
        db = max(abs(r["beta"] - float(st[(r["run"], r["set"])]["beta"])) for r in mine)
        out.append(f"v035 Q_a seed {SEED} recomputed vs stored per_run_errors.csv ({len(mine)} rows): largest relative "
                   f"difference of e (all, wet, dry) {de:.1e}; largest |difference| of beta {db:.1e}")
    return out


def eval_summary(records, checks, setups):
    L = ["v040 (b, q, q_s -> Q) and v041 (b, q, q_s, log10 Ra -> Q), seed 42. e = sqrt(sum (Q^ - Q)^2 / sum Q^2) per",
         "run and set over every frame of the block(s); wet: DNS Q_c > 0; beta = (sum Q^ - sum Q) / sum Q_c; beta_0: Q^ = 0.",
         "", "1. Checks"] + ["   " + c for c in checks]
    L += ["", "2. Training: epochs, best epoch, best validation loss"]
    for su in setups:
        sm = su["summary"][SEED]
        L.append(f"   {su['key']:<13} {sm['epochs_run']:>4} {sm['best_epoch']:>4} {sm['best_val_loss']:.4e}")
    L += ["", "3. Per run and set: e all, e wet, e dry, beta (beta_0)"]
    for r in sorted(records, key=lambda r: (r["ra"], r["set"], r["model"], r["seed"])):
        L.append(f"   {r['run']:<15} {r['set']:<5} {r['model']:<13} {r['seed']:>3} {r['e_all']:.4f} {r['e_wet']:.4f} "
                 f"{r['e_dry']:.4f} {r['beta']:+.3e} ({r['beta_zero']:+.3e})")
    return "\n".join(L) + "\n"


def part_eval(setups, qa):
    evals = [(su, [SEED]) for su in setups] + ([(qa, [SEED])] if qa else [])
    records = []
    for label in T.TRAIN_RUNS + T.TEST_RUNS:
        records += eval_run(evals, label)
    checks = eval_checks(records, setups)
    keys = list(records[0])
    with open(OUT_DIR / "per_run_errors.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(records)
    text = eval_summary(records, checks, setups)
    (OUT_DIR / "summary_eval.txt").write_text(text)
    print(text)


# ============================================================
# 3. Part jac (Jacobians and kink)
# ============================================================

def explained_frames():
    va = list(T.frame_indices(T.VAL_FRAMES))
    sel = np.unique(np.linspace(0, len(va) - 1, min(QK.N_FRAMES, len(va))).round().astype(int))
    return [va[i] for i in sel]


def per_cell(su, J, run, qs_patch, qd_c):
    """Per-cell quantities (docstring): Jb, JbT, Jp, JpT (q_s inputs), J2, Jqs, Jr, Jr_ex."""
    inputs = su["inputs"]
    f = (1.0 / T.NZ) ** 2 / run["kappa"]
    jb = J[:, inputs.index("b")]
    q = {"Jb": jb * f}
    q["JbT"] = q["Jb"] @ U
    if "q_s" in inputs:
        jq_s = J[:, inputs.index("q_s")]
        q["Jp"] = (jb + run["alpha"] * qs_patch * jq_s) * f
        q["JpT"] = q["Jp"] @ U
        q["Jqs"] = jq_s
    q["J2"] = J[:, inputs.index("q" if "q" in inputs else "q_minus_qs")]
    if "log10_Ra" in inputs:
        q["Jr"] = J[:, inputs.index("log10_Ra")].sum(axis=1)
        q["Jr_ex"] = -0.5 * math.log(10.0) * qd_c
    return q


def describe(q, mask):
    out = {"n": int(mask.sum())}
    for k, v in q.items():
        if k != "Jr_ex":
            out[k] = np.percentile(v[mask], PCT, axis=0)
    if "Jr" in q:
        den = float(np.sum(q["Jr_ex"][mask] ** 2))
        out["r_ra"] = float(np.sum(q["Jr"][mask] * q["Jr_ex"][mask])) / den if den > 0 else float("nan")
    return out


def bin_sums(s, values, edges):
    """Per bin of s (qc_stencil_kink.bin_means' rule): counts and sums of each array in values."""
    k = np.digitize(s, edges[1:-1])
    inside = (s >= edges[0]) & (s <= edges[-1])
    n = np.bincount(k[inside], minlength=len(edges) - 1)
    return n, {nm: np.bincount(k[inside], weights=np.asarray(v, np.float64)[inside], minlength=len(edges) - 1)
               for nm, v in values.items()}


def jac_data(chans):
    rows, cols = QK.sample_cells(T.NZ, T.NY)
    frames = explained_frames()
    data = {}
    for label in T.TRAIN_RUNS:
        run = read_frames(label, frames, chans)
        run["c_s"] = QK.centre(run["s"].astype(np.float64), rows, cols)
        run["c_qc"] = QK.centre(run["Qc"], rows, cols)
        run["c_qd"] = QK.centre(run["Qd"], rows, cols)
        run["qs_patch"] = (QK.patches(run["fields"]["q_s"][..., None], rows, cols).reshape(-1, 9).astype(np.float64)
                           if "q_s" in run["fields"] else None)
        del run["Qd"], run["Qc"], run["s"]
        data[label] = run
        print(f"  jac data {label}: {len(run['c_s'])} cells", flush=True)
    return data, rows, cols


def jac_model(su, seed, data, rows, cols, edges):
    """stats[(run or 'train', class)], kink sums, per-run cell counts for one network and seed."""
    pm = QK.patch_model(su["models"][seed])
    my, sy = su["target_norm"]
    scale = np.array([sy / su["input_norm"][c][1] for c in su["inputs"]])[None, :, None]
    stats, pool, kn, ks = {}, {}, None, {}
    for label, run in data.items():
        P = QK.patches(model_inputs(su, run), rows, cols)
        yn, g = QK.predict_and_grad(pm, P)
        q = per_cell(su, g * scale, run, run["qs_patch"], run["c_qd"])
        wet = run["c_qc"] > 0
        masks = {"all": np.ones_like(wet), "wet": wet, "dry": ~wet}
        for c, m in masks.items():
            stats[(label, c)] = describe(q, m)
        keep = wet | (np.cumsum(~wet) % DRY_STRIDE == 1) & ~wet
        for k, v in q.items():
            pool.setdefault(k, []).append(v[keep].astype(np.float32 if v.ndim > 1 else np.float64))
        pool.setdefault("_wet", []).append(wet[keep])
        n, sums = bin_sums(run["c_s"], {"q": my + sy * yn, "jc": q["J2"][:, 4], "js": q["J2"].sum(axis=1)}, edges)
        kn = n if kn is None else kn + n
        for k, v in sums.items():
            ks[k] = ks.get(k, 0) + v
    wet = np.concatenate(pool.pop("_wet"))
    pooled = {k: np.concatenate(v).astype(np.float64) for k, v in pool.items()}
    for c, m in {"all": np.ones_like(wet), "wet": wet, "dry": ~wet}.items():
        stats[("train", c)] = describe(pooled, m)
    return stats, kn, ks


def stored_jac_check(stats, path):
    """Q_a seed 42 per-run medians vs the stored v035 jacobian.npz: largest |difference| / max |stored| per quantity."""
    if not Path(path).is_file():
        return "stored jacobian.npz not found: check skipped"
    out = {}
    with np.load(path, allow_pickle=True) as z:
        for (label, c), d in stats.items():
            if label == "train":
                continue
            for mine, theirs in (("JbT", "JbT"), ("Jb", "Jb"), ("J2", "Js"), ("Jr", "Jr")):
                k = f"Q_a__{SEED}__{label}__{c}__{theirs}"
                if k in z.files:
                    ref = np.asarray(z[k])[1]
                    out[mine] = max(out.get(mine, 0.0), float(np.max(np.abs(d[mine][1] - ref)) / np.max(np.abs(ref))))
            k = f"Q_a__{SEED}__{label}__{c}__n"
            if k in z.files and int(z[k]) != d["n"]:
                out["n"] = f"cell counts differ at {label} {c}: {d['n']} vs {int(z[k])}"
    return ("v035 Q_a seed 42 per-run medians vs stored jacobian.npz: largest |difference| / max|stored|: "
            + ", ".join(f"{k} {v:.1e}" if isinstance(v, float) else v for k, v in out.items()))


def save_jac(allstats, path):
    d = {}
    for (key, s), stats in allstats.items():
        for (label, c), st in stats.items():
            for k, v in st.items():
                d[f"{tag(key)}__{s}__{label}__{c}__{k}"] = np.asarray(v)
    np.savez_compressed(path, **d)


def grid_text(v9):
    return " / ".join(" ".join(f"{x:+8.3f}" for x in v9[3 * p:3 * p + 3]) for p in (2, 1, 0))


def op_text(med):
    return " ".join(f"c_{a}{b} {med[TEMPLATE_ORDER.index((a, b))] / OPS[(a, b)][0]:+.3f}" for a, b in OPS)


def jac_summary(allstats, checks, gt, edges, kn, kmeans, keys):
    L = ["Jacobians of the v040/v041 networks (seed 42) and v035 Q_a at v035's explained cells; raw units; medians [model].",
         "Jt_b = (dz^2/kappa) dQ^/db; Jt_b|| = (dz^2/kappa)(dQ^/db + alpha q_s dQ^/dq_s) (slope along the data); exact on",
         f"dry cells: L, c_20 = c_02 = 1, c_22 = -2/3. J_2 = dQ^/dq (dQ^/ds for Q_a): exact centre gamma/tau = {gt:g} on wet",
         "cells, 0 elsewhere. r_Ra: 1 for the exact Q. Stencils printed z+1 / z / z-1, columns y-1 y y+1.", "",
         "Checks:"] + ["  " + c for c in checks] + [""]
    for key, s in keys:
        st = allstats[(key, s)]
        L.append(f"=== {key} seed {s} (pooled over the 8 training runs)")
        for c in ("dry", "wet"):
            d = st[("train", c)]
            L.append(f"  {c} (n {d['n']}): Jt_b {grid_text(d['Jb'][1])}; {op_text(d['JbT'][1])}")
            if "Jp" in d:
                L.append(f"  {'':>{len(c) + 9}}Jt_b|| {grid_text(d['Jp'][1])}; {op_text(d['JpT'][1])}")
            L.append(f"  {'':>{len(c) + 9}}J_2 {grid_text(d['J2'][1])}; centre {d['J2'][1][4]:+.3f}, "
                     f"patch sum {d['J2'][1].sum():+.3f}")
            if "Jqs" in d:
                L.append(f"  {'':>{len(c) + 9}}J_q_s {grid_text(d['Jqs'][1])}")
        if "r_ra" in st[("train", "all")]:
            L.append("  r_Ra: all " + " ".join(f"{c} {st[('train', c)]['r_ra']:+.3f}" for c in CLASSES))
        L.append("  per run, dry: " + "; ".join(
            f"{l}: {op_text(st[(l, 'dry')]['JpT' if 'JpT' in st[(l, 'dry')] else 'JbT'][1])}"
            for l in T.TRAIN_RUNS))
        L.append("")
    L += ["Kink: per bin of the centre s, mean over all cells of the DNS Q, then per network Q^, J_2,00, sum J_2",
          "   s_lo s_hi n | DNS Q | " + " | ".join(f"{k} {s}" for k, s in keys)]
    for b in range(len(kn)):
        row = f"   {edges[b]:+.2e} {edges[b + 1]:+.2e} {kn[b]:>7d} | {kmeans['dns_q'][b]:+.3e}"
        for k, s in keys:
            t = f"{tag(k)}__{s}"
            row += f" | {kmeans['q__' + t][b]:+.3e} {kmeans['jc__' + t][b]:+7.3f} {kmeans['js__' + t][b]:+7.3f}"
        L.append(row)
    return "\n".join(L) + "\n"


def part_jac(setups, qa):
    chans = field_chans(setups + [qa])
    data, rows, cols = jac_data(chans)
    gts = {run["gt"] for run in data.values()}
    if len(gts) != 1:
        sys.exit(f"gamma/tau differs between runs: {gts}")
    gt = gts.pop()
    S = np.concatenate([run["c_s"] for run in data.values()])
    QC = np.concatenate([run["c_qc"] for run in data.values()])
    QD = np.concatenate([run["c_qd"] for run in data.values()])
    wet = QC > 0
    s_w = float(np.percentile(S[wet], 99))
    edges = np.linspace(-s_w, s_w, N_BINS + 1)
    checks = []
    if Path(REF["kink"]).is_file():
        with np.load(REF["kink"]) as z:
            se = np.asarray(z["edges"])
        checks.append(f"s bins vs stored kink file: largest |edge difference| {float(np.max(np.abs(se - edges))):.1e} "
                      f"(s_w {s_w:.6e})" if se.shape == edges.shape else f"s bins: stored {se.shape}, here {edges.shape}")
    kn, dsum = bin_sums(S, {"dns_q": QD + QC, "dns_qc": QC, "exact_qc": gt * np.maximum(S, 0.0)}, edges)
    kmeans = {k: np.where(kn > 0, v / np.maximum(kn, 1), np.nan) for k, v in dsum.items()}
    keys = [(su["key"], SEED) for su in setups] + [(qa["key"], s) for s in qa["seeds"]]
    allstats = {}
    for su in setups + [qa]:
        for s in ([SEED] if su is not qa else qa["seeds"]):
            t0 = time.time()
            stats, n, sums = jac_model(su, s, data, rows, cols, edges)
            if not np.array_equal(n, kn):
                raise ValueError(f"{su['key']} {s}: bin counts differ from the DNS pass")
            allstats[(su["key"], s)] = stats
            for k, v in sums.items():
                kmeans[f"{k}__{tag(su['key'])}__{s}"] = np.where(kn > 0, v / np.maximum(kn, 1), np.nan)
            print(f"  jac {su['key']} seed {s}: {time.time() - t0:.0f} s", flush=True)
    checks.append(stored_jac_check(allstats[(qa["key"], SEED)], REF["jac"]))
    save_jac(allstats, OUT_DIR / "jacobian.npz")
    np.savez_compressed(OUT_DIR / "kink.npz", edges=edges, counts=kn, gamma_tau=gt, n_wet=int(wet.sum()),
                        **{f"bin__{k}": v for k, v in kmeans.items()})
    text = jac_summary(allstats, checks, gt, edges, kn, kmeans, keys)
    (OUT_DIR / "summary_jacobian.txt").write_text(text)
    print(text)


# ============================================================
# 4. Part dns (test runs, every frame)
# ============================================================

def npz_shape(path, key):
    """Shape of a stored array from its .npy header (no data read)."""
    import zipfile
    with zipfile.ZipFile(path) as zf, zf.open(f"{key}.npy") as fh:
        major, _ = np.lib.format.read_magic(fh)
        hdr = np.lib.format.read_array_header_1_0 if major == 1 else np.lib.format.read_array_header_2_0
        return hdr(fh)[0]


def dns_run(setups, best, label):
    nt = int(npz_shape(T.run_paths(label)["fields"], "theta")[2])
    run = read_frames(label, list(range(nt)), field_chans(setups), need_s=False)
    q = run.pop("Qd")
    q += run["Qc"]
    qc = run.pop("Qc").astype(np.float32)
    dm_c = qc.mean(axis=(1, 2), dtype=np.float64)
    frames = {"t_star": SPIN + int(np.argmax(dm_c[SPIN:])), "t_quiet": SPIN + int(np.argmin(dm_c[SPIN:]))}
    lo, hi = np.percentile(q[SPIN::10], [0.01, 99.99])
    edges = np.linspace(lo, hi, NBIN + 1)
    r = {"label": label, "ra": run["ra"], "ly": run["ly"], "frames": frames, "dm": q.mean(axis=(1, 2)), "dm_c": dm_c,
         "prof": q[SPIN:].mean(axis=(0, 2)), "range": (float(lo), float(hi)), "snap": {}, "pred": {}, "joint": {}}
    for w, fr in frames.items():
        r["snap"][("dns", w)] = q[fr].copy()
    for b0 in range(0, nt, BATCH):
        ii = np.arange(b0, min(b0 + BATCH, nt))
        y = q[ii]
        late = ii >= SPIN
        for su in setups:
            p = predict(su, SEED, model_inputs(su, run, ii))
            a = r["pred"].setdefault(su["key"], {"dm": np.zeros(nt), "prof": np.zeros(T.NZ), "sse": np.zeros(nt),
                                                  "sy2": np.zeros(nt)})
            a["dm"][ii] = p.mean(axis=(1, 2))
            a["sse"][ii] = ((p - y) ** 2).sum(axis=(1, 2))
            a["sy2"][ii] = (y ** 2).sum(axis=(1, 2))
            if late.any():
                a["prof"] += p[late].sum(axis=(0, 2)) / ((nt - SPIN) * T.NY)
            if su["key"] in best.values():
                if late.any():
                    h, _, _ = np.histogram2d(y[late].ravel(), p[late].ravel(), bins=(edges, edges))
                    r["joint"][su["key"]] = r["joint"].get(su["key"], 0) + h
                for w, fr in frames.items():
                    if fr in ii:
                        r["snap"][(su["key"], w)] = p[list(ii).index(fr)].copy()
    del run, q, qc
    gc.collect()
    print(f"  dns {label} done; t* {frames['t_star']}, t_q {frames['t_quiet']}", flush=True)
    return r


def dns_err(a, sl):
    return math.sqrt(float(a["sse"][sl].sum() / a["sy2"][sl].sum()))


def part_dns(setups):
    best = best_keys(setups)
    res = {l: dns_run(setups, best, l) for l in T.TEST_RUNS}
    checks = []
    if Path(REF["dns"]).is_file():
        with np.load(REF["dns"]) as z:
            for l, r in res.items():
                d = max(float(np.max(np.abs(r[k] - z[f"{l}__{k}"]))) / float(np.max(np.abs(z[f"{l}__{k}"])))
                        for k in ("dm", "dm_c", "prof"))
                fr = list(z[f"{l}__frames"]) == [r["frames"]["t_star"], r["frames"]["t_quiet"]]
                checks.append(f"{l}: DNS <Q>(t), <Q_c>(t), profile vs stored dns_vs_cnn.npz: largest relative "
                              f"difference {d:.1e}; t*, t_q equal: {fr}")
    d = {}
    for l, r in res.items():
        d[f"{l}__dm"], d[f"{l}__dm_c"], d[f"{l}__prof"] = r["dm"], r["dm_c"], r["prof"]
        d[f"{l}__frames"] = np.array([r["frames"]["t_star"], r["frames"]["t_quiet"]])
        d[f"{l}__range"], d[f"{l}__ly"], d[f"{l}__ra"] = np.array(r["range"]), r["ly"], r["ra"]
        for key, a in r["pred"].items():
            for k, v in a.items():
                d[f"{l}__{tag(key)}__{k}"] = v
        for key, h in r["joint"].items():
            d[f"{l}__{tag(key)}__joint"] = h
        for (key, w), f in r["snap"].items():
            d[f"{l}__{tag(key)}__snap_{w}"] = f
    d["best"] = np.array([best["v040"], best["v041"]])
    np.savez_compressed(OUT_DIR / "dns.npz", **d)
    L = ["Networks against the DNS on every frame of the test runs (seed 42). e over the frames named; beta =",
         f"(mean_t <Q^> - mean_t <Q>) / mean_t <Q_c>, frames >= {SPIN}; best per version (lowest validation loss): "
         f"{best['v040']}, {best['v041']}.", "", "Checks:"] + ["  " + c for c in checks] + [""]
    for l, r in res.items():
        dm, dmc = r["dm"][SPIN:].mean(), r["dm_c"][SPIN:].mean()
        L.append(f"=== {l}: t* = {r['frames']['t_star']}, t_q = {r['frames']['t_quiet']}; beta_0 = {beta(0.0, dm, dmc):+.3e}")
        for key, a in r["pred"].items():
            L.append(f"  {key:<13} e all {dns_err(a, slice(None)):.4f}  e 0..{SPIN - 1} {dns_err(a, slice(0, SPIN)):.4f}  "
                     f"e {SPIN}.. {dns_err(a, slice(SPIN, None)):.4f}  beta {beta(a['dm'][SPIN:].mean(), dm, dmc):+.3e}")
        L.append("")
    (OUT_DIR / "summary_dns.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ============================================================
# 5. Part figs
# ============================================================

def check_layout(fig, name):
    """Text boxes (titles, axis labels, tick labels inside the limits, legends, suptitle): inside the canvas and not
    overlapping one another (as tmp/v035_redraw/redraw_analysis_2.py)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    boxes = []

    def add(t_, t):
        if t is not None and t.get_visible() and t.get_text():
            boxes.append((f"{t_}:{t.get_text()[:28]}", t.get_window_extent(r)))
    for i, ax in enumerate(fig.axes):
        if not ax.axison:
            continue
        for t in (ax.title, ax.xaxis.label, ax.yaxis.label):
            add(f"ax{i}", t)
        for nm, axis, lim in (("xtick", ax.xaxis, ax.get_xlim()), ("ytick", ax.yaxis, ax.get_ylim())):
            lo, hi = sorted(lim)
            for tick in axis.get_major_ticks():
                if lo <= tick.get_loc() <= hi:
                    add(f"ax{i} {nm}", tick.label1)
                    add(f"ax{i} {nm}", tick.label2)
        if ax.get_legend() is not None:
            boxes.append((f"ax{i} legend", ax.get_legend().get_window_extent(r)))
    for k, lg in enumerate(fig.legends):
        boxes.append((f"figure legend {k}", lg.get_window_extent(r)))
    if fig._suptitle is not None:
        add("suptitle", fig._suptitle)
    out = [n for n, b in boxes if b.x0 < -0.5 or b.y0 < -0.5 or b.x1 > W + 0.5 or b.y1 > H + 0.5]
    over = [(a, c) for k, (a, b) in enumerate(boxes) for (c, d) in boxes[k + 1:] if b.overlaps(d)]
    print(f"  {name}: {len(boxes)} text boxes; outside the canvas {out}; overlapping {over}", flush=True)
    if out or over:
        ISSUES.append(name)


def save(fig, name, dpi=200):
    if SAVE_ONLY is not None and name not in SAVE_ONLY:
        plt.close(fig)
        return
    check_layout(fig, name)
    fig.savefig(OUT_DIR / f"{name}.png", dpi=dpi)
    plt.close(fig)


def ra_tex(label, ra):
    m, e = f"{ra:.2e}".split("e")
    m, e = float(m), int(e)
    return r"$\mathrm{Ra}=" + (rf"10^{{{e}}}" if abs(m - 1.0) < 1e-9 else rf"{m:g}\times10^{{{e}}}") + "$"


def ra_axis(ax, xlabel):
    ax.set_xscale("log")
    ax.set_xlim(6e5, 2.5e8)
    ax.grid(True, which="major", ls=":", alpha=0.5)
    if xlabel:
        ax.set_xlabel(r"$\mathrm{Ra}$", fontsize=12)


def net_style(key):
    version, name = key.split("/")
    ls, mfc = VSTYLE[version]
    return {"color": NAME_COL[name], "ls": ls, "mfc": mfc}


def stencil(ax, M, lim):
    ax.imshow(M, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim)
    for a in range(3):
        for c in range(3):
            ax.text(c, a, f"{M[a, c]:+.3g}", ha="center", va="center", fontsize=9,
                    color="w" if abs(M[a, c]) > 0.6 * lim else "k")
    ax.set_xticks([0, 1, 2], [r"$y-1$", r"$y$", r"$y+1$"])
    ax.set_yticks([0, 1, 2], [r"$z-1$", r"$z$", r"$z+1$"])


def load_fig_data():
    recs = list(csv.DictReader(open(OUT_DIR / "per_run_errors.csv")))
    for r in recs:
        for k in ("ra", "e_all", "e_wet", "e_dry", "beta"):
            r[k] = float(r[k])
    ref = [r for r in csv.DictReader(open(REF["errors"])) if r["model"] in ("Q_a", "sum")]
    for r in ref:
        for k in ("ra", "e_all", "e_wet", "e_dry"):
            r[k] = float(r[k])
    summ = {f"{v}/{n}": json.loads((ROOT / v / n / "summary.json").read_text()) for v, n in NETS}
    hist = {f"{v}/{n}": json.loads((ROOT / v / n / f"seed_{SEED}" / "history.json").read_text()) for v, n in NETS}
    best = {}
    for key, sm in summ.items():
        s = [x for x in sm if x["seed"] == SEED][0]
        v = key.split("/")[0]
        if v not in best or s["best_val_loss"] < best[v][1]:
            best[v] = (key, s["best_val_loss"])
    return recs, ref, summ, hist, {v: k for v, (k, _) in best.items()}


def fig_bar(recs, ref):
    runs = (("Ra_8.7e6_Pr_1", "tab:blue", r"$\mathrm{Ra}=8.7\times10^6$"),
            ("Ra_1.5e8_Pr_1", "tab:red", r"$\mathrm{Ra}=1.5\times10^8$"))
    rows = []
    for v, n in NETS:
        key = f"{v}/{n}"
        rows.append((bar_label(key), 1, {l: np.array([r["e_all"] for r in recs if r["model"] == key and r["set"] == "test"
                                                and r["run"] == l and int(r["seed"]) == SEED]) for l, _, _ in runs}))
    for m, key in (("Q_a", "v035/Q_a"), ("sum", "sum")):
        rows.append((bar_label(key), 3, {l: np.array([r["e_all"] for r in ref if r["model"] == m and r["set"] == "test"
                                                and r["run"] == l]) for l, _, _ in runs}))
    for lab, n, v in rows:
        if any(len(v[l]) != n for l, _, _ in runs):
            raise ValueError(f"{lab}: seeds {[len(v[l]) for l, _, _ in runs]}, expected {n}")
    rows.sort(key=lambda x: -np.mean([x[2][l].mean() for l, _, _ in runs]))
    fig, ax = plt.subplots(figsize=(20, 7), layout="constrained")
    for k, (lab, n, v) in enumerate(rows):
        for o, (l, col, rlab) in enumerate(runs):
            x, e = k + (o - 0.5) * 0.38, v[l]
            ax.bar(x, e.mean(), width=0.36, color=col, alpha=0.85, label=rlab if k == 0 else None)
            if n > 1:
                ax.errorbar(x, *whisker(e), color="k", capsize=4)
    ax.set_xticks(range(len(rows)), [lab for lab, _, _ in rows], fontsize=10)
    ax.set_yscale("log")
    ax.axhline(1.0, color="0.5", ls=":", label=r"$e=1$: $\hat Q=0$")
    ax.grid(True, axis="y", which="both", ls=":", alpha=0.5)
    ax.set_ylabel(r"$e=\sqrt{\sum_c(\hat Q_c-Q_c)^2/\sum_c Q_c^2}$, test run (both blocks)", fontsize=12)
    h, l = ax.get_legend_handles_labels()
    h.append(Line2D([], [], color="k", marker="_", ls="", ms=10))
    l.append("mean over 3 seeds, whisker: min to max")
    h.append(Line2D([], [], ls="", marker=""))
    l.append(r"no whisker: one seed (42);  $^*$: whitened $3\times3$ patch")
    ax.legend(h, l, fontsize=9, loc="upper right")
    save(fig, "Q_test_errors_bar")


def fig_errors(recs, ref):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharey=True, sharex=True, layout="constrained")
    offs = dict(zip(NAMES, (0.93, 0.97, 1.03, 1.07)))
    for i, v in enumerate(("v040", "v041")):
        for j, cls in enumerate(CLASSES):
            ax = axes[i][j]
            for m, key, f in (("Q_a", "v035/Q_a", 0.9), ("sum", "sum", 1.1)):
                for st, mk in (("val", "o"), ("test", "*")):
                    for l in sorted({r["run"] for r in ref if r["set"] == st}):
                        e = np.array([r[f"e_{cls}"] for r in ref if r["model"] == m and r["set"] == st and r["run"] == l])
                        ra = [r["ra"] for r in ref if r["run"] == l][0]
                        ax.errorbar(ra * f, *whisker(e), fmt=mk,
                                    ms=11 if mk == "*" else 5, color=REF_COL[m], alpha=0.6, elinewidth=1, capsize=2)
            for n in NAMES:
                key = f"{v}/{n}"
                for st, mk in (("val", "o"), ("test", "*")):
                    rs = [r for r in recs if r["model"] == key and r["set"] == st]
                    ax.plot([r["ra"] * offs[n] for r in rs], [r[f"e_{cls}"] for r in rs], mk, color=NAME_COL[n],
                            ms=13 if mk == "*" else 7, mfc=VSTYLE[v][1], ls="")
            ax.axhline(1.0, color="0.5", ls=":", lw=1)
            ax.set_yscale("log")
            ra_axis(ax, xlabel=i == 1)
            ax.set_title(("without " if v == "v040" else "with ") + rf"${RA}$: "
                         + {"all": "all cells", "wet": r"wet, $Q_c^{\mathrm{DNS}}>0$", "dry": r"dry, $Q_c^{\mathrm{DNS}}=0$"}[cls],
                         fontsize=12)
        axes[i][0].set_ylabel(r"$e=\sqrt{\sum(\hat Q-Q)^2/\sum Q^2}$", fontsize=12)
    handles = [Line2D([], [], marker="o", ls="", color=NAME_COL[n], label=tex(f"v041/{n}").replace(rf",{RA}", "")
                      .replace(r"\hat Q(", r"(")) for n in NAMES]
    handles += [Line2D([], [], marker="o", ls="", color=REF_COL["Q_a"], label=tex("v035/Q_a") + " (3 seeds)"),
                Line2D([], [], marker="o", ls="", color=REF_COL["sum"], label=tex("sum") + " (3 seeds)"),
                Line2D([], [], marker="o", ls="", color="0.4", label="validation block"),
                Line2D([], [], marker="*", ls="", color="0.4", ms=11, label="test run (both blocks)"),
                Line2D([], [], color="0.5", ls=":", label=r"$e=1$: $\hat Q=0$")]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, fontsize=10)
    save(fig, "Q_errors_by_run")


def fig_training(hist, summ):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), sharey=True, layout="constrained")
    for ax, v in zip(axes, ("v040", "v041")):
        for n in NAMES:
            key = f"{v}/{n}"
            h = hist[key]
            ep = np.arange(1, len(h["loss"]) + 1)
            ax.plot(ep, h["loss"], color=NAME_COL[n], lw=1.2, ls="-")
            ax.plot(ep, h["val_loss"], color=NAME_COL[n], lw=1.2, ls="--")
            b = [x for x in summ[key] if x["seed"] == SEED][0]["best_epoch"]
            ax.plot(b, h["val_loss"][b - 1], "o", color=NAME_COL[n])
        ax.set_yscale("log")
        ax.set_xlabel("epoch")
        ax.grid(True, which="both", ls=":", alpha=0.5)
        ax.set_title(("without " if v == "v040" else "with ") + rf"${RA}$ (seed 42)", fontsize=12)
    axes[0].set_ylabel(r"$\frac{1}{8}\sum_{r}\frac{\sum_c(\hat Q-Q)^2}{\sum_c Q^2}$", fontsize=13)
    handles = [Line2D([], [], color=NAME_COL[n], label=tex(f"v040/{n}").replace(r"\hat Q(", r"(")) for n in NAMES]
    handles += [Line2D([], [], color="0.4", ls="-", label="training"), Line2D([], [], color="0.4", ls="--", label="validation"),
                Line2D([], [], color="0.4", marker="o", ls="", label="best validation epoch")]
    fig.legend(handles=handles, loc="outside lower center", ncol=7, fontsize=10)
    save(fig, "Q_training_curves")


def jstat(z, t, s, label, cls, q):
    k = f"{t}__{s}__{label}__{cls}__{q}"
    return np.asarray(z[k]) if k in z.files else None


def seed_med(z, t, seeds, label, cls, q, i=1):
    v = [jstat(z, t, s, label, cls, q) for s in seeds]
    return None if any(x is None for x in v) else np.mean([x[i] if np.ndim(x) else x for x in v], axis=0)


def fig_stencils(jz, rz, best, gt):
    exact = {"Jb": L9, "Jp": L9, "Jbw": L9, "J2w": np.r_[np.zeros(4), gt, np.zeros(4)], "J2d": np.zeros(9)}
    rows = [("exact", r"exact $Q$")]
    rows += [("Q_a", tex("v035/Q_a")), ("sum", rf"$\hat Q_d(b^*,{RA})$" + "\n" + r"$+\,\hat Q_c(b,s)$")]
    rows += [(best[v], tex(best[v]) + "\n(best, seed 42)") for v in ("v040", "v041")]
    cols = (("Jb", "dry", r"$\frac{\Delta z^2}{\kappa}\partial\hat Q/\partial b$, dry"),
            ("Jp", "dry", r"$\frac{\Delta z^2}{\kappa}(\partial_b\hat Q+\alpha q_s\partial_{q_s}\hat Q)$, dry"),
            ("Jb", "wet", r"$\frac{\Delta z^2}{\kappa}\partial\hat Q/\partial b$, wet"),
            ("J2", "wet", r"$\partial\hat Q/\partial q$ ($\partial s$ for refs), wet"),
            ("J2", "dry", r"$\partial\hat Q/\partial q$ ($\partial s$ for refs), dry"))
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(17, 3.1 * len(rows) + 1), squeeze=False, layout="constrained")
    for i, (key, lab) in enumerate(rows):
        for j, (q, cls, title) in enumerate(cols):
            ax = axes[i][j]
            if key == "exact":
                M = exact[{"Jb": "Jb" if cls == "dry" else "Jbw", "Jp": "Jp", "J2": "J2w" if cls == "wet" else "J2d"}[q]]
            elif key in ("Q_a", "sum"):
                M = None if q == "Jp" else seed_med(rz, key, QA_SEEDS, "train", cls, {"Jb": "Jb", "J2": "Js"}[q])
            else:
                M = seed_med(jz, tag(key), (SEED,), "train", cls, q)
            if M is None:
                ax.axis("off")
                ax.text(0.5, 0.5, "no $q_s$ input", ha="center", va="center", fontsize=10, transform=ax.transAxes)
            else:
                stencil(ax, np.asarray(M).reshape(3, 3), 5.0 if q in ("Jb", "Jp") else gt)
            if i == 0:
                ax.set_title(title, fontsize=10)
            if j == 0:
                ax.set_ylabel(lab, fontsize=10)
    fig.suptitle(r"median over the cells of the 8 training runs (references: mean over 3 seeds); wet: $Q_c^{\mathrm{DNS}}>0$; "
                 r"colour scale $\pm5$ ($b$), $\pm\gamma/\tau$ ($q$, $s$)", fontsize=12)
    save(fig, "Q_jacobian_stencils")


def fig_jac_by_run(jz, rz, best, gt, ra_of):
    def op(d, ab):
        return d[TEMPLATE_ORDER.index(ab)] / OPS[ab][0]
    panels = (((2, 0), r"$\partial_z^2$ coefficient, dry", OPS[(2, 0)][1]),
              ((0, 2), r"$\partial_y^2$ coefficient, dry", OPS[(0, 2)][1]),
              ((2, 2), r"$\partial_z^2\partial_y^2$ coefficient, dry", OPS[(2, 2)][1]),
              ("c", r"$\partial\hat Q/\partial q$ ($\partial s$), centre, wet", gt),
              ("s", r"$\partial\hat Q/\partial q$ ($\partial s$), patch sum, wet", gt),
              ("r", r"$r_{\mathrm{Ra}}$, all cells", 1.0))
    series = [(best[v], (SEED,), jz, tag(best[v])) for v in ("v040", "v041")] + [("Q_a", QA_SEEDS, rz, "Q_a"),
                                                                              ("sum", QA_SEEDS, rz, "sum")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), sharex=True, layout="constrained")
    for n, (ax, (what, ylab, refv)) in enumerate(zip(axes.ravel(), panels)):
        ax.axhline(refv, color="k", ls="--", lw=1.2)
        for k, (key, seeds, z, t) in enumerate(series):
            f = 10 ** (0.015 * (k - 1.5))
            col = REF_COL[key] if key in ("Q_a", "sum") else NAME_COL[key.split("/")[1]]
            mfc = None if key in ("Q_a", "sum") else VSTYLE[key.split("/")[0]][1]
            for l in T.TRAIN_RUNS:
                vals = []
                for s in seeds:
                    if isinstance(what, tuple):
                        q = "JpT" if jstat(z, t, s, l, "dry", "JpT") is not None else "JbT"
                        d = jstat(z, t, s, l, "dry", q)
                        vals.append(None if d is None else op(d[1], what))
                    elif what in ("c", "s"):
                        d = jstat(z, t, s, l, "wet", "J2" if z is jz else "Js")
                        vals.append(None if d is None else (d[1][4] if what == "c" else float(np.sum(d[1]))))
                    else:
                        d = jstat(z, t, s, l, "all", "r_ra" if z is jz else "r_rho")
                        vals.append(None if d is None else float(d))
                if any(x is None for x in vals):
                    continue
                v = np.array(vals, float)
                m = float(v.mean())
                ax.errorbar(ra_of[l] * f, *whisker(v), fmt="o", ms=6, color=col, mfc=mfc,
                            elinewidth=1.0, capsize=2)
        ax.set_ylabel(ylab, fontsize=11)
        ra_axis(ax, xlabel=n >= 3)
    handles = [Line2D([], [], color=NAME_COL[best[v].split("/")[1]], marker="o", ls="", mfc=VSTYLE[v][1],
                      label=tex(best[v]) + " (best)") for v in ("v040", "v041")]
    handles += [Line2D([], [], color=REF_COL[t], marker="o", ls="", label=tex("v035/Q_a" if t == "Q_a" else "sum"))
                for t in ("Q_a", "sum")]
    handles += [Line2D([], [], color="k", ls="--", label=r"exact $Q$")]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, fontsize=10,
               title=r"dry: $\frac{\Delta z^2}{\kappa}(\partial_b\hat Q+\alpha q_s\partial_{q_s}\hat Q)$ for $q_s$ inputs, "
                     r"$\frac{\Delta z^2}{\kappa}\partial_b\hat Q$ otherwise; references: mean over 3 seeds, bar min to max; "
                     r"training runs; no $r_{\mathrm{Ra}}$ without a Ra input", title_fontsize=9)
    save(fig, "Q_jacobian_by_run")


def fig_kink(kz, cz):
    edges, gt = np.asarray(kz["edges"]), float(kz["gamma_tau"])
    x = 0.5 * (edges[1:] + edges[:-1])
    c4_ok = cz is not None and np.allclose(np.asarray(cz["edges"]), edges, rtol=0, atol=1e-12)
    fig, axes = plt.subplots(3, 2, figsize=(15, 13), sharex=True, layout="constrained")
    for j, v in enumerate(("v040", "v041")):
        a1, a2, a3 = axes[:, j]
        step = np.r_[[0.0 if e < 0 else gt for e in edges[:-1]], gt]
        for ax in (a1, a2):
            ax.step(edges, step, where="post", color="k", ls="--", lw=2, label=r"exact $\frac{\gamma}{\tau}H(s)$")
        a3.plot(x, kz["bin__dns_q"], "o", color="0.3", ms=4, label=r"DNS $Q$")
        for n in NAMES:
            t = f"{tag(f'{v}/{n}')}__{SEED}"
            st = dict(color=NAME_COL[n], lw=1.5, ls=VSTYLE[v][0], label=tex(f"{v}/{n}"))
            a1.plot(x, kz[f"bin__jc__{t}"], **st)
            a2.plot(x, kz[f"bin__js__{t}"], **st)
            a3.plot(x, kz[f"bin__q__{t}"], **st)
        for k, (a, nm) in enumerate(((a1, "jc"), (a2, "js"), (a3, "q"))):
            a.plot(x, np.mean([kz[f"bin__{nm}__v035_Q_a__{s}"] for s in QA_SEEDS], axis=0), color=REF_COL["Q_a"],
                   lw=1.5, label=tex("v035/Q_a") + r", $\partial s$ (3 seeds)")
            if c4_ok and nm != "q":
                a.plot(x, np.mean([cz[f"bin__{nm}__Q_c_C4__{s}"] for s in QA_SEEDS], axis=0), color=REF_COL["C4"],
                       lw=1.5, label=tex("C4") + r", $\partial s$, target $Q_c$ (3 seeds)")
        a1.set_title(("without " if v == "v040" else "with ") + rf"${RA}$", fontsize=12)
        a1.set_ylabel(r"bin mean of $\partial\hat Q(i,j)/\partial q(i,j)$", fontsize=11)
        a2.set_ylabel(r"bin mean of $\sum_{pq}\partial\hat Q(i,j)/\partial q(i+p,j+q)$", fontsize=11)
        a3.set_ylabel(r"bin mean of $\hat Q$, $Q$", fontsize=11)
        a3.set_xlabel(r"$s=q-q_s$ at the centre cell (DNS)", fontsize=12)
        for ax in (a1, a2, a3):
            ax.axvline(0.0, color="0.7", lw=0.8)
            ax.grid(True, ls=":", alpha=0.5)
        for ax, row in ((a1, "centre"), (a2, "patch sum")):
            ax.set_ylim(*KINK_YLIM)
            for line in ax.get_lines()[1:]:              # the curves (the first line is the exact step)
                y = np.asarray(line.get_ydata(), float)
                off = int(np.sum(np.isfinite(y) & ((y < KINK_YLIM[0]) | (y > KINK_YLIM[1]))))
                if off:
                    print(f"  Q_kink {v} {row}: {line.get_label()}: {off} of {len(y)} bins outside {KINK_YLIM}", flush=True)
        a2.legend(fontsize=8, loc="upper left")
    fig.suptitle(r"kink at $s=0$: all sampled cells of the 8 training runs, binned by the DNS $s$; seed 42 "
                 + ("" if c4_ok else "(stored C4 bins differ: C4 not drawn)"), fontsize=12)
    save(fig, "Q_kink")


def dns_series(dz, rz, best, l):
    """[(label, colour, linestyle, prediction dict)] for the DNS figures: the best of each version, Q_a, sum."""
    out = [(tex(best[v]) + " (best, seed 42)", NAME_COL[best[v].split("/")[1]], VSTYLE[v][0],
            {k: dz[f"{l}__{tag(best[v])}__{k}"] for k in ("dm", "prof")}) for v in ("v040", "v041")]
    for t, key in (("Q_a", "v035/Q_a"), ("sum", "sum")):
        for s, ls in zip(QA_SEEDS, ("-", "-.", ":")):
            out.append((tex(key) + f", seed {s}", REF_COL[t], ls, {k: rz[f"{l}__{t}__{s}__{k}"] for k in ("dm", "prof")}))
    return out


def fig_dns(dz, rz, best):
    labels = list(T.TEST_RUNS)
    fig, axes = plt.subplots(len(labels), 1, figsize=(15, 4.4 * len(labels)), squeeze=False, layout="constrained")
    for ax, l in zip(axes[:, 0], labels):
        t = np.arange(len(dz[f"{l}__dm"]))
        ax.plot(t, dz[f"{l}__dm"], color="k", lw=1.6, label="DNS")
        for lab, col, ls, a in dns_series(dz, rz, best, l):
            ax.plot(t, a["dm"], color=col, ls=ls, lw=0.9, label=lab)
        ax.axvspan(0, SPIN - 0.5, color="0.92", lw=0)
        fr = dz[f"{l}__frames"]
        ax.axvline(fr[0], color="0.3", ls="--", lw=0.8)
        ax.axvline(fr[1], color="0.3", ls=":", lw=0.8)
        ax.set_title(ra_tex(l, float(dz[f"{l}__ra"])), fontsize=12)
        ax.set_ylabel(r"$\langle Q\rangle(t)=\frac{1}{N_zN_y}\sum_{i,j}Q$", fontsize=12)
    axes[-1][0].set_xlabel(r"$t$ (frame)", fontsize=12)
    h, lab = axes[0][0].get_legend_handles_labels()
    h += [Patch(color="0.92"), Line2D([], [], color="0.3", ls="--"), Line2D([], [], color="0.3", ls=":")]
    lab += [r"$t<25$: never trained on", r"$t^*$", r"$t_q$"]
    fig.legend(h, lab, loc="outside lower center", ncol=4, fontsize=9)
    save(fig, "Q_timeseries")
    fig, axes = plt.subplots(1, len(labels), figsize=(7 * len(labels), 6.5), squeeze=False, layout="constrained")
    z = (np.arange(T.NZ) + 0.5) / T.NZ
    for ax, l in zip(axes[0], labels):
        ax.plot(dz[f"{l}__prof"], z, color="k", lw=2, label="DNS")
        for lab, col, ls, a in dns_series(dz, rz, best, l):
            ax.plot(a["prof"], z, color=col, ls=ls, lw=1, label=lab)
        ax.axvline(0.0, color="0.6", lw=0.8)
        ax.locator_params(axis="x", nbins=5)
        ax.set_xlabel(r"$\langle Q\rangle_{y,t}(z)$, $t\geq25$", fontsize=12)
        ax.set_ylabel(r"$z$", fontsize=12)
        ax.set_title(ra_tex(l, float(dz[f"{l}__ra"])), fontsize=12)
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=3, fontsize=9)
    save(fig, "Q_profiles")
    cols = [(tag(best[v]), tex(best[v]), dz) for v in ("v040", "v041")] + [("Q_a", tex("v035/Q_a"), rz),
                                                                          ("sum", tex("sum"), rz)]
    fig, axes = plt.subplots(len(labels), len(cols), figsize=(5.4 * len(cols), 5.2 * len(labels)), squeeze=False,
                             layout="constrained")
    for i, l in enumerate(labels):
        lo, hi = dz[f"{l}__range"]
        for j, (t, lab, z_) in enumerate(cols):
            ax = axes[i][j]
            h = z_[f"{l}__{t}__joint"]
            im = ax.imshow(h.T, origin="lower", extent=(lo, hi, lo, hi), norm=LogNorm(vmin=1, vmax=max(h.max(), 2)),
                           cmap="viridis", aspect="auto")
            ax.plot([lo, hi], [lo, hi], color="r", lw=0.8, ls="--")
            ax.locator_params(axis="x", nbins=4)
            ax.set_xlabel(r"$Q$ (DNS)", fontsize=11)
            ax.set_ylabel(lab + " (seed 42)", fontsize=10)
            ax.set_title(ra_tex(l, float(dz[f"{l}__ra"])) + r", $t\geq25$", fontsize=11)
            fig.colorbar(im, ax=ax, label="cells")
    fig.suptitle(r"red dashed: $\hat Q=Q$; axes: $[P_{0.01},P_{99.99}]$ of the DNS $Q$ (every 10th frame $t\geq25$); "
                 r"cells outside not counted", fontsize=12)
    save(fig, "Q_joint")
    rws = [(l, k, w) for l in labels for k, w in ((0, "t_star"), (1, "t_quiet"))]
    cols = [("dns", r"$Q$ (DNS)", dz), ("Q_a", tex("v035/Q_a"), rz)] + [(tag(best[v]), tex(best[v]), dz)
                                                                      for v in ("v040", "v041")]
    fig, axes = plt.subplots(len(rws), len(cols), figsize=(22, 2.3 * len(rws) + 1.6), squeeze=False, layout="constrained")
    for i, (l, k, w) in enumerate(rws):
        snap0 = dz[f"{l}__dns__snap_{w}"]
        lim = float(np.percentile(np.abs(snap0), 99.9)) or 1.0
        ly = float(dz[f"{l}__ly"])
        for j, (t, lab, z_) in enumerate(cols):
            im = axes[i][j].imshow(z_[f"{l}__{t}__snap_{w}"], origin="lower", extent=(0, ly, 0, 1), cmap="RdBu_r",
                                   vmin=-lim, vmax=lim, aspect="auto")
            axes[i][j].set_title(f"{lab}, " + ra_tex(l, float(dz[f'{l}__ra'])) + f", $t={int(dz[f'{l}__frames'][k])}$",
                                 fontsize=10)
        fig.colorbar(im, ax=axes[i].tolist(), shrink=0.8)
    for ax in axes[-1]:
        ax.set_xlabel(r"$y$", fontsize=11)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$z$", fontsize=11)
    fig.suptitle(r"seed 42; one colour scale per row: $\pm P_{99.9}(|Q|)$ of the DNS frame; $t^*$: largest "
                 r"$\langle Q_c\rangle$, $t_q$: smallest, $t\geq25$", fontsize=12)
    save(fig, "Q_snapshots", dpi=150)


def part_figs():
    recs, ref, summ, hist, best = load_fig_data()
    ra_of = {r["run"]: r["ra"] for r in recs}
    fig_bar(recs, ref)
    fig_errors(recs, ref)
    fig_training(hist, summ)
    with np.load(OUT_DIR / "jacobian.npz") as jz, np.load(REF["jac"], allow_pickle=True) as rz, \
            np.load(OUT_DIR / "kink.npz") as kz:
        gt = float(kz["gamma_tau"])
        fig_stencils(jz, rz, best, gt)
        fig_jac_by_run(jz, rz, best, gt, ra_of)
        cz = np.load(REF["kink"]) if Path(REF["kink"]).is_file() else None
        fig_kink(kz, cz)
    with np.load(OUT_DIR / "dns.npz") as dz, np.load(REF["dns"]) as rz:
        if [str(x) for x in dz["best"]] != [best["v040"], best["v041"]]:
            raise ValueError(f"dns.npz best {list(dz['best'])}, summaries {best}")
        fig_dns(dz, rz, best)
    print("Layout problems in: " + (", ".join(ISSUES) if ISSUES else "none"))


# ============================================================
# 6. Main
# ============================================================

def main(argv=None):
    global SAVE_ONLY
    argv = sys.argv[1:] if argv is None else argv
    names = list(argv[1:])
    if not argv or argv[0] not in PART_OUT or (names and argv[0] != "figs") or not set(names) <= set(FIG_NAMES):
        sys.exit(f"usage: python diagnostics/v040_q_analysis.py <{' | '.join(PART_OUT)}> (figs [NAME ...], NAME in "
                 f"{', '.join(FIG_NAMES)})")
    part = argv[0]
    SAVE_ONLY = set(names) if names else None
    refuse([OUT_DIR / f"{n}.png" for n in names] if names else [OUT_DIR / f for f in PART_OUT[part]])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if part == "figs":
        part_figs()
    else:
        T.configure_gpu()                          # TF32 off (v034 USE_TF32 = False)
        setups, qa = load_all(with_qa=part != "dns")
        {"eval": lambda: part_eval(setups, qa), "jac": lambda: part_jac(setups, qa),
         "dns": lambda: part_dns(setups)}[part]()
    print(f"Elapsed: {(time.time() - t0) / 60:.1f} min")
    return 1 if ISSUES else 0


if __name__ == "__main__":
    sys.exit(main())
