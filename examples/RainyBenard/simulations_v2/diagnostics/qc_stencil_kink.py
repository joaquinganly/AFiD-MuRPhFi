"""Stencils and kink of Q_c networks (asked by the user, 2026-12-09; changelog.txt): does the network with whitened inputs,
v039 Q_c_wbs (b*, s*; s = q - q_s; seed 42), still spread its slope in s over the 3 x 3 patch as v034 Q_c_C4 (raw b,
s; seeds 42-44) does, or does it learn the exact Q_c = (gamma/tau) max(s, 0) (Vallis, Parker & Tobias 2019), whose
slope is gamma/tau at the centre cell where s > 0 and 0 elsewhere?
Added 2026-12-09 (user's request): other models can be named on the command line, e.g. v034 Q_c_C3 (raw b, q) as an
example of a network that did not learn the condensation. For inputs (b, q) the stencil is d Q^_c / d q: at fixed b,
q_s(b, z) is fixed, so d s / d q = 1 and the exact slope is the same, (gamma/tau) H(s) at the centre, 0 elsewhere.

Cells: as the qc_jacobian part of diagnostics/xai_figures.py (so that v034 numbers can be checked against
v034/xai/qc_jacobian.npz): the 8 evenly spaced validation-block frames of each of the 8 training runs; rows 0 and 1
mod 3 without the wall rows, columns 0 mod 3 (v034 evaluate.py sample_cells).
1. Stencils [model]: J_ch,pq = d Q^_c(i, j) / d x_ch(i + p, j + q), raw units of channel ch (Q_c per unit of x_ch), by
   automatic differentiation of the model on 3 x 3 patches (its layers without the padding, as
   xai_attribution.patch_model); median over the condensing cells (DNS Q_c > 0) of the 8 training runs pooled, per
   seed. Exact: J_s,00 = gamma/tau, 0 elsewhere (and J_b = 0). The second input channel (s, or q) is the one
   reported in the kink table and figure.
   Check: v034 medians against v034/xai/qc_jacobian.npz (same models, cells and frames).
2. Kink [model vs DNS]: over all those cells (condensing or not), the centre value of s (from the DNS) in N_BINS equal
   bins on [-s_w, s_w], s_w = 99th percentile of s over the condensing cells; per bin the mean of the DNS Q_c, of the
   exact (gamma/tau) max(s, 0), of Q^_c, of the centre slope J_2,00 and of the patch sum sum_pq J_2,pq (channel 2: s or
   q). Exact slopes: (gamma/tau) H(s) for both.
Output (refuses to overwrite): simulations_v2/v039/qc_stencil_kink/ for the default models, otherwise
  simulations_v2/v039/qc_stencil_kink_<config>_<config>.../: summary.txt, stencil_kink.npz, Qc_stencil_kink.png.
Usage : python diagnostics/qc_stencil_kink.py [version/config ...]      (from simulations_v2/, inside the Docker container)
        e.g. python diagnostics/qc_stencil_kink.py v034/Q_c_C4 v039/Q_c_wbs v034/Q_c_C3
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SIM = Path(__file__).resolve().parents[1]
ROOT = SIM                                         # folder holding v034/ and v039/ (tests point it elsewhere)
V = sys.modules.get("v039")
if V is None:
    _spec = importlib.util.spec_from_file_location("v039", SIM / "v039 stencil CNN.py")
    V = importlib.util.module_from_spec(_spec)
    sys.modules["v039"] = V
    _spec.loader.exec_module(V)
T = V.m                                            # the v034 training module (loader, normalisation, StencilPad)

MODELS = (("v034", "Q_c_C4"), ("v039", "Q_c_wbs"))
LOADER = {("b", "q_minus_qs"): "Q_c_wbs", ("b", "q"): "Q_c_wbq"}   # a v039 configuration with these inputs and Q_c
LABELS = {"Q_c_C4": r"$(b,\,s)$ raw (C4)", "Q_c_wbs": r"$(b^*,\,s^*)$ whitened", "Q_c_C3": r"$(b,\,q)$ raw (C3)",
          "Q_c_wbq": r"$(b^*,\,q^*)$ whitened"}
COLOURS = ("tab:red", "tab:blue", "tab:green", "tab:purple", "tab:orange")
N_FRAMES = 8
N_BINS = 40
BATCH = 1 << 15


# ============================================================
# 1. Cells, patches, gradients (tested in tests/test_qc_stencil_kink.py)
# ============================================================

def sample_cells(nz, ny):
    """Interior rows 0 and 1 mod 3 and columns 0 mod 3 (v034 evaluate.py sample_cells; wall rows removed as in
    xai_attribution.interior_row_sets)."""
    cols = np.arange(0, ny, 3)
    if ny - cols[-1] < 3:
        cols = cols[:-1]
    rows = np.sort(np.concatenate([np.arange(o, nz, 3) for o in (0, 1)]))
    return rows[(rows >= 1) & (rows <= nz - 2)], cols


def patches(X, rows, cols):
    """X (B, NZ, NY, C) -> (B * nr * nc, 3, 3, C), entry [p + 1, q + 1, ch] = X[b, i + p, (j + q) mod NY, ch]."""
    ny = X.shape[2]
    P = np.stack([np.stack([X[:, rows + p][:, :, (cols + q) % ny] for q in (-1, 0, 1)], axis=3)
                  for p in (-1, 0, 1)], axis=3)
    return P.reshape(-1, 3, 3, X.shape[3])


def centre(F, rows, cols):
    """F (B, NZ, NY) -> (B * nr * nc,) in the order of patches()."""
    return F[:, rows][:, :, cols].reshape(-1)


def patch_model(model):
    """The model on (n, 3, 3, C) patches: its layers without StencilPad; output (n, 1, 1, 1) at the centre."""
    x = inp = tf.keras.layers.Input((3, 3, model.inputs[0].shape[-1]))
    for layer in model.layers[1:]:
        if type(layer).__name__ != "StencilPad":
            x = layer(x)
    if tuple(x.shape[1:]) != (1, 1, 1):
        raise ValueError(f"{model.name}: patch model output {x.shape}, expected (None, 1, 1, 1)")
    return tf.keras.Model(inp, x)


def predict_and_grad(pm, P, batch=BATCH):
    """Normalised prediction (n,) and its gradient (n, C, 9) with respect to the normalised patch, m = 3 (p+1) + (q+1)."""
    ys, gs = [], []
    for i in range(0, len(P), batch):
        x = tf.constant(P[i:i + batch].astype(np.float32))
        with tf.GradientTape() as tape:
            tape.watch(x)
            y = tf.cast(pm(x, training=False)[:, 0, 0, 0], tf.float64)
            tot = tf.reduce_sum(y)
        g = tape.gradient(tot, x).numpy().astype(np.float64)
        ys.append(y.numpy())
        gs.append(np.transpose(g, (0, 3, 1, 2)).reshape(len(g), g.shape[3], 9))
    return np.concatenate(ys), np.concatenate(gs)


def bin_means(s, values, edges):
    """Per bin of s (edges, right-open except the last): count and mean of each array in `values` (nan if empty)."""
    k = np.digitize(s, edges[1:-1])
    inside = (s >= edges[0]) & (s <= edges[-1])
    n = np.bincount(k[inside], minlength=len(edges) - 1)
    out = {}
    for name, v in values.items():
        tot = np.bincount(k[inside], weights=np.asarray(v, np.float64)[inside], minlength=len(edges) - 1)
        out[name] = np.where(n > 0, tot / np.maximum(n, 1), np.nan)
    return n, out


def tag(k):
    """Name of a (config, seed) key in the data file and the bin dictionary."""
    return f"{k[0]}__{k[1]}"


# ============================================================
# 2. Models and data
# ============================================================

def load_setup(version, name):
    d = ROOT / version / name
    cfg = json.loads((d / "config.json").read_text())
    inputs = tuple(cfg["inputs"])
    if inputs not in LOADER or cfg["target"] != "Q_c" or cfg["train_runs"] != T.TRAIN_RUNS:
        sys.exit(f"{d}/config.json: inputs {cfg['inputs']}, target {cfg['target']}; expected one of {list(LOADER)}, Q_c")
    with np.load(d / "normalization_constants.npz") as f:
        input_norm = {str(c): (float(mu), float(sd)) for c, mu, sd in zip(f["inputs"], f["input_mean"], f["input_std"])}
        target_norm = (float(f["target_mean"]), float(f["target_std"]))
    seeds = sorted(s["seed"] for s in json.loads((d / "summary.json").read_text()))
    models = {s: tf.keras.models.load_model(d / f"seed_{s}" / "model.keras", compile=False) for s in seeds}
    return {"version": version, "name": name, "inputs": inputs, "input_norm": input_norm, "target_norm": target_norm,
            "seeds": seeds, "patch_models": {s: patch_model(m) for s, m in models.items()}}


def normalised(fields, input_norm):
    """Raw fields (B, NZ, NY, 2) in the current configuration's INPUTS order -> z-scored as in training
    (apply_input_norm, float32)."""
    rd = {"fields": fields.copy(), "xm": np.zeros(T.NZ), "params": {}}
    T.apply_input_norm(rd, input_norm)
    return rd["fields"]


def collect(setups):
    """Centre s, DNS Q_c, and per (config, seed): Q^_c and J (n, 2, 9) at the cells of every training run."""
    rows, cols = sample_cells(T.NZ, T.NY)
    S, Y, gts = [], [], set()
    Q = {(su["name"], s): [] for su in setups for s in su["seeds"]}
    J = {k: [] for k in Q}
    need = {("b", "q_minus_qs")} | {su["inputs"] for su in setups}
    for label in T.TRAIN_RUNS:
        F = {}
        for inputs in sorted(need):
            T.select_config(LOADER[inputs])
            run = T.load_run(label)
            val = run["parts"]["val"]
            n = val.stop - val.start
            sel = np.unique(np.linspace(0, n - 1, min(N_FRAMES, n)).round().astype(int))
            F[inputs] = run["fields"][val][sel]
            y = run["y"][val][sel].astype(np.float64)
            del run
        h = T.pp.read_humid(T.run_paths(label)["humid"])
        gts.add(h["gamma"] / h["tau"])
        S.append(centre(F[("b", "q_minus_qs")][..., 1].astype(np.float64), rows, cols))
        Y.append(centre(y, rows, cols))
        for su in setups:
            T.select_config(LOADER[su["inputs"]])
            P = patches(normalised(F[su["inputs"]], su["input_norm"]), rows, cols)
            m_y, s_y = su["target_norm"]
            scale = np.array([s_y / su["input_norm"][c][1] for c in su["inputs"]])[None, :, None]
            for s, pm in su["patch_models"].items():
                yn, g = predict_and_grad(pm, P)
                Q[(su["name"], s)].append(m_y + s_y * yn)
                J[(su["name"], s)].append((g * scale).astype(np.float32))
        print(f"  {label:<15} {len(S[-1])} cells", flush=True)
    if len(gts) != 1:
        sys.exit(f"gamma/tau differs between runs: {gts}")
    return (np.concatenate(S), np.concatenate(Y), {k: np.concatenate(v) for k, v in Q.items()},
            {k: np.concatenate(v) for k, v in J.items()}, gts.pop())


def stored_check(medians, setups):
    """Largest |median - stored| / max|stored| over the v034 models (v034/xai/qc_jacobian.npz); nan if none stored."""
    path = ROOT / "v034" / "xai" / "qc_jacobian.npz"
    if not path.is_file():
        return float("nan")
    version = {su["name"]: su["version"] for su in setups}
    out = []
    with np.load(path) as z:
        for (n, s), m in medians.items():
            k = f"v034__{n}__{s}__train__median"
            if version[n] == "v034" and k in z.files:
                out.append(float(np.max(np.abs(m - z[k])) / np.max(np.abs(z[k]))))
    return max(out) if out else float("nan")


# ============================================================
# 3. Summary and figure
# ============================================================

def grid_text(v9):
    return " / ".join(" ".join(f"{x:+7.3f}" for x in v9[3 * p:3 * p + 3]) for p in (2, 1, 0))


def summary_text(setups, gt, n_wet, n_all, medians, check, edges, counts, means, keys):
    inputs = {su["name"]: su["inputs"] for su in setups}
    L = ["Stencils and kink of Q_c networks: " + ", ".join(f"{su['version']} {su['name']} {su['inputs']}" for su in setups),
         f"Cells: 8 validation-block frames of the 8 training runs, rows 0, 1 mod 3 (interior), columns 0 mod 3: {n_all}",
         f"cells, {n_wet} condensing (DNS Q_c > 0). gamma/tau = {gt:g}. s = q - q_s (DNS).", "",
         f"Check: v034 medians vs v034/xai/qc_jacobian.npz: largest |difference| / max|stored| = {check:.2e}", "",
         "1. Stencils [model]: median over the condensing cells of J_ch,pq = d Q^_c(i,j) / d x_ch(i+p, j+q), raw units.",
         "   Rows printed top to bottom z+1 / z / z-1, columns y-1 y y+1. Exact: J_s (and J_q at fixed b) centre = gamma/tau,",
         "   all else 0."]
    for k in keys:
        m = medians[k]
        for c, ch in enumerate(inputs[k[0]]):
            L.append(f"   {k[0]} seed {k[1]}  {ch:<10} {grid_text(m[c])}   centre {m[c, 4]:+.3f}  sum {m[c].sum():+.3f}")
    L += ["", "2. Kink [model vs DNS]: per bin of the centre s, means over all cells in the bin; J_2: derivative with respect",
          "   to the second input (s or q); exact slope (gamma/tau) H(s).",
          "   s_lo s_hi n | DNS Q_c | exact | " + " | ".join(f"{k[0]} {k[1]}: Q^_c, J_2,00, sum J_2" for k in keys)]
    for b in range(len(counts)):
        row = f"   {edges[b]:+.2e} {edges[b + 1]:+.2e} {counts[b]:>7d} | {means['dns'][b]:.3e} | {means['exact'][b]:.3e}"
        for k in keys:
            row += f" | {means['q__' + tag(k)][b]:.3e} {means['jc__' + tag(k)][b]:+7.3f} {means['js__' + tag(k)][b]:+7.3f}"
        L.append(row)
    return "\n".join(L) + "\n"


def plot(setups, gt, medians, keys, edges, means, path):
    names = [su["name"] for su in setups]
    col = {n: COLOURS[i % len(COLOURS)] for i, n in enumerate(names)}
    second = {su["name"]: ("s" if su["inputs"][1] == "q_minus_qs" else "q") for su in setups}
    fig = plt.figure(figsize=(5 * (1 + len(names)), 10), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.15])
    ax_s = top.subplots(1, 1 + len(names))
    panels = [(r"exact: $\frac{\gamma}{\tau}\max(s,0)$", np.r_[np.zeros(4), gt, np.zeros(4)], "s")]
    for n in names:
        ks = [k for k in keys if k[0] == n]
        panels.append((LABELS.get(n, n) + f", seed{'s' if len(ks) > 1 else ''} " + ", ".join(str(k[1]) for k in ks),
                       np.mean([medians[k][1] for k in ks], axis=0), second[n]))
    for ax, (title, m, x2) in zip(ax_s, panels):
        M = m.reshape(3, 3)
        ax.imshow(M, origin="lower", cmap="RdBu_r", vmin=-gt, vmax=gt)
        for p in range(3):
            for q in range(3):
                ax.text(q, p, f"{M[p, q]:.2f}", ha="center", va="center", fontsize=12,
                        color="w" if abs(M[p, q]) > 0.6 * gt else "k")
        ax.set_xticks([0, 1, 2], [r"$y-1$", r"$y$", r"$y+1$"])
        ax.set_yticks([0, 1, 2], [r"$z-1$", r"$z$", r"$z+1$"])
        ax.set_title(title + "\n" + rf"$J_{{{x2}}}$, $\sum_{{pq}}={m.sum():.2f}$", fontsize=12)
    top.suptitle(r"$J_{x,pq}=\mathrm{median}_{c:\,Q_c^{\mathrm{DNS}}>0}\ \partial\hat Q_c(i,j)/\partial x(i+p,\,j+q)$, $x=s$ or $q$"
                 r"  (condensing cells of the 8 training runs)", fontsize=13)
    a1, a2 = bottom.subplots(1, 2)
    x = 0.5 * (edges[1:] + edges[:-1])
    a1.plot(x, means["exact"], "k--", lw=2, label=r"exact: $\frac{\gamma}{\tau}\max(s,0)$ (bin mean)")
    a1.plot(x, means["dns"], "o", color="0.5", ms=4, label=r"DNS $Q_c$ (bin mean)")
    a2.step(edges, np.r_[[0.0 if e < 0 else gt for e in edges[:-1]], gt], where="post", color="k", ls="--", lw=2,
            label=r"exact: $\frac{\gamma}{\tau}H(s)$")
    for k in keys:
        lab = LABELS.get(k[0], k[0]) + f" seed {k[1]}"
        x2 = second[k[0]]
        a1.plot(x, means["q__" + tag(k)], "-", color=col[k[0]], lw=1.4, label=lab)
        a2.plot(x, means["jc__" + tag(k)], "-", color=col[k[0]], lw=1.4, label=lab + rf": centre $J_{{{x2},00}}$")
        a2.plot(x, means["js__" + tag(k)], ":", color=col[k[0]], lw=1.4,
                label=lab + rf": patch sum $\sum_{{pq}}J_{{{x2},pq}}$")
    a1.set_ylabel(r"bin mean of $\hat Q_c$, $Q_c$")
    a2.set_ylabel(r"bin mean of $\partial\hat Q_c/\partial x$, $x=s$ or $q$")
    for ax in (a1, a2):
        ax.axvline(0.0, color="0.7", lw=0.8)
        ax.set_xlabel(r"$s=q-q_s$ at the centre cell")
        ax.grid(True, ls=":", alpha=0.5)
        ax.legend(fontsize=8)
    bottom.suptitle(r"kink of $Q_c$ at $s=0$: all sampled cells of the 8 training runs, binned by $s$", fontsize=13)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(argv=None):
    t0 = time.time()
    specs = list(sys.argv[1:] if argv is None else argv)
    models = tuple(tuple(s.split("/")) for s in specs) if specs else MODELS
    if any(len(m) != 2 for m in models) or len({m[1] for m in models}) != len(models):
        sys.exit(f"bad model list {specs}: give distinct version/config, e.g. v034/Q_c_C4")
    out = ROOT / "v039" / ("qc_stencil_kink" + ("_" + "_".join(m[1] for m in models) if specs else ""))
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} exists and is not empty; refusing to overwrite.")
    T.configure_gpu()                                          # TF32 off (v034 USE_TF32 = False)
    setups = [load_setup(v, n) for v, n in models]
    S, Y, Q, J, gt = collect(setups)
    keys = [(su["name"], s) for su in setups for s in su["seeds"]]
    wet = Y > 0
    medians = {k: np.median(J[k][wet], axis=0) for k in keys}
    check = stored_check(medians, setups)
    s_w = float(np.percentile(S[wet], 99)) if wet.any() else float(np.percentile(np.abs(S), 99))
    edges = np.linspace(-s_w, s_w, N_BINS + 1)
    values = {"dns": Y, "exact": gt * np.maximum(S, 0.0)}
    for k in keys:
        values["q__" + tag(k)] = Q[k]
        values["jc__" + tag(k)] = J[k][:, 1, 4]
        values["js__" + tag(k)] = J[k][:, 1, :].sum(axis=1)
    counts, means = bin_means(S, values, edges)
    out.mkdir(parents=True, exist_ok=True)
    text = summary_text(setups, gt, int(wet.sum()), len(S), medians, check, edges, counts, means, keys)
    (out / "summary.txt").write_text(text)
    print("\n" + text)
    np.savez_compressed(out / "stencil_kink.npz", edges=edges, counts=counts, gamma_tau=gt,
                        **{"median__" + tag(k): medians[k] for k in keys},
                        **{f"bin__{name}": v for name, v in means.items()})
    plot(setups, gt, medians, keys, edges, means, out / "Qc_stencil_kink.png")
    print(f"Elapsed: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
