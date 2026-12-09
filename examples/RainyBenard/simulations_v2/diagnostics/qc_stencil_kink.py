"""Stencils and kink of the (b, s) -> Q_c networks, s = q - q_s (asked by the user, 2026-12-09; changelog.txt): does the
network with whitened inputs, v039 Q_c_wbs (b*, s*; seed 42), still spread its slope in s over the 3 x 3 patch as
v034 Q_c_C4 (raw b, s; seeds 42-44) does, or does it learn the exact Q_c = (gamma/tau) max(s, 0) (Vallis, Parker &
Tobias 2019), whose slope is gamma/tau at the centre cell where s > 0 and 0 elsewhere?

Cells: as the qc_jacobian part of diagnostics/xai_figures.py (so that C4's numbers can be checked against
v034/xai/qc_jacobian.npz): the 8 evenly spaced validation-block frames of each of the 8 training runs; rows 0 and 1
mod 3 without the wall rows, columns 0 mod 3 (v034 evaluate.py sample_cells).
1. Stencils [model]: J_ch,pq = d Q^_c(i, j) / d x_ch(i + p, j + q), raw units of channel ch (Q_c per unit of x_ch), by
   automatic differentiation of the model on 3 x 3 patches (its layers without the padding, as
   xai_attribution.patch_model); median over the condensing cells (DNS Q_c > 0) of the 8 training runs pooled, per
   seed. Exact: J_s,00 = gamma/tau, 0 elsewhere (and J_b = 0).
   Check: the C4 medians against v034/xai/qc_jacobian.npz (same models, cells and frames).
2. Kink [model vs DNS]: over all those cells (condensing or not), the centre value of s in N_BINS equal bins on
   [-s_w, s_w], s_w = 99th percentile of s over the condensing cells; per bin the mean of the DNS Q_c, of the exact
   (gamma/tau) max(s, 0), of Q^_c, of the centre slope J_s,00 and of the patch sum sum_pq J_s,pq. Exact slopes:
   (gamma/tau) H(s) for both.
Output: simulations_v2/v039/qc_stencil_kink/ (refuses to overwrite): summary.txt, stencil_kink.npz, Qc_stencil_kink.png.
Usage : python diagnostics/qc_stencil_kink.py      (from simulations_v2/, inside the Docker container)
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
LABELS = {"v034": r"$(b,\,s)$ raw (C4)", "v039": r"$(b^*,\,s^*)$ whitened"}
INPUTS = ("b", "q_minus_qs")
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


# ============================================================
# 2. Models and data
# ============================================================

def load_setup(version, name):
    d = ROOT / version / name
    cfg = json.loads((d / "config.json").read_text())
    if tuple(cfg["inputs"]) != INPUTS or cfg["target"] != "Q_c" or cfg["train_runs"] != T.TRAIN_RUNS:
        sys.exit(f"{d}/config.json: inputs {cfg['inputs']}, target {cfg['target']}; expected {INPUTS}, Q_c")
    with np.load(d / "normalization_constants.npz") as f:
        input_norm = {str(c): (float(mu), float(sd)) for c, mu, sd in zip(f["inputs"], f["input_mean"], f["input_std"])}
        target_norm = (float(f["target_mean"]), float(f["target_std"]))
    seeds = sorted(s["seed"] for s in json.loads((d / "summary.json").read_text()))
    models = {s: tf.keras.models.load_model(d / f"seed_{s}" / "model.keras", compile=False) for s in seeds}
    return {"version": version, "name": name, "input_norm": input_norm, "target_norm": target_norm, "seeds": seeds,
            "patch_models": {s: patch_model(m) for s, m in models.items()}}


def normalised(fields, input_norm):
    """Raw fields (B, NZ, NY, 2) in INPUTS order -> z-scored as in training (apply_input_norm, float32)."""
    rd = {"fields": fields.copy(), "xm": np.zeros(T.NZ), "params": {}}
    T.apply_input_norm(rd, input_norm)
    return rd["fields"]


def collect(setups):
    """Centre s, DNS Q_c, and per model and seed: Q^_c and J (n, 2, 9) at the cells of every training run."""
    rows, cols = sample_cells(T.NZ, T.NY)
    S, Y, gts = [], [], set()
    Q = {(su["version"], s): [] for su in setups for s in su["seeds"]}
    J = {k: [] for k in Q}
    for label in T.TRAIN_RUNS:
        run = T.load_run(label)
        h = T.pp.read_humid(T.run_paths(label)["humid"])
        gts.add(h["gamma"] / h["tau"])
        val = run["parts"]["val"]
        n = val.stop - val.start
        sel = np.unique(np.linspace(0, n - 1, min(N_FRAMES, n)).round().astype(int))
        fields, y = run["fields"][val][sel], run["y"][val][sel].astype(np.float64)
        del run
        S.append(centre(fields[..., INPUTS.index("q_minus_qs")].astype(np.float64), rows, cols))
        Y.append(centre(y, rows, cols))
        for su in setups:
            P = patches(normalised(fields, su["input_norm"]), rows, cols)
            m_y, s_y = su["target_norm"]
            scale = np.array([s_y / su["input_norm"][c][1] for c in INPUTS])[None, :, None]
            for s, pm in su["patch_models"].items():
                yn, g = predict_and_grad(pm, P)
                Q[(su["version"], s)].append(m_y + s_y * yn)
                J[(su["version"], s)].append((g * scale).astype(np.float32))
        print(f"  {label:<15} {len(S[-1])} cells", flush=True)
    if len(gts) != 1:
        sys.exit(f"gamma/tau differs between runs: {gts}")
    return (np.concatenate(S), np.concatenate(Y), {k: np.concatenate(v) for k, v in Q.items()},
            {k: np.concatenate(v) for k, v in J.items()}, gts.pop())


def stored_check(medians):
    """Largest |median - stored| / max|stored| over C4's seeds (v034/xai/qc_jacobian.npz); nan if absent."""
    path = ROOT / "v034" / "xai" / "qc_jacobian.npz"
    if not path.is_file():
        return float("nan")
    out = []
    with np.load(path) as z:
        for (v, s), m in medians.items():
            k = f"v034__Q_c_C4__{s}__train__median"
            if v == "v034" and k in z.files:
                out.append(float(np.max(np.abs(m - z[k])) / np.max(np.abs(z[k]))))
    return max(out) if out else float("nan")


# ============================================================
# 3. Summary and figure
# ============================================================

def tag(k):
    """Name of a (version, seed) key in the data file and the bin dictionary."""
    return f"{k[0]}__{k[1]}"


def grid_text(v9):
    return " / ".join(" ".join(f"{x:+7.3f}" for x in v9[3 * p:3 * p + 3]) for p in (2, 1, 0))


def summary_text(gt, n_wet, n_all, medians, check, edges, counts, means, keys):
    L = ["Stencils and kink of (b, s) -> Q_c, s = q - q_s: v034 Q_c_C4 (raw inputs) and v039 Q_c_wbs (whitened b, s).",
         f"Cells: 8 validation-block frames of the 8 training runs, rows 0, 1 mod 3 (interior), columns 0 mod 3: {n_all}",
         f"cells, {n_wet} condensing (DNS Q_c > 0). gamma/tau = {gt:g}.", "",
         f"Check: C4 medians vs v034/xai/qc_jacobian.npz: largest |difference| / max|stored| = {check:.2e}", "",
         "1. Stencils [model]: median over the condensing cells of J_ch,pq = d Q^_c(i,j) / d x_ch(i+p, j+q), raw units.",
         "   Rows printed top to bottom z+1 / z / z-1, columns y-1 y y+1. Exact: J_s centre = gamma/tau, all else 0."]
    for k in keys:
        m = medians[k]
        for c, ch in enumerate(INPUTS):
            L.append(f"   {k[0]} seed {k[1]}  {ch:<10} {grid_text(m[c])}   centre {m[c, 4]:+.3f}  sum {m[c].sum():+.3f}")
    L += ["", "2. Kink [model vs DNS]: per bin of the centre s, means over all cells in the bin; exact slope (gamma/tau) H(s).",
          "   s_lo s_hi n | DNS Q_c | exact | " + " | ".join(f"{k[0]} {k[1]}: Q^_c, J_s00, sum J_s" for k in keys)]
    for b in range(len(counts)):
        row = f"   {edges[b]:+.2e} {edges[b + 1]:+.2e} {counts[b]:>7d} | {means['dns'][b]:.3e} | {means['exact'][b]:.3e}"
        for k in keys:
            row += f" | {means['q__' + tag(k)][b]:.3e} {means['jc__' + tag(k)][b]:+7.3f} {means['js__' + tag(k)][b]:+7.3f}"
        L.append(row)
    return "\n".join(L) + "\n"


def plot(gt, medians, keys, edges, means, path):
    fig = plt.figure(figsize=(15, 10), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.15])
    ax_s = top.subplots(1, 3)
    panels = [(r"exact: $\frac{\gamma}{\tau}\max(s,0)$", np.r_[np.zeros(4), gt, np.zeros(4)])]
    c4 = [k for k in keys if k[0] == "v034"]
    panels.append((LABELS["v034"] + f", mean of {len(c4)} seeds", np.mean([medians[k][1] for k in c4], axis=0)))
    wb = [k for k in keys if k[0] == "v039"]
    panels.append((LABELS["v039"] + ", seed " + ", ".join(str(k[1]) for k in wb),
                   np.mean([medians[k][1] for k in wb], axis=0)))
    for ax, (title, m) in zip(ax_s, panels):
        M = m.reshape(3, 3)
        ax.imshow(M, origin="lower", cmap="RdBu_r", vmin=-gt, vmax=gt)
        for p in range(3):
            for q in range(3):
                ax.text(q, p, f"{M[p, q]:.2f}", ha="center", va="center", fontsize=12,
                        color="w" if abs(M[p, q]) > 0.6 * gt else "k")
        ax.set_xticks([0, 1, 2], [r"$y-1$", r"$y$", r"$y+1$"])
        ax.set_yticks([0, 1, 2], [r"$z-1$", r"$z$", r"$z+1$"])
        ax.set_title(title + "\n" + rf"$\sum_{{pq}}J_{{s,pq}}={m.sum():.2f}$", fontsize=12)
    top.suptitle(r"$J_{s,pq}=\mathrm{median}_{c:\,Q_c^{\mathrm{DNS}}>0}\ \partial\hat Q_c(i,j)/\partial s(i+p,\,j+q)$"
                 r"  (condensing cells of the 8 training runs)", fontsize=13)
    a1, a2 = bottom.subplots(1, 2)
    x = 0.5 * (edges[1:] + edges[:-1])
    cols = {k: ("tab:red" if k[0] == "v034" else "tab:blue") for k in keys}
    a1.plot(x, means["exact"], "k--", lw=2, label=r"exact: $\frac{\gamma}{\tau}\max(s,0)$ (bin mean)")
    a1.plot(x, means["dns"], "o", color="0.5", ms=4, label=r"DNS $Q_c$ (bin mean)")
    a2.step(edges, np.r_[[0.0 if e < 0 else gt for e in edges[:-1]], gt], where="post", color="k", ls="--", lw=2,
            label=r"exact: $\frac{\gamma}{\tau}H(s)$")
    for k in keys:
        lab = LABELS[k[0]] + f" seed {k[1]}"
        a1.plot(x, means["q__" + tag(k)], "-", color=cols[k], lw=1.4, label=lab)
        a2.plot(x, means["jc__" + tag(k)], "-", color=cols[k], lw=1.4, label=lab + r": centre $J_{s,00}$")
        a2.plot(x, means["js__" + tag(k)], ":", color=cols[k], lw=1.4, label=lab + r": patch sum $\sum_{pq}J_{s,pq}$")
    a1.set_ylabel(r"bin mean of $\hat Q_c$, $Q_c$")
    a2.set_ylabel(r"bin mean of $\partial\hat Q_c/\partial s$")
    for ax in (a1, a2):
        ax.axvline(0.0, color="0.7", lw=0.8)
        ax.set_xlabel(r"$s=q-q_s$ at the centre cell")
        ax.grid(True, ls=":", alpha=0.5)
        ax.legend(fontsize=8)
    bottom.suptitle(r"kink of $Q_c$ at $s=0$: all sampled cells of the 8 training runs, binned by $s$", fontsize=13)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    t0 = time.time()
    out = ROOT / "v039" / "qc_stencil_kink"
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} exists and is not empty; refusing to overwrite.")
    T.configure_gpu()                                          # TF32 off (v034 USE_TF32 = False)
    T.select_config("Q_c_wbs")                                 # loader: raw b, q - q_s and the target Q_c
    setups = [load_setup(v, n) for v, n in MODELS]
    S, Y, Q, J, gt = collect(setups)
    keys = sorted(J)
    wet = Y > 0
    medians = {k: np.median(J[k][wet], axis=0) for k in keys}
    check = stored_check(medians)
    s_w = float(np.percentile(S[wet], 99)) if wet.any() else float(np.percentile(np.abs(S), 99))
    edges = np.linspace(-s_w, s_w, N_BINS + 1)
    values = {"dns": Y, "exact": gt * np.maximum(S, 0.0)}
    for k in keys:
        values["q__" + tag(k)] = Q[k]
        values["jc__" + tag(k)] = J[k][:, 1, 4]
        values["js__" + tag(k)] = J[k][:, 1, :].sum(axis=1)
    counts, means = bin_means(S, values, edges)
    out.mkdir(parents=True, exist_ok=True)
    text = summary_text(gt, int(wet.sum()), len(S), medians, check, edges, counts, means, keys)
    (out / "summary.txt").write_text(text)
    print("\n" + text)
    np.savez_compressed(out / "stencil_kink.npz", edges=edges, counts=counts, gamma_tau=gt,
                        **{"median__" + tag(k): medians[k] for k in keys},
                        **{f"bin__{name}": v for name, v in means.items()})
    plot(gt, medians, keys, edges, means, out / "Qc_stencil_kink.png")
    print(f"Elapsed: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
