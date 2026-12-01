"""Presentation figures (agreed with the user 2026-12-01; changelog.txt): three summary figures for the
supervisor meeting, redrawn from stored results only (nothing is recomputed).

 1. presentation_stencils.png - "what did it learn?": the local linear response of each network next to the
    exact operator, on one colour scale per row.
    Row 1, diffusion: J_pq = dz^2 d(psi^)_ij / d b_(i+p, j+q), psi^ the predicted Lap b, mean over the interior
    cells of the 8 validation-block frames of the 8 training runs and over the 3 seeds
    (v034/jacobian_2/jacobian_data.npz, automatic differentiation; handover 7.10). Exact: L = [0 1 0; 1 -4 1; 0 1 0].
      raw input  = v033 Q_d_b (b -> Lap b, raw 3 x 3 patch);  whitened = v034 Q_d_b (whitened patch).
    Row 2, condensation: dQ^_c,ij / dx_(i+p, j+q) for the input x = q (v034 Q_c_C1) or x = s = q - q_s
      (v034 Q_c_C4), median over the condensing cells (DNS Q_c > 0) of the training runs, mean of the 3 seeds'
      medians (v034/xai/qc_jacobian.npz; handover 7.12 follow-up). Exact: gamma/tau = 20 at the centre, 0 elsewhere.
    Under each network: e = sqrt(sum (p - y)^2 / sum y^2) on the validation blocks, range over the 8 training
      runs of the seed means (v033/evaluation, v034/evaluation per_run_errors.csv).
 2. presentation_whitening.png - why whitening works.
    (a), (b) schematic: gradient descent w <- w - eta grad f on f(w) = (lambda_1 w_1^2 + lambda_2 w_2^2) / 2,
      with lambda_1 / lambda_2 = 100 (a; the real input patches have 1e9 to 1e12) and 1 (b, whitened);
      eta = 1.8 / lambda_1, the largest stable step is 2 / lambda_1 (each component is multiplied by
      1 - eta lambda_k per step; Nocedal & Wright 2006, sec. 3.3).
    (c) data: validation loss (1/8) sum_r e_r^2 of the linear 3 x 3 model of Lap b on raw and on whitened
      patches, same data, loss and optimiser (v033/linear_conv_test/summary.txt; handover 7.5), and the
      float32 floor (the exact operator on the float32 b).
 3. presentation_physics_given.png - handing the physics to the network: e on the two test runs (Ra 8.7e6,
    1.5e8; never trained on), seed mean with min-max bars, v034: condensation with input q (C1) or s (C4);
    diffusion with log10 Ra as input (Q_d_a: must learn kappa) or kappa divided out (Q_d_b).
Usage : python diagnostics/presentation_figures.py           (draws into simulations_v2/figures/presentation/)
        python diagnostics/presentation_figures.py --dump    (prints the plotted numbers as JSON; draws nothing)
"""
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

SIM = Path(__file__).resolve().parents[1]
OUT = SIM / "figures" / "presentation"
TRAIN_RUNS = ["Ra_1e6_Pr_1", "Ra_5e6_Pr_1", "Ra_7.5e6_Pr_1", "Ra_1e7_Pr_1",
              "Ra_1.75e7_Pr_1", "Ra_2.5e7_Pr_1", "Ra_5e7_Pr_1", "Ra_1e8_Pr_1"]
TEST_RUNS = ["Ra_8.7e6_Pr_1", "Ra_1.5e8_Pr_1"]
SEEDS = (42, 43, 44)
GAMMA_TAU = 20.0
L = np.array([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]])


# ============================================================
# 1. Data (stored results only)
# ============================================================

def read_errors(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def seed_means(rows, config, st, runs):
    """{run: [e per seed]} for one configuration and set."""
    out = {}
    for run in runs:
        v = [float(r["rel_rmse"]) for r in rows if r["config"] == config and r["run"] == run and r["set"] == st]
        if len(v) != len(SEEDS):
            raise ValueError(f"{config} {run} {st}: {len(v)} seeds in the errors file")
        out[run] = v
    return out


def val_range(rows, config):
    m = [float(np.mean(v)) for v in seed_means(rows, config, "val", TRAIN_RUNS).values()]
    return [min(m), max(m)]


def qd_jacobian(z, version, config):
    keys = [f"{version}__{config}__{s}__{r}__mean_interior" for s in SEEDS for r in TRAIN_RUNS]
    missing = [k for k in keys if k not in z.files]
    if missing:
        raise KeyError(f"jacobian_data.npz lacks {missing[:3]}")
    return np.mean([z[k] for k in keys], axis=0)


def qc_jacobian(z, config, channel):
    """Mean over the seeds of the median over the condensing cells of the training runs (pooled), (3, 3)."""
    meds = []
    for s in SEEDS:
        k = f"v034__{config}__{s}__train__median"
        if k not in z.files:
            raise KeyError(f"qc_jacobian.npz lacks {k}")
        meds.append(z[k][channel].reshape(3, 3))
    return np.mean(meds, axis=0)


def linear_history(path):
    """Epoch and validation loss of the raw and whitened linear models from summary.txt."""
    rows = []
    for line in Path(path).read_text().splitlines():
        if re.match(r"^\s*\d+\s+[\d.eE+-]+\s+[\d.eE+-]+\s+[\d.eE+-]+\s+[\d.eE+-]+\s*$", line):
            rows.append([float(x) for x in line.split()])
    a = np.array(rows)
    floor = float(re.search(r"mean relative MSE ([\d.eE+-]+)", Path(path).read_text()).group(1))
    return {"epoch": a[:, 0].tolist(), "raw_val": a[:, 2].tolist(), "whitened_val": a[:, 4].tolist(), "floor": floor}


def collect():
    e33 = read_errors(SIM / "v033" / "evaluation" / "per_run_errors.csv")
    e34 = read_errors(SIM / "v034" / "evaluation" / "per_run_errors.csv")
    with np.load(SIM / "v034" / "jacobian_2" / "jacobian_data.npz") as z:
        jd_raw, jd_wh = qd_jacobian(z, "v033", "Q_d_b"), qd_jacobian(z, "v034", "Q_d_b")
    with np.load(SIM / "v034" / "xai" / "qc_jacobian.npz") as z:
        jc_q, jc_s = qc_jacobian(z, "Q_c_C1", 1), qc_jacobian(z, "Q_c_C4", 1)
    test = {}
    for c in ("Q_c_C1", "Q_c_C4", "Q_d_a", "Q_d_b"):
        test[c] = {r: v for r, v in seed_means(e34, c, "test", TEST_RUNS).items()}
    return {
        "stencils": {"qd_raw": jd_raw.tolist(), "qd_whitened": jd_wh.tolist(),
                     "qc_q": jc_q.tolist(), "qc_s": jc_s.tolist()},
        "e_val": {"qd_raw": val_range(e33, "Q_d_b"), "qd_whitened": val_range(e34, "Q_d_b"),
                  "qc_q": val_range(e34, "Q_c_C1"), "qc_s": val_range(e34, "Q_c_C4")},
        "linear": linear_history(SIM / "v033" / "linear_conv_test" / "summary.txt"),
        "test": test,
    }


# ============================================================
# 2. Figures
# ============================================================

def fmt(v):
    if v == 0.0:
        return "0"
    if float(v).is_integer():
        return f"{int(v)}".replace("-", "−")
    t = f"{v:.2f}" if abs(v) >= 0.095 else f"{v:.0e}".replace("e-0", "e-")
    return t.replace("-", "−", 1) if t.startswith("-") else t


def sci(v):
    """LaTeX number: two significant digits, m x 10^k below 0.01."""
    if abs(v) >= 0.01:
        return f"{v:.2g}"
    k = int(np.floor(np.log10(abs(v))))
    return rf"{v / 10 ** k:.1f}\times10^{{{k}}}"


def e_text(r):
    lo, hi = r
    return rf"$e={sci(lo)}$" + ("" if np.isclose(lo, hi) else rf"$\,$–$\,{sci(hi)}$")


def stencil_panel(ax, M, vmax, title, sub=None, cmap="RdBu_r"):
    ax.imshow(M, origin="lower", cmap=cmap, vmin=-vmax, vmax=vmax)
    for a in range(3):
        for c in range(3):
            v = M[a, c]
            ax.text(c, a, fmt(v), ha="center", va="center", fontsize=11,
                    color="white" if abs(v) > 0.6 * vmax else "black")
    ax.set_xticks([0, 1, 2], [r"$j-1$", r"$j$", r"$j+1$"])
    ax.set_yticks([0, 1, 2], [r"$i-1$", r"$i$", r"$i+1$"])
    ax.tick_params(length=0)
    ax.set_title(title, fontsize=13)
    if sub:
        ax.set_xlabel(sub, fontsize=12)


def fig_stencils(d, path):
    S, E = d["stencils"], d["e_val"]
    exact_c = np.zeros((3, 3)); exact_c[1, 1] = GAMMA_TAU
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 8.2), layout="constrained")
    stencil_panel(axes[0, 0], L, 4.0, r"exact $L$")
    stencil_panel(axes[0, 1], np.array(S["qd_raw"]), 4.0, r"raw $\mathbf{x}$", "\n" + e_text(E["qd_raw"]))
    stencil_panel(axes[0, 2], np.array(S["qd_whitened"]), 4.0, r"whitened $\tilde{\mathbf{x}}$",
                  "\n" + e_text(E["qd_whitened"]))
    qq, qs = np.array(S["qc_q"]), np.array(S["qc_s"])
    stencil_panel(axes[1, 0], exact_c, GAMMA_TAU, r"exact $\gamma/\tau$", "\n" + rf"$\sum_{{pq}}={GAMMA_TAU:.0f}$")
    stencil_panel(axes[1, 1], qq, GAMMA_TAU, r"input $q$",
                  "\n" + rf"$\sum_{{pq}}={qq.sum():.2g}$,  " + e_text(E["qc_q"]))
    stencil_panel(axes[1, 2], qs, GAMMA_TAU, r"input $s=q-q_s$",
                  "\n" + rf"$\sum_{{pq}}={qs.sum():.1f}$,  " + e_text(E["qc_s"]))
    axes[0, 0].set_ylabel(r"$\Delta^2\,\partial\hat\psi_{ij}/\partial b_{i+p,\,j+q}$", fontsize=13)
    axes[1, 0].set_ylabel(r"$\partial\hat Q_{c,ij}/\partial x_{i+p,\,j+q}$", fontsize=13)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def gd_path(lam, eta, w0, steps):
    w = np.array(w0, dtype=float)
    path = [w.copy()]
    for _ in range(steps):
        w = w - eta * lam * w
        path.append(w.copy())
    return np.array(path)


def bowl_panel(ax, lam, title):
    g = np.linspace(-1.1, 1.1, 301)
    W1, W2 = np.meshgrid(g, g)
    F = 0.5 * (lam[0] * W1 ** 2 + lam[1] * W2 ** 2)
    ax.contour(W1, W2, F, levels=np.geomspace(F.max() * 1e-4, F.max(), 12), colors="0.6", linewidths=0.8)
    p = gd_path(lam, 1.8 / lam[0], (0.9, 0.9), 40)
    ax.plot(p[:, 0], p[:, 1], "o-", color="tab:red", markersize=3, linewidth=1,
            label=r"$w_{t+1}=w_t-\eta\nabla f$, $\eta=1.8/\lambda_1$")
    ax.plot([0], [0], "k*", markersize=12, label=r"$\min f$")
    ax.legend(fontsize=9, loc="lower left")
    ax.set_xlabel(r"$w_1$"); ax.set_ylabel(r"$w_2$")
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=12)


def fig_whitening(d, path):
    lin = d["linear"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), layout="constrained")
    bowl_panel(axes[0], np.array([1.0, 0.01]), r"(a) $\lambda_1/\lambda_2=10^2$, 40 steps")
    bowl_panel(axes[1], np.array([1.0, 1.0]), r"(b) $\lambda_1/\lambda_2=1$, 40 steps")
    ax = axes[2]
    ax.semilogy(lin["epoch"], lin["raw_val"], "o-", color="tab:blue", label=r"raw $\mathbf{x}$")
    ax.semilogy(lin["epoch"], lin["whitened_val"], "s-", color="tab:orange", label=r"whitened $\tilde{\mathbf{x}}$")
    ax.axhline(lin["floor"], color="k", linestyle=":", label="float32 floor")
    ax.set_xlabel("epoch")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_ylabel(r"$\frac{1}{8}\sum_{r=1}^{8} e_r^2$")
    ax.set_title(r"(c) linear $3\times3$ model of $\nabla^2 b$", fontsize=12)
    ax.legend()
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_physics(d, path):
    T = d["test"]
    groups = [("Q_c_C1", r"$(b,\,q)\to Q_c$"), ("Q_c_C4", r"$(b,\,s)\to Q_c$"),
              ("Q_d_a", r"$(b,\,\log_{10}\mathrm{Ra})\to Q_d$"), ("Q_d_b", r"$b\to Q_d/\kappa$")]
    cols = {"Ra_8.7e6_Pr_1": ("tab:blue", r"$\mathrm{Ra}=8.7\times10^6$"),
            "Ra_1.5e8_Pr_1": ("tab:red", r"$\mathrm{Ra}=1.5\times10^8$")}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, layout="constrained")
    for ax, pair, title in ((axes[0], groups[:2], r"$\hat Q_c$"), (axes[1], groups[2:], r"$\hat Q_d$")):
        for k, (cfg, lab) in enumerate(pair):
            for o, (run, (col, rlab)) in enumerate(cols.items()):
                v = np.array(T[cfg][run])
                m = v.mean()
                ax.bar(k + (o - 0.5) * 0.38, m, width=0.36, color=col, alpha=0.85, label=rlab if k == 0 else None)
                ax.errorbar(k + (o - 0.5) * 0.38, m, yerr=[[m - v.min()], [v.max() - m]], color="k", capsize=4)
        ax.set_xticks(range(len(pair)), [lab for _, lab in pair], fontsize=12)
        ax.set_yscale("log")
        ax.set_title(title, fontsize=14)
        ax.axhline(1.0, color="0.5", linestyle=":", label=r"$e=1$: $\hat y=0$" if ax is axes[0] else None)
        ax.grid(True, axis="y", which="both", linestyle=":", alpha=0.5)
    axes[0].set_ylabel(r"$e=\sqrt{\sum_c(\hat y_c-y_c)^2/\sum_c y_c^2}$", fontsize=12)
    axes[0].legend()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def draw(d, out):
    out.mkdir(parents=True, exist_ok=True)
    fig_stencils(d, out / "presentation_stencils.png")
    fig_whitening(d, out / "presentation_whitening.png")
    fig_physics(d, out / "presentation_physics_given.png")


def main(argv):
    d = collect()
    if "--dump" in argv:
        print(json.dumps(d))
        return
    if OUT.exists() and any(OUT.iterdir()):
        sys.exit(f"{OUT} exists and is not empty; refusing to overwrite.")
    draw(d, OUT)
    (OUT / "presentation_data.json").write_text(json.dumps(d, indent=1))
    print(f"written: {sorted(p.name for p in OUT.iterdir())}")


if __name__ == "__main__":
    main(sys.argv[1:])
