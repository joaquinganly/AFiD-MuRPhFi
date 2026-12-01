"""Discovery test of the coarse condensation-closure networks: the implied cloud fraction (user's go 2026-12-01;
changelog.txt). Read-only on the models, the coarse files and the runs.

Question: which sub-grid physics did the Pi_cond network learn? Compare its response to a uniform shift of humidity
with the exact response of the filtered DNS and with the Gaussian (assumed-PDF) closure (coarse_gauss.py).

Notation (coarse cell (i, J) of ratio r, fine columns j = rJ .. rJ + r - 1; validation block, frames 811..1000 every
3rd; interior rows i = 1 .. NZ - 2; all coarse columns):
  s_ij = q_ij - q_s(b_ij)          fine supersaturation [DNS], q_s(b) = exp(alpha (b - beta z))
  s_hat = q_bar - q_s(b_bar)       coarse supersaturation, the network's input (coarse file) [from DNS]
  mu, sigma_s                      mean and standard deviation (1/r normalisation) of the r values s_ij [from DNS]
  f_sat = (1/r) sum_j H(s_ij)      saturated fraction of the cell ("cloud fraction") [from DNS]
  C = (gamma/tau) s H(s)           condensation; gamma, tau from the run's humid.in
Shift q -> q + delta everywhere with b fixed: s -> s + delta, s_hat -> s_hat + delta, mu -> mu + delta, sigma_s fixed.
For the total coarse condensation T(delta) of each model, the implied cloud fraction is
a = (tau/gamma) dT/ddelta at delta = 0 [math]:
  filtered DNS  T = W C(b, q)                     a = f_sat              (d/ds [s H(s)] = H(s) for s != 0)
  no closure    T = C(b_bar, q_bar)               a_0 = H(s_hat)
  Gaussian      T = (gamma/tau) G(mu, sigma_s)    a_G = Phi(mu/sigma_s)  (sigma_s = 0: H(mu))
  network       T = C(b_bar, q_bar) + Pi_hat      a_net = H(s_hat) + (tau/gamma) J_sum
  G(mu, s) = mu Phi(mu/s) + s phi(mu/s) (coarse_gauss.py); dG/dmu = Phi + (mu/s) phi + s phi'(mu/s)/s = Phi, since
  phi'(x) = -x phi(x).
  J_sum(i, J) = sum_{p,q = -1..1} d Pi_hat_{i,J} / d s_hat_{i+p, J+q}: the derivative of the network output along a
  uniform shift of its s_hat input, by forward-mode automatic differentiation (tf.autodiff.ForwardAccumulator;
  Baydin, Pearlmutter, Radul & Siskind 2018, JMLR 18(153), sec. 3.1). The receptive field is exactly 3 x 3 (v034),
  so the shift moves exactly the 9 inputs of each interior cell. Wall rows (i = 0, NZ - 1) are excluded: their ghost
  values 2 s_wall - s_edge (v034 StencilPad) move by -delta.
Scores per run over the cells above:
  P = {0 < f_sat < 1} (partly saturated cells), F = the other cells (f_sat = 0 or 1);
  e_P(a) = sqrt(mean_P (a - f_sat)^2), e_F(a) = the same over F. Perfect: 0; a_0 is the no-closure baseline.
  Bin means of f_sat, a_0, a_G and a_net (each seed) in bins of x = mu/sigma_s (cells with sigma_s > 0), width 0.25,
  centres -4 .. 4; the figure leaves out bins with fewer than MIN_COUNT cells. The Gaussian hypothesis predicts
  a = Phi(x).
Checks (stop the run): s_hat recomputed from the movie equals the coarse file's, and mu, sigma_s recomputed equal
coarse/<run>/gauss_r<r>.npz, each to SAME_TOL of the largest stored value (same frames and data path). Reported: the
network's eps = sqrt(sum (Pi_hat - Pi)^2 / sum Pi^2) on the validation block against the earlier evaluations
(v036/evaluation for r = 8; v037/r<r>/Pi_cond_evaluation). TF32 off (CLAUDE.md sec. 4; v034 configure_gpu).
Output: simulations_v2/v037/r<r>/Pi_cond_cloud_fraction/ (refuses to overwrite): summary.txt, cloud_fraction.npz,
        cloud_fraction.png.
Usage : python diagnostics/cloud_fraction_probe.py [r]     (from simulations_v2/, in Docker; default r = 8)
"""
import csv
import importlib.util
import math
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import tensorflow as tf
from scipy.special import ndtr                      # standard normal distribution function
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

SIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM))
import coarse_gauss as cgs  # noqa: E402
import coarse_grain as cg  # noqa: E402
import postprocess as pp  # noqa: E402

E = sys.modules.get("v037_evaluate")
if E is None:
    _spec = importlib.util.spec_from_file_location("v037_evaluate", SIM / "v037 evaluate.py")
    E = importlib.util.module_from_spec(_spec)
    sys.modules["v037_evaluate"] = E
    _spec.loader.exec_module(E)
T, m = E.T, E.m

CONFIG = "Pi_cond"
CHANNEL = "q_minus_qs"
BATCH = 8
SAME_TOL = 1e-6                     # float32 storage rounds each value by at most 2^-24 = 6e-8 of itself
EDGES = np.linspace(-4.125, 4.125, 34)
CENTRES = 0.5 * (EDGES[:-1] + EDGES[1:])
MIN_COUNT = 100
TABLE_X = (-2.0, -1.0, 0.0, 1.0, 2.0)


# ---------------------------------------------------------------- network derivative
def predict_and_shift_derivative(model, X, ch, inv_std, batch=BATCH):
    """Normalised output y_n (n, NZ, NY) and its derivative along a uniform shift of input channel ch by one physical
    unit (tangent inv_std = 1/std of the channel, in normalised units), at every cell, by forward-mode AD."""
    ys, js = [], []
    for i in range(0, len(X), batch):
        xb = X[i:i + batch]
        t = np.zeros(xb.shape, np.float32)
        t[..., ch] = inv_std
        x = tf.constant(xb)
        with tf.autodiff.ForwardAccumulator(primals=x, tangents=tf.constant(t)) as acc:
            y = model(x, training=False)
        ys.append(y.numpy()[..., 0])
        js.append(acc.jvp(y).numpy()[..., 0])
    return np.concatenate(ys).astype(np.float64), np.concatenate(js).astype(np.float64)


# ---------------------------------------------------------------- DNS statistics
def fine_frame_stats(b, q, zc, h, r):
    """One frame (float64): mu, sigma_s (coarse_gauss.cell_stats), f_sat and s_hat (coarse_grain's formula)."""
    s = q - pp.saturation(b, zc, h["alpha"], h["beta"])
    mu, sd = cgs.cell_stats(s, r)
    f_sat = cg.box((s > 0.0).astype(np.float64), r)
    s_hat = cg.box(q, r) - pp.saturation(cg.box(b, r), zc, h["alpha"], h["beta"])
    return mu, sd, f_sat, s_hat


def read_fine(label, frames, r, runs_dir=None):
    """fine_frame_stats for the given DNS frames of a run, from its movie (as coarse_gauss.process); and humid.in."""
    run = Path(runs_dir or cg.RUNS) / label
    p = pp.read_bou(run / "bou.in")
    h = pp.read_humid(run / "humid.in")
    zc, _, _ = pp.read_grid(run / "outputdir" / "cordin_info.h5", p["nz"], p["ny"], p["ly"])
    nz, ny = p["nz"], p["ny"]
    movie = run / "outputdir" / "flowmov" / "movie_zcut.h5"
    out = {k: np.empty((len(frames), nz, ny // r)) for k in ("mu", "sigma", "f_sat", "s_hat")}
    with h5py.File(movie, "r") as f:
        for n_, fr in enumerate(frames):
            k = f"{int(fr):05d}"
            b = np.ascontiguousarray(f["temp"][k][()].T, dtype=np.float64)       # movie arrays are (ny, nz)
            q = np.ascontiguousarray(f["qhum"][k][()].T, dtype=np.float64)
            if b.shape != (nz, ny) or q.shape != (nz, ny):
                raise ValueError(f"{movie}: frame {k} shapes {b.shape}, {q.shape}")
            if not (np.isfinite(b).all() and np.isfinite(q).all()):
                raise ValueError(f"{movie}: frame {k} has non-finite values")
            for key, a in zip(("mu", "sigma", "f_sat", "s_hat"), fine_frame_stats(b, q, zc, h, r)):
                out[key][n_] = a
    return out, h


def rel_max_diff(a, ref):
    """max |a - ref| / max |ref| (0 if equal)."""
    ref = np.asarray(ref, np.float64)
    d = float(np.max(np.abs(np.asarray(a, np.float64) - ref)))
    scale = float(np.max(np.abs(ref)))
    return 0.0 if d == 0.0 else (d / scale if scale > 0 else math.inf)


# ---------------------------------------------------------------- implied cloud fractions and scores
def implied_fractions(s_hat, mu, sigma, J, gamma_over_tau):
    """a_0, a_G and {seed: a_net} of the docstring."""
    a0 = (s_hat > 0.0).astype(np.float64)
    pos = sigma > 0.0
    x = np.divide(mu, sigma, out=np.zeros(np.shape(mu)), where=pos)
    aG = np.where(pos, ndtr(x), (mu > 0.0).astype(np.float64))
    return a0, aG, {s: a0 + j / gamma_over_tau for s, j in J.items()}


def rms_over(a, f, sel):
    return math.sqrt(float(np.mean((a[sel] - f[sel]) ** 2))) if sel.any() else math.nan


def binned(x, values, edges=EDGES):
    """Counts and means of each array of `values` in the bins of x (NaN for an empty bin)."""
    idx = np.digitize(x, edges) - 1
    ok = (idx >= 0) & (idx < len(edges) - 1)
    cnt = np.bincount(idx[ok], minlength=len(edges) - 1)
    means = {k: np.where(cnt > 0, np.bincount(idx[ok], weights=v[ok], minlength=len(edges) - 1) / np.maximum(cnt, 1),
                         np.nan) for k, v in values.items()}
    return cnt, means


def analyse(s_hat, mu, sigma, f_sat, J, gamma_over_tau):
    """Scores of one run. Arrays (n, NZ, N) over the validation frames, J {seed: J_sum}; the wall rows are dropped."""
    s_hat, mu, sigma, f_sat = (np.asarray(a, np.float64)[:, 1:-1] for a in (s_hat, mu, sigma, f_sat))
    J = {s: np.asarray(j, np.float64)[:, 1:-1] for s, j in J.items()}
    a0, aG, an = implied_fractions(s_hat, mu, sigma, J, gamma_over_tau)
    preds = {"no_closure": a0, "gauss": aG, **{f"net_{s}": a for s, a in an.items()}}
    P = (f_sat > 0.0) & (f_sat < 1.0)
    pos = sigma > 0.0
    cnt, means = binned(mu[pos] / sigma[pos], {"dns": f_sat[pos], **{k: a[pos] for k, a in preds.items()}})
    return {"n_cells": int(f_sat.size), "frac_P": float(P.mean()),
            "e_P": {k: rms_over(a, f_sat, P) for k, a in preds.items()},
            "e_F": {k: rms_over(a, f_sat, ~P) for k, a in preds.items()}, "count": cnt, "means": means}


def earlier_eps(path, label):
    """{predictor: eps} of the network seeds, validation block, from an earlier per_run_errors.csv ({} if absent)."""
    if not Path(path).exists():
        return {}
    with open(path) as f:
        return {x["predictor"]: float(x["eps"]) for x in csv.DictReader(f)
                if x["run"] == label and x["block"] == "val" and x["predictor"].startswith("net_")}


# ---------------------------------------------------------------- outputs
def summary_text(results, seeds, r, cfg):
    labels = sorted(results, key=lambda l: results[l]["ra"])
    preds = ["no_closure", "gauss"] + [f"net_{s}" for s in seeds]
    L = ["Implied cloud fraction of the coarse condensation closure (definitions: diagnostics/cloud_fraction_probe.py).",
         f"r = {r}; models {E.model_dir(CONFIG, r)} (inputs {cfg['inputs']}, seeds {seeds}); validation block, frames "
         "811..1000 every 3rd; interior rows; TF32 off. Test runs marked *.",
         "a = (tau/gamma) dT/ddelta under q -> q + delta: f_sat [from DNS]; H(s_hat) [no closure]; Phi(mu/sigma_s) "
         "[Gaussian, DNS mu, sigma_s]; H(s_hat) + (tau/gamma) J_sum [network].",
         "e_P = sqrt(mean over P of (a - f_sat)^2), P = partly saturated cells (0 < f_sat < 1); e_F the same over the "
         "other cells; frac_P = |P| / cells. Perfect: 0.", "",
         f"{'run':<16} {'frac_P':>7} | " + " ".join(f"{'e_P ' + k:>15}" for k in preds) + " | "
         + " ".join(f"{'e_F ' + k:>15}" for k in preds)]
    for l in labels:
        x = results[l]
        L.append(f"{l + ('*' if x['set'] == 'test' else ''):<16} {x['frac_P']:>7.4f} | "
                 + " ".join(f"{x['e_P'][k]:>15.4f}" for k in preds) + " | "
                 + " ".join(f"{x['e_F'][k]:>15.4f}" for k in preds))
    L += ["", "Checks: max |recomputed - stored| / max |stored| (s_hat: coarse file; mu, sigma: gauss file); network eps "
          "on the validation block (seeds in order) and its largest difference to the earlier evaluations:"]
    for l in labels:
        x = results[l]
        diffs = []
        for name, d in x["eps_earlier"].items():
            common = [s for s in seeds if f"net_{s}" in d]
            diffs.append(f"{name} {max(abs(x['eps'][s] - d[f'net_{s}']) for s in common):.1e}" if common
                         else f"{name} n/a")
        L.append(f"  {l:<15} " + "  ".join(f"{k} {v:.1e}" for k, v in x["checks"].items())
                 + "; eps " + " ".join(f"{x['eps'][s]:.4f}" for s in seeds) + "; |eps - earlier| " + "; ".join(diffs))
    L += ["", "Bin means at x = mu/sigma_s (bin width 0.25; count = cells; net = mean over seeds [min, max]):"]
    for l in labels:
        x = results[l]
        L.append(f"  {l}")
        L.append(f"    {'x':>5} {'count':>8} {'f_sat':>7} {'Phi':>7} {'H(s_hat)':>8} {'net':>7}  {'[min, max]':<16}")
        for xv in TABLE_X:
            k = int(np.argmin(np.abs(CENTRES - xv)))
            nets = [x["means"][f"net_{s}"][k] for s in seeds]
            L.append(f"    {CENTRES[k]:>5.1f} {int(x['count'][k]):>8d} {x['means']['dns'][k]:>7.3f} "
                     f"{x['means']['gauss'][k]:>7.3f} {x['means']['no_closure'][k]:>8.3f} {np.mean(nets):>7.3f}  "
                     f"[{min(nets):.3f}, {max(nets):.3f}]")
    return "\n".join(L) + "\n"


def save_data(results, seeds, path):
    d = {"edges": EDGES, "centres": CENTRES, "seeds": np.array(seeds)}
    for l, x in results.items():
        d[f"{l}__count"] = x["count"]
        d[f"{l}__frac_P"] = np.float64(x["frac_P"])
        d[f"{l}__ra"] = np.float64(x["ra"])
        for k, v in x["means"].items():
            d[f"{l}__mean_{k}"] = v
        for k in x["e_P"]:
            d[f"{l}__e_P_{k}"] = np.float64(x["e_P"][k])
            d[f"{l}__e_F_{k}"] = np.float64(x["e_F"][k])
    np.savez_compressed(path, **d)


def plot(results, seeds, r, path):
    labels = sorted(results, key=lambda l: results[l]["ra"])
    ncol = 5
    nrow = math.ceil(len(labels) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.0 * ncol, 3.6 * nrow + 1.4), sharex=True, sharey=True,
                             squeeze=False, constrained_layout=True)
    xs = np.linspace(-4.0, 4.0, 401)
    for ax, l in zip(axes.ravel(), labels):
        x = results[l]
        show = lambda v: np.where(x["count"] >= MIN_COUNT, v, np.nan)  # noqa: E731
        ax.plot(xs, ndtr(xs), color="tab:green", ls="--", lw=2.0)
        ax.plot(CENTRES, show(x["means"]["no_closure"]), color="0.5", ls=":", lw=1.6)
        for s in seeds:
            ax.plot(CENTRES, show(x["means"][f"net_{s}"]), color="tab:red", lw=1.0)
        ax.plot(CENTRES, show(x["means"]["dns"]), color="k", lw=2.0)
        ax.axhline(0.0, color="0.8", lw=0.6)
        ax.axhline(1.0, color="0.8", lw=0.6)
        ax.set_title(rf"$\mathrm{{Ra}}={E.ra_tex(x['ra'])}$" + (r"$^{\dagger}$" if x["set"] == "test" else ""),
                     fontsize=11)
        ax.grid(True, ls=":", alpha=0.5)
    for ax in axes.ravel()[len(labels):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel(r"$\mu/\sigma_s$", fontsize=12)
    for row in axes:
        row[0].set_ylabel(r"$a$", fontsize=12)
    handles = [Line2D([], [], color="k", lw=2.0, label=r"$f_{sat}=\frac{1}{r}\sum_j H(s_{ij})$ [from DNS]"),
               Line2D([], [], color="tab:green", ls="--", lw=2.0, label=r"$\Phi(\mu/\sigma_s)$: Gaussian hypothesis"),
               Line2D([], [], color="0.5", ls=":", lw=1.6, label=r"$H(\hat s)$: no closure"),
               Line2D([], [], color="tab:red", lw=1.0,
                      label=r"$H(\hat s)+\frac{\tau}{\gamma}\sum_{p,q}\partial\hat\Pi_{cond}/\partial\hat s_{p,q}$"
                            r" [network], one line per seed"),
               Line2D([], [], color="0.8", lw=0.6, label=r"$a=0,\ a=1$")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=10)
    fig.suptitle(rf"$a=\frac{{\tau}}{{\gamma}}\,\frac{{dT}}{{d\delta}}$, $q\to q+\delta$; bin means over cells, "
                 rf"$r={r}$, frames $811$-$1000$, interior rows; $^\dagger$ test run", fontsize=12)
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main(r=8):
    t0 = time.time()
    T.configure(r)
    m.select_config(CONFIG)
    out = m.OUT_DIR / f"{CONFIG}_cloud_fraction"
    if out.exists():
        sys.exit(f"{out} exists; refusing to overwrite.")
    m.configure_gpu()
    if tf.config.experimental.tensor_float_32_execution_enabled():
        sys.exit("TF32 is on; CLAUDE.md sec. 4 requires it off")
    cfg, norm, models = E.load_setup(CONFIG, r)
    seeds = sorted(models)
    ch = cfg["inputs"].index(CHANNEL)
    inv_std = np.float32(1.0 / norm["in_std"][ch])
    earlier = {"v036/evaluation": E.V036_DIR / "evaluation" / "per_run_errors.csv"} if r == 8 else {}
    earlier[f"v037/r{r}/{CONFIG}_evaluation"] = m.OUT_DIR / f"{CONFIG}_evaluation" / "per_run_errors.csv"
    results = {}
    for label in list(m.TRAIN_RUNS) + list(m.TEST_RUNS):
        t1 = time.time()
        run = T.load_run(label)
        sl = run["parts"]["val"]
        frames = run["frames"]["val"]
        fields = run["fields"][sl]
        s_hat = fields[..., ch].astype(np.float64)
        X = ((fields - norm["in_mean"]) / norm["in_std"]).astype(np.float32)
        y = run["y"][sl].astype(np.float64)
        fine, h = read_fine(label, frames, r)
        checks = {"s_hat": rel_max_diff(fine["s_hat"], s_hat)}
        gpath = T.COARSE_DIR / label / f"gauss_r{r}.npz"
        with np.load(gpath) as g:
            rows = E.rows_for(g["frames"], frames, gpath)
            checks["mu"] = rel_max_diff(fine["mu"], g["mu"][rows])
            checks["sigma"] = rel_max_diff(fine["sigma"], g["sigma"][rows])
        bad = {k: v for k, v in checks.items() if not v <= SAME_TOL}
        if bad:
            raise RuntimeError(f"{label}: recomputed values differ from the stored ones: {bad}")
        J, eps = {}, {}
        for s in seeds:
            yn, jn = predict_and_shift_derivative(models[s], X, ch, inv_std)
            p = yn * norm["t_std"] + norm["t_mean"]
            eps[s] = math.sqrt(float(np.sum((p - y) ** 2)) / float(np.sum(y * y)))
            J[s] = jn * norm["t_std"]
        res = analyse(s_hat, fine["mu"], fine["sigma"], fine["f_sat"], J, h["gamma"] / h["tau"])
        res.update(ra=run["ra"], set="test" if label in m.TEST_RUNS else "train", eps=eps, checks=checks,
                   eps_earlier={name: earlier_eps(path, label) for name, path in earlier.items()})
        results[label] = res
        print(f"  {label:<15} frac_P {res['frac_P']:.4f}  e_P no closure {res['e_P']['no_closure']:.3f}, Gaussian "
              f"{res['e_P']['gauss']:.3f}, network " + " ".join(f"{res['e_P'][f'net_{s}']:.3f}" for s in seeds)
              + f"  ({time.time() - t1:.0f} s)", flush=True)
        del run, fields, X, y, fine, J
    out.mkdir(parents=True)
    text = summary_text(results, seeds, r, cfg)
    (out / "summary.txt").write_text(text)
    print("\n" + text, flush=True)
    save_data(results, seeds, out / "cloud_fraction.npz")
    plot(results, seeds, r, out / "cloud_fraction.png")
    print(f"Elapsed: {time.time() - t0:.1f} s", flush=True)
    return results


if __name__ == "__main__":
    args = sys.argv[1:]
    main(int(args[0]) if args else 8)
