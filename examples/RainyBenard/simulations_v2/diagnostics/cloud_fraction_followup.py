"""Follow-ups 1-3 of the Pi_cond discovery test (diagnostics/cloud_fraction_probe.py) at r = 8 (user's go 2026-12-01;
changelog.txt). Read-only on the models, coarse files and runs. Same models (v036/Pi_cond, seeds 42, 43, 44), frames
(validation block, 811..1000 every 3rd: 64 frames), cells (interior rows, all coarse columns) and notation as
cloud_fraction_probe.py: f_sat = (1/r) sum_j H(s_ij) [from DNS], s_hat, mu, sigma_s, J_sum, a_net, e_P.

1. Value error by cell type. Cell sets [from DNS]: C = {f_sat = 0} (clear), P = {0 < f_sat < 1} (partly saturated),
   S = {f_sat = 1} (saturated). For each set X and model M (the Gaussian reference Pi_G of coarse/<run>/gauss_r8.npz,
   or the network, each seed), with Pi = Pi_cond [from DNS]:
     n_X = |X| / cells;   w_X = sum_X Pi^2 / sum Pi^2  (share of the squared closure term);
     eps_X(M) = sqrt( sum_X (Pi_M - Pi)^2 / sum_X Pi^2 )  (relative RMS error; zero prediction: 1);
     c_X(M) = sum_X (Pi_M - Pi)^2 / sum (Pi_M - Pi)^2     (share of the model's squared error).
2. Own-cell and neighbour parts of the network's humidity sensitivity: J_sum = J_c + J_n,
     J_c(i, J) = d Pi_hat_{i,J} / d s_hat_{i,J} (own cell),   J_n = J_sum - J_c (the 8 neighbours).
   J_c by forward-mode AD with a tangent on the sublattice i = a (mod 3), J = b (mod 4) only (12 passes): the nearest
   other sublattice points are 3 rows or 4 columns away, outside the 3 x 3 patch, so on a sublattice cell the JVP is
   its own-cell derivative (N = 256 is a multiple of 4, so this also holds across the periodic seam). The slope the
   closure needs [from DNS]: D = f_sat - H(s_hat) (then a_net = f_sat). Over P:
     g = sum_P (tau/gamma)(J_c + J_n) D / sum_P D^2 = g_c + g_n   (share of the needed slope delivered: perfect 1,
     no closure 0); g_c, g_n the same with J_c or J_n alone.
3. Moving-block bootstrap over the 64 frames (Kuensch 1989, Ann. Statist. 17, 1217-1241): blocks of L = 7
   consecutive frames (21 DNS frames, at least the longest decorrelation time, 20 frames: the 60-frame gap between the
   v033/v034 blocks is 3 times it), ceil(64 / 7) blocks per resample truncated to 64 frames, B = 2000 resamples, seed 0,
   the same resampled frames for every quantity of a run. 95 % percentile intervals (2.5 and 97.5 percentiles) of e_P
   for no closure, Gaussian and each network seed, of the gap e_P(no closure) - e_P(network), and of g.
   A resample whose frames hold no partly saturated cell (possible in runs with quiet intervals, e.g. Ra 1.5e8) has no
   e_P or g; such resamples are left out and counted (n_empty).
Checks (stop the run): s_hat, mu, sigma_s recomputed from the movie equal the stored files (as cloud_fraction_probe.py).
Reported: the largest difference of e_P from v037/r8/Pi_cond_cloud_fraction/cloud_fraction.npz. TF32 off.
Output: simulations_v2/v037/r8/Pi_cond_cloud_fraction_followup_2/ (refuses to overwrite): summary.txt, followup.npz,
        sensitivity_split.png.
Usage : python diagnostics/cloud_fraction_followup.py      (from simulations_v2/, in Docker)
"""
import importlib.util
import math
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

SIM = Path(__file__).resolve().parents[1]
P = sys.modules.get("cloud_fraction_probe")
if P is None:
    _spec = importlib.util.spec_from_file_location("cloud_fraction_probe", SIM / "diagnostics" / "cloud_fraction_probe.py")
    P = importlib.util.module_from_spec(_spec)
    sys.modules["cloud_fraction_probe"] = P
    _spec.loader.exec_module(P)
E, T, m = P.E, P.T, P.m

R = 8
BLOCK = 7
N_BOOT = 2000
BOOT_SEED = 0
SETS = ("C", "P", "S")
OUT_NAME = "Pi_cond_cloud_fraction_followup_2"   # _2: the first run (2026-12-01) had NaN intervals for Ra 1.5e8


# ---------------------------------------------------------------- item 2: own-cell derivative
def centre_derivative(model, X, ch, inv_std, batch=P.BATCH):
    """d y_n(i, j) / d x_ch(i, j) at every cell (normalised output per physical unit of channel ch), by forward-mode AD
    with sublattice tangents (docstring). NY must be a multiple of 4."""
    n, nz, ny, _ = X.shape
    if ny % 4:
        raise ValueError(f"NY = {ny} is not a multiple of 4")
    out = np.empty((n, nz, ny))
    for i in range(0, n, batch):
        xb = X[i:i + batch]
        x = tf.constant(xb)
        for a in range(3):
            for b in range(4):
                t = np.zeros(xb.shape, np.float32)
                t[:, a::3, b::4, ch] = inv_std
                with tf.autodiff.ForwardAccumulator(primals=x, tangents=tf.constant(t)) as acc:
                    y = model(x, training=False)
                out[i:i + len(xb), a::3, b::4] = acc.jvp(y).numpy()[:, a::3, b::4, 0]
    return out


# ---------------------------------------------------------------- items 1 and 2: scores
def cell_sets(f_sat):
    return {"C": f_sat == 0.0, "P": (f_sat > 0.0) & (f_sat < 1.0), "S": f_sat == 1.0}


def value_split(pi, preds, f_sat):
    """Item 1: n_X, w_X, eps_X(M), c_X(M) (docstring) on the cells given."""
    sets = cell_sets(f_sat)
    tot = float(np.sum(pi * pi))
    err = {k: float(np.sum((p - pi) ** 2)) for k, p in preds.items()}
    out = {"n": {}, "w": {}, "eps": {}, "c": {}}
    for x, sel in sets.items():
        s2 = float(np.sum(pi[sel] ** 2))
        out["n"][x] = float(sel.mean())
        out["w"][x] = s2 / tot
        out["eps"][x] = {k: math.sqrt(float(np.sum((p[sel] - pi[sel]) ** 2)) / s2) if s2 > 0 else math.nan
                         for k, p in preds.items()}
        out["c"][x] = {k: float(np.sum((p[sel] - pi[sel]) ** 2)) / err[k] if err[k] > 0 else math.nan
                       for k, p in preds.items()}
    return out


def slope_split(Jc, Jn, f_sat, s_hat, gamma_over_tau):
    """Item 2 over P: g = g_c + g_n, and the mean and RMS of D, (tau/gamma) J_c, (tau/gamma) J_n."""
    sel = (f_sat > 0.0) & (f_sat < 1.0)
    D = (f_sat - (s_hat > 0.0))[sel]
    c, n = Jc[sel] / gamma_over_tau, Jn[sel] / gamma_over_tau
    dd = float(np.sum(D * D))
    out = {"g_c": float(np.sum(c * D)) / dd, "g_n": float(np.sum(n * D)) / dd}
    out["g"] = out["g_c"] + out["g_n"]
    for k, v in (("D", D), ("c", c), ("n", n)):
        out[f"mean_{k}"] = float(np.mean(v))
        out[f"rms_{k}"] = math.sqrt(float(np.mean(v * v)))
    return out


# ---------------------------------------------------------------- item 3: moving-block bootstrap
def block_indices(n, L, B, rng):
    """(B, n) frame indices: ceil(n / L) blocks of L consecutive frames with uniform random starts, truncated to n."""
    nb = math.ceil(n / L)
    starts = rng.integers(0, n - L + 1, size=(B, nb))
    return (starts[:, :, None] + np.arange(L)[None, None, :]).reshape(B, nb * L)[:, :n]


def resampled_ratio(num, den, idx):
    """num (K, n) and den (n,) per-frame sums, idx (B, n) -> (B, K): sum over the resampled frames of num / of den."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return (num[:, idx].sum(axis=2) / den[idx].sum(axis=1)[None, :]).T


def interval(v):
    """2.5 and 97.5 percentiles of the finite values (NaN, NaN if there are none)."""
    v = np.asarray(v, np.float64)
    v = v[np.isfinite(v)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if v.size else (math.nan, math.nan)


def bootstrap(f_sat, preds, D, slopes, idx):
    """Item 3. f_sat, preds {name: a} and D, slopes {seed: (tau/gamma) J_sum} are (n_frames, rows, N). Returns point
    values and 95 % intervals of e_P (each predictor), the gap e_P(no_closure) - e_P(net_s), and g (each seed)."""
    sel = (f_sat > 0.0) & (f_sat < 1.0)
    names = list(preds)
    cnt = sel.sum(axis=(1, 2)).astype(np.float64)
    sq = np.stack([np.where(sel, (preds[k] - f_sat) ** 2, 0.0).sum(axis=(1, 2)) for k in names])
    e = np.sqrt(resampled_ratio(sq, cnt, idx))                                     # (B, K)
    e0 = np.sqrt(sq.sum(axis=1) / cnt.sum())
    out = {"e_P": {k: (float(e0[i]), *interval(e[:, i])) for i, k in enumerate(names)}, "gap": {}, "g": {},
           "n_empty": int(np.sum(cnt[idx].sum(axis=1) == 0))}
    i0 = names.index("no_closure")
    dd = np.where(sel, D * D, 0.0).sum(axis=(1, 2))
    for s, sl in slopes.items():
        i = names.index(f"net_{s}")
        out["gap"][s] = (float(e0[i0] - e0[i]), *interval(e[:, i0] - e[:, i]))
        num = np.where(sel, sl * D, 0.0).sum(axis=(1, 2))[None, :]
        gb = resampled_ratio(num, dd, idx)[:, 0]
        out["g"][s] = (float(num.sum() / dd.sum()), *interval(gb))
    return out


# ---------------------------------------------------------------- outputs
def summary_text(results, seeds, cfg, idx_info):
    labels = sorted(results, key=lambda l: results[l]["ra"])
    nets = [f"net_{s}" for s in seeds]
    L = ["Follow-ups 1-3 of the Pi_cond discovery test (definitions: diagnostics/cloud_fraction_followup.py).",
         f"r = {R}; models {E.model_dir('Pi_cond', R)} (seeds {seeds}); validation block, 64 frames; interior rows; "
         "TF32 off. Test runs marked *.", "",
         "1. Value error by cell type: n_X = cell fraction, w_X = sum_X Pi^2 / sum Pi^2, eps_X = relative RMS error on X "
         "(zero prediction 1), c_X = share of the model's squared error on X. Network: median over seeds [min, max].",
         f"{'run':<16} {'set':>3} {'n_X':>7} {'w_X':>7} {'eps_X Gauss':>12} {'eps_X net':>24} {'c_X Gauss':>10} "
         f"{'c_X net':>8}"]
    for l in labels:
        v = results[l]["values"]
        tag = l + ("*" if results[l]["set"] == "test" else "")
        for x in SETS:
            en = [v["eps"][x][k] for k in nets]
            cn = [v["c"][x][k] for k in nets]
            L.append(f"{tag if x == 'C' else '':<16} {x:>3} {v['n'][x]:>7.4f} {v['w'][x]:>7.4f} "
                     f"{v['eps'][x]['gauss']:>12.4f} {np.median(en):>8.4f} [{min(en):.4f}, {max(en):.4f}] "
                     f"{v['c'][x]['gauss']:>10.4f} {np.median(cn):>8.4f}")
    L += ["", "2. Network humidity sensitivity over P: g = share of the needed slope D = f_sat - H(s_hat) delivered "
          "(perfect 1, no closure 0) = g_c (own cell) + g_n (8 neighbours); RMS of D and of the two parts (tau/gamma) J.",
          f"{'run':<16} {'seed':>4} {'g':>7} {'g_c':>7} {'g_n':>7} {'mean D':>8} {'mean c':>8} {'mean n':>8} "
          f"{'RMS D':>7} {'RMS c':>7} {'RMS n':>7}"]
    for l in labels:
        for s in seeds:
            q = results[l]["slopes"][s]
            L.append(f"{l if s == seeds[0] else '':<16} {s:>4} {q['g']:>7.3f} {q['g_c']:>7.3f} {q['g_n']:>7.3f} "
                     f"{q['mean_D']:>8.3f} {q['mean_c']:>8.3f} {q['mean_n']:>8.3f} {q['rms_D']:>7.3f} "
                     f"{q['rms_c']:>7.3f} {q['rms_n']:>7.3f}")
    L += ["", f"3. Moving-block bootstrap ({idx_info}): value [2.5 %, 97.5 %].",
          f"{'run':<16} {'e_P no closure':>24} {'e_P Gaussian':>24} " + " ".join(f"{'e_P ' + k:>24}" for k in nets)]
    for l in labels:
        b = results[l]["boot"]["e_P"]
        L.append(f"{l:<16} " + " ".join(f"{b[k][0]:>7.4f} [{b[k][1]:.4f}, {b[k][2]:.4f}]"
                                         for k in ["no_closure", "gauss"] + nets))
    L.append(f"{'run':<16} " + " ".join(f"{'gap seed ' + str(s):>24}" for s in seeds) + " "
             + " ".join(f"{'g seed ' + str(s):>24}" for s in seeds))
    for l in labels:
        b = results[l]["boot"]
        L.append(f"{l:<16} " + " ".join(f"{b['gap'][s][0]:>7.4f} [{b['gap'][s][1]:.4f}, {b['gap'][s][2]:.4f}]"
                                         for s in seeds) + " "
                 + " ".join(f"{b['g'][s][0]:>7.3f} [{b['g'][s][1]:.3f}, {b['g'][s][2]:.3f}]" for s in seeds))
    L.append("Resamples without a partly saturated cell (left out): "
             + ", ".join(f"{l} {results[l]['boot']['n_empty']}" for l in labels))
    L += ["", "Checks: max |recomputed - stored| / max |stored|; largest |e_P - e_P of cloud_fraction_probe| over predictors:"]
    for l in labels:
        x = results[l]
        L.append(f"  {l:<15} " + "  ".join(f"{k} {v:.1e}" for k, v in x["checks"].items())
                 + f"; e_P difference {x['e_P_diff']:.1e}")
    return "\n".join(L) + "\n"


def save_data(results, seeds, path):
    d = {"centres": P.CENTRES, "edges": P.EDGES, "seeds": np.array(seeds)}
    for l, x in results.items():
        d[f"{l}__ra"] = np.float64(x["ra"])
        d[f"{l}__count"] = x["count"]
        for k, v in x["curves"].items():
            d[f"{l}__curve_{k}"] = v
        for xs in SETS:
            d[f"{l}__n_{xs}"] = np.float64(x["values"]["n"][xs])
            d[f"{l}__w_{xs}"] = np.float64(x["values"]["w"][xs])
            for k, v in x["values"]["eps"][xs].items():
                d[f"{l}__eps_{xs}_{k}"] = np.float64(v)
        for s in seeds:
            for k, v in x["slopes"][s].items():
                d[f"{l}__slope_{s}_{k}"] = np.float64(v)
            d[f"{l}__boot_gap_{s}"] = np.array(x["boot"]["gap"][s])
            d[f"{l}__boot_g_{s}"] = np.array(x["boot"]["g"][s])
        for k, v in x["boot"]["e_P"].items():
            d[f"{l}__boot_e_P_{k}"] = np.array(v)
    np.savez_compressed(path, **d)


def plot(results, path):
    labels = sorted(results, key=lambda l: results[l]["ra"])
    ncol = 5
    nrow = math.ceil(len(labels) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.0 * ncol, 3.6 * nrow + 1.4), sharex=True, sharey=True,
                             squeeze=False, constrained_layout=True)
    style = {"D": ("k", "-", 2.0), "sum": ("tab:purple", "--", 1.6), "c": ("tab:red", "-", 1.4),
             "n": ("tab:blue", "-", 1.4)}
    for ax, l in zip(axes.ravel(), labels):
        x = results[l]
        ok = x["count"] >= P.MIN_COUNT
        for k, (col, ls, lw) in style.items():
            ax.plot(P.CENTRES, np.where(ok, x["curves"][k], np.nan), color=col, ls=ls, lw=lw)
        ax.axhline(0.0, color="0.7", lw=0.6)
        ax.set_title(rf"$\mathrm{{Ra}}={E.ra_tex(x['ra'])}$" + (r"$^{\dagger}$" if x["set"] == "test" else ""),
                     fontsize=11)
        ax.grid(True, ls=":", alpha=0.5)
    for ax in axes.ravel()[len(labels):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel(r"$\mu/\sigma_s$", fontsize=12)
    for row in axes:
        row[0].set_ylabel(r"bin mean", fontsize=12)
    handles = [Line2D([], [], color="k", lw=2.0, label=r"$D=f_{sat}-H(\hat s)$: needed closure slope [from DNS]"),
               Line2D([], [], color="tab:purple", ls="--", lw=1.6,
                      label=r"$\frac{\tau}{\gamma}J_{sum}$ [network]"),
               Line2D([], [], color="tab:red", lw=1.4,
                      label=r"$\frac{\tau}{\gamma}J_c=\frac{\tau}{\gamma}\partial\hat\Pi_{i,J}/\partial\hat s_{i,J}$: own cell"),
               Line2D([], [], color="tab:blue", lw=1.4, label=r"$\frac{\tau}{\gamma}J_n$: 8 neighbours"),
               Line2D([], [], color="0.7", lw=0.6, label=r"$0$")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=10)
    fig.suptitle(rf"Network parts: mean over seeds; bin means over cells, $r={R}$, frames $811$-$1000$, interior rows; "
                 r"$^\dagger$ test run", fontsize=12)
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    t0 = time.time()
    T.configure(R)
    m.select_config("Pi_cond")
    out = m.OUT_DIR / OUT_NAME
    if out.exists():
        sys.exit(f"{out} exists; refusing to overwrite.")
    m.configure_gpu()
    if tf.config.experimental.tensor_float_32_execution_enabled():
        sys.exit("TF32 is on; CLAUDE.md sec. 4 requires it off")
    cfg, norm, models = E.load_setup("Pi_cond", R)
    seeds = sorted(models)
    ch = cfg["inputs"].index(P.CHANNEL)
    inv_std = np.float32(1.0 / norm["in_std"][ch])
    prev_path = m.OUT_DIR / "Pi_cond_cloud_fraction" / "cloud_fraction.npz"
    prev = dict(np.load(prev_path)) if prev_path.exists() else {}
    idx = None
    results = {}
    for label in list(m.TRAIN_RUNS) + list(m.TEST_RUNS):
        t1 = time.time()
        run = T.load_run(label)
        sl = run["parts"]["val"]
        frames = run["frames"]["val"]
        fields = run["fields"][sl]
        s_hat = fields[..., ch].astype(np.float64)
        X = ((fields - norm["in_mean"]) / norm["in_std"]).astype(np.float32)
        pi = run["y"][sl].astype(np.float64)
        fine, h = P.read_fine(label, frames, R)
        checks = {"s_hat": P.rel_max_diff(fine["s_hat"], s_hat)}
        gpath = T.COARSE_DIR / label / f"gauss_r{R}.npz"
        with np.load(gpath) as g:
            rows = E.rows_for(g["frames"], frames, gpath)
            checks["mu"] = P.rel_max_diff(fine["mu"], g["mu"][rows])
            checks["sigma"] = P.rel_max_diff(fine["sigma"], g["sigma"][rows])
            pi_g = np.asarray(g["Pi_cond_G"][rows], np.float64)
        bad = {k: v for k, v in checks.items() if not v <= P.SAME_TOL}
        if bad:
            raise RuntimeError(f"{label}: recomputed values differ from the stored ones: {bad}")
        gt = h["gamma"] / h["tau"]
        pred, Jsum, Jc = {}, {}, {}
        for s in seeds:
            yn, jn = P.predict_and_shift_derivative(models[s], X, ch, inv_std)
            pred[s] = yn * norm["t_std"] + norm["t_mean"]
            Jsum[s] = jn * norm["t_std"]
            Jc[s] = centre_derivative(models[s], X, ch, inv_std) * norm["t_std"]
        cut = lambda a: np.asarray(a, np.float64)[:, 1:-1]  # noqa: E731  (interior rows)
        pi_i, f_i, sh_i, mu_i, sg_i, pg_i = (cut(a) for a in (pi, fine["f_sat"], s_hat, fine["mu"], fine["sigma"], pi_g))
        Js_i, Jc_i = {s: cut(Jsum[s]) for s in seeds}, {s: cut(Jc[s]) for s in seeds}
        values = value_split(pi_i, {"gauss": pg_i, **{f"net_{s}": cut(pred[s]) for s in seeds}}, f_i)
        slopes = {s: slope_split(Jc_i[s], Js_i[s] - Jc_i[s], f_i, sh_i, gt) for s in seeds}
        a0, aG, an = P.implied_fractions(sh_i, mu_i, sg_i, Js_i, gt)
        D = f_i - a0
        if idx is None:
            idx = block_indices(f_i.shape[0], BLOCK, N_BOOT, np.random.default_rng(BOOT_SEED))
        boot = bootstrap(f_i, {"no_closure": a0, "gauss": aG, **{f"net_{s}": an[s] for s in seeds}}, D,
                         {s: Js_i[s] / gt for s in seeds}, idx)
        e_diff = max((abs(boot["e_P"][k][0] - float(prev[f"{label}__e_P_{k}"])) for k in boot["e_P"]
                      if f"{label}__e_P_{k}" in prev), default=math.nan)
        pos = sg_i > 0.0
        cnt, curves = P.binned(mu_i[pos] / sg_i[pos], {
            "D": D[pos], "sum": np.mean([Js_i[s][pos] for s in seeds], axis=0) / gt,
            "c": np.mean([Jc_i[s][pos] for s in seeds], axis=0) / gt,
            "n": np.mean([(Js_i[s] - Jc_i[s])[pos] for s in seeds], axis=0) / gt})
        results[label] = {"ra": run["ra"], "set": "test" if label in m.TEST_RUNS else "train", "values": values,
                          "slopes": slopes, "boot": boot, "checks": checks, "e_P_diff": e_diff, "count": cnt,
                          "curves": curves}
        print(f"  {label:<15} g " + " ".join(f"{slopes[s]['g']:.3f}" for s in seeds) + "  g_c "
              + " ".join(f"{slopes[s]['g_c']:.3f}" for s in seeds) + f"  w_P {values['w']['P']:.3f}"
              + f"  ({time.time() - t1:.0f} s)", flush=True)
        del run, fields, X, pi, fine, pred, Jsum, Jc
    out.mkdir(parents=True)
    info = f"L = {BLOCK} frames, B = {N_BOOT}, seed {BOOT_SEED}"
    text = summary_text(results, seeds, cfg, info)
    (out / "summary.txt").write_text(text)
    print("\n" + text, flush=True)
    save_data(results, seeds, out / "followup.npz")
    plot(results, out / "sensitivity_split.png")
    print(f"Elapsed: {time.time() - t0:.1f} s", flush=True)
    return results


if __name__ == "__main__":
    main()
