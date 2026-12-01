"""Discovery test of the Pi_adv and Pi_diff networks at r = 8: linear response to a buoyancy wave (user's go
2026-12-01; changelog.txt). Read-only on the models, coarse files and runs. The counterpart, for these two terms, of
the cloud-fraction test of the Pi_cond network (diagnostics/cloud_fraction_probe.py).

A uniform shift of b changes neither closure term (both are divergences of fluxes that vanish on the walls), so the
probe is a wave. Add to the fine buoyancy of a DNS frame
    delta b_ij = eps cos(k y_j)  or  eps sin(k y_j),   y_j = (j + 1/2) dy,   k = 2 pi m / L_y,
uniform in z, m = MODES wavelengths per box length; theta = k r dy = 2 pi m / N is the phase step per coarse cell
(coarse Nyquist: theta = pi). Its coarse version is delta b_bar = W delta b (box average over r = 8 columns). The
linear response of each model of the target (Pi_adv, or Pi_diff / kappa) at that frame, R = d Pi / d eps at eps = 0:
  exact [from DNS]   the closure of coarse_grain.py, affine in b at fixed velocity (wall values enter only the constant
                     part), so with walls 0:
                       Pi_diff / kappa:  R = W L_h(delta b) - L_H(delta b_bar)
                       Pi_adv:           R = -[ W A_h(delta b; w, v) - A_H(delta b_bar; w_bar, v^H) ]
                     (A the flux-form advection of postprocess.py; fine velocities w, v of the frame from its movie;
                     w_bar = W w, v^H_J = v_{rJ} as coarse_grain.py);
  reference [model]  the Taylor model -sigma2 D_y^4(delta b_bar), or the gradient model of coarse_models.py with
                     w_bar, v^H of the frame (both linear in b_bar);
  network [model]    the derivative of Pi_hat along delta b_bar in its b input (other inputs fixed) at the DNS state
                     of the frame, by forward-mode AD (tf.autodiff.ForwardAccumulator; Baydin, Pearlmutter, Radul &
                     Siskind 2018, JMLR 18(153), sec. 3.1).
For one mode the exact Pi_diff / kappa response is (lambda_h - lambda_H) delta b_bar, lambda_h = -(4/dy^2)
sin^2(k dy / 2), lambda_H = -(4/(r dy)^2) sin^2(k r dy / 2) (coarse_models.py; tested).
Scores per run and mode, over N_FRAMES evenly spaced validation-block frames (811..1000), both phases, interior rows
(the network's wall ghost values move with the edge row), all coarse columns:
    eps_k(M) = sqrt( sum (R_M - R)^2 / sum R^2 )   relative RMS error of the response (zero response: 1; exact: 0)
    g_k(M)   = sum R_M R / sum R^2                 gain, the projection on the exact response (exact: 1; zero: 0)
Checks (stop the run): b_bar (and, for Pi_adv, w_bar) recomputed from the movie equal the coarse file to SAME_TOL of
the largest value. TF32 off (CLAUDE.md sec. 4; v034 configure_gpu).
Output: simulations_v2/v037/r8/<config>_wave_response/ (refuses to overwrite): summary.txt, wave_response.npz,
        wave_response.png.
Usage : python diagnostics/wave_response_probe.py <Pi_adv | Pi_diff>     (from simulations_v2/, in Docker)
"""
import importlib.util
import math
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

SIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM))
import coarse_grain as cg  # noqa: E402
import coarse_models as cm  # noqa: E402
import postprocess as pp  # noqa: E402

E = sys.modules.get("v037_evaluate")
if E is None:
    _spec = importlib.util.spec_from_file_location("v037_evaluate", SIM / "v037 evaluate.py")
    E = importlib.util.module_from_spec(_spec)
    sys.modules["v037_evaluate"] = E
    _spec.loader.exec_module(E)
T, m = E.T, E.m

R = 8
MODES = (8, 16, 32, 64, 96)
N_FRAMES = 16
BATCH = 8
SAME_TOL = 1e-6                     # float32 storage rounds each value by at most 2^-24 = 6e-8 of itself
REF = {"Pi_adv": "gradient", "Pi_diff": "taylor"}
TEX = {"Pi_adv": r"\Pi_{adv}", "Pi_diff": r"\Pi_{diff}/\kappa"}
REF_TEX = {"Pi_adv": "gradient model", "Pi_diff": "Taylor model"}


# ---------------------------------------------------------------- perturbation and responses
def wave(ny, dy, ly, mode, phase):
    """cos or sin of k y_j on the fine cell centres, k = 2 pi mode / ly."""
    y = (np.arange(ny) + 0.5) * dy
    k = 2.0 * math.pi * mode / ly
    return np.cos(k * y) if phase == "cos" else np.sin(k * y)


def exact_response(config, db, flow, r, dz, dy):
    """Exact response of the closure (Pi_adv, or Pi_diff / kappa) to the fine perturbation db (nz, ny)."""
    dbb = cg.box(db, r)
    if config == "Pi_diff":
        return cg.box(pp.laplacian(db, dz, dy, 0.0, 0.0), r) - pp.laplacian(dbb, dz, r * dy, 0.0, 0.0)
    w, v = flow["w"], flow["v"]
    return -(cg.box(pp.flux_divergence(db, w, v, dz, dy), r)
             - pp.flux_divergence(dbb, cg.box(w, r), cg.faces(v, r), dz, r * dy))


def reference_response(config, dbb, flow, r, dz, dy):
    """Response of the reference closure to the coarse perturbation dbb (nz, N)."""
    if config == "Pi_diff":
        return cm.pi_diff_taylor(dbb, r, dy)
    return cm.pi_adv_gradient(cg.box(flow["w"], r), cg.faces(flow["v"], r), dbb, r, dz, dy)


def network_response(model, X, ch, tangent, batch=BATCH):
    """d y_n / d eps along tangent (NZ, NY) (normalised units) in input channel ch, at every frame of X (float64)."""
    out = []
    for i in range(0, len(X), batch):
        xb = X[i:i + batch]
        t = np.zeros(xb.shape, np.float32)
        t[..., ch] = tangent[None]
        x = tf.constant(xb)
        with tf.autodiff.ForwardAccumulator(primals=x, tangents=tf.constant(t)) as acc:
            y = model(x, training=False)
        out.append(acc.jvp(y).numpy()[..., 0])
    return np.concatenate(out).astype(np.float64)


def score(ee, dd, me):
    """eps_k and g_k from sum R^2, sum (R_M - R)^2 and sum R_M R."""
    return math.sqrt(dd / ee), me / ee


# ---------------------------------------------------------------- DNS frames
def read_flow(label, frames, velocity, runs_dir=None):
    """Fine b (and w on the z-faces with the wall faces set to 0, v on the y-faces) of the given frames; grid."""
    run = Path(runs_dir or cg.RUNS) / label
    p = pp.read_bou(run / "bou.in")
    _, dz, dy = pp.read_grid(run / "outputdir" / "cordin_info.h5", p["nz"], p["ny"], p["ly"])
    nz, ny = p["nz"], p["ny"]
    movie = run / "outputdir" / "flowmov" / "movie_zcut.h5"
    flows = []
    with h5py.File(movie, "r") as f:
        for fr in frames:
            k = f"{int(fr):05d}"
            d = {"b": np.ascontiguousarray(f["temp"][k][()].T, dtype=np.float64)}
            if velocity:
                d["w"] = np.ascontiguousarray(f["vx"][k][()].T, dtype=np.float64)
                d["v"] = np.ascontiguousarray(f["vy"][k][()].T, dtype=np.float64)
                d["w"][0] = 0.0                                  # no penetration (as coarse_grain.py)
                d["w"][-1] = 0.0
            shapes = {key: a.shape for key, a in d.items()}
            if shapes["b"] != (nz, ny) or (velocity and (shapes["w"] != (nz + 1, ny) or shapes["v"] != (nz, ny))):
                raise ValueError(f"{movie}: frame {k} shapes {shapes}")
            if not all(np.isfinite(a).all() for a in d.values()):
                raise ValueError(f"{movie}: frame {k} has non-finite values")
            flows.append(d)
    return flows, {"nz": nz, "ny": ny, "ly": p["ly"], "dz": dz, "dy": dy}


def rel_max_diff(a, ref):
    ref = np.asarray(ref, np.float64)
    d = float(np.max(np.abs(np.asarray(a, np.float64) - ref)))
    scale = float(np.max(np.abs(ref)))
    return 0.0 if d == 0.0 else (d / scale if scale > 0 else math.inf)


# ---------------------------------------------------------------- one run
def run_scores(config, models, X, ib, sb, t_std, flows, g):
    """eps_k, g_k of the reference and each network seed for every mode (docstring), and the sums."""
    seeds = sorted(models)
    names = ["ref"] + [f"net_{s}" for s in seeds]
    res = {}
    for mode in MODES:
        ee, dd, me = 0.0, dict.fromkeys(names, 0.0), dict.fromkeys(names, 0.0)
        for phase in ("cos", "sin"):
            db = np.broadcast_to(wave(g["ny"], g["dy"], g["ly"], mode, phase)[None, :], (g["nz"], g["ny"])).copy()
            dbb = cg.box(db, R)
            net = {s: network_response(models[s], X, ib, (dbb / sb).astype(np.float32)) * t_std for s in seeds}
            for f, flow in enumerate(flows):
                rex = exact_response(config, db, flow, R, g["dz"], g["dy"])[1:-1]
                resp = {"ref": reference_response(config, dbb, flow, R, g["dz"], g["dy"])[1:-1],
                        **{f"net_{s}": net[s][f][1:-1] for s in seeds}}
                ee += float(np.sum(rex * rex))
                for k, rm in resp.items():
                    dd[k] += float(np.sum((rm - rex) ** 2))
                    me[k] += float(np.sum(rm * rex))
        res[mode] = {k: score(ee, dd[k], me[k]) for k in names}
    return res


# ---------------------------------------------------------------- outputs
def theta(mode, n):
    return 2.0 * math.pi * mode / n


def summary_text(config, results, seeds, n_cols, frames_info):
    labels = sorted(results, key=lambda l: results[l]["ra"])
    L = [f"Linear response of {config} to a buoyancy wave (definitions: diagnostics/wave_response_probe.py).",
         f"r = {R}; models {E.model_dir(config, R)} (seeds {seeds}); reference: {REF_TEX[config]}; {N_FRAMES} "
         f"validation-block frames per run ({frames_info}); both phases; interior rows; TF32 off. Test runs marked *.",
         "eps_k = sqrt(sum (R_M - R)^2 / sum R^2) (zero response 1, exact 0); g_k = sum R_M R / sum R^2 (exact 1); "
         "R the exact response [from DNS]. Network: median over seeds [min, max].",
         "Modes m (wavelengths per box) and theta = 2 pi m / N (phase step per coarse cell; pi = coarse Nyquist): "
         + ", ".join(f"m = {k}: theta = {theta(k, n_cols):.3f}" for k in MODES), ""]
    for key, col in (("eps", 0), ("g", 1)):
        L.append(f"--- {'eps_k' if key == 'eps' else 'g_k'} ---")
        L.append(f"{'run':<16} " + " ".join(f"{'m=' + str(k) + ' ref':>9} {'net [min, max]':>22}" for k in MODES))
        for l in labels:
            x = results[l]["scores"]
            cells = []
            for k in MODES:
                nets = [x[k][f"net_{s}"][col] for s in seeds]
                cells.append(f"{x[k]['ref'][col]:>9.3f} {np.median(nets):>7.3f} [{min(nets):>6.3f}, {max(nets):>6.3f}]")
            tag = l + ("*" if results[l]["set"] == "test" else "")
            L.append(f"{tag:<16} " + " ".join(cells))
        tr = [l for l in labels if results[l]["set"] == "train"]
        L.append(f"{'mean train runs':<16} " + " ".join(
            f"{np.mean([results[l]['scores'][k]['ref'][col] for l in tr]):>9.3f} "
            f"{np.mean([np.median([results[l]['scores'][k][f'net_{s}'][col] for s in seeds]) for l in tr]):>7.3f}"
            f"{'':>16}" for k in MODES))
        L.append("")
    L.append("Checks: max |recomputed - stored| / max |stored|:")
    for l in labels:
        L.append(f"  {l:<15} " + "  ".join(f"{k} {v:.1e}" for k, v in results[l]["checks"].items()))
    return "\n".join(L) + "\n"


def save_data(results, seeds, n_cols, path):
    d = {"modes": np.array(MODES), "theta": np.array([theta(k, n_cols) for k in MODES]), "seeds": np.array(seeds)}
    for l, x in results.items():
        d[f"{l}__ra"] = np.float64(x["ra"])
        for name in ["ref"] + [f"net_{s}" for s in seeds]:
            d[f"{l}__eps_{name}"] = np.array([x["scores"][k][name][0] for k in MODES])
            d[f"{l}__g_{name}"] = np.array([x["scores"][k][name][1] for k in MODES])
    np.savez_compressed(path, **d)


def plot(config, results, seeds, n_cols, path):
    labels = sorted(results, key=lambda l: results[l]["ra"])
    th = np.array([theta(k, n_cols) for k in MODES])
    lra = np.array([math.log10(results[l]["ra"]) for l in labels])
    cmap = plt.get_cmap("viridis")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)
    for i, l in enumerate(labels):
        col = cmap((lra[i] - lra.min()) / (np.ptp(lra) or 1.0))
        x = results[l]["scores"]
        for ax, c in zip(axes, (0, 1)):
            net = [np.median([x[k][f"net_{s}"][c] for s in seeds]) for k in MODES]
            ax.plot(th, net, "o-", color=col, lw=1.4, mfc="none" if results[l]["set"] == "test" else col,
                    label=rf"$\mathrm{{Ra}}={E.ra_tex(results[l]['ra'])}$")
            ax.plot(th, [x[k]["ref"][c] for k in MODES], "^--", color=col, lw=1.0, mfc="none")
    axes[0].axhline(1.0, color="k", lw=0.8, ls=":")
    axes[1].axhline(1.0, color="k", lw=0.8, ls=":")
    axes[1].axhline(0.0, color="0.6", lw=0.6)
    axes[0].set_ylabel(r"$\varepsilon_k=\sqrt{\sum(R_M-R)^2/\sum R^2}$", fontsize=12)
    axes[1].set_ylabel(r"$g_k=\sum R_M R/\sum R^2$", fontsize=12)
    for ax in axes:
        ax.set_xlabel(r"$\theta=k\,r\,\Delta y$", fontsize=12)
        ax.grid(True, ls=":", alpha=0.5)
    handles = [Line2D([], [], color="0.3", marker="o", lw=1.4, label="network (median over seeds)"),
               Line2D([], [], color="0.3", marker="^", ls="--", lw=1.0, mfc="none", label=REF_TEX[config]),
               Line2D([], [], color="0.3", marker="o", lw=0, mfc="none", label="open circles: test runs"),
               Line2D([], [], color="k", ls=":", lw=0.8,
                      label=r"$\varepsilon_k=1$: zero response; $g_k=1$: exact response")]
    axes[0].legend(handles=handles, fontsize=9, loc="best")
    axes[1].legend(fontsize=8, ncol=2, loc="best")
    fig.suptitle(rf"Response $R$ of ${TEX[config]}$ to $\delta b=\cos(ky),\ \sin(ky)$; $R$ exact [from DNS], $R_M$ "
                 rf"[model]; $r={R}$, {N_FRAMES} frames per run, interior rows", fontsize=12)
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main(config):
    if config not in REF:
        sys.exit(f"config {config}; choose from {list(REF)}")
    t0 = time.time()
    T.configure(R)
    m.select_config(config)
    out = m.OUT_DIR / f"{config}_wave_response"
    if out.exists():
        sys.exit(f"{out} exists; refusing to overwrite.")
    m.configure_gpu()
    if tf.config.experimental.tensor_float_32_execution_enabled():
        sys.exit("TF32 is on; CLAUDE.md sec. 4 requires it off")
    cfg, norm, models = E.load_setup(config, R)
    seeds = sorted(models)
    ib = cfg["inputs"].index("b")
    sb = float(norm["in_std"][ib])
    results, frames_info = {}, ""
    for label in list(m.TRAIN_RUNS) + list(m.TEST_RUNS):
        t1 = time.time()
        run = T.load_run(label)
        sl = run["parts"]["val"]
        nval = sl.stop - sl.start
        sel = np.unique(np.linspace(0, nval - 1, min(N_FRAMES, nval)).round().astype(int))
        frames = [run["frames"]["val"][i] for i in sel]
        frames_info = f"frames {frames[0]}..{frames[-1]}"
        fields = run["fields"][sl][sel]
        X = ((fields - norm["in_mean"]) / norm["in_std"]).astype(np.float32)
        flows, g = read_flow(label, frames, config == "Pi_adv")
        checks = {"b_bar": rel_max_diff(np.stack([cg.box(f["b"], R) for f in flows]), fields[..., ib])}
        if config == "Pi_adv":
            path = T.COARSE_DIR / label / f"coarse_r{R}.npz"
            with np.load(path) as z:
                w_stored = z["w"][E.rows_for(z["frames"], frames, path)]
            checks["w_bar"] = rel_max_diff(np.stack([cg.box(f["w"], R) for f in flows]), w_stored)
        bad = {k: v for k, v in checks.items() if not v <= SAME_TOL}
        if bad:
            raise RuntimeError(f"{label}: recomputed values differ from the coarse file: {bad}")
        sc = run_scores(config, models, X, ib, sb, float(norm["t_std"]), flows, g)
        results[label] = {"ra": run["ra"], "set": "test" if label in m.TEST_RUNS else "train", "scores": sc,
                          "checks": checks}
        print(f"  {label:<15} eps ref " + " ".join(f"{sc[k]['ref'][0]:.3f}" for k in MODES) + " | net "
              + " ".join(f"{np.median([sc[k][f'net_{s}'][0] for s in seeds]):.3f}" for k in MODES)
              + f"  ({time.time() - t1:.0f} s)", flush=True)
        del run, fields, X, flows
    n_cols = m.NY
    out.mkdir(parents=True)
    text = summary_text(config, results, seeds, n_cols, frames_info)
    (out / "summary.txt").write_text(text)
    print("\n" + text, flush=True)
    save_data(results, seeds, n_cols, out / "wave_response.npz")
    plot(config, results, seeds, n_cols, out / "wave_response.png")
    print(f"Elapsed: {time.time() - t0:.1f} s", flush=True)
    return results


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python diagnostics/wave_response_probe.py <Pi_adv | Pi_diff>")
    main(sys.argv[1])
