"""Presentation figures (agreed with the user 2026-12-01; changelog.txt): summary figures for the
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
 2. presentation_whitening.png - why whitening works (changed 2026-12-02 at the user's request: the schematic
    two-eigenvalue bowls were replaced by panel (a) with the real eigenvalues).
    (a) plain gradient descent w <- w - eta grad l on the linear least-squares loss
      l(w) = (1/2) E[(w . x - y)^2], whose Hessian is C = Cov(x) = sum_k lambda_k v_k v_k^T: the error along v_k is
      multiplied by (1 - eta lambda_k) per step, so after t steps the learned fraction is
      f_k(t) = 1 - (1 - eta lambda_k)^t (Nocedal & Wright 2006, sec. 3.3). eta = 1 / lambda_1 (the stability limit
      is 2 / lambda_1, so no stable step is more than 2 times faster). lambda_k: the eigenvalues of the pooled
      covariance of the 3 x 3 patches of the normalised b in the training blocks [DNS only]
      (v034/Q_d_b/normalization_constants.npz, the v034 whitening layer; handover 7.7); k = 1, 2, 4, 9 are the
      templates mean, d_z, d_z^2, d_z^2 d_y^2 (handover 7.10). Whitened: lambda~_k = 1 for every k, so with
      eta = 1 every direction is learned in one step. Marker: 1.6e4, the largest number of Adam updates of the
      saved v033 Q_d models (handover 7.3); for Adam and a ReLU network f_k is a guide, not exact (handover 7.6).
    (b) data: validation loss (1/8) sum_r e_r^2 of the linear 3 x 3 model of Lap b on raw and on whitened
      patches, same data, loss and optimiser (v033/linear_conv_test/summary.txt; handover 7.5), and the
      float32 floor (the exact operator on the float32 b).
 3. presentation_physics_given.png - handing the physics to the network: e on the two test runs (Ra 8.7e6,
    1.5e8; never trained on), seed mean with min-max bars, v034: condensation with input q (C1) or s (C4);
    diffusion with log10 Ra as input (Q_d_a: must learn kappa) or kappa divided out (Q_d_b).
 4. presentation_resolution.png - resolution of the DNS (added 2026-12-02 at the user's request; one panel and
    the 8 training and 2 test runs only, 2026-12-02), from the outputs of diagnostics/check_v2_runs.py
    (tmp/v2_checks*/summary.json) [DNS only]; filled: training runs, open: test runs.
    max(dz, dy) / (pi eta_K), eta_K = (nu^3 / eps)^(1/4), eps = nu <d_j u_i d_j u_i>_y from means.h5 at the most
    dissipative height, smallest eta_K over t >= 10. Groetzbach's criterion: <= 1 for Pr <= 1 (Groetzbach 1983, as
    stated by Wagner, Shishkina & Wagner 2014, sec. 2.3, who define it with the volume-time mean of eps; the worst
    height and instant used here is the stricter choice).
 5. presentation_qc_errors.png - the v033 condensation errors per run (redraw of v033/evaluation/Qc_errors_by_run.png
    at the user's request, 2026-12-02) [model vs DNS]: e = sqrt(sum (p - y)^2 / sum y^2) of each seed of v033 Q_c_C1 -
    Q_c_C4 on each training run's training and validation block and on the test runs (both blocks), read from
    v033/evaluation/per_run_errors.csv. Changes from the original: no best-z-profile reference, panel titles give the
    inputs only, the y label is the formula of e. Dotted: e = 1, the error of predicting 0.
 6. presentation_qd_errors.png - the same for the v033 diffusion models (raw-input CNN; redraw of
    v033/evaluation/Qd_errors_by_run.png at the user's request, 2026-12-02) [model vs DNS]: Q_d_a (b, log10 Ra -> Q_d)
    and Q_d_b (b -> Q_d / kappa; kappa is constant within a run, so e is the same in Q_d units), from
    v033/evaluation/per_run_errors.csv; same changes as figure 5, and a linear y axis from 0 (user's request: e spans
    less than a decade, 0.45 - 1).
 7. presentation_v033_qd_stencils.png - redraw of v033/evaluation/Qd_stencils.png at the user's request (2026-12-02)
    [model]: J_pq = dz^2 d(psi^_ij)/d(b_(i+p, j+q)) by central differences, psi^ = Q^_d / kappa, of v033 Q_d_a and
    Q_d_b, mean +- std over the sampled interior cells per seed, to 4 decimals (the original showed 2), from
    v033/evaluation_stencil_precise/stencils.npz (diagnostics/v033_stencil_precise.py: the same probe rerun at full
    precision); exact L in the first column.
 8. presentation_linear_baseline_stencil.png - redraw of v033/diagnostics_3/Qd_linear_baseline_stencil.png at the
    user's request (2026-12-02) [DNS only]: interior only (the wall rows and the intercepts left out): exact L and the
    least-squares coefficients (x dz^2) of Q_d / kappa on the 3 x 3 patch of b, as printed (6 decimals) in
    v033/diagnostics_3/summary.txt.
    Figures 7 and 8 share a colour map, light green (negative) - white - light red (positive), on -5 .. 5 as the
    originals, so that the black numbers stay readable on the -4 centre.
 9. presentation_whitening_scheme.png - what whitening does, at the user's request (2026-12-02) [DNS only]: the 9
    eigenvectors v_k of C = Cov(x) of the v034 whitening layer (x: the normalised 3 x 3 patch of b, pooled training
    patches; v034/Q_d_b/normalization_constants.npz), each drawn as a 3 x 3 pattern and labelled with its nearest
    finite-difference template u_ab = P_a(z) P_b(y) (Gram polynomials P_0, P_1, P_2, as diagnostics/v033_diagnostics.py;
    sign of v_k chosen so that u_ab . v_k > 0), and the standard deviation of the input coordinate k before
    (v_k . (x - xbar): sqrt(lambda_k)) and after whitening (x~_k: 1). Shaded: the directions carrying the Laplacian,
    with f_k = lambda_k (L^ . v_k)^2 / L^T C L^ (as C03a (b)).
 10. presentation_compare_laplacian.png - side by side, at the user's request (2026-12-02): b -> Lap b with the
    raw 3 x 3 patch (v033 Q_d_b) and with the whitened patch (v034 Q_d_b). Row 1 [model vs DNS]: e of each seed on
    each training run's training and validation block and on the test runs (v033, v034 evaluation
    per_run_errors.csv). Row 2 [model]: the centre coefficient dz^2 d(psi^_ij)/d(b_ij) of the mean interior
    Jacobian (automatic differentiation; v034/jacobian_2/jacobian_data.npz, 8 validation-block frames per run),
    per seed; exact -4.
 11. presentation_compare_qd.png - the same for (b, log10 Ra) -> Q_d (v033 and v034 Q_d_a; psi^ = Q^_d / kappa).
 12. presentation_compare_inputs.png - the three whitened Q_d networks side by side, in the user's order: b -> Q_d
    (v038 Q_d_noRa), (b, log10 Ra) -> Q_d (v034 Q_d_a) and (b, log10 Ra, Pr) -> Q_d (v038 Q_d_RaPr), from
    v038/evaluation/per_run_errors.csv. Row 1: e as above; row 2: kappa^ = sum Q^_d psi / sum psi^2,
    psi = Lap b [DNS], per seed, against kappa = (Ra Pr)^(-1/2) (the data of v038/evaluation/Qd_kappa.png, one
    column per network).
 13. presentation_template_removal.png - at the user's request (2026-12-03), C08 for the presentation: the template
    removal errors e_-k (diagnostics/xai_attribution.py) of (b, log10 Ra) -> Q_d with raw (v033 Q_d_a) and whitened
    (v034 Q_d_a) input, mean over the seeds with a min-max band, and of the exact operator, on the two test runs only
    (from v034/xai/xai_qd.npz).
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
import matplotlib.colors
import matplotlib.ticker

SIM = Path(__file__).resolve().parents[1]
OUT = SIM / "figures" / "presentation"
CHECKS = SIM.parents[2] / "tmp"     # outputs of diagnostics/check_v2_runs.py (repository-root tmp/)
TRAIN_RUNS = ["Ra_1e6_Pr_1", "Ra_5e6_Pr_1", "Ra_7.5e6_Pr_1", "Ra_1e7_Pr_1",
              "Ra_1.75e7_Pr_1", "Ra_2.5e7_Pr_1", "Ra_5e7_Pr_1", "Ra_1e8_Pr_1"]
TEST_RUNS = ["Ra_8.7e6_Pr_1", "Ra_1.5e8_Pr_1"]
SEEDS = (42, 43, 44)
GAMMA_TAU = 20.0
L = np.array([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]])
LEARN_K = ((1, "mean"), (2, r"$\partial_z$"), (4, r"$\partial_z^2$"), (9, r"$\partial_z^2\partial_y^2$"))
V033_UPDATES = 1.6e4   # largest number of Adam updates of the saved v033 Q_d models (handover 7.3)
QC_PANELS = (("Q_c_C1", r"$(b,\,q,\,z)\to Q_c$"), ("Q_c_C2", r"$(b,\,q-q_s,\,z)\to Q_c$"),
             ("Q_c_C3", r"$(b,\,q)\to Q_c$"), ("Q_c_C4", r"$(b,\,q-q_s)\to Q_c$"))
QD_PANELS = (("Q_d_a", r"$(b,\,\log_{10}\mathrm{Ra})\to Q_d$"), ("Q_d_b", r"$b\to Q_d/\kappa$"))
STENCIL_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list("green_white_red",
                                                                 ["#5aae61", "#ffffff", "#d6604d"])
STENCIL_VMAX = 5.0    # colour range -5 .. 5, as the original figures
GRAM = (np.ones(3) / np.sqrt(3.0), np.array([-1.0, 0.0, 1.0]) / np.sqrt(2.0),
        np.array([1.0, -2.0, 1.0]) / np.sqrt(6.0))   # P_0, P_1, P_2 on 3 points (as diagnostics/v033_diagnostics.py)
SET_STYLE = {"train": ("o", "tab:blue", "training block", -0.025),      # as v033 evaluate.py
             "val": ("s", "tab:orange", "validation block", 0.025),
             "test": ("*", "tab:red", "test run", 0.0)}
COMPARE_LAPLACIAN = (("v033", "Q_d_b", r"$b\to\nabla^2 b$"), ("v034", "Q_d_b", r"$b\to\nabla^2 b$ (whitened)"))
COMPARE_QD = (("v033", "Q_d_a", r"$(b,\,\log_{10}\mathrm{Ra})\to Q_d$"),
              ("v034", "Q_d_a", r"$(b,\,\log_{10}\mathrm{Ra})\to Q_d$ (whitened)"))
COMPARE_INPUTS = (("Q_d_noRa", r"$b\to Q_d$"), ("Q_d_a", r"$(b,\,\log_{10}\mathrm{Ra})\to Q_d$"),
                  ("Q_d_RaPr", r"$(b,\,\log_{10}\mathrm{Ra},\,\mathrm{Pr})\to Q_d$"))
TEMPLATE_TEX = {"u00": r"$\bar b$", "u10": r"$\partial_z$", "u01": r"$\partial_y$", "u20": r"$\partial_z^2$",
                "u11": r"$\partial_z\partial_y$", "u02": r"$\partial_y^2$", "u21": r"$\partial_z^2\partial_y$",
                "u12": r"$\partial_z\partial_y^2$", "u22": r"$\partial_z^2\partial_y^2$"}
REMOVAL_MODELS = (("v033", r"$(b,\,\log_{10}\mathrm{Ra})\to Q_d$", "tab:blue"),
                  ("v034", r"$(b,\,\log_{10}\mathrm{Ra})\to Q_d$ (whitened)", "tab:red"))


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


def run_ra(rows, run):
    """Ra of a run as stored in the errors file (exactly one value)."""
    v = {float(r["ra"]) for r in rows if r["run"] == run}
    if len(v) != 1:
        raise ValueError(f"{run}: Ra values {sorted(v)} in the errors file")
    return v.pop()


def errors_by_run(rows, panels):
    """{config: {set: {run: {"ra": Ra, "e": [e per seed]}}}} for the configurations of `panels`."""
    out = {}
    for c, _ in panels:
        out[c] = {}
        for st, runs in (("train", TRAIN_RUNS), ("val", TRAIN_RUNS), ("test", TEST_RUNS)):
            e = seed_means(rows, c, st, runs)
            out[c][st] = {r: {"ra": run_ra(rows, r), "e": e[r]} for r in runs}
    return out


def v033_stencils():
    """Interior mean and std per v033 Q_d configuration and seed (v033/evaluation_stencil_precise/stencils.npz)."""
    out = {}
    with np.load(SIM / "v033" / "evaluation_stencil_precise" / "stencils.npz") as z:
        for c, _ in QD_PANELS:
            out[c] = {}
            for s in SEEDS:
                keys = [f"{c}__{s}__interior__{q}" for q in ("mean", "std")]
                missing = [k for k in keys if k not in z.files]
                if missing:
                    raise KeyError(f"stencils.npz lacks {missing}")
                out[c][str(s)] = {"mean": z[keys[0]].tolist(), "std": z[keys[1]].tolist()}
    return out


def linear_baseline():
    """Interior least-squares coefficients x dz^2 as printed in v033/diagnostics_3/summary.txt (rows z-1, z, z+1)."""
    lines = (SIM / "v033" / "diagnostics_3" / "summary.txt").read_text().splitlines()
    k = [i for i, line in enumerate(lines) if line.strip().startswith("interior: intercept")]
    if len(k) != 1:
        raise ValueError(f"{len(k)} interior blocks in v033/diagnostics_3/summary.txt")
    g = [[float(v) for v in lines[k[0] + 1 + a].split()] for a in range(3)]
    if any(len(r) != 3 for r in g):
        raise ValueError(f"cannot parse the interior coefficients: {g}")
    return g


def whitening_scheme():
    """Eigenvalues, eigenvectors (rows, patch order [p + 1, q + 1]), nearest templates and Laplacian shares f_k of the
    v034 whitening layer (pooled covariance of the normalised training patches)."""
    with np.load(SIM / "v034" / "Q_d_b" / "normalization_constants.npz") as z:
        W, lam = np.asarray(z["whiten_W"], np.float64), np.asarray(z["whiten_eigenvalues"], np.float64)
    V = W * np.sqrt(lam)[:, None]                                  # W = Lambda^(-1/2) V^T  ->  row k = v_k
    if not np.allclose(V @ V.T, np.eye(9), atol=1e-8):
        raise ValueError("whitening eigenvectors are not orthonormal")
    match = []
    for k in range(9):
        a, b, cos = max(((a, b, float(np.outer(GRAM[a], GRAM[b]).ravel() @ V[k])) for a in range(3) for b in range(3)),
                        key=lambda t: abs(t[2]))
        V[k] *= np.sign(cos)                                       # sign of v_k: positive overlap with its template
        match.append([a, b, abs(cos)])
    Lh = L.ravel() / np.linalg.norm(L)
    C = (V.T * lam) @ V
    f = lam * (V @ Lh) ** 2 / float(Lh @ C @ Lh)
    return {"eigenvalues": lam.tolist(), "V": V.tolist(), "match": match, "f": f.tolist()}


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


def resolution():
    """Groetzbach ratio and Kolmogorov length per run from check_v2_runs.py's summary.json files."""
    rows = {}
    for sub in ("v2_checks", "v2_checks_test", "v2_checks_test2"):
        for r in json.loads((CHECKS / sub / "summary.json").read_text()):
            rows[r["run"]] = {"ra": r["ra"], "groetzbach": r["groetzbach"], "eta_min": r["eta_min"]}
    want = TRAIN_RUNS + TEST_RUNS
    missing = [w for w in want if w not in rows]
    if missing:
        raise KeyError(f"summary.json lacks {missing}")
    return {w: rows[w] for w in want}


def column_by_run(rows, config, column, sets=("train", "val", "test")):
    """{set: {run: {"ra": Ra, "v": [value of `column` per seed]}}} for one configuration of an errors file."""
    out = {}
    for st in sets:
        out[st] = {}
        for r in (TEST_RUNS if st == "test" else TRAIN_RUNS):
            v = [float(x[column]) for x in rows if x["config"] == config and x["run"] == r and x["set"] == st]
            if len(v) != len(SEEDS):
                raise ValueError(f"{config} {r} {st}: {len(v)} seeds of {column} in the errors file")
            out[st][r] = {"ra": run_ra(rows, r), "v": v}
    return out


def jacobian_centre(z, rows, version, config):
    """{set: {run: {"ra": Ra, "v": [centre coefficient per seed]}}}: entry [1, 1] of the mean interior Jacobian
    (jacobian_data.npz: 8 validation-block frames of each training run ("val") and of each test run)."""
    out = {}
    for st, runs in (("val", TRAIN_RUNS), ("test", TEST_RUNS)):
        out[st] = {}
        for r in runs:
            keys = [f"{version}__{config}__{s}__{r}__mean_interior" for s in SEEDS]
            missing = [k for k in keys if k not in z.files]
            if missing:
                raise KeyError(f"jacobian_data.npz lacks {missing}")
            out[st][r] = {"ra": run_ra(rows, r), "v": [float(np.asarray(z[k])[1, 1]) for k in keys]}
    return out


def template_removal(z, rows):
    """Template-removal errors e_-k (definition: docstring of diagnostics/xai_attribution.py) of Q_d_a with raw
    (v033) and whitened (v034) input, every seed, and of the exact operator, on the test runs, from
    v034/xai/xai_qd.npz: {"templates": ["u00", ...], "runs": {run: {"ra", "exact": [e_0, e_-1 .. e_-9],
    version: [[e_0, e_-1 .. e_-9] per seed]}}}."""
    order = []
    for t in z["template_order"]:
        a, b = (int(c) for c in str(t).strip("[]").split())
        order.append(f"u{a}{b}")
    if len(order) != 9 or sorted(order) != sorted(TEMPLATE_TEX):
        raise ValueError(f"unexpected template order {order}")
    out = {"templates": order, "runs": {}}
    for r in TEST_RUNS:
        def errs(tag):
            return [float(z[f"{tag}__{r}__e0"])] + [float(v) for v in np.asarray(z[f"{tag}__{r}__e_abl"])]
        d = {"ra": run_ra(rows, r), "exact": errs("exact__Q_d_a__0")}
        for v, _, _ in REMOVAL_MODELS:
            d[v] = [errs(f"{v}__Q_d_a__{s}") for s in SEEDS]
        out["runs"][r] = d
    return out


def collect():
    e33 = read_errors(SIM / "v033" / "evaluation" / "per_run_errors.csv")
    e34 = read_errors(SIM / "v034" / "evaluation" / "per_run_errors.csv")
    e38 = read_errors(SIM / "v038" / "evaluation" / "per_run_errors.csv")
    with np.load(SIM / "v034" / "jacobian_2" / "jacobian_data.npz") as z:
        jd_raw, jd_wh = qd_jacobian(z, "v033", "Q_d_b"), qd_jacobian(z, "v034", "Q_d_b")
        cmp_qd = {f"{v}__{c}": {"e": column_by_run(e33 if v == "v033" else e34, c, "rel_rmse"),
                                "j": jacobian_centre(z, e33 if v == "v033" else e34, v, c)}
                  for v, c, _ in COMPARE_LAPLACIAN + COMPARE_QD}
    with np.load(SIM / "v034" / "xai" / "qc_jacobian.npz") as z:
        jc_q, jc_s = qc_jacobian(z, "Q_c_C1", 1), qc_jacobian(z, "Q_c_C4", 1)
    with np.load(SIM / "v034" / "Q_d_b" / "normalization_constants.npz") as z:
        lam = np.asarray(z["whiten_eigenvalues"], dtype=np.float64)
    if lam.shape != (9,) or not np.all(np.diff(lam) <= 0) or lam[-1] <= 0:
        raise ValueError(f"unexpected whitening eigenvalues {lam}")
    test = {}
    for c in ("Q_c_C1", "Q_c_C4", "Q_d_a", "Q_d_b"):
        test[c] = {r: v for r, v in seed_means(e34, c, "test", TEST_RUNS).items()}
    qc, qd = errors_by_run(e33, QC_PANELS), errors_by_run(e33, QD_PANELS)
    cmp_in = {c: {"e": column_by_run(e38, c, "rel_rmse"), "kappa": column_by_run(e38, c, "kappa_hat")}
              for c, _ in COMPARE_INPUTS}
    with np.load(SIM / "v034" / "xai" / "xai_qd.npz") as z:
        removal = template_removal(z, e34)
    return {
        "stencils": {"qd_raw": jd_raw.tolist(), "qd_whitened": jd_wh.tolist(),
                     "qc_q": jc_q.tolist(), "qc_s": jc_s.tolist()},
        "e_val": {"qd_raw": val_range(e33, "Q_d_b"), "qd_whitened": val_range(e34, "Q_d_b"),
                  "qc_q": val_range(e34, "Q_c_C1"), "qc_s": val_range(e34, "Q_c_C4")},
        "linear": linear_history(SIM / "v033" / "linear_conv_test" / "summary.txt"),
        "eigenvalues": lam.tolist(),
        "resolution": resolution(),
        "test": test,
        "qc_errors": qc,
        "qd_errors": qd,
        "v033_stencils": v033_stencils(),
        "linear_baseline": linear_baseline(),
        "whitening_scheme": whitening_scheme(),
        "compare_qd": cmp_qd,
        "compare_inputs": cmp_in,
        "template_removal": removal,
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


def learned_fraction(lam_k, eta, t):
    """f(t) = 1 - (1 - eta lam_k)^t for 0 < eta lam_k <= 1, without round-off for small eta lam_k."""
    a = eta * lam_k
    if a >= 1.0:
        return np.ones_like(t)
    return -np.expm1(t * np.log1p(-a))


def fig_whitening(d, path):
    lam, lin = np.array(d["eigenvalues"]), d["linear"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), layout="constrained")
    ax = axes[0]
    t = np.logspace(0, 12, 481)
    ax.semilogx(t, np.ones_like(t), color="tab:orange", linewidth=7, alpha=0.35,
                label=r"whitened $\tilde{\mathbf{x}}$, every $k$ ($\tilde\lambda_k=1$)")
    for (k, name), col in zip(LEARN_K, ("0.25", "tab:purple", "tab:blue", "tab:cyan")):
        ax.semilogx(t, learned_fraction(lam[k - 1], 1.0 / lam[0], t), color=col, linewidth=1.8,
                    label=rf"raw $\mathbf{{x}}$, $k={k}$ ({name}): $\lambda_k/\lambda_1={sci(lam[k - 1] / lam[0])}$")
    ax.axvline(V033_UPDATES, color="tab:red", linestyle=":", linewidth=1.5,
               label=r"$t=1.6\times10^4$: v033 training")
    ax.set_xlim(1, 1e12)
    ax.set_ylim(-0.02, 1.08)
    ax.set_xlabel(r"gradient-descent steps $t$")
    ax.set_ylabel(r"learned fraction $1-(1-\eta\lambda_k)^t$, $\eta=1/\lambda_1$")
    ax.set_title(r"(a) direction $\mathbf{v}_k$ of $C=\mathrm{Cov}(\mathbf{x})$, real $\lambda_k$", fontsize=12)
    ax.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    ax.grid(True, which="major", linestyle=":", alpha=0.5)
    ax = axes[1]
    ax.semilogy(lin["epoch"], lin["raw_val"], "o-", color="tab:blue", label=r"raw $\mathbf{x}$")
    ax.semilogy(lin["epoch"], lin["whitened_val"], "s-", color="tab:orange", label=r"whitened $\tilde{\mathbf{x}}$")
    ax.axhline(lin["floor"], color="k", linestyle=":", label="float32 floor")
    ax.set_xlabel("epoch")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_ylabel(r"$\frac{1}{8}\sum_{r=1}^{8} e_r^2$")
    ax.set_title(r"(b) linear $3\times3$ model of $\nabla^2 b$", fontsize=12)
    ax.legend()
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_resolution(d, path):
    R = d["resolution"]
    fig, ax = plt.subplots(figsize=(6.4, 4.6), layout="constrained")
    for runs, fill in ((TRAIN_RUNS, "tab:blue"), (TEST_RUNS, "none")):
        ax.plot([np.log10(R[r]["ra"]) for r in runs], [R[r]["groetzbach"] for r in runs], "o", color="tab:blue",
                mfc=fill, markersize=8)
    ax.axhline(1.0, color="tab:red", linestyle="--", label=r"limit $\leq 1$ (Grötzbach 1983)")
    ax.set_xlim(5.9, 8.3)
    ax.set_ylim(0, 1.15)
    ax.set_xlabel(r"$\log_{10}\mathrm{Ra}$")
    ax.set_ylabel(r"$\Delta/(\pi\,\eta_K)$,  $\eta_K=(\nu^3/\varepsilon)^{1/4}$")
    ax.set_title(r"grid spacing vs. Kolmogorov length", fontsize=12)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, linestyle=":", alpha=0.5)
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


def fig_errors(E, panels, path, log_y=True):
    """e per run and seed against log10 Ra, one panel per configuration (figures 5 and 6); log_y False: linear
    y axis from 0."""
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4.4), sharey=True, layout="constrained")
    for ax, (cfg, title) in zip(axes, panels):
        for st, (mk, col, lab, dx) in SET_STYLE.items():
            xs, ys = [], []
            for v in E[cfg][st].values():
                xs += [np.log10(v["ra"]) + dx] * len(v["e"])
                ys += v["e"]
            ax.scatter(xs, ys, marker=mk, color=col, s=90 if mk == "*" else 26, alpha=0.85, label=lab)
        ax.axhline(1.0, color="0.5", linestyle=":", linewidth=1, label=r"$e=1$: $\hat y=0$")
        if log_y:
            ax.set_yscale("log")
        else:
            ax.set_ylim(0.0, 1.05)
        ax.set_xlabel(r"$\log_{10}\mathrm{Ra}$")
        ax.set_title(title, fontsize=13)
        ax.grid(True, which="both", linestyle=":", alpha=0.5)
    axes[0].set_ylabel(r"$e=\sqrt{\sum_i(\hat y_i-y_i)^2/\sum_i y_i^2}$", fontsize=13)
    axes[0].legend(fontsize=8)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def coef_panel(ax, M, title, sd=None, fontsize=9):
    """3 x 3 coefficients [p + 1, q + 1] to 4 decimals (and +- sd), colour map STENCIL_CMAP on -5 .. 5."""
    ax.imshow(M, origin="lower", cmap=STENCIL_CMAP, vmin=-STENCIL_VMAX, vmax=STENCIL_VMAX)
    for a in range(3):
        for c in range(3):
            t = f"{M[a, c]:.4f}" + ("" if sd is None else f"\n±{sd[a, c]:.4f}")
            ax.text(c, a, t.replace("-", "−"), ha="center", va="center", fontsize=fontsize)
    ax.set_xticks([0, 1, 2], [r"$j-1$", r"$j$", r"$j+1$"])
    ax.set_yticks([0, 1, 2], [r"$i-1$", r"$i$", r"$i+1$"])
    ax.tick_params(length=0)
    ax.set_title(title, fontsize=11)


def fig_v033_stencils(d, path):
    S = d["v033_stencils"]
    fig, axes = plt.subplots(len(QD_PANELS), 1 + len(SEEDS), figsize=(3.1 * (1 + len(SEEDS)), 3.3 * len(QD_PANELS)),
                             layout="constrained")
    for i, (cfg, row) in enumerate(QD_PANELS):
        coef_panel(axes[i, 0], L, rf"{row}, exact $L$")
        for j, s in enumerate(SEEDS, start=1):
            v = S[cfg][str(s)]
            coef_panel(axes[i, j], np.array(v["mean"]), rf"{row}, seed ${s}$", sd=np.array(v["std"]))
    fig.suptitle(r"$\Delta^2\,\partial\hat\psi_{ij}/\partial b_{i+p,\,j+q}$,  $\hat\psi=\hat Q_d/\kappa$:  "
                 r"mean $\pm$ std over interior cells", fontsize=12)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_linear_baseline(d, path):
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.7), layout="constrained")
    coef_panel(axes[0], L, r"exact $L$", fontsize=10)
    coef_panel(axes[1], np.array(d["linear_baseline"]), "least squares", fontsize=10)
    fig.suptitle(r"$Q_d/\kappa$ from the $3\times3$ patch of $b$: coefficients $\times\,\Delta^2$, interior cells",
                 fontsize=11)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def template_tex(a, b):
    """Label of the template u_ab: the mean, or the derivative d_z^a d_y^b that it differences."""
    if a == b == 0:
        return r"$\bar b$"
    return "$" + "".join(rf"\partial_{v}" + (f"^{k}" if k > 1 else "") for v, k in (("z", a), ("y", b)) if k) + "$"


def fig_whitening_scheme(d, path):
    S = d["whitening_scheme"]
    lam, V, f = np.array(S["eigenvalues"]), np.array(S["V"]), np.array(S["f"])
    raw = np.sqrt(lam)
    fig = plt.figure(figsize=(12, 6))
    ax = fig.add_axes([0.08, 0.10, 0.90, 0.56])
    k = np.arange(9)
    for kk in (3, 5):                                              # directions carrying the Laplacian
        ax.axvspan(kk - 0.45, kk + 0.45, color="0.9", zorder=0)
        ax.text(kk, 5.0, rf"$f_{kk + 1}={f[kk]:.2f}$", ha="center", va="center", fontsize=11)
    for kk in k:
        ax.annotate("", xy=(kk, 1.0), xytext=(kk, raw[kk]),
                    arrowprops=dict(arrowstyle="-|>", color="0.45", lw=1.2, shrinkA=6, shrinkB=6))
    ax.plot(k, raw, "o", color="tab:blue", markersize=9, label=r"raw $x$:  $\sqrt{\lambda_k}$")
    ax.plot(k, np.ones(9), "s", color="tab:orange", markersize=9, label=r"whitened $\tilde x$:  $1$")
    ax.plot([], [], color="0.45", marker=r"$\uparrow$", linestyle="none", markersize=11,
            label=r"$\div\sqrt{\lambda_k}$")
    ax.fill_between([], [], color="0.9", label=r"carries $\nabla^2 b$: $f_k=\lambda_k(\hat L\cdot v_k)^2/\hat L^T C\hat L$")
    ax.annotate(rf"$\times\,{1 / raw[3]:.0f}$", xy=(3, np.sqrt(raw[3])), xytext=(3.12, np.sqrt(raw[3])),
                fontsize=11, va="center")
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 12)
    ax.set_xlim(-0.5, 8.5)
    ax.set_xticks(k, [rf"${kk + 1}$" for kk in k])
    ax.set_xlabel(r"direction $k$  ($\lambda_1\geq\dots\geq\lambda_9$)", fontsize=11)
    ax.set_ylabel(r"std of input coordinate $k$", fontsize=11)
    ax.grid(True, axis="y", which="major", linestyle=":", alpha=0.5)
    ax.legend(loc="lower left", fontsize=10)
    w = 0.06
    for kk in k:
        x0 = 0.08 + 0.90 * (kk + 0.5) / 9 - w / 2
        ia = fig.add_axes([x0, 0.70, w, w * 12 / 6])
        vk = V[kk].reshape(3, 3)
        m = np.abs(vk).max()
        ia.imshow(vk, origin="lower", cmap=STENCIL_CMAP, vmin=-m, vmax=m)
        ia.set_xticks([]); ia.set_yticks([])
        a, b, _ = S["match"][kk]
        ia.set_title(template_tex(a, b), fontsize=13)
    fig.suptitle(r"$\tilde x=\Lambda^{-1/2}V^T(x-\bar x)$:   $\tilde x_k=v_k\cdot(x-\bar x)\,/\sqrt{\lambda_k}$",
                 fontsize=14, y=0.985)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def scatter_runs(ax, D):
    """One point per seed and run against log10 Ra, styled by SET_STYLE (as fig_errors)."""
    for st, (mk, col, lab, dx) in SET_STYLE.items():
        if st not in D:
            continue
        xs, ys = [], []
        for v in D[st].values():
            xs += [np.log10(v["ra"]) + dx] * len(v["v"])
            ys += v["v"]
        ax.scatter(xs, ys, marker=mk, color=col, s=90 if mk == "*" else 26, alpha=0.85, label=lab)


E_ROW = {"key": "e", "ylabel": r"$e=\sqrt{\sum_i(\hat y_i-y_i)^2/\sum_i y_i^2}$", "log": True,
         "hline": (1.0, "0.5", ":", r"$e=1$: $\hat y=0$")}
J_ROW = {"key": "j", "ylabel": r"centre: $\Delta^2\,\partial\hat\psi_{ij}/\partial b_{ij}$", "log": False,
         "ylim": (-5.5, 0.7), "hline": (-4.0, "k", "--", r"exact: $-4$")}
K_ROW = {"key": "kappa", "ylabel": r"$\hat\kappa=\sum_i\hat Q_{d,i}\,\psi_i\,/\sum_i\psi_i^2$", "log": True,
         "kappa": True}


def fig_compare(cols, rows, path, suptitle=None):
    """Models side by side (cols: (title, data)), one metric per row against log10 Ra; one point per seed and run."""
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(4.3 * len(cols), 3.8 * len(rows)), sharex=True,
                             sharey="row", layout="constrained", squeeze=False)
    xr = np.linspace(5.9, 8.3, 50)
    for j, (title, data) in enumerate(cols):
        for i, row in enumerate(rows):
            ax = axes[i, j]
            scatter_runs(ax, data[row["key"]])
            if "hline" in row:
                y, col, ls, lab = row["hline"]
                ax.axhline(y, color=col, linestyle=ls, linewidth=1, label=lab)
            if row.get("kappa"):
                ax.plot(xr, (10.0 ** xr) ** -0.5, "k-", linewidth=1,
                        label=r"exact $\kappa=(\mathrm{Ra\,Pr})^{-1/2}$, $\mathrm{Pr}=1$")
            if row["log"]:
                ax.set_yscale("log")
            if "ylim" in row:
                ax.set_ylim(*row["ylim"])
            ax.set_xlim(xr[0], xr[-1])
            ax.grid(True, which="both", linestyle=":", alpha=0.5)
        axes[0, j].set_title(title, fontsize=12)
        axes[-1, j].set_xlabel(r"$\log_{10}\mathrm{Ra}$")
    for i, row in enumerate(rows):
        axes[i, 0].set_ylabel(row["ylabel"], fontsize=11)
        axes[i, 0].legend(fontsize=8)
    if suptitle:
        fig.suptitle(suptitle, fontsize=11)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def removal_ra_tex(ra):
    e = int(np.floor(np.log10(ra)))
    m = ra / 10.0 ** e
    return f"10^{{{e}}}" if abs(m - 1.0) < 1e-9 else f"{m:g}\\times10^{{{e}}}"


def fig_template_removal(d, path):
    """Test runs side by side: e_-k against the removed template k for (b, log10 Ra) -> Q_d with raw and with
    whitened input (mean over the seeds; band: min to max) and for the exact operator (from v034/xai/xai_qd.npz)."""
    tr = d["template_removal"]
    runs = list(tr["runs"])
    x = np.arange(10)
    ticks = [r"$\emptyset$"] + [TEMPLATE_TEX[t] for t in tr["templates"]]
    fig, axes = plt.subplots(1, len(runs), figsize=(7.2 * len(runs), 6.0), sharey=True, layout="constrained",
                             squeeze=False)
    for ax, r in zip(axes[0], runs):
        R = tr["runs"][r]
        for v, lab, col in REMOVAL_MODELS:
            E = np.array(R[v])
            ax.fill_between(x, E.min(0), E.max(0), color=col, alpha=0.2, lw=0)
            ax.plot(x, E.mean(0), color=col, marker="o", ms=5, lw=1.6,
                    label=lab + f": mean over the {len(E)} seeds (band: min to max)")
        ax.plot(x, R["exact"], color="k", ls="--", lw=2.0, marker="D", ms=5,
                label=r"exact operator: $\Psi=\Delta z^2\nabla_h^2 b$")
        ax.axhline(1.0, color="0.5", ls=":", lw=1.2, label=r"$e=1$: prediction $\Psi=0$")
        ax.set_yscale("log")
        ax.set_xticks(x, ticks, fontsize=12)
        ax.set_xlabel(r"template $\mathbf{u}_k$ removed from the input patch", fontsize=11)
        ax.set_title(rf"$\mathrm{{Ra}}={removal_ra_tex(R['ra'])}$ (test run"
                     + (", outside the training range)" if R["ra"] > 1e8 else ")"), fontsize=12)
        ax.grid(True, which="major", ls=":", alpha=0.5)
    axes[0][0].set_ylabel(r"$e_{-k}$", fontsize=13)
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=2, fontsize=10)
    fig.suptitle(r"$e_{-k}=\sqrt{\frac{\sum_c\left(\Psi(\mathbf{x}-a_k\mathbf{u}_k)-\Psi_{\mathrm{DNS}}\right)^2}"
                 r"{\sum_c\Psi_{\mathrm{DNS}}^2}},\quad a_k=\mathbf{u}_k\cdot(\mathbf{x}-\bar{\mathbf{x}})$" + "\n"
                 r"$\Psi=\Delta z^2\,\hat Q_d/\kappa$ (network), $\Psi_{\mathrm{DNS}}=\Delta z^2\,\nabla_h^2 b$ "
                 r"($\nabla_h^2$: the DNS's discrete Laplacian); $\mathbf{x}$: $3\times3$ patch of $b$ around cell $c$, "
                 r"$\bar{\mathbf{x}}$: mean patch" + "\n"
                 r"$c$: interior cells of 8 frames ($t$ = 811 to 1000); $\emptyset$: nothing removed", fontsize=11)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def draw(d, out):
    out.mkdir(parents=True, exist_ok=True)
    fig_stencils(d, out / "presentation_stencils.png")
    fig_whitening(d, out / "presentation_whitening.png")
    fig_physics(d, out / "presentation_physics_given.png")
    fig_resolution(d, out / "presentation_resolution.png")
    fig_errors(d["qc_errors"], QC_PANELS, out / "presentation_qc_errors.png")
    fig_errors(d["qd_errors"], QD_PANELS, out / "presentation_qd_errors.png", log_y=False)
    fig_v033_stencils(d, out / "presentation_v033_qd_stencils.png")
    fig_linear_baseline(d, out / "presentation_linear_baseline_stencil.png")
    fig_whitening_scheme(d, out / "presentation_whitening_scheme.png")
    Q = d["compare_qd"]
    fig_compare([(t, Q[f"{v}__{c}"]) for v, c, t in COMPARE_LAPLACIAN], (E_ROW, J_ROW),
                out / "presentation_compare_laplacian.png",
                r"$\hat\psi$: the predicted $\nabla^2 b$;  centre coefficient: mean over interior cells")
    fig_compare([(t, Q[f"{v}__{c}"]) for v, c, t in COMPARE_QD], (E_ROW, J_ROW),
                out / "presentation_compare_qd.png",
                r"$\hat\psi=\hat Q_d/\kappa$;  centre coefficient: mean over interior cells")
    fig_compare([(t, d["compare_inputs"][c]) for c, t in COMPARE_INPUTS], (E_ROW, K_ROW),
                out / "presentation_compare_inputs.png",
                r"all three: whitened $3\times3$ patch of $b$;  $\psi=\nabla^2 b$ from the DNS")
    fig_template_removal(d, out / "presentation_template_removal.png")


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
