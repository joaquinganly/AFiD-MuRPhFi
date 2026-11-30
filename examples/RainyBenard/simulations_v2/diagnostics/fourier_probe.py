"""Fourier probe of the stencil CNNs (agreed with the user, 2026-11-30; changelog.txt): how the trained
networks respond to a wave added to real DNS frames, compared with the exact operator. Read-only on the
models. Reuses diagnostics/jacobian_attribution.py (ja) and diagnostics/xai_attribution.py (xa).

Notation. Frames: the N_FRAMES = 8 validation-block frames per run of ja (811, 838, ..., 1000). Cell (i, j):
row i (height z), column j (y). Scored cells: the interior rows 1 .. NZ-2, every column, every frame (their
3 x 3 patches never reach the ghost rows beyond the walls). Inputs are the model's normalised channels,
x_n = (x - m) / sigma_in (training normalisation); outputs y_n = (y - mu_y) / sigma_y.
Wave: w_ij = cos(theta_z i + theta_y j), theta_y = 2 pi n_y / NY with n_y an integer (periodic in y), on every
  row. It is added to the normalised input channel of the operator (b for the Q_d models, s = q - q_s for C4)
  with amplitude a: x_n -> x_n + a w, i.e. a change a sigma_in w in raw units. Families: vertical
  (theta_y = 0), horizontal (theta_z = 0), diagonal (theta_z = theta_y), theta in THETAS; a in AMPS.
Exact response. Five-point Laplacian (L b)_ij = (b_{i+1,j} + b_{i-1,j} + b_{i,j+1} + b_{i,j-1} - 4 b_ij) / dz^2,
  dz = dy = 1/NZ: at interior cells L w = lambda w with
      lambda = -(4 / dz^2) [sin^2(theta_z / 2) + sin^2(theta_y / 2)]
  (cos(c + t) + cos(c - t) = 2 cos c cos t and cos t - 1 = -2 sin^2(t/2); the eigenvalues of the five-point
  Laplacian, LeVeque 2007, sec. 3.4, eq. 3.15; the modified wavenumber, Lele 1992, sec. 3.1). Factor Lam of
  the target: Q_d_b (target Lap b): lambda; Q_d_a (target Q_d = kappa Lap b, kappa = (Ra Pr)^(-1/2)):
  kappa lambda; C4 (target Q_c = (gamma/tau) s H(s)): gamma/tau on wet cells (s > a sigma_s: the cell stays
  condensing), 0 on dry cells (s < -a sigma_s: it stays dry); cells within a sigma_s of saturation are left out.
Measured [model output]: dy_n = y_n(x_n + a w) - y_n(x_n) at the scored cells c (C4: the wet cells).
  Gain G = sigma_y sum_c dy_n,c w_c / (Lam sigma_in a sum_c w_c^2): the least-squares multiple g of the wave in
      the response (minimising sum_c (dy_n,c - g w_c)^2 gives g = sum dy_n w / sum w^2), divided by the exact
      multiple. G = 1: the network treats the wave as the exact operator does; G = 0: it ignores the wave.
  Leftover R = ||dy_n - g w|| / ||dy_n|| (root-sum-square over the same cells): the part of the response that
      is not the wave; R = 0 for the exact operator and any linear stencil that is the same at every cell.
  Linearised gain G_0 = sigma_y sum_c w_c (J w)_c / (Lam sigma_in sum_c w_c^2), J = d y_n / d x_n (channel of
      the wave) the network's Jacobian at the DNS frame, by reverse-mode automatic differentiation (the
      gradient of sum_c y_n,c w_c, dotted with w on every cell; Baydin et al. 2018, sec. 3.2). For a
      piecewise-linear (ReLU) network G -> G_0 as a -> 0 (Montufar et al. 2014).
  C4, dry cells: D_dry = sigma_y ||dy_n||_dry / ((gamma/tau) sigma_s a ||w||_dry) (exact 0).
  Distance from the data (b models): d = a d_1, d_1 = RMS over the scored cells of ||W w_c||, with w_c the wave's
      3 x 3 patch at cell c (a = 1, patch order m = 3 (p + 1) + (q + 1)) and W = Lambda^(-1/2) V^T the v034
      whitening of the normalised b patch (Cov(W x_n) = I over the training patches; Kessy, Lewin & Strimmer
      2018, eqs. 3 and 9). ||W dx||^2 = dx^T V Lambda^(-1) V^T dx = dx^T Sigma^(-1) dx (Sigma = V Lambda V^T, the
      patch covariance): the change in units of the training patches' spread along each direction. For C4: a.
Checks (summary.txt): (1) the relative error e = sqrt(sum_c (y - y_DNS)^2 / sum_c y_DNS^2) of the unperturbed
  prediction at the cells of xa (interior sampled cells of the same frames) reproduces e_0 of v034/xai (same
  models); the run stops otherwise (E0_TOL). (2) The exact operators through the same code (float32 inputs:
  their departures from G = 1, R = 0 are the float32 floor). (3) G at the smallest a against G_0.
Output: simulations_v2/v034/fourier_probe/ (refuses to overwrite): summary.txt, fourier_probe.npz,
  fourier_gain.png, fourier_departure.png.
Usage (from simulations_v2/, inside the Docker container):
  python diagnostics/fourier_probe.py [--runs LABEL ...] [--out DIR]
  python diagnostics/fourier_probe.py --replot NPZ --out DIR     (figures and summary from a saved data file)
"""
import argparse
import gc
import importlib.util
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

SIM = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("xai_attribution", SIM / "diagnostics" / "xai_attribution.py")
xa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(xa)
ja, T = xa.ja, xa.T

THETAS = np.pi * np.array([1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 3 / 4, 1.0])
THETA_TEX = [r"$\pi/64$", r"$\pi/32$", r"$\pi/16$", r"$\pi/8$", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"]
FAMILIES = ("vertical", "horizontal", "diagonal")
FAMILY_TEX = {"vertical": r"$\theta_z=\theta,\ \theta_y=0$", "horizontal": r"$\theta_z=0,\ \theta_y=\theta$",
              "diagonal": r"$\theta_z=\theta_y=\theta$"}
FAMILY_MK = {"vertical": "o", "horizontal": "s", "diagonal": "^"}
AMPS = (1e-4, 1e-3, 1e-2, 1e-1)
MODELS = (("v034", "Q_d_b"), ("v034", "Q_d_a"), ("v033", "Q_d_b"), ("v034", "Q_c_C4"))
EXACT_OF = ("Q_d_b", "Q_d_a", "Q_c_C4")             # exact controls, built with the v034 normalisation
CHANNEL = {"Q_d_a": "b", "Q_d_b": "b", "Q_c_C4": "q_minus_qs"}
TARGET = {"Q_d_a": "Q_d", "Q_d_b": "Q_d_over_kappa", "Q_c_C4": "Q_c"}
MODEL_TEX = {("v034", "Q_d_b"): r"v034: $\widehat{\nabla^2 b}(b)$",
             ("v034", "Q_d_a"): r"v034: $\hat Q_d(b,\log_{10}\mathrm{Ra})$",
             ("v033", "Q_d_b"): r"v033: $\widehat{\nabla^2 b}(b)$",
             ("v034", "Q_c_C4"): r"v034: $\hat Q_c(b,s)$, wet cells"}
OUT_DIR = SIM / "v034" / "fourier_probe"
XAI_DIR = SIM / "v034" / "xai"
WHITENING = SIM / "v034" / "Q_d_b" / "normalization_constants.npz"
E0_TOL = 1e-2                                       # largest accepted |e - e_0| / e_0 (check 1)
FIELDS = ("G", "R", "G0", "D", "n_main", "n_dry", "e", "e_ref")


# ============================================================
# 1. Waves, eigenvalues, distance
# ============================================================

def wave_list(ny):
    """The probed waves: family, index k into THETAS, theta, theta_z, n_y (theta_y = 2 pi n_y / ny)."""
    out = []
    for fam in FAMILIES:
        for k, th in enumerate(THETAS):
            tz = th if fam in ("vertical", "diagonal") else 0.0
            ty = th if fam in ("horizontal", "diagonal") else 0.0
            ny_ = ty * ny / (2.0 * np.pi)
            if abs(ny_ - round(ny_)) > 1e-9:
                raise ValueError(f"theta_y = {ty} is not 2 pi n / {ny} with integer n: the wave would not be periodic")
            out.append({"family": fam, "k": k, "theta": float(th), "theta_z": float(tz), "n_y": int(round(ny_))})
    return out


def theta_y_of(wv, ny):
    return 2.0 * np.pi * wv["n_y"] / ny


def wave(nz, ny, theta_z, n_y):
    """w_ij = cos(theta_z i + 2 pi n_y j / ny), (nz, ny) float64."""
    i = np.arange(nz)[:, None]
    j = np.arange(ny)[None, :]
    return np.cos(theta_z * i + 2.0 * np.pi * n_y * j / ny)


def lap_eigenvalue(theta_z, theta_y, dz):
    """lambda = -(4/dz^2)[sin^2(theta_z/2) + sin^2(theta_y/2)] (LeVeque 2007, eq. 3.15)."""
    return -(4.0 / dz ** 2) * (np.sin(theta_z / 2.0) ** 2 + np.sin(theta_y / 2.0) ** 2)


def exact_factor(name, wv, ny, dz, kappa, gamma_tau):
    """Lam: the exact output change per unit raw input change, for the target of configuration `name`."""
    if name == "Q_c_C4":
        return float(gamma_tau)
    lam = lap_eigenvalue(wv["theta_z"], theta_y_of(wv, ny), dz)
    return float(kappa * lam if name == "Q_d_a" else lam)


def distance_unit(W, nz, ny, theta_z, n_y):
    """d_1 = RMS over the interior cells of ||W w_c|| (normalised units, a = 1)."""
    w = wave(nz, ny, theta_z, n_y)
    P = ja.gather_patches(w[None], np.arange(1, nz - 1), np.arange(ny)).reshape(-1, 9)
    return float(np.sqrt(np.mean(np.sum((P @ np.asarray(W, np.float64).T) ** 2, axis=1))))


# ============================================================
# 2. The probe of one model on one run
# ============================================================

def predict(model, X, chunk=ja.CHUNK):
    """Normalised prediction (B, NZ, NY) float64, by calling the model on tensors of X's dtype (Keras'
    predict_on_batch rounds numpy inputs to float32 even for a float64 model; the trained models take float32,
    for which both give the same)."""
    return np.concatenate([np.asarray(model(tf.constant(X[f:f + chunk]), training=False))[..., 0]
                           for f in range(0, len(X), chunk)]).astype(np.float64)


def lin_numerator(model, X0, ib, w, mask, chunk=ja.CHUNK):
    """sum_c w_c (J w)_c over the cells of `mask` (B, NZ, NY), normalised units: the gradient of
    sum_c y_n,c w_c with respect to input channel ib, dotted with w on every cell."""
    total = 0.0
    wm = mask * w[None]
    for f in range(0, len(X0), chunk):
        Xt = tf.constant(X0[f:f + chunk])
        m = tf.constant(wm[f:f + chunk, :, :, None], tf.float64)
        with tf.GradientTape() as tape:
            tape.watch(Xt)
            y = model(Xt, training=False)
            s = tf.reduce_sum(tf.cast(y, tf.float64) * m)
        g = tape.gradient(s, Xt).numpy().astype(np.float64)[..., ib]
        total += float(np.sum(g * w[None]))
    return total


def probe_model(model, X0, ib, waves, factor, sigma_in, sigma_y, s_raw=None, chunk=ja.CHUNK, amps=AMPS):
    """G, R, G0 (and for C4 D) of one model on one run, arrays [wave, amplitude] (docstring). X0 (B, NZ, NY, C):
    normalised inputs; ib: the perturbed channel; factor(wave) -> Lam; s_raw (B, NZ, NY): raw s for C4 (wet and
    dry cells), None for the Q_d models (scored cells: the interior rows). n_main, n_dry: cell counts per a."""
    B, nz, ny, _ = X0.shape
    y0 = predict(model, X0, chunk)
    inner = np.zeros((B, nz, ny), bool)
    inner[:, 1:nz - 1] = True
    c4 = s_raw is not None
    cellsets = [((inner & (s_raw > a * sigma_in)), (inner & (s_raw < -a * sigma_in))) if c4 else (inner, None)
                for a in amps]
    shape = (len(waves), len(amps))
    out = {k: np.full(shape, np.nan) for k in ("G", "R", "G0", "D")}
    out["n_main"] = np.array([m.sum() for m, _ in cellsets], np.int64)
    out["n_dry"] = np.array([0 if d is None else d.sum() for _, d in cellsets], np.int64)
    for iw, wv in enumerate(waves):
        w = wave(nz, ny, wv["theta_z"], wv["n_y"])
        Wf = np.broadcast_to(w[None], (B, nz, ny))
        unit = sigma_y / (factor(wv) * sigma_in)
        g0 = None
        for ia, a in enumerate(amps):
            main, dry = cellsets[ia]
            if not main.any():
                continue
            X = X0.copy()
            X[..., ib] += (a * w).astype(X.dtype)[None]
            dy = predict(model, X, chunk) - y0
            wm, dm = Wf[main], dy[main]
            ww = float(wm @ wm)
            g = float(dm @ wm) / ww
            out["G"][iw, ia] = unit * g / a
            den = float(dm @ dm)
            out["R"][iw, ia] = math.sqrt(float(np.sum((dm - g * wm) ** 2)) / den) if den > 0 else np.nan
            if c4 or g0 is None:                      # Q_d models: the same cells for every a
                g0 = unit * lin_numerator(model, X0, ib, w, main, chunk) / ww
            out["G0"][iw, ia] = g0
            if dry is not None and dry.any():
                wd, dd = Wf[dry], dy[dry]
                out["D"][iw, ia] = abs(unit) * math.sqrt(float(dd @ dd)) / (a * math.sqrt(float(wd @ wd)))
    return out, y0


def e_at_cells(y0_n, mu_y, sigma_y, y_dns):
    """e = sqrt(sum_c (y - y_DNS)^2 / sum_c y_DNS^2) over the interior sampled cells of xa."""
    row_sets, cols = xa.interior_row_sets(y0_n.shape[1], y0_n.shape[2])
    pred = sigma_y * y0_n + mu_y
    p = np.concatenate([xa.cells(pred, r, cols).ravel() for r in row_sets])
    d = np.concatenate([xa.cells(np.asarray(y_dns, np.float64), r, cols).ravel() for r in row_sets])
    return math.sqrt(float(np.sum((p - d) ** 2) / np.sum(d ** 2)))


# ============================================================
# 3. Data
# ============================================================

def load_probe_run(label):
    """b, s = q - q_s (raw, float32) and the targets Q_d, Q_d / kappa, Q_c on the N_FRAMES validation-block
    frames of ja, read as the training script's load_run reads them (float64 arrays, frames selected, cast to
    float32 after the division by kappa)."""
    paths = T.run_paths(label)
    p = T.pp.read_bou(paths["bou"])
    h = T.pp.read_humid(paths["humid"])
    if (p["nz"], p["ny"]) != (T.NZ, T.NY):
        raise ValueError(f"{label}: bou.in grid {p['nz']} x {p['ny']}, expected {T.NZ} x {T.NY}")
    if not math.isclose(p["ly"] / p["ny"], 1.0 / p["nz"], rel_tol=1e-12):      # lambda assumes dy = dz = 1/NZ
        raise ValueError(f"{label}: dy = {p['ly'] / p['ny']} differs from dz = {1.0 / p['nz']}")
    zc, _, _ = T.pp.read_grid(paths["grid"], p["nz"], p["ny"], p["ly"])
    val = T.frame_indices(T.VAL_FRAMES)
    sel = np.unique(np.linspace(0, len(val) - 1, min(ja.N_FRAMES, len(val))).round().astype(int))
    frames = val[sel]
    need = int(frames.max()) + 1
    chans = ["b", "q_minus_qs"]
    fields = np.empty((len(frames), T.NZ, T.NY, len(chans)), np.float32)
    for i, c in enumerate(chans):
        kind, key = T.CHANNELS[c]["source"]
        with np.load(paths[kind]) as d:
            arr = d[key]
        T._check_shape(label, key, arr, need)
        fields[..., i] = np.moveaxis(arr[:, :, frames], -1, 0)
        del arr
    raw = {}
    with np.load(paths["qdc"]) as d:
        for key in ("Q_d", "Q_c"):
            arr = d[key]
            T._check_shape(label, key, arr, need)
            raw[key] = np.moveaxis(arr[:, :, frames], -1, 0)
            del arr
    kappa = 1.0 / math.sqrt(p["ra"] * p["pr"])
    targets = {"Q_d": np.ascontiguousarray(raw["Q_d"], np.float32),
               "Q_d_over_kappa": np.ascontiguousarray(raw["Q_d"] / kappa, np.float32),
               "Q_c": np.ascontiguousarray(raw["Q_c"], np.float32)}
    del raw
    gc.collect()
    return {"label": label, "chans": chans, "fields": fields, "targets": targets, "xm": zc[:, 0].astype(np.float64),
            "params": {"log10_Ra": float(np.log10(p["ra"]))}, "ra": p["ra"], "pr": p["pr"], "kappa": kappa,
            "gamma_tau": h["gamma"] / h["tau"], "frames": [int(f) for f in frames]}


def e0_references():
    """e_0 of v034/xai: {tag: value}, tag = version__config__seed__run (exact controls: exact__config__0__run)."""
    ref = {}
    for part in ("qd", "qc"):
        with np.load(XAI_DIR / f"xai_{part}.npz") as d:
            for k in d.files:
                if k.endswith("__e0"):
                    ref[k[:-4]] = float(d[k])
    return ref


# ============================================================
# 4. Results: aggregation, summary, data file
# ============================================================

def entries(res, v, n):
    return [r for (vv, nn, s, l), r in sorted(res.items(), key=lambda kv: str(kv[0])) if vv == v and nn == n]


def stack(res, v, n, key):
    """(entries over runs and seeds, waves, amplitudes)."""
    return np.array([r[key] for r in entries(res, v, n)], np.float64)


def stats(x, axis=0):
    """median, min, max ignoring NaN (an all-NaN slice gives NaN, without a warning)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(x, axis), np.nanmin(x, axis), np.nanmax(x, axis)


def summary_text(res, waves, d1, runs, info):
    labels = sorted(runs, key=lambda l: runs[l]["ra"])
    a_hdr = " ".join(f"{'a=' + format(a, '.0e'):>26}" for a in AMPS)
    L = ["Fourier probe of the stencil CNNs (definitions: docstring of diagnostics/fourier_probe.py).",
         "Wave w_ij = cos(theta_z i + theta_y j) added to the normalised input channel with amplitude a (b for the Q_d",
         "models, s = q - q_s for C4); scored cells: interior rows, every column, the frames below.",
         "G = sigma_y sum_c dy_n w / (Lam sigma_in a sum_c w^2) (exact 1; 0 = wave ignored); R = ||dy_n - g w|| / ||dy_n||",
         "(exact 0); G_0 = the same with dy_n -> J w (Jacobian at the DNS frame; limit a -> 0); Lam = lambda (Q_d_b),",
         "kappa lambda (Q_d_a), gamma/tau on wet cells (C4), lambda = -(4/dz^2)[sin^2(theta_z/2) + sin^2(theta_y/2)].",
         "d = a d_1: distance of the perturbed b patch from the data in whitened units (v034 whitening); C4: a = ds/sigma_s.",
         "Network statistics: median [min, max] over runs x seeds; exact controls: over runs.",
         "Frames per run: " + "; ".join(f"{l}: {runs[l]['frames']}" for l in labels), "", "Checks"]
    devs = [abs(r["e"] - r["e_ref"]) / r["e_ref"] for r in res.values() if np.isfinite(r["e_ref"]) and r["e_ref"] > 0]
    L.append(f"  (1) e of the unperturbed prediction vs e_0 of v034/xai (same models, frames, cells): max |e - e_0| / e_0 = "
             f"{max(devs) if devs else float('nan'):.1e} over {len(devs)} model-run pairs (tolerance {E0_TOL:.0e})")
    L.append("  (2) exact operators through the same code (float32 inputs): max |G - 1|, max R, max |G_0 - 1|, per amplitude")
    for n in EXACT_OF:
        if not entries(res, "exact", n):
            continue
        G, R, G0 = (stack(res, "exact", n, k) for k in ("G", "R", "G0"))
        L.append(f"      {n:<7} |G-1| " + " ".join(f"{np.nanmax(np.abs(G[..., ia] - 1)):.1e}" for ia in range(len(AMPS)))
                 + "   R " + " ".join(f"{np.nanmax(R[..., ia]):.1e}" for ia in range(len(AMPS)))
                 + f"   |G_0-1| {np.nanmax(np.abs(G0 - 1)):.1e}")
    L.append(f"  (3) |G(a={AMPS[0]:.0e}) - G_0|: max over runs, seeds and waves")
    for v, n in MODELS + tuple(("exact", n) for n in EXACT_OF):
        if entries(res, v, n):
            G, G0 = stack(res, v, n, "G"), stack(res, v, n, "G0")
            L.append(f"      {v:<6} {n:<7} {np.nanmax(np.abs(G[..., 0] - G0[..., 0])):.1e}")
    L.append(f"  d_1 per wave (family, theta/pi): " + "; ".join(f"{w['family'][0]} {w['theta'] / np.pi:.4g}: {d1[i]:.3g}"
                                                         for i, w in enumerate(waves)))
    for v, n in MODELS + tuple(("exact", n) for n in EXACT_OF):
        if not entries(res, v, n):
            continue
        c4 = n == "Q_c_C4"
        L += ["", f"=== {v} {n}   (channel {CHANNEL[n]}, target {TARGET[n]}; {len(entries(res, v, n))} run x seed entries)"]
        for key, what in (("G", "G"), ("R", "R")) + ((("D", "D_dry"),) if c4 else ()):
            X = stack(res, v, n, key)
            G0 = stack(res, v, n, "G0")
            L.append(f"  {what}: {'family':<10} {'theta/pi':>8} {'d_1' if not c4 else '':>7} "
                     + (f"{'G_0':>26} " if key == "G" else "") + a_hdr)
            for iw, wv in enumerate(waves):
                cell = []
                if key == "G":
                    m, lo, hi = stats(G0[:, iw, 0])
                    cell.append(f"{m:+9.3e} [{lo:+.2e},{hi:+.2e}]")
                for ia in range(len(AMPS)):
                    m, lo, hi = stats(X[:, iw, ia])
                    cell.append(f"{m:+9.3e} [{lo:+.2e},{hi:+.2e}]" if key == "G" else f"{m:9.2e} [{lo:.1e},{hi:.1e}]")
                L.append(f"     {wv['family']:<10} {wv['theta'] / np.pi:8.4f} {'' if c4 else format(d1[iw], '7.3g'):>7} "
                         + " ".join(f"{c:>26}" for c in cell))
        if c4:
            for l in labels:
                r = [x for (vv, nn, s, ll), x in res.items() if vv == v and nn == n and ll == l]
                if r:
                    L.append(f"  cells {l:<15} wet " + " ".join(str(int(x)) for x in r[0]["n_main"])
                             + "  dry " + " ".join(str(int(x)) for x in r[0]["n_dry"]) + f"  (per a = {', '.join(map(str, AMPS))})")
    L += ["", f"Elapsed: {info.get('elapsed', float('nan')) / 60:.1f} min"]
    return "\n".join(L) + "\n"


def save_data(res, waves, d1, runs, path):
    d = {"amps": np.array(AMPS), "thetas": THETAS, "d1": np.asarray(d1),
         "wave_family": np.array([w["family"] for w in waves]), "wave_k": np.array([w["k"] for w in waves]),
         "wave_theta_z": np.array([w["theta_z"] for w in waves]), "wave_n_y": np.array([w["n_y"] for w in waves]),
         "run_labels": np.array(list(runs)), "run_ra": np.array([runs[l]["ra"] for l in runs]),
         "run_frames": np.array([runs[l]["frames"] for l in runs])}
    for (v, n, s, l), r in res.items():
        for k in FIELDS:
            d[f"{v}__{n}__{s}__{l}__{k}"] = np.asarray(r[k], np.float64)
    np.savez_compressed(path, **d)


def load_data(path):
    with np.load(path) as d:
        waves = [{"family": str(f), "k": int(k), "theta": float(THETAS[int(k)]), "theta_z": float(tz), "n_y": int(nn)}
                 for f, k, tz, nn in zip(d["wave_family"], d["wave_k"], d["wave_theta_z"], d["wave_n_y"])]
        runs = {str(l): {"ra": float(ra), "frames": [int(x) for x in fr]}
                for l, ra, fr in zip(d["run_labels"], d["run_ra"], d["run_frames"])}
        res = {}
        for k in d.files:
            parts = k.split("__")
            if len(parts) == 5 and parts[4] in FIELDS:
                v, n, s, l, f = parts
                key = (v, n, int(s), l)
                res.setdefault(key, {})[f] = d[k] if d[k].ndim else float(d[k])
        return res, waves, np.array(d["d1"]), runs


# ============================================================
# 5. Figures (formulas, few words)
# ============================================================

GAIN_TEX = (r"$G=\frac{\sigma_y\sum_c \delta y_{n,c}\,w_c}{\Lambda\,\sigma_{in}\,a\sum_c w_c^2},\quad"
            r"w_{ij}=\cos(\theta_z i+\theta_y j),\quad \Lambda=\lambda,\ \kappa\lambda,\ \gamma/\tau,\quad"
            r"\lambda=-\frac{4}{\Delta^2}\left[\sin^2\frac{\theta_z}{2}+\sin^2\frac{\theta_y}{2}\right]$")


def theta_axis(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks(THETAS, THETA_TEX, fontsize=9)
    ax.minorticks_off()
    ax.grid(True, ls=":", alpha=0.5)


def plot_gain(res, waves, path, ylim=None):
    fig, axes = plt.subplots(len(MODELS), len(FAMILIES), figsize=(15, 3.2 * len(MODELS) + 1.6), sharex=True,
                             squeeze=False, layout="constrained")
    cols = plt.get_cmap("plasma")(np.linspace(0.05, 0.8, len(AMPS)))
    for i, (v, n) in enumerate(MODELS):
        if not entries(res, v, n):
            continue
        G, G0 = stack(res, v, n, "G"), stack(res, v, n, "G0")
        for j, fam in enumerate(FAMILIES):
            ax = axes[i][j]
            idx = [k for k, w in enumerate(waves) if w["family"] == fam]
            ax.axhline(1.0, color="0.35", lw=1.3)
            ax.axhline(0.0, color="0.35", lw=1.0, ls=":")
            for ia in range(len(AMPS)):
                m, lo, hi = stats(G[:, idx, ia])
                ax.fill_between(THETAS, lo, hi, color=cols[ia], alpha=0.15, lw=0)
                ax.plot(THETAS, m, color=cols[ia], marker="o", ms=3.5, lw=1.4)
            m0, _, _ = stats(G0[:, idx, 0])
            ax.plot(THETAS, m0, color="k", ls="--", marker="x", ms=5, lw=1.2)
            theta_axis(ax)
            if ylim and ylim.get(n):
                ax.set_ylim(*ylim[n])
            if i == 0:
                ax.set_title(FAMILY_TEX[fam], fontsize=12)
            if i == len(MODELS) - 1:
                ax.set_xlabel(r"$\theta$", fontsize=12)
            if j == 0:
                ax.set_ylabel(MODEL_TEX[(v, n)] + "\n" + (r"$G_{\mathrm{wet}}$" if n == "Q_c_C4" else r"$G$"), fontsize=11)
    handles = [Line2D([], [], color=cols[ia], marker="o", ms=3.5, label=rf"$a=10^{{{int(round(math.log10(a)))}}}$")
               for ia, a in enumerate(AMPS)]
    handles += [Patch(color="0.6", alpha=0.3, label=r"$[\min,\max]$ over runs $\times$ seeds (lines: median)"),
                Line2D([], [], color="k", ls="--", marker="x", label=r"$G_0$: $\delta y_n\to J\mathbf{w}$ (limit $a\to0$)"),
                Line2D([], [], color="0.35", lw=1.3, label=r"$G=1$: exact operator"),
                Line2D([], [], color="0.35", ls=":", label=r"$G=0$: wave ignored")]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=10)
    fig.suptitle(GAIN_TEX, fontsize=13)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_departure(res, waves, d1, path):
    fig, axes = plt.subplots(2, len(MODELS), figsize=(4.7 * len(MODELS), 8.6), squeeze=False, layout="constrained")
    tcol = plt.get_cmap("viridis")(np.linspace(0.0, 0.92, len(THETAS)))
    for j, (v, n) in enumerate(MODELS):
        if not entries(res, v, n):
            continue
        c4 = n == "Q_c_C4"
        G, G0, R = (stack(res, v, n, k) for k in ("G", "G0", "R"))
        ex = entries(res, "exact", n)
        if ex:
            Ge, G0e, Re = (stack(res, "exact", n, k) for k in ("G", "G0", "R"))
        for iw, wv in enumerate(waves):
            x = np.array(AMPS) * (1.0 if c4 else d1[iw])
            dev, _, _ = stats(np.abs(G[:, iw, :] - G0[:, iw, :]))
            rr, _, _ = stats(R[:, iw, :])
            kw = dict(marker=FAMILY_MK[wv["family"]], color=tcol[wv["k"]], ms=5, ls="")
            axes[0][j].plot(x, np.where(dev > 0, dev, np.nan), **kw)
            axes[1][j].plot(x, np.where(rr > 0, rr, np.nan), **kw)
            if ex:
                de, _, _ = stats(np.abs(Ge[:, iw, :] - G0e[:, iw, :]))
                re, _, _ = stats(Re[:, iw, :])
                axes[0][j].plot(x, np.where(de > 0, de, np.nan), "x", color="0.55", ms=4)
                axes[1][j].plot(x, np.where(re > 0, re, np.nan), "x", color="0.55", ms=4)
        for i in range(2):
            ax = axes[i][j]
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.grid(True, which="major", ls=":", alpha=0.5)
            if not c4:
                ax.axvline(1.0, color="0.3", ls="-.", lw=1.0)
        axes[0][j].set_title(MODEL_TEX[(v, n)], fontsize=11)
        axes[1][j].set_xlabel(r"$a=\delta s/\sigma_s$" if c4 else r"$d=a\,\mathrm{RMS}_c\|W\mathbf{w}_c\|$", fontsize=12)
    axes[0][0].set_ylabel(r"$|G-G_0|$", fontsize=13)
    axes[1][0].set_ylabel(r"$R=\frac{\|\delta y_n-g\mathbf{w}\|}{\|\delta y_n\|}$", fontsize=13)
    handles = [Line2D([], [], marker="o", ls="", color=tcol[k], label=THETA_TEX[k]) for k in range(len(THETAS))]
    handles += [Line2D([], [], marker=FAMILY_MK[f], ls="", color="0.3", label=f + ": " + FAMILY_TEX[f]) for f in FAMILIES]
    handles += [Line2D([], [], marker="x", ls="", color="0.55", label="exact operator, float32 inputs (rounding floor)"),
                Line2D([], [], color="0.3", ls="-.", label=r"hypothesis: linear regime ends near $d\approx1$")]
    fig.legend(handles=handles, loc="outside lower center", ncol=6, fontsize=10, title=r"colour: $\theta$")
    fig.suptitle(r"median over runs $\times$ seeds; $G_0$: linearised gain ($\delta y_n\to J\mathbf{w}$); "
                 r"$W=\Lambda^{-1/2}V^{\top}$: v034 whitening; $a$: wave amplitude in units of $\sigma_{in}$", fontsize=12)
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ============================================================
# 6. Main
# ============================================================

def write_outputs(res, waves, d1, runs, info, out, data=True):
    out.mkdir(parents=True, exist_ok=True)
    text = summary_text(res, waves, d1, runs, info)
    (out / "summary.txt").write_text(text)
    print("\n" + text, flush=True)
    if data:
        save_data(res, waves, d1, runs, out / "fourier_probe.npz")
    plot_gain(res, waves, out / "fourier_gain.png", ylim=info.get("ylim"))
    plot_departure(res, waves, d1, out / "fourier_departure.png")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Fourier probe of the stencil CNNs (see the docstring).")
    ap.add_argument("--runs", nargs="*", default=None, help="run labels (default: the 8 training and 2 test runs)")
    ap.add_argument("--out", default=str(OUT_DIR), help="output folder (refused if not empty)")
    ap.add_argument("--replot", default=None, help="data file of an earlier run: write summary and figures only")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} exists and is not empty; refusing to overwrite.")
    if a.replot:
        res, waves, d1, runs = load_data(a.replot)
        write_outputs(res, waves, d1, runs, {}, out, data=False)
        return res
    labels = a.runs or (T.TRAIN_RUNS + T.TEST_RUNS)
    unknown = [l for l in labels if l not in T.TRAIN_RUNS + T.TEST_RUNS]
    if unknown:
        sys.exit(f"unknown runs {unknown}")
    t_start = time.time()
    T.configure_gpu()
    with np.load(WHITENING) as f:
        Wh = np.asarray(f["whiten_W"], np.float64)
    waves = wave_list(T.NY)
    dz = 1.0 / T.NZ
    d1 = np.array([distance_unit(Wh, T.NZ, T.NY, w["theta_z"], w["n_y"]) for w in waves])
    runs = {l: load_probe_run(l) for l in labels}
    gts = {r["gamma_tau"] for r in runs.values()}
    if len(gts) != 1:
        sys.exit(f"gamma/tau differs between runs: {gts}")
    gamma_tau = gts.pop()
    e_ref = e0_references()
    print(f"Data loaded ({time.time() - t_start:.0f} s): {len(runs)} runs, {len(waves)} waves, d_1 "
          f"{d1.min():.3g} .. {d1.max():.3g}", flush=True)
    res = {}
    for v, n in MODELS:
        ev = ja.EVS[v]
        setup = ev.load_config(n)
        if setup is None:
            sys.exit(f"{v} {n} is not trained")
        t = ev.T
        t.select_config(n)
        ib = list(t.INPUTS).index(CHANNEL[n])
        sigma_in = float(setup["input_norm"][CHANNEL[n]][1])
        mu_y, sigma_y = (float(x) for x in setup["target_norm"])
        models = [(v, s, m) for s, m in setup["models"].items()]
        if v == "v034" and n in EXACT_OF:
            models.append(("exact", 0, xa.exact_model(t, setup, gamma_tau)))
        for l, run in runs.items():
            X0 = xa.model_inputs(t, setup, run)
            factor = (lambda wv, run=run: exact_factor(n, wv, T.NY, dz, run["kappa"], gamma_tau))
            s_raw = run["fields"][..., run["chans"].index("q_minus_qs")].astype(np.float64) if n == "Q_c_C4" else None
            for vv, s, model in models:
                t0 = time.time()
                r, y0 = probe_model(model, X0, ib, waves, factor, sigma_in, sigma_y, s_raw)
                r["e"] = e_at_cells(y0, mu_y, sigma_y, run["targets"][TARGET[n]])
                r["e_ref"] = e_ref.get(f"{vv}__{n}__{s}__{l}", np.nan)
                res[(vv, n, s, l)] = r
                dev = abs(r["e"] - r["e_ref"]) / r["e_ref"] if np.isfinite(r["e_ref"]) and r["e_ref"] > 0 else float("nan")
                print(f"  {vv} {n} seed {s} {l:<15} e {r['e']:.3e} (xai {r['e_ref']:.3e}, rel. diff {dev:.1e})  "
                      f"G(a=1e-4) median {np.nanmedian(r['G'][:, 0]):+.3f}  G_0 median {np.nanmedian(r['G0'][:, 0]):+.3f}  "
                      f"({time.time() - t0:.0f} s)", flush=True)
                if not (dev <= E0_TOL):
                    sys.exit(f"check (1) failed for {vv} {n} seed {s} {l}: e {r['e']:.4e} vs e_0 {r['e_ref']:.4e}")
            del X0
        del setup, models
        xa._PATCH_MODELS.clear()
        tf.keras.backend.clear_session()
        gc.collect()
    info = {"elapsed": time.time() - t_start}
    write_outputs(res, waves, d1, runs, info, out)
    print(f"Elapsed: {info['elapsed']:.1f} s ({info['elapsed'] / 60:.1f} min)")
    return res


if __name__ == "__main__":
    main()
