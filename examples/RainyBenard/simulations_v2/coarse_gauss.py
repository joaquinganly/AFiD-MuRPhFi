"""Gaussian reference for the coarse condensation closure Pi_cond (Step 2a, agreed with the user 2026-11-30;
changelog.txt). Read-only on the runs and on simulations_v2/coarse/<run>/coarse_r<r>.npz (coarse_grain.py); writes
coarse/<run>/gauss_r<r>.npz and gauss_r<r>.txt (refuses to overwrite; the .txt is written last).

Per coarse cell (i, J), from the r fine values s_ij = q_ij - q_s(b_ij) [DNS], q_s = exp(alpha (b - beta z)):
  mu = (1/r) sum_j s_ij,   sigma^2 = (1/r) sum_j (s_ij - mu)^2          (mean and variance of the r values)
  Pi_G = (gamma/tau) [ G(mu, sigma) - s_hat H(s_hat) ],   s_hat = q_bar - q_s(b_bar),
  G(mu, sigma) = E[s H(s)] for s ~ N(mu, sigma^2) = mu Phi(mu/sigma) + sigma phi(mu/sigma),
  phi, Phi the standard normal density and distribution function; sigma = 0 gives G = mu H(mu).
  Derivation: E[s H(s)] = int_0^inf s phi((s - mu)/sigma)/sigma ds = int_{-mu/sigma}^inf (mu + sigma x) phi(x) dx
  (x = (s - mu)/sigma) = mu Phi(mu/sigma) + sigma phi(mu/sigma), with int_a^inf phi = Phi(-a), int_a^inf x phi = phi(a).
  The idea (an assumed subgrid PDF of the saturation variable): Tsang & Vallis 2018, J. Atmos. Sci. 75, 3925.
The exact closure Pi_cond = W C(b, q) - C(b_bar, q_bar) = (gamma/tau)[(1/r) sum_j s_ij H(s_ij) - s_hat H(s_hat)]
(as coarse_grain.py) is recomputed in float64 from the same values and compared with the stored (float32) Pi_cond:
chk_same = max |Pi_cond(recomputed) - Pi_cond(stored)| / max |Pi_cond(stored)| over all frames <= SAME_TOL, otherwise
the run stops before writing (it checks that the same frames and fields were read).
Output arrays (n_frames, nz, N), N = ny / r, float32: mu, sigma, Pi_cond_G; float64: frames, r, chk_same.
Usage (from simulations_v2/): python coarse_gauss.py [RUN ...]   (default: the 10 runs of coarse_grain.py)
"""
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
from scipy.special import ndtr                      # standard normal distribution function

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import coarse_grain as cg  # noqa: E402
import postprocess as pp  # noqa: E402

R = 8
SAME_TOL = 1e-6          # float32 storage rounds each value by at most 2^-24 = 6e-8 of itself


def gauss_ramp(mu, sigma):
    """E[s H(s)] for s ~ N(mu, sigma^2), elementwise (float64); sigma = 0 gives mu H(mu)."""
    mu = np.asarray(mu, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    pos = sigma > 0.0
    x = np.divide(mu, sigma, out=np.zeros(np.broadcast(mu, sigma).shape), where=pos)
    g = mu * ndtr(x) + sigma * np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
    return np.where(pos, g, np.maximum(mu, 0.0))


def cell_stats(s, r):
    """Mean and standard deviation (1/r normalisation) of the r fine values of every coarse cell."""
    mu = cg.box(s, r)
    dev = s - np.repeat(mu, r, axis=1)
    return mu, np.sqrt(cg.box(dev * dev, r))


def gauss_frame(b, q, zc, h, r):
    """One frame: mu, sigma, Pi_cond_G and the recomputed exact Pi_cond (float64)."""
    qs = pp.saturation(b, zc, h["alpha"], h["beta"])
    mu, sigma = cell_stats(q - qs, r)
    bb, qb = cg.box(b, r), cg.box(q, r)
    cond_hat = pp.condensation(qb, pp.saturation(bb, zc, h["alpha"], h["beta"]), h["gamma"], h["tau"])
    pi_g = (h["gamma"] / h["tau"]) * gauss_ramp(mu, sigma) - cond_hat
    pi_exact = cg.box(pp.condensation(q, qs, h["gamma"], h["tau"]), r) - cond_hat
    return mu, sigma, pi_g, pi_exact


def process(label, runs_dir=cg.RUNS, coarse_root=cg.OUT, r=R):
    """Gaussian reference of one run (docstring). Returns chk_same, or None if gauss_r<r>.txt already exists."""
    run, out = Path(runs_dir) / label, Path(coarse_root) / label
    npz, prov = out / f"gauss_r{r}.npz", out / f"gauss_r{r}.txt"
    if prov.exists():
        pp.log(f"skip {label}: {prov} exists")
        return None
    existing = [p.name for p in (npz, npz.with_name(npz.name + ".partial"), prov.with_name(prov.name + ".partial"))
                if p.exists()]
    if existing:
        raise FileExistsError(f"{out}: earlier output {existing} without {prov.name}; not overwritten (move it away)")
    if not (out / "coarse.txt").exists():
        raise FileNotFoundError(f"{out / 'coarse.txt'} missing: run coarse_grain.py first")
    t0 = time.time()
    src = out / f"coarse_r{r}.npz"
    with np.load(src) as z:
        frames = z["frames"].astype(np.int64)
        stored = np.array(z["Pi_cond"])
        if float(z["r"]) != r:
            raise ValueError(f"{src}: r = {float(z['r'])}, expected {r}")
    p = pp.read_bou(run / "bou.in")
    h = pp.read_humid(run / "humid.in")
    zc, _, _ = pp.read_grid(run / "outputdir" / "cordin_info.h5", p["nz"], p["ny"], p["ly"])
    nz, ny = p["nz"], p["ny"]
    if stored.shape != (len(frames), nz, ny // r):
        raise ValueError(f"{src}: Pi_cond shape {stored.shape}, expected {(len(frames), nz, ny // r)}")
    movie = run / "outputdir" / "flowmov" / "movie_zcut.h5"
    res = {k: np.empty(stored.shape, np.float32) for k in ("mu", "sigma", "Pi_cond_G")}
    diff = 0.0
    with h5py.File(movie, "r") as f:
        for m_, fr in enumerate(frames):
            k = f"{int(fr):05d}"
            b = np.ascontiguousarray(f["temp"][k][()].T, dtype=np.float64)       # movie arrays are (ny, nz)
            q = np.ascontiguousarray(f["qhum"][k][()].T, dtype=np.float64)
            if b.shape != (nz, ny) or q.shape != (nz, ny):
                raise ValueError(f"{movie}: frame {k} shapes {b.shape}, {q.shape}")
            if not (np.isfinite(b).all() and np.isfinite(q).all()):
                raise ValueError(f"{movie}: frame {k} has non-finite values")
            mu, sigma, pi_g, pi_exact = gauss_frame(b, q, zc, h, r)
            res["mu"][m_], res["sigma"][m_], res["Pi_cond_G"][m_] = mu, sigma, pi_g
            d = float(np.max(np.abs(pi_exact - stored[m_])))
            if not d <= diff:                                                    # keeps a NaN
                diff = d
    scale = float(np.max(np.abs(stored)))
    chk = 0.0 if diff == 0.0 else (diff / scale if scale > 0 else math.inf)
    if not chk <= SAME_TOL:
        raise RuntimeError(f"{label}: recomputed Pi_cond differs from {src.name}: {chk:.3e} > {SAME_TOL:.0e}")
    pp.save_npz(npz, False, **res, frames=frames.astype(np.float64), r=np.float64(r), chk_same=np.float64(chk))
    me = Path(__file__).resolve()
    lines = [f"created  {datetime.now(timezone.utc).isoformat(timespec='seconds')} by {me.name} (md5 {pp.md5(me)}); "
             f"coarse_grain.py md5 {pp.md5(HERE / 'coarse_grain.py')}; postprocess.py md5 {pp.md5(HERE / 'postprocess.py')}",
             f"input    {movie} ({movie.stat().st_size} bytes); {src.name} (frames, Pi_cond for the check)",
             f"params   Ra {p['ra']:.6g}  alpha {h['alpha']:g}  beta {h['beta']:g}  gamma {h['gamma']:g}  tau {h['tau']:g};"
             f" r = {r}",
             f"frames   {len(frames)}: {frames[0]} .. {frames[-1]}",
             f"check    max |Pi_cond recomputed - stored| / max |Pi_cond| = {chk:.2e} (tolerance {SAME_TOL:.0e})",
             f"output   {npz.name} ({npz.stat().st_size} bytes): mu, sigma, Pi_cond_G",
             f"time     {time.time() - t0:.0f} s"]
    tmp = prov.with_name(prov.name + ".partial")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.rename(prov)
    pp.log(f"{label}: wrote {npz.name} (check {chk:.1e}; {time.time() - t0:.0f} s)")
    return chk


if __name__ == "__main__":
    labels = sys.argv[1:] or cg.TRAIN_RUNS + cg.TEST_RUNS
    failed = []
    for label in labels:
        try:
            process(label)
        except Exception as e:                           # report and continue with the next run
            pp.log(f"FAILED {label}: {type(e).__name__}: {e}")
            failed.append(label)
    pp.log(f"finished: {len(labels) - len(failed)} of {len(labels)} runs ok" + (f"; failed {failed}" if failed else ""))
    sys.exit(1 if failed else 0)
