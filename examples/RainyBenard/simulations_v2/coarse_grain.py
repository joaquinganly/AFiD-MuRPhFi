"""Coarse-graining of the simulations_v2 runs in the horizontal (y) and the exact closure terms of the buoyancy
equation (agreed with the user, 2026-11-30; changelog.txt). Read-only on the runs; writes simulations_v2/coarse/.

Fine grid (the solver's): cells (i, j), i = 0 .. nz-1 (z; walls below row 0 and above row nz-1), j = 0 .. ny-1
(y, periodic); dz = 1/nz, dy = Ly/ny. b, q at cell centres; w on the z-faces k = 0 .. nz (face k between rows
k-1 and k; set to 0 on the walls k = 0, nz, as postprocess.py does); v[:, j] on the y-face between columns j-1 and j.
Right-hand side of the buoyancy equation, with the stencils of postprocess.py (equal to the solver's to round-off;
handover sec. 5.1):
  F_h = -A_h + kappa L_h b + C(b, q),  kappa = (Ra Pr)^(-1/2)
  A_h  flux-form advection (ExplicitTermsTemp.F90): (F^z_{k+1} - F^z_k)/dz + (F^y_{j+1} - F^y_j)/dy, with
       F^z_k = w_k (b_{k-1} + b_k)/2 (b = 0 beyond the walls, where w = 0) and F^y_j = v_j (b_{j-1} + b_j)/2;
       (the code's "adv" arrays hold -A, the advective tendency);
  L_h  five-point Laplacian with the wall ghost value 2 b_wall - b (b_wall = 0 bottom, beta - 1 top);
  C    (gamma/tau) s H(s), s = q - q_s(b), q_s = exp(alpha (b - beta z)).
Filter W (y only, ratio r; coarse column J = fine columns rJ .. rJ + r - 1): cell-centred fields and w are averaged
  over the r columns, f_bar_{i,J} = (1/r) sum_j f_{i,j}; v is taken on the coarse faces, v^H_J = v_{rJ} (a coarse
  y-face is one fine face: the face-averaging filter of Agdestein & Sanderse, J. Comput. Phys.,
  doi:10.1016/j.jcp.2024.113577, eq. 13, when only y is coarsened). Averaging the fine divergence D_h over a coarse
  column telescopes its y-differences, so W D_h = D_H, the coarse divergence (check chk_div).
Coarse operators: the same functions on the coarse grid (dz, r dy) applied to (b_bar, q_bar, w_bar, v^H). Closure
  ("discretise first, filter next"; van Gastelen, Edeling & Sanderse 2024, J. Comput. Phys. 508, 113003, eqs. 23-24;
  no pressure projection enters the buoyancy equation):
  W F_h = F_H + Pi,   Pi = Pi_adv + Pi_diff + Pi_cond,
  Pi_adv  = -(W A_h - A_H) = -[(tau^z_{k+1} - tau^z_k)/dz + (tau^y_{J+1} - tau^y_J)/(r dy)],
            tau^z = W F^z - w_bar (b_bar_{k-1} + b_bar_k)/2: subgrid vertical flux on the z-faces (0 on the walls),
            tau^y_J = F^y_{rJ} - v^H_J (b_bar_{J-1} + b_bar_J)/2: subgrid horizontal flux on the coarse y-faces;
  Pi_diff = kappa (W L_h b - L_H b_bar): the z part commutes with W exactly (z is not filtered and the wall ghost
            value is linear); the y part is (kappa/(r dy)) [(g - g^H)_{J+1} - (g - g^H)_J], g and g^H the fine and
            coarse y-gradients on the coarse faces;
  Pi_cond = W C(b, q) - C(b_bar, q_bar) = (gamma/tau)[mean(s H(s)) - s_hat H(s_hat)], s_hat = q_bar - q_s(b_bar).
  Reference values: r = 1 gives Pi = 0; fields constant in y give Pi = 0 (both tested).
Frames: the training (25..750) and validation (811..1000) blocks of v033/v034, every 3rd frame (306 per run), read
  from outputdir/flowmov/movie_zcut.h5 (the raw staggered w and v), computed in float64. A frame with a non-finite
  value stops the run.
Output per run (refuses to overwrite; coarse.txt is written last): coarse/<run>/coarse_r<r>.npz, uncompressed,
  arrays (n_frames, rows, N), N = ny / r, float32:
    b, q, s_hat, v, Pi_adv, Pi_diff, Pi_cond, adv_H (= -A_H), diff_H (= kappa L_H b_bar), cond_H (= C(b_bar, q_bar)),
    tau_y: rows = nz;  w, tau_z: rows = nz + 1 (z-faces);
  and float64: frames, z (cell-centre heights), r, dz, dy_coarse, ra, pr, kappa, alpha, beta, gamma, tau (the
    condensation time of humid.in), w_wall (max |w| on the wall faces in the movie, before they are set to 0);
    prof_<t> (nz,) = sqrt(mean over frames and J of t^2) and rms_<t> over all frames and cells, for t in WF
    (= W F_h, the filtered DNS tendency), Pi_adv, Pi_diff, Pi_cond, Pi, adv_H, diff_H, cond_H;
    sum_Pi_cond, sum_W_cond (box sums over all frames; sum W C = sum (cond_H + Pi_cond));
    chk_adv, chk_div, chk_sum_adv, chk_sum_diff (checks below), b_min, div_fine (RMS(D_h) / RMS(dw/dz)).
  coarse/<run>/coarse.txt: provenance (parameters, frames, script md5s, outputs, checks).
Checks per run and r: float64 round-off of identities that hold exactly in exact arithmetic, each divided by the size
  of the operands that set the round-off (not by the result, which can be ~0 in a quiet frame: 2026-11-30 run); maxima
  over frames; the run stops before writing if one exceeds CHECK_TOL or is NaN. S = max(max|F^z|/dz, max|F^y|/dy),
  the largest fine advective flux difference scale of the frame; M = number of coarse cells.
  chk_adv      max|Pi_adv - (-div tau)| / S  (direct definition vs the subgrid-flux form);
  chk_div      max|D_H - W D_h| / RMS(dw/dz) of the frame;
  chk_sum_adv  |sum Pi_adv| / (M S)  (box sum of a divergence of fluxes that vanish on the walls, periodic in y);
  chk_sum_diff |sum Pi_diff| / sum W|kappa L_h b|  (the same for the diffusive fluxes).
  Reported, not tested: b_min (>= 0 by the minimum principle), div_fine (the solver's divergence residual over the
  whole run), w_wall.
Report (python coarse_grain.py report): coarse/report/summary.txt (RMS(Pi_k) / RMS(W F_h) per run and r; sum Pi_cond
  / sum W C) and coarse/report/coarse_profiles.png (RMS_{y,t} profiles against z).
Usage (from simulations_v2/): python coarse_grain.py [RUN ...]     (default: the 8 training and 2 test runs)
                              python coarse_grain.py report
"""
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import postprocess as pp  # noqa: E402

RUNS = HERE / "runs"
OUT = HERE / "coarse"
RATIOS = (4, 8, 16)
TRAIN_FRAMES, VAL_FRAMES, STRIDE = (25, 750), (811, 1000), 3       # as v033 / v034 (checked by the test)
TRAIN_RUNS = ["Ra_1e6_Pr_1", "Ra_5e6_Pr_1", "Ra_7.5e6_Pr_1", "Ra_1e7_Pr_1",
              "Ra_1.75e7_Pr_1", "Ra_2.5e7_Pr_1", "Ra_5e7_Pr_1", "Ra_1e8_Pr_1"]
TEST_RUNS = ["Ra_8.7e6_Pr_1", "Ra_1.5e8_Pr_1"]
CHECK_TOL = 1e-10
FIELD_KEYS = ("b", "q", "s_hat", "w", "v", "Pi_adv", "Pi_diff", "Pi_cond", "adv_H", "diff_H", "cond_H", "tau_z", "tau_y")
FACE_KEYS = ("w", "tau_z")                                          # nz + 1 rows
PROFILE_TERMS = ("WF", "Pi_adv", "Pi_diff", "Pi_cond", "Pi", "adv_H", "diff_H", "cond_H")
CHECKS = ("chk_adv", "chk_div", "chk_sum_adv", "chk_sum_diff")


# ---------------------------------------------------------------- filter and operators
def frame_list():
    return np.concatenate([np.arange(TRAIN_FRAMES[0], TRAIN_FRAMES[1] + 1, STRIDE),
                           np.arange(VAL_FRAMES[0], VAL_FRAMES[1] + 1, STRIDE)])


def box(f, r):
    """Average over r consecutive columns: (rows, ny) -> (rows, ny / r)."""
    rows, ny = f.shape
    if ny % r:
        raise ValueError(f"ny = {ny} is not a multiple of r = {r}")
    return f.reshape(rows, ny // r, r).mean(axis=2)


def faces(v, r):
    """Values on the coarse y-faces: coarse face J (between coarse columns J-1 and J) is fine face rJ."""
    return np.ascontiguousarray(v[:, ::r])


def z_flux(b, w_edge):
    """F^z_k = w_k (b_{k-1} + b_k) / 2 on the z-faces (nz + 1, ny); b = 0 beyond the walls (w = 0 there)."""
    bp = np.pad(b, ((1, 1), (0, 0)))
    return w_edge * 0.5 * (bp[:-1] + bp[1:])


def y_flux(b, v):
    """F^y_j = v_j (b_{j-1} + b_j) / 2 on the y-faces (periodic)."""
    return v * 0.5 * (np.roll(b, 1, axis=1) + b)


def divergence(w_edge, v, dz, dy):
    return (w_edge[1:] - w_edge[:-1]) / dz + (np.roll(v, -1, axis=1) - v) / dy


def rhs_terms(b, q, w_edge, v, zc, dz, dy, kappa, h):
    """-A, kappa L b and C on any grid (fine or coarse) with the stencils of postprocess.py."""
    qs = pp.saturation(b, zc, h["alpha"], h["beta"])
    return (-pp.flux_divergence(b, w_edge, v, dz, dy), kappa * pp.laplacian(b, dz, dy, 0.0, h["beta"] - 1.0),
            pp.condensation(q, qs, h["gamma"], h["tau"]))


def fine_terms(b, q, w_edge, v, zc, dz, dy, kappa, h):
    """The fine-grid quantities that coarse_frame needs (computed once per frame for every r)."""
    adv, dif, con = rhs_terms(b, q, w_edge, v, zc, dz, dy, kappa, h)
    Fz, Fy = z_flux(b, w_edge), y_flux(b, v)
    dwdz = (w_edge[1:] - w_edge[:-1]) / dz
    return {"adv": adv, "dif": dif, "con": con, "Fz": Fz, "Fy": Fy, "D": divergence(w_edge, v, dz, dy),
            "dwdz_rms": math.sqrt(float(np.mean(dwdz ** 2))),
            "flux_scale": max(float(np.max(np.abs(Fz))) / dz, float(np.max(np.abs(Fy))) / dy),
            "dif_abs_sum": float(np.abs(dif).sum())}


def _ratio(num, den):
    if num == 0.0:
        return 0.0
    return num / den if den > 0 else math.inf


def coarse_frame(b, q, w_edge, v, zc, dz, dy, kappa, h, r, fine=None):
    """One frame, ratio r: the coarse fields, closure terms and subgrid fluxes (dict, float64), W F_h, and the
    check values of the frame (docstring). w_edge must be 0 on the walls."""
    f = fine_terms(b, q, w_edge, v, zc, dz, dy, kappa, h) if fine is None else fine
    bb, qb, wb, vb = box(b, r), box(q, r), box(w_edge, r), faces(v, r)
    dyc = r * dy
    adv_H, diff_H, cond_H = rhs_terms(bb, qb, wb, vb, zc, dz, dyc, kappa, h)
    c = {"b": bb, "q": qb, "s_hat": qb - pp.saturation(bb, zc, h["alpha"], h["beta"]), "w": wb, "v": vb,
         "Pi_adv": box(f["adv"], r) - adv_H, "Pi_diff": box(f["dif"], r) - diff_H, "Pi_cond": box(f["con"], r) - cond_H,
         "adv_H": adv_H, "diff_H": diff_H, "cond_H": cond_H,
         "tau_z": box(f["Fz"], r) - z_flux(bb, wb), "tau_y": faces(f["Fy"], r) - y_flux(bb, vb)}
    WF = box(f["adv"] + f["dif"] + f["con"], r)
    tz, ty = c["tau_z"], c["tau_y"]
    pi_tau = -((tz[1:] - tz[:-1]) / dz + (np.roll(ty, -1, axis=1) - ty) / dyc)
    D_H = divergence(wb, vb, dz, dyc)
    chk = {"chk_adv": _ratio(float(np.max(np.abs(c["Pi_adv"] - pi_tau))), f["flux_scale"]),
           "chk_div": _ratio(float(np.max(np.abs(D_H - box(f["D"], r)))), f["dwdz_rms"]),
           "chk_sum_adv": _ratio(abs(float(c["Pi_adv"].sum())), c["Pi_adv"].size * f["flux_scale"]),
           "chk_sum_diff": _ratio(abs(float(c["Pi_diff"].sum())), f["dif_abs_sum"] / r)}
    return c, WF, chk


# ---------------------------------------------------------------- one run
def process(label, runs_dir=RUNS, out_root=OUT, ratios=RATIOS, frames=None):
    """Coarse-grain one run for every r in ratios (docstring). Returns the per-r statistics, or None if the run's
    coarse.txt already exists."""
    run, out = Path(runs_dir) / label, Path(out_root) / label
    prov = out / "coarse.txt"
    files = {r: out / f"coarse_r{r}.npz" for r in ratios}
    if prov.exists():
        pp.log(f"skip {label}: {prov} exists")
        return None
    existing = [p.name for p in list(files.values()) + [prov.with_name(prov.name + ".partial")] if p.exists()]
    if existing:
        raise FileExistsError(f"{out}: earlier output {existing} without coarse.txt; not overwritten (move it away)")
    frames = frame_list() if frames is None else np.asarray(frames, int)
    t0 = time.time()
    p = pp.read_bou(run / "bou.in")
    h = pp.read_humid(run / "humid.in")
    zc, dz, dy = pp.read_grid(run / "outputdir" / "cordin_info.h5", p["nz"], p["ny"], p["ly"])
    nz, ny = p["nz"], p["ny"]
    kappa = 1.0 / math.sqrt(p["ra"] * p["pr"])
    for r in ratios:
        if ny % r:
            raise ValueError(f"{label}: ny = {ny} is not a multiple of r = {r}")
    movie = run / "outputdir" / "flowmov" / "movie_zcut.h5"
    n = len(frames)
    store = {r: {k: np.empty((n, nz + 1 if k in FACE_KEYS else nz, ny // r), np.float32) for k in FIELD_KEYS}
             for r in ratios}
    acc = {r: {"prof": {t: np.zeros(nz) for t in PROFILE_TERMS}, "sum_Pi_cond": 0.0, "sum_W_cond": 0.0,
               "b_min": math.inf, **dict.fromkeys(CHECKS, 0.0)} for r in ratios}
    div_sq = dwdz_sq = w_wall = 0.0
    with h5py.File(movie, "r") as f:
        for var in ("temp", "qhum", "vx", "vy"):
            missing = [int(x) for x in frames if f"{int(x):05d}" not in f[var]]
            if missing:
                raise ValueError(f"{movie}: {var} has no frames {missing[:5]}")
        for m, fr in enumerate(frames):
            k = f"{int(fr):05d}"
            b = np.ascontiguousarray(f["temp"][k][()].T, dtype=np.float64)     # movie arrays are (ny, nz)
            q = np.ascontiguousarray(f["qhum"][k][()].T, dtype=np.float64)
            w_edge = np.ascontiguousarray(f["vx"][k][()].T, dtype=np.float64)
            v = np.ascontiguousarray(f["vy"][k][()].T, dtype=np.float64)
            if b.shape != (nz, ny) or q.shape != (nz, ny) or v.shape != (nz, ny) or w_edge.shape != (nz + 1, ny):
                raise ValueError(f"{movie}: frame {k} shapes {b.shape}, {q.shape}, {w_edge.shape}, {v.shape}")
            if not all(np.isfinite(x).all() for x in (b, q, w_edge, v)):
                raise ValueError(f"{movie}: frame {k} has non-finite values")
            w_wall = max(w_wall, float(np.max(np.abs(w_edge[[0, -1]]))))
            w_edge[0] = 0.0                                         # no penetration (as postprocess.py)
            w_edge[-1] = 0.0
            fine = fine_terms(b, q, w_edge, v, zc, dz, dy, kappa, h)
            div_sq += float(np.sum(fine["D"] ** 2))
            dwdz_sq += fine["dwdz_rms"] ** 2 * nz * ny
            for r in ratios:
                c, WF, chk = coarse_frame(b, q, w_edge, v, zc, dz, dy, kappa, h, r, fine=fine)
                for key in FIELD_KEYS:
                    store[r][key][m] = c[key]
                a = acc[r]
                terms = {"WF": WF, "Pi_adv": c["Pi_adv"], "Pi_diff": c["Pi_diff"], "Pi_cond": c["Pi_cond"],
                         "Pi": c["Pi_adv"] + c["Pi_diff"] + c["Pi_cond"], "adv_H": c["adv_H"], "diff_H": c["diff_H"],
                         "cond_H": c["cond_H"]}
                for t, x in terms.items():
                    a["prof"][t] += np.sum(x * x, axis=1)
                a["sum_Pi_cond"] += float(c["Pi_cond"].sum())
                a["sum_W_cond"] += float((c["cond_H"] + c["Pi_cond"]).sum())
                a["b_min"] = min(a["b_min"], float(c["b"].min()))
                for key in CHECKS:
                    if not chk[key] <= a[key]:                       # keeps a NaN (max() would drop it)
                        a[key] = chk[key]
            if (m + 1) % 50 == 0:
                pp.log(f"{label}: {m + 1} / {n} frames ({time.time() - t0:.0f} s)")
    div_fine = math.sqrt(div_sq / dwdz_sq) if dwdz_sq > 0 else 0.0
    failed = {(r, key): acc[r][key] for r in ratios for key in CHECKS if not acc[r][key] <= CHECK_TOL}
    if failed:
        raise RuntimeError(f"{label}: checks failed (tolerance {CHECK_TOL:.0e}): {failed}")
    out.mkdir(parents=True, exist_ok=True)
    stats = {}
    for r in ratios:
        a = acc[r]
        N = ny // r
        scal = {"frames": frames.astype(np.float64), "z": zc[:, 0].astype(np.float64), "r": float(r), "dz": dz,
                "dy_coarse": r * dy, "ra": p["ra"], "pr": p["pr"], "kappa": kappa, "alpha": h["alpha"],
                "beta": h["beta"], "gamma": h["gamma"], "tau": h["tau"], "w_wall": w_wall,
                "sum_Pi_cond": a["sum_Pi_cond"], "sum_W_cond": a["sum_W_cond"], "b_min": a["b_min"],
                "div_fine": div_fine, **{key: a[key] for key in CHECKS},
                **{f"prof_{t}": np.sqrt(a["prof"][t] / (n * N)) for t in PROFILE_TERMS},
                **{f"rms_{t}": math.sqrt(float(a["prof"][t].sum()) / (n * nz * N)) for t in PROFILE_TERMS}}
        pp.save_npz(files[r], False, **store[r], **{k: np.asarray(x, np.float64) for k, x in scal.items()})
        stats[r] = scal
        store[r] = None
        pp.log(f"{label}: wrote {files[r].name} ({time.time() - t0:.0f} s)")
    me = Path(__file__).resolve()
    lines = [f"created  {datetime.now(timezone.utc).isoformat(timespec='seconds')} by {me.name} (md5 {pp.md5(me)}); "
             f"postprocess.py md5 {pp.md5(HERE / 'postprocess.py')}",
             f"input    {movie} ({movie.stat().st_size} bytes), bou.in, humid.in, outputdir/cordin_info.h5",
             f"params   Ra {p['ra']:.6g}  Pr {p['pr']:g}  kappa = (Ra Pr)^-1/2 = {kappa:.10e}  alpha {h['alpha']:g}  "
             f"beta {h['beta']:g}  gamma {h['gamma']:g}  tau {h['tau']:g}",
             f"grid     nz {nz}  ny {ny}  dz {dz:.10g}  dy {dy:.10g}; filter in y only, ratios {list(ratios)}",
             f"frames   {n}: {frames[0]} .. {frames[-1]} ({', '.join(str(int(x)) for x in frames[:4])}, ...)",
             f"walls    max |w| on the wall faces in the movie {w_wall:.3e} (set to 0)",
             f"divergence of the fine velocity: RMS(D_h) / RMS(dw/dz) = {div_fine:.3e}"]
    for r in ratios:
        s = stats[r]
        lines.append(f"r = {r:<3} {files[r].name} ({files[r].stat().st_size} bytes); checks: "
                     + "  ".join(f"{k} {s[k]:.1e}" for k in CHECKS) + f"; b_min {s['b_min']:.4g}; RMS(W F_h) "
                     f"{s['rms_WF']:.4g}, RMS(Pi_adv, Pi_diff, Pi_cond) / RMS(W F_h) "
                     f"{s['rms_Pi_adv'] / s['rms_WF']:.3g} {s['rms_Pi_diff'] / s['rms_WF']:.3g} "
                     f"{s['rms_Pi_cond'] / s['rms_WF']:.3g}")
    lines.append(f"time     {time.time() - t0:.0f} s")
    tmp = prov.with_name(prov.name + ".partial")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.rename(prov)
    pp.log(f"{label}: done ({time.time() - t0:.0f} s)")
    return stats


# ---------------------------------------------------------------- report
REPORT_SCALARS = ("ra", "r", "dy_coarse", "rms_WF", "rms_Pi_adv", "rms_Pi_diff", "rms_Pi_cond", "rms_Pi", "rms_adv_H",
                  "rms_diff_H", "rms_cond_H", "sum_Pi_cond", "sum_W_cond", "b_min", "div_fine", "w_wall") + CHECKS


def read_stats(out_root=OUT):
    """{(label, r): small arrays and scalars} of every run with a coarse.txt (only the small keys are read)."""
    out = {}
    for d in sorted(Path(out_root).iterdir()):
        if not (d / "coarse.txt").exists():
            continue
        for f in sorted(d.glob("coarse_r*.npz")):
            with np.load(f) as z:
                s = {k: float(z[k]) for k in REPORT_SCALARS}
                s["n_frames"] = int(z["frames"].size)
                s.update({k: np.array(z[k]) for k in ("z",) + tuple(f"prof_{t}" for t in PROFILE_TERMS)})
            out[(d.name, int(s["r"]))] = s
    return out


def report_text(stats):
    keys = sorted(stats, key=lambda k: (stats[k]["ra"], k[1]))
    nf = sorted({s["n_frames"] for s in stats.values()})
    L = ["Coarse-graining in y: closure terms against the filtered DNS tendency W F_h (definitions: coarse_grain.py).",
         f"rho_k = RMS(Pi_k) / RMS(W F_h), RMS over all frames ({', '.join(map(str, nf))} per run), rows and coarse "
         "columns [computed from DNS].",
         "lat = sum Pi_cond / sum W C: share of the box-integrated latent heating that C(b_bar, q_bar) misses.",
         f"Checks (maxima over frames; tolerance {CHECK_TOL:.0e}): chk_adv, chk_div, chk_sum_adv, chk_sum_diff. "
         "div_fine = RMS(D_h)/RMS(dw/dz); w_wall = max |w| on the wall faces in the movie (set to 0). "
         "Test runs marked *.", "",
         f"{'run':<16} {'r':>3} {'Delta_Y':>8} {'RMS(W F_h)':>11} {'rho_adv':>8} {'rho_diff':>9} {'rho_cond':>9} "
         f"{'rho_Pi':>7} {'lat':>8} {'b_min':>8} {'max check':>10} {'div_fine':>9} {'w_wall':>8}"]
    for k in keys:
        s = stats[k]
        tag = k[0] + ("*" if k[0] in TEST_RUNS else "")
        lat = s["sum_Pi_cond"] / s["sum_W_cond"] if s["sum_W_cond"] != 0 else float("nan")
        L.append(f"{tag:<16} {k[1]:>3} {s['dy_coarse']:>8.4f} {s['rms_WF']:>11.4g} {s['rms_Pi_adv'] / s['rms_WF']:>8.3g} "
                 f"{s['rms_Pi_diff'] / s['rms_WF']:>9.3g} {s['rms_Pi_cond'] / s['rms_WF']:>9.3g} "
                 f"{s['rms_Pi'] / s['rms_WF']:>7.3g} {lat:>8.3g} {s['b_min']:>8.3g} "
                 f"{max(s[c] for c in CHECKS):>10.1e} {s['div_fine']:>9.2e} {s['w_wall']:>8.1e}")
    return "\n".join(L) + "\n"


def plot_profiles(stats, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    labels = sorted({k[0] for k in stats}, key=lambda l: next(s["ra"] for k, s in stats.items() if k[0] == l))
    want = [l for l in ("Ra_1e6_Pr_1", "Ra_1e7_Pr_1", "Ra_1e8_Pr_1") if l in labels] or labels[:3]
    ratios = sorted({k[1] for k in stats})
    nf = sorted({s["n_frames"] for s in stats.values()})
    style = {"WF": ("k", "-", r"$W F_h$"), "Pi_adv": ("tab:red", "-", r"$\Pi_{adv}$"),
             "Pi_diff": ("tab:blue", "--", r"$\Pi_{diff}$"), "Pi_cond": ("tab:green", "-", r"$\Pi_{cond}$")}
    fig, axes = plt.subplots(len(want), len(ratios), figsize=(4.2 * len(ratios), 3.6 * len(want) + 0.8), sharey=True,
                             squeeze=False, constrained_layout=True)
    for i, l in enumerate(want):
        for j, r in enumerate(ratios):
            ax = axes[i][j]
            s = stats.get((l, r))
            if s is None:
                ax.axis("off")
                continue
            for t, (col, ls, _) in style.items():
                x = s[f"prof_{t}"]
                ax.plot(np.where(x > 0, x, np.nan), s["z"], color=col, ls=ls, lw=1.5)
            ax.set_xscale("log")
            ax.grid(True, which="major", ls=":", alpha=0.5)
            m, e = f"{s['ra']:.2e}".split("e")
            ra = rf"10^{{{int(e)}}}" if abs(float(m) - 1) < 1e-9 else rf"{float(m):g}\times10^{{{int(e)}}}"
            ax.set_title(rf"$\mathrm{{Ra}}={ra},\ r={r},\ \Delta_Y={s['dy_coarse']:.4g}$", fontsize=11)
            if j == 0:
                ax.set_ylabel(r"$z$", fontsize=12)
            if i == len(want) - 1:
                ax.set_xlabel(r"$\sqrt{\langle X^2\rangle_{J,t}}$", fontsize=12)
    axes[0][0].legend(handles=[Line2D([], [], color=c, ls=ls, lw=1.5, label=lab) for c, ls, lab in style.values()],
                      fontsize=10, loc="best")
    fig.suptitle(r"$W F_h=F_H(\bar b,\bar q,\bar w,v^H)+\Pi_{adv}+\Pi_{diff}+\Pi_{cond}$; "
                 rf"$\langle\cdot\rangle_{{J,t}}$: mean over coarse columns and {', '.join(map(str, nf))} frames "
                 "[from DNS]", fontsize=12)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def report(out_root=OUT):
    rep = Path(out_root) / "report"
    outs = (rep / "summary.txt", rep / "coarse_profiles.png")
    if any(p.exists() for p in outs):
        sys.exit(f"{rep}: report exists; refusing to overwrite.")
    stats = read_stats(out_root)
    if not stats:
        sys.exit(f"{out_root}: no coarse-grained runs")
    rep.mkdir(parents=True, exist_ok=True)
    text = report_text(stats)
    outs[0].write_text(text)
    print(text, flush=True)
    plot_profiles(stats, outs[1])
    return stats


if __name__ == "__main__":
    if sys.argv[1:] == ["report"]:
        report()
        sys.exit(0)
    labels = sys.argv[1:] or TRAIN_RUNS + TEST_RUNS
    failed = []
    for label in labels:
        try:
            process(label)
        except Exception as e:                           # report and continue with the next run
            pp.log(f"FAILED {label}: {type(e).__name__}: {e}")
            failed.append(label)
    pp.log(f"finished: {len(labels) - len(failed)} of {len(labels)} runs ok" + (f"; failed {failed}" if failed else ""))
    sys.exit(1 if failed else 0)
