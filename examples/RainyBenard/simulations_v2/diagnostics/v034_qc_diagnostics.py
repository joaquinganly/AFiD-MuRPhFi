"""v034 Q_c_C4: the Q_c part of diagnostics/v033_diagnostics.py (error against supersaturation; the learned
function) rerun on the v034 models (agreed with the user 2026-12-01; changelog.txt). The presentation quotes
the v034 networks; these two figures existed for v033 only. The functions of v033_diagnostics.py are used
unchanged; only the evaluation and training modules they read (EV, T) are v034's.

Data: the validation blocks of the 8 training runs and both blocks of the 2 test runs [DNS]; Q^_c of the 3 seeds
of v034 Q_c_C4 [model]. s = q - q_s [DNS]; e_c = Q^_c - Q_c per cell c [model vs DNS].
Per run: e = sqrt(sum e_c^2 / sum Q_c^2) per seed; the floor sqrt(sum ((gamma/tau) max(s32, 0) - Q_c)^2 / sum Q_c^2)
of the exact function on the float32 s the network receives; F(x) = sum_{|s_c| < x} e_c^2 / sum_c e_c^2 (e_c^2 the
mean over the seeds), the share of the squared error in cells with |s| < x, at x = 1e-5 ... 1e-2; s_50, the smallest
bin edge x with F(x) >= 1/2; s_eq, the smallest s > 0 at which the RMS error per bin of s is not larger than the
target (gamma/tau) s there; and, from the DNS alone, the fraction of cells with s > 0 and the median and 90th
percentile of s over them.
Output: simulations_v2/v034/diagnostics_qc/ (refuses to overwrite): summary.txt, qc_diagnostics_data.npz,
        Qc_C4_learned_function.png, Qc_C4_cumulative_error.png
Usage : python diagnostics/v034_qc_diagnostics.py   (from simulations_v2/, inside the Docker container)
"""
import importlib.util
import math
import sys
import time
from pathlib import Path

import numpy as np

SIM = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("v033_diagnostics", SIM / "diagnostics" / "v033_diagnostics.py")
D = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(D)                       # its module globals EV, T, pp are v033's until replaced below
_spec = importlib.util.spec_from_file_location("v034_evaluate", SIM / "v034 evaluate.py")
EV = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(EV)
D.EV, D.T, D.pp = EV, EV.T, EV.T.pp               # the functions of D look these names up when called

NAME = "Q_c_C4"
THRESHOLDS = (1e-5, 1e-4, 1e-3, 1e-2)


def summary_text(res):
    edges = res["edges"]
    L = [f"v034 {NAME} (inputs b, q - q_s; seeds {res['seeds']}): error against supersaturation s = q - q_s",
         "e: relative RMS error per seed; floor: the exact function on the float32 s; F(<x): share of the squared error",
         "(mean over the seeds) in cells with |s| < x; s_50: smallest x with F >= 1/2; s_eq: smallest s > 0 where the RMS",
         "error per bin <= (gamma/tau) s. Columns frac, median, p90: DNS only (cells with s > 0).", "",
         f"{'run':<15} {'set':<5} {'frames':>6} {'frac s>0':>9} {'med s>0':>9} {'p90 s>0':>9} {'floor':>9} "
         f"{'e (seeds)':>32} " + " ".join(f"{'F(<' + f'{x:g}' + ')':>10}" for x in THRESHOLDS) + f" {'s_50':>8} {'s_eq':>8}"]
    for label, r in res["runs"].items():
        frac = r["s_pos"].size / r["counts"].sum()
        es = ", ".join(f"{r['rel'][s]:.3e}" for s in res["seeds"])
        L.append(f"{label:<15} {r['set']:<5} {r['n_frames']:>6} {frac:>9.4f} {D.pct(r['s_pos'], 50):>9.2e} "
                 f"{D.pct(r['s_pos'], 90):>9.2e} {r['floor_rel']:>9.2e} {es:>32} "
                 + " ".join(f"{D.share_within(r['sse_mean'], x, edges):>10.3f}" for x in THRESHOLDS)
                 + f" {D.s_half(r['sse_mean'], edges):>8.1e} {r['s_eq']:>8.1e}")
    return "\n".join(L) + "\n"


def save(res, path):
    arrays = {"edges": res["edges"], "lin_edges": np.linspace(D.LIN_LO, D.LIN_HI, D.LIN_BINS + 1),
              "seeds": np.array(res["seeds"])}
    for label, r in res["runs"].items():
        for k in ("counts", "sse_mean", "F", "G", "lin_count", "lin_mean", "lin_std"):
            arrays[f"{label}__{k}"] = r[k]
        arrays[f"{label}__rel"] = np.array([r["rel"][s] for s in res["seeds"]])
        arrays[f"{label}__floor_rel"] = np.array(r["floor_rel"])
    np.savez(path, **arrays)


def main():
    t0 = time.time()
    out = EV.T.OUT_DIR / "diagnostics_qc"
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} exists and is not empty; refusing to overwrite.")
    EV.T.configure_gpu()
    res = D.qc_diagnostics(NAME, with_qs=False)
    out.mkdir(parents=True, exist_ok=True)
    text = summary_text(res)
    (out / "summary.txt").write_text(text)
    print("\n" + text)
    save(res, out / "qc_diagnostics_data.npz")
    D.plot_qc_function(res, out / "Qc_C4_learned_function.png")
    D.plot_qc_cumulative(res, out / "Qc_C4_cumulative_error.png")
    print(f"Elapsed: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
