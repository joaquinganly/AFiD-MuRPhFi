"""Full-precision rerun of the v033 Q_d stencil probe (analysis 2 of "v033 evaluate.py") for the presentation
(user's request, 2026-12-02: show the coefficients to 4 decimals; the evaluation stored them only rounded, in
v033/evaluation/summary.txt with 3 decimals, and drew them with 2 in Qd_stencils.png).

Same models, frames, cells, perturbation and code: load_config() and stencil_analysis() are imported from
"v033 evaluate.py" and called as its main() does (TF32 off via configure_gpu). Only the 8 training runs are loaded:
the probe uses their validation frames only. Nothing else is evaluated.
Quantity [model]: per seed, mean and standard deviation over the sampled cells of each kind (interior, bottom and
top wall rows) of J_pq = dz^2 d(psi^_ij)/d(b_(i+p, j+q)) by central differences (EPS in normalised b), with
psi^ = Q^_d / kappa (Q_d_a) or the prediction itself (Q_d_b, whose target is Q_d / kappa). Exact interior operator:
[0 1 0; 1 -4 1; 0 1 0].
Check: every interior mean and standard deviation, rounded to 3 decimals, must equal v033/evaluation/summary.txt;
otherwise nothing is written.
Output: v033/evaluation_stencil_precise/stencils.npz (refuses to overwrite); keys <config>__<seed>__<kind>__<mean|
std|n>, 3 x 3 arrays with index [p + 1, q + 1] (p along z, q along y), NaN beyond a wall.
Usage (Docker, GPU): python diagnostics/v033_stencil_precise.py
"""
import gc
import importlib.util
import re
import sys
from pathlib import Path

import numpy as np

SIM = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("v033_evaluate", SIM / "v033 evaluate.py")
EV = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(EV)
T = EV.T
OUT = SIM / "v033" / "evaluation_stencil_precise"
SUMMARY = SIM / "v033" / "evaluation" / "summary.txt"
ROUNDING = 5.0e-4             # largest difference that rounding to 3 decimals allows


def summary_interior():
    """{(config, seed): (mean, std)} of the interior coefficients as printed (3 decimals) in the evaluation summary."""
    lines = SUMMARY.read_text().splitlines()
    out = {}
    for k, line in enumerate(lines):
        m = re.match(r"\s+(Q_d_[ab]) seed (\d+): interior mean", line)
        if m:
            rows = [re.findall(r"([+-]\d+\.\d+) ± (\d+\.\d+)", lines[k + 1 + a]) for a in range(3)]
            if any(len(r) != 3 for r in rows):
                sys.exit(f"cannot parse the interior block of {m.group(1)} seed {m.group(2)} in {SUMMARY}")
            out[(m.group(1), int(m.group(2)))] = (np.array([[float(v) for v, _ in r] for r in rows]),
                                                  np.array([[float(s) for _, s in r] for r in rows]))
    return out


def main():
    if OUT.exists() and any(OUT.iterdir()):
        sys.exit(f"{OUT} exists and is not empty; refusing to overwrite.")
    T.configure_gpu()
    printed = summary_interior()
    data, worst = {}, 0.0
    for name in EV.QD_CONFIGS:
        setup = EV.load_config(name)
        if setup is None:
            sys.exit(f"{name} is not trained")
        runs = {}
        for label in T.TRAIN_RUNS:
            run = T.load_run(label)
            T.apply_input_norm(run, setup["input_norm"])
            runs[label] = run
        res = EV.stencil_analysis(setup, runs)
        for s, r in res.items():
            for kind, st in r["stats"].items():
                data[f"{name}__{s}__{kind}__mean"] = st["mean"]
                data[f"{name}__{s}__{kind}__std"] = st["std"]
                data[f"{name}__{s}__{kind}__n"] = np.array(st["n"])
            if (name, s) not in printed:
                sys.exit(f"{name} seed {s} is not in {SUMMARY}")
            pm, ps = printed[(name, s)]
            m, sd = r["stats"]["interior"]["mean"], r["stats"]["interior"]["std"]
            dev = float(max(np.max(np.abs(m - pm)), np.max(np.abs(sd - ps))))
            worst = max(worst, dev)
            print(f"{name} seed {s}: interior mean (n = {r['stats']['interior']['n']})\n"
                  f"{np.array2string(m, precision=5)}\n  max |value - summary.txt| = {dev:.2e}", flush=True)
        del runs, setup, res
        T.tf.keras.backend.clear_session()
        gc.collect()
    if worst > ROUNDING + 1e-9:
        sys.exit(f"FAILED: largest deviation from summary.txt {worst:.2e} exceeds the 3-decimal rounding {ROUNDING:.1e}")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "stencils.npz", **data)
    print(f"check passed (largest deviation from summary.txt {worst:.2e} <= {ROUNDING:.1e}); written {OUT / 'stencils.npz'}")


if __name__ == "__main__":
    main()
