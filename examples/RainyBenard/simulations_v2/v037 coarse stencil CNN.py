# ============================================================
# v037 - the v034 3x3 stencil CNN on the coarse-grained closure terms Pi_cond, Pi_adv and Pi_diff at any of the
#        ratios r = 4, 8, 16 (Steps 2b, 2c, 2d of the coarse-graining plan; user's go 2026-11-30; changelog.txt)
#
# Generalises "v036 coarse stencil CNN.py" (Pi_cond at r = 8, unchanged and not re-trained here) to the three closure
# terms and the three ratios. Like v036 it imports "v034 stencil CNN.py" and changes only the data source, the grid
# width and the configurations; architecture, padding, z-scoring from the training frames, run weights (loss = mean
# relative MSE over runs), Adam, learning rate held 50 epochs then ReduceLROnPlateau and EarlyStopping, seeds 42, 43,
# 44, split, model selection and output files are v034's code, unchanged. Configurations, each matched to the
# corresponding baseline ("comparable to baseline", user 2026-11-30):
#   Pi_cond  inputs b_bar, s_hat = q_bar - q_s(b_bar)   -> Pi_cond          (as v036 = coarse v034 Q_c_C4)
#   Pi_diff  input b_bar, 3 x 3 patch whitened         -> Pi_diff / kappa  (coarse v034 Q_d_b: Q_d / kappa,
#                                                                            whitened, kappa = (Ra Pr)^(-1/2))
#   Pi_adv   inputs b_bar, w_c, v_c                     -> Pi_adv           (no v034 counterpart; the velocities that
#                                                                            carry the subgrid flux, see coarse_models.py)
# with w_c = (w_bar_k + w_bar_{k+1})/2 (coarse w from the z-faces to the cell centres, as postprocess.py does for u) and
# v_c = (v^H_J + v^H_{J+1})/2 (coarse v from the y-faces to the cell centres); both are 0 on the walls (no-slip:
# bou.in inslwS = inslwN = 1, wall velocities 0), so their ghost values are 2 * 0 - edge (v034 Dirichlet padding).
# Data: simulations_v2/coarse/<run>/coarse_r<r>.npz (coarse_grain.py), frames picked by DNS frame number.
# Usage : python "v037 coarse stencil CNN.py" <config> <r> [seed ...]     e.g.  Pi_adv 8 42 43 44
# Output: simulations_v2/v037/r<r>/<config>/ (as v034).
# ============================================================
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
m = sys.modules.get("v034")
if m is None:
    _spec = importlib.util.spec_from_file_location("v034", SCRIPT_DIR / "v034 stencil CNN.py")
    m = importlib.util.module_from_spec(_spec)
    sys.modules["v034"] = m
    _spec.loader.exec_module(m)
pp = m.pp
if getattr(m, "_modified_by_v036", False) or getattr(m, "_modified_by_v037", False):
    raise RuntimeError("the v034 module in this process was already modified by v036 or v037; import v037 only once")
m._modified_by_v037 = True

RATIOS = (4, 8, 16)
NY_FINE = m.NY
COARSE_DIR = SCRIPT_DIR / "coarse"
OUT_ROOT = SCRIPT_DIR / "v037"
R = None                                   # set by configure()

m.VERSION = "v037"
m.CONFIGS = {"Pi_cond": {"inputs": ("b", "q_minus_qs"), "target": "Pi_cond"},
             "Pi_adv": {"inputs": ("b", "w", "v"), "target": "Pi_adv"},
             "Pi_diff": {"inputs": ("b",), "target": "Pi_diff_over_kappa"}}
m.WHITEN_CONFIGS = ("Pi_diff",)
m.TARGET_DEFINITIONS.update({
    "Pi_cond": "coarse_r<r>.npz Pi_cond = W C(b, q) - C(b_bar, q_bar) (coarse_grain.py)",
    "Pi_adv": "coarse_r<r>.npz Pi_adv = -(W A_h - A_H) = -div tau (coarse_grain.py)",
    "Pi_diff_over_kappa": "coarse_r<r>.npz Pi_diff / kappa = W L_h b - L_H b_bar, kappa = (Ra Pr)^(-1/2) from bou.in"})
m.TARGET_KEYS.update({"Pi_cond": ("Pi_cond",), "Pi_adv": ("Pi_adv",), "Pi_diff_over_kappa": ("Pi_diff",)})
m.TEX.update({"Pi_cond": r"$\Pi_{cond}$", "Pi_adv": r"$\Pi_{adv}$", "Pi_diff_over_kappa": r"$\Pi_{diff}/\kappa$"})
m.CHANNELS = {"b": dict(m.CHANNELS["b"], source=("coarse", "b")),
              "q_minus_qs": dict(m.CHANNELS["q_minus_qs"], source=("coarse", "s_hat")),
              "w": {"source": ("coarse", "w_c"), "wall": (0.0, 0.0)},
              "v": {"source": ("coarse", "v_c"), "wall": (0.0, 0.0)}}


def configure(r):
    """Ratio r: coarse grid width, output folder."""
    global R
    if r not in RATIOS:
        raise ValueError(f"r = {r}; choose from {RATIOS}")
    R = r
    m.NY = NY_FINE // r
    m.OUT_DIR = OUT_ROOT / f"r{r}"


def run_paths(label):
    d, c = m.RUNS_DIR / label, COARSE_DIR / label
    return {"coarse": c / f"coarse_r{R}.npz", "coarse_done": c / "coarse.txt",
            "grid": d / "outputdir" / "cordin_info.h5", "bou": d / "bou.in", "humid": d / "humid.in",
            "setup": d / "setup.txt", "postprocess": d / "postprocess.txt"}


def needed_kinds():
    return ["coarse", "coarse_done"]


def coarse_channel(z, key, sel):
    """One input channel at the cell centres, rows sel of the stored frames."""
    if key == "w_c":
        w = z["w"][sel]
        return 0.5 * (w[:, :-1] + w[:, 1:])
    if key == "v_c":
        v = z["v"][sel]
        return 0.5 * (v + np.roll(v, -1, axis=2))
    return z[key][sel]


def coarse_target(z, target, sel, kappa):
    if target == "Pi_diff_over_kappa":
        return z["Pi_diff"][sel].astype(np.float64) / kappa
    return z[m.TARGET_KEYS[target][0]][sel]


def load_run(label):
    """As v034 load_run, from coarse_r<R>.npz: fields (n, NZ, NY, channels) float32 in INPUTS order, y (n, NZ, NY)
    float32, parts, frames, xm, params, Ra, Pr, kappa. Sample i of a block is DNS frame frames[block][i]."""
    if R is None:
        raise RuntimeError("call configure(r) first")
    paths = run_paths(label)
    p = pp.read_bou(paths["bou"])
    h = pp.read_humid(paths["humid"])
    if p["ny"] % R or (p["nz"], p["ny"] // R) != (m.NZ, m.NY):
        raise ValueError(f"{label}: bou.in grid {p['nz']} x {p['ny']}, expected {m.NZ} x {m.NY * R} (r = {R})")
    if not (math.isclose(h["alpha"], m.ALPHA) and math.isclose(h["beta"], m.BETA)):
        raise ValueError(f"{label}: humid.in alpha {h['alpha']}, beta {h['beta']}; the wall values assume alpha "
                         f"{m.ALPHA}, beta {m.BETA}")
    zc, _, _ = pp.read_grid(paths["grid"], p["nz"], p["ny"], p["ly"])
    kappa = 1.0 / math.sqrt(p["ra"] * p["pr"])
    idx = {"train": m.frame_indices(m.TRAIN_FRAMES), "val": m.frame_indices(m.VAL_FRAMES)}
    used = np.concatenate([idx["train"], idx["val"]])
    n = used.size
    chans = m.field_channels()
    with np.load(paths["coarse"]) as z:
        if float(z["r"]) != R:
            raise ValueError(f"{paths['coarse']}: r = {float(z['r'])}, expected {R}")
        if not math.isclose(float(z["ra"]), p["ra"], rel_tol=1e-12):
            raise ValueError(f"{paths['coarse']}: Ra {float(z['ra'])} differs from bou.in {p['ra']}")
        if not np.allclose(z["z"], zc[:, 0], rtol=0.0, atol=1e-12):
            raise ValueError(f"{paths['coarse']}: cell heights differ from cordin_info.h5")
        stored = z["frames"].astype(np.int64)
        pos = {int(f): k for k, f in enumerate(stored)}
        missing = [int(f) for f in used if int(f) not in pos]
        if missing:
            raise ValueError(f"{paths['coarse']}: frames {missing[:5]} not stored")
        sel = np.array([pos[int(f)] for f in used])
        fields = np.empty((n, m.NZ, m.NY, len(chans)), dtype=np.float32)
        for i, c in enumerate(chans):
            arr = coarse_channel(z, m.CHANNELS[c]["source"][1], sel)
            if arr.shape != (n, m.NZ, m.NY):
                raise ValueError(f"{paths['coarse']}: '{c}' has shape {arr.shape}")
            fields[..., i] = arr
        y = np.ascontiguousarray(coarse_target(z, m.TARGET, sel, kappa), dtype=np.float32)
    if y.shape != (n, m.NZ, m.NY):
        raise ValueError(f"{paths['coarse']}: target has shape {y.shape}")
    if "b" in chans:
        b_min = float(fields[..., chans.index("b")].min())
        if b_min < -m.B_NEG_TOL:
            raise ValueError(f"{label}: min(b_bar) = {b_min:.4f} < -{m.B_NEG_TOL}")
    ntr = idx["train"].size
    print(f"  {label:<15s} Ra = {p['ra']:.4g}  Pr = {p['pr']:g}  kappa = {kappa:.4e}  r = {R}  "
          f"training frames {ntr}  validation frames {idx['val'].size}", flush=True)
    return {"label": label, "fields": fields, "y": y, "xm": zc[:, 0].astype(np.float64),
            "params": {"log10_Ra": float(np.log10(p["ra"]))}, "ra": p["ra"], "pr": p["pr"], "kappa": kappa,
            "ly": p["ly"], "parts": {"train": slice(0, ntr), "val": slice(ntr, n)},
            "frames": {k: v.tolist() for k, v in idx.items()}}


_write_or_check = m.write_or_check_config_files


def write_or_check_config_files(cfg_dir, config, norm_arrays):
    """v034's, with a "coarse" entry in config.json."""
    config = dict(config, coarse={
        "ratio": R, "grid": [m.NZ, m.NY],
        "source": f"simulations_v2/coarse/<run>/coarse_r{R}.npz (coarse_grain.py; box average in y, z not filtered)",
        "coarse_grain_md5": pp.md5(SCRIPT_DIR / "coarse_grain.py"),
        "channels": {"b": "b_bar", "q_minus_qs": "s_hat = q_bar - q_s(b_bar)",
                     "w": "w_c = (w_bar_k + w_bar_{k+1})/2", "v": "v_c = (v^H_J + v^H_{J+1})/2"}})
    return _write_or_check(cfg_dir, config, norm_arrays)


m.run_paths = run_paths
m.needed_kinds = needed_kinds
m.load_run = load_run
m.write_or_check_config_files = write_or_check_config_files


def parse(argv):
    if len(argv) < 2 or argv[0] not in m.CONFIGS:
        raise ValueError(f"usage: <config> <r> [seed ...]; configs {list(m.CONFIGS)}, r in {RATIOS}")
    return argv[0], int(argv[1]), list(argv[2:])


def main(argv=None):
    name, r, seeds = parse(sys.argv[1:] if argv is None else argv)
    configure(r)
    m.main([name] + seeds)


if __name__ == "__main__":
    main()
