# ============================================================
# v036 - the v034 3x3 stencil CNN trained on the coarse-grained condensation closure Pi_cond
#        (Step 2a of the coarse-graining plan; agreed with the user 2026-11-30; changelog.txt)
#
# Imports "v034 stencil CNN.py" and changes only the following; everything else (architecture, padding,
# z-scoring from the training frames, run weights sigma^2 / mean(y^2) so that the loss is the mean relative MSE
# over runs, Adam, learning rate held 50 epochs then ReduceLROnPlateau and EarlyStopping, seeds, split, model
# selection, output files) is v034's code, unchanged:
#   - data: simulations_v2/coarse/<run>/coarse_r8.npz (coarse_grain.py: box average over r = R = 8 columns in y,
#     z not filtered), grid 128 x 256. Frames are picked by their DNS frame number; every frame of the v034
#     training (25..748) and validation (811..1000) blocks, every 3rd, must be stored;
#   - one configuration, Pi_cond: inputs b_bar ("b") and s_hat = q_bar - q_s(b_bar) ("q_minus_qs"), the coarse
#     versions of the inputs of v034 Q_c_C4 (b, q - q_s), as the user asked (2026-11-30); target
#     Pi_cond = W C(b, q) - C(b_bar, q_bar). Not whitened (as Q_c_C4). The walls are not filtered, so the wall
#     values of the ghost padding are v034's;
#   - config.json gets a "coarse" entry (ratio, source, md5 of coarse_grain.py).
# Usage : python "v036 coarse stencil CNN.py" Pi_cond [seed ...]   (seeds from SEEDS = 42, 43, 44; default all)
# Output: simulations_v2/v036/Pi_cond/ (as v034: config, normalisation constants, summary; seed_<s>/ best model,
#         history, loss plots).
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
if getattr(m, "_modified_by_v036", False):
    raise RuntimeError("the v034 module in this process was already modified by v036; import v036 only once")
m._modified_by_v036 = True

R = 8
COARSE_DIR = SCRIPT_DIR / "coarse"
CONFIG = "Pi_cond"

m.VERSION = "v036"
m.OUT_DIR = SCRIPT_DIR / "v036"
m.NY = m.NY // R
m.CONFIGS = {CONFIG: {"inputs": ("b", "q_minus_qs"), "target": "Pi_cond"}}
m.TARGET_DEFINITIONS["Pi_cond"] = ("coarse_r8.npz Pi_cond = W C(b, q) - C(b_bar, q_bar): condensation closure of the "
                                   "buoyancy equation coarse-grained in y (coarse_grain.py)")
m.TARGET_KEYS["Pi_cond"] = ("Pi_cond",)
m.TEX["Pi_cond"] = r"$\Pi_{cond}$"
m.CHANNELS = {"b": dict(m.CHANNELS["b"], source=("coarse", "b")),
              "q_minus_qs": dict(m.CHANNELS["q_minus_qs"], source=("coarse", "s_hat"))}
m.select_config(CONFIG)


def run_paths(label):
    d, c = m.RUNS_DIR / label, COARSE_DIR / label
    return {"coarse": c / f"coarse_r{R}.npz", "coarse_done": c / "coarse.txt",
            "grid": d / "outputdir" / "cordin_info.h5", "bou": d / "bou.in", "humid": d / "humid.in",
            "setup": d / "setup.txt", "postprocess": d / "postprocess.txt"}


def needed_kinds():
    return ["coarse", "coarse_done"]


def load_run(label):
    """As v034 load_run, from the coarse file: fields (n, NZ, NY, 2) float32 [b_bar, s_hat], y (n, NZ, NY) float32
    Pi_cond, parts, frames, xm, params, Ra, Pr, kappa. Sample i of a block is DNS frame frames[block][i]."""
    paths = run_paths(label)
    p = pp.read_bou(paths["bou"])
    h = pp.read_humid(paths["humid"])
    if p["ny"] % R or (p["nz"], p["ny"] // R) != (m.NZ, m.NY):
        raise ValueError(f"{label}: bou.in grid {p['nz']} x {p['ny']}, expected {m.NZ} x {m.NY * R} (r = {R})")
    if not (math.isclose(h["alpha"], m.ALPHA) and math.isclose(h["beta"], m.BETA)):
        raise ValueError(f"{label}: humid.in alpha {h['alpha']}, beta {h['beta']}; the wall values assume alpha "
                         f"{m.ALPHA}, beta {m.BETA}")
    zc, _, _ = pp.read_grid(paths["grid"], p["nz"], p["ny"], p["ly"])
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
            arr = z[m.CHANNELS[c]["source"][1]]
            if arr.shape != (stored.size, m.NZ, m.NY):
                raise ValueError(f"{paths['coarse']}: '{c}' has shape {arr.shape}")
            fields[..., i] = arr[sel]
        y = np.ascontiguousarray(z[m.TARGET_KEYS[m.TARGET][0]][sel], dtype=np.float32)
    if y.shape != (n, m.NZ, m.NY):
        raise ValueError(f"{paths['coarse']}: target has shape {y.shape}")
    if "b" in chans:
        b_min = float(fields[..., chans.index("b")].min())
        if b_min < -m.B_NEG_TOL:
            raise ValueError(f"{label}: min(b_bar) = {b_min:.4f} < -{m.B_NEG_TOL}")
    kappa = 1.0 / math.sqrt(p["ra"] * p["pr"])
    ntr = idx["train"].size
    print(f"  {label:<15s} Ra = {p['ra']:.4g}  Pr = {p['pr']:g}  kappa = {kappa:.4e}  r = {R}  "
          f"training frames {ntr}  validation frames {idx['val'].size}", flush=True)
    return {"label": label, "fields": fields, "y": y, "xm": zc[:, 0].astype(np.float64),
            "params": {"log10_Ra": float(np.log10(p["ra"]))}, "ra": p["ra"], "pr": p["pr"], "kappa": kappa,
            "parts": {"train": slice(0, ntr), "val": slice(ntr, n)},
            "frames": {k: v.tolist() for k, v in idx.items()}}


_write_or_check = m.write_or_check_config_files


def write_or_check_config_files(cfg_dir, config, norm_arrays):
    """v034's, with a "coarse" entry in config.json."""
    config = dict(config, coarse={
        "ratio": R, "grid": [m.NZ, m.NY],
        "source": f"simulations_v2/coarse/<run>/coarse_r{R}.npz (coarse_grain.py; box average in y, z not filtered)",
        "coarse_grain_md5": pp.md5(SCRIPT_DIR / "coarse_grain.py"),
        "inputs_from": "coarse versions of the v034 Q_c_C4 inputs (b, q - q_s): b_bar, s_hat = q_bar - q_s(b_bar)"})
    return _write_or_check(cfg_dir, config, norm_arrays)


m.run_paths = run_paths
m.needed_kinds = needed_kinds
m.load_run = load_run
m.write_or_check_config_files = write_or_check_config_files


def main(argv=None):
    m.main(sys.argv[1:] if argv is None else argv)


if __name__ == "__main__":
    main()
