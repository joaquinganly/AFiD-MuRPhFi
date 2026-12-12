# ============================================================
# v040 - the whole source term Q = Q_d + Q_c from (b, q, q_s), with and without whitened 3 x 3 patches (agreed with
# the user 2026-12-12; changelog.txt). No log10 Ra input (the user's choice): kappa = (Ra Pr)^(-1/2) in
# Q_d = kappa Lap b is not an input, so the network sees Ra only through the fields.
#   Q_raw   : b,  q,  q_s -> Q   no whitening; trainable 3 x 3 convolution (as v034 Q_c_C3)
#   Q_wb    : b*, q,  q_s -> Q   b patch whitened; q, q_s patches raw
#   Q_wbq   : b*, q*, q_s -> Q   b and q patches whitened, each with its own transform; q_s raw
#   Q_wbqqs : b*, q*, q_s*-> Q   b, q and q_s patches whitened, each with its own transform
# (* = whitened 3 x 3 patch, x~_k = W_k (x_k - xbar_k), W_k = Lambda_k^(-1/2) V_k^T; Kessy, Lewin & Strimmer 2018.)
# All four have 7233 trainable parameters: 3 x 3 x 3 x 32 + 32 = 27 x 32 + 32 weights in the first layer, since each
# W_k is invertible (the same function class and receptive field; LeCun, Bottou, Orr & Mueller 1998, sec. 4.3).
#
# New input channel q_s (saturation humidity): q_s = exp(alpha (b - beta z)) at cell centres (Vallis, Parker & Tobias
# 2019), computed per frame with postprocess.py's saturation() from the stored float64 b (<run>_fields_Q.npz theta),
# the cell-centre heights xm of outputdir/cordin_info.h5 and alpha, beta of the run's humid.in (load_run checks them
# against ALPHA = 3, BETA = 2), then stored in float32 like every other input: the q_s that postprocess.py used to
# write rel_q = q - q_s, so q_s + rel_q = q to rounding. Ghost-cell wall values (v034's QS_WALL): q_s = exp(0) = 1 at
# the bottom (b = 0, z = 0), exp(alpha (beta - 1 - beta)) = exp(-3) at the top (b = beta - 1, z = 1).
#
# Imports "v039 stencil CNN.py" (which imports "v034 stencil CNN.py" and installs the per-channel whitening of its
# header) and changes only the following; everything else (data, split, the layers after the first one, padding,
# z-scoring from the training frames, run weights sigma^2 / mean(y^2) so that the loss is the mean relative MSE over
# runs, Adam, learning rate held 50 epochs then ReduceLROnPlateau and EarlyStopping, seeds 42-44, model selection,
# output files) is v034's code, and the first layer of the whitened configurations is v039's:
#   - VERSION "v040", OUT_DIR simulations_v2/v040, CONFIGS as above (target "Q"), WHITEN_CONFIGS = the three whitened
#     ones (v039's WHITENED holds their whitened channels); Q_raw takes v034's path without a fixed first layer;
#   - CHANNELS["q_s"] (source "derived", wall QS_WALL); load_run computes it (above) and inserts it in INPUTS order;
#     needed_kinds reads <run>_fields_Q.npz for it;
#   - config.json gets "q_s_definition"; Q_raw writes v034's config files (no whitening entry), the others v039's.
# The whitening cells are drawn exactly as v034's fit_whitening draws them (v039), so the b transform equals v034's
# and the b, q transforms of Q_wbq equal those of Q_wbqqs.
# Usage : python "v040 stencil CNN.py" <config> [seed ...]   (configs above; seeds from 42, 43, 44)
# Output: simulations_v2/v040/<config>/ (as v034: config, normalisation constants incl. the whitening, summary;
#         seed_<s>/ best model, history, loss plots).
# ============================================================
import importlib.util
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
v39 = sys.modules.get("v039")
if v39 is None:
    _spec = importlib.util.spec_from_file_location("v039", SCRIPT_DIR / "v039 stencil CNN.py")
    v39 = importlib.util.module_from_spec(_spec)
    sys.modules["v039"] = v39
    _spec.loader.exec_module(v39)
m = v39.m
pp = m.pp
if getattr(m, "_modified_by", None) != "v039":
    raise RuntimeError("the v034 module in this process was already modified by another wrapper; import one only")
m._modified_by = "v040"

INPUTS = ("b", "q", "q_s")
RAW_CONFIGS = ("Q_raw",)
WHITENED = {"Q_wb": ("b",), "Q_wbq": ("b", "q"), "Q_wbqqs": ("b", "q", "q_s")}
Q_S_DEFINITION = ("q_s = exp(alpha (b - beta z)) at cell centres (postprocess.py saturation(), float64 from the stored "
                  "b, xm of cordin_info.h5, alpha and beta of humid.in), stored float32; wall values (bottom, top) "
                  f"{tuple(m.QS_WALL)}")

m.VERSION = "v040"
m.OUT_DIR = SCRIPT_DIR / "v040"
m.CONFIGS = {name: {"inputs": INPUTS, "target": "Q"} for name in RAW_CONFIGS + tuple(WHITENED)}
m.WHITEN_CONFIGS = tuple(WHITENED)
m.CHANNELS["q_s"] = {"source": ("derived", "q_s"), "wall": m.QS_WALL}
v39.WHITENED.clear()
v39.WHITENED.update(WHITENED)


def needed_kinds():
    """v034's input files, with <run>_fields_Q.npz (b) for the derived q_s."""
    kinds = {m.CHANNELS[c]["source"][0] for c in m.field_channels()} | {"qdc"}
    if "q_s" in m.INPUTS:
        kinds.add("fields")
    return sorted(kinds - {"derived"})


_load_run = m.load_run


def load_run(label):
    """v034's load_run for the inputs other than q_s; then q_s (header) at the frames used, inserted in INPUTS order."""
    inputs = tuple(m.INPUTS)
    if "q_s" not in inputs:
        return _load_run(label)
    if "b" not in inputs:
        raise ValueError("q_s is computed from b: b must be an input")
    m.INPUTS = tuple(c for c in inputs if c != "q_s")
    try:
        run = _load_run(label)                        # checks grid, alpha, beta and b >= 0
        before = m.field_channels()
    finally:
        m.INPUTS = inputs
    paths = m.run_paths(label)
    h = pp.read_humid(paths["humid"])
    used = np.concatenate([run["frames"]["train"], run["frames"]["val"]]).astype(np.int64)
    zc = run["xm"][:, None]                           # (NZ, 1) float64 cell-centre heights
    with np.load(paths["fields"]) as data:
        theta = data["theta"]                         # (nz, ny, nt) float64
    m._check_shape(label, "theta", theta, int(used.max()) + 1)
    qs = np.empty((used.size, m.NZ, m.NY), dtype=np.float32)
    for n, t in enumerate(used):
        qs[n] = pp.saturation(theta[:, :, t], zc, h["alpha"], h["beta"])
    del theta
    after = m.field_channels()
    fields = np.empty(run["fields"].shape[:3] + (len(after),), dtype=np.float32)
    for k, c in enumerate(after):
        fields[..., k] = qs if c == "q_s" else run["fields"][..., before.index(c)]
    run["fields"] = fields
    print(f"  {label:<15s} q_s from b: {float(qs.min()):.4e} to {float(qs.max()):.4e}", flush=True)
    return run


_write_v39 = m.write_or_check_config_files            # v039's (whitened channels in the npz and config.json)
_write_v34 = v39._write_or_check                      # v034's


def write_or_check_config_files(cfg_dir, config, norm_arrays):
    """v039's for the whitened configurations, v034's for Q_raw; config.json also gets q_s_definition."""
    config = dict(config, q_s_definition=Q_S_DEFINITION)
    if v39.CURRENT["name"] in WHITENED:
        return _write_v39(cfg_dir, config, norm_arrays)
    return _write_v34(cfg_dir, config, norm_arrays)


m.needed_kinds = needed_kinds
m.load_run = load_run
m.write_or_check_config_files = write_or_check_config_files
m.select_config("Q_raw")


def main(argv=None):
    m.main(sys.argv[1:] if argv is None else argv)


if __name__ == "__main__":
    main()
