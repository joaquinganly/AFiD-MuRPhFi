# ============================================================
# v039 - Q_c from (b, q) with separately whitened 3 x 3 patches (agreed with the user 2026-12-08; changelog.txt):
#   Q_c_wbq : b, q -> Q_c   b patch and q patch whitened, each with its own transform
#   Q_c_wb  : b, q -> Q_c   b patch whitened, q patch raw (z-scored only)
#   Q_c_wq  : b, q -> Q_c   q patch whitened, b patch raw (z-scored only)
# With v034 Q_c_C3 (b, q -> Q_c, neither whitened; 6945 trainable parameters) they form a 2 x 2 design:
# whitening of b x whitening of q.
#
# Imports "v034 stencil CNN.py" (as v038 does) and changes only the following; everything else (data, split, the
# layers after the first one, padding, z-scoring from the training frames, run weights sigma^2 / mean(y^2) so that
# the loss is the mean relative MSE over runs, Adam, learning rate held 50 epochs then ReduceLROnPlateau and
# EarlyStopping, seeds 42-44, model selection, output files) is v034's code, unchanged:
#   - VERSION "v039", OUT_DIR simulations_v2/v039, CONFIGS as above, WHITEN_CONFIGS = all three;
#   - the fixed float64 first layer outputs 9 values per input channel k (INPUTS order), outputs 9k .. 9k + 8:
#       whitened channel:  x~_k = W_k (x_k - xbar_k),  W_k = Lambda_k^(-1/2) V_k^T,
#       raw channel:       x_k (W_k = I, xbar_k = 0; as v035's PATCH_CHANNELS),
#     x_k the 9 normalised patch values in the order m = 3 (di + 1) + (dj + 1), Lambda_k, V_k the eigen-decomposition
#     of their covariance over WHITEN_CELLS random interior patches per training run (training blocks, pooled). The
#     cells are drawn exactly as v034's fit_whitening draws them (same seed WHITEN_SEED, same order), and the same
#     cells serve every whitened channel, so the b transform equals v034's. The first trainable layer is then a 1 x 1
#     convolution on the 18 values: the same function class and receptive field as Q_c_C3's 3 x 3 convolution, since
#     each W_k is invertible (decorrelating inputs: LeCun, Bottou, Orr & Mueller 1998, sec. 4.3), and the same number
#     of trainable parameters (6945);
#   - normalization_constants.npz: whiten_W (2, 9, 9), whiten_xbar (2, 9) in INPUTS order (identity and 0 for a raw
#     channel), whiten_eigenvalues (9 per whitened channel, concatenated in INPUTS order), whitened_channels;
#     config.json: the whitening and first-layer descriptions name the whitened channels. v034's log line "Whitening
#     of the 3x3 b patch ... eigenvalues X to Y" refers here to the concatenated list; the line printed just before it
#     by this script gives each channel's range.
# Usage : python "v039 stencil CNN.py" <config> [seed ...]   (configs Q_c_wbq, Q_c_wb, Q_c_wq; seeds from 42, 43, 44)
# Output: simulations_v2/v039/<config>/ (as v034: config, normalisation constants incl. the whitening, summary;
#         seed_<s>/ best model, history, loss plots).
# ============================================================
import importlib.util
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
if getattr(m, "_modified_by", None) or getattr(m, "_modified_by_v036", False) or getattr(m, "_modified_by_v037", False):
    raise RuntimeError("the v034 module in this process was already modified by another wrapper; import one only")
m._modified_by = "v039"

WHITENED = {"Q_c_wbq": ("b", "q"), "Q_c_wb": ("b",), "Q_c_wq": ("q",)}

m.VERSION = "v039"
m.OUT_DIR = SCRIPT_DIR / "v039"
m.CONFIGS = {name: {"inputs": ("b", "q"), "target": "Q_c"} for name in WHITENED}
m.WHITEN_CONFIGS = tuple(m.CONFIGS)
CURRENT = {"name": None}
_select_config = m.select_config


def select_config(name):
    """v034's select_config, which also records the configuration name (the three share INPUTS and TARGET)."""
    _select_config(name)
    CURRENT["name"] = name


def whitened_channels():
    if CURRENT["name"] not in WHITENED:
        raise RuntimeError(f"configuration {CURRENT['name']!r} has no whitening entry; call select_config first")
    return WHITENED[CURRENT["name"]]


def fit_whitening(runs):
    """Per-channel whitening (header): W (C, 9, 9), xbar (C, 9), eigenvalues of the whitened channels (descending,
    concatenated in INPUTS order), channels. The patch cells are drawn exactly as v034's fit_whitening draws them."""
    chans = m.field_channels()
    if list(m.INPUTS) != chans:
        raise ValueError(f"inputs {m.INPUTS}: v039 needs field channels only")
    wc = whitened_channels()
    rng = np.random.default_rng(m.WHITEN_SEED)
    patches = {c: [] for c in wc}
    for run in runs:
        f = run["fields"][run["parts"]["train"]]
        t = rng.integers(0, f.shape[0], m.WHITEN_CELLS)
        i = rng.integers(1, m.NZ - 1, m.WHITEN_CELLS)
        j = rng.integers(0, m.NY, m.WHITEN_CELLS)
        for c in wc:
            x = f[..., chans.index(c)]
            patches[c].append(np.stack([x[t, i + di, (j + dj) % m.NY] for di in (-1, 0, 1) for dj in (-1, 0, 1)],
                                       axis=1).astype(np.float64))
    W, xbar, lams = np.repeat(np.eye(9)[None], len(chans), axis=0), np.zeros((len(chans), 9)), []
    for k, c in enumerate(chans):
        if c not in wc:
            continue
        P = np.concatenate(patches[c])
        lam, V = np.linalg.eigh(np.cov(P, rowvar=False))
        lam, V = lam[::-1], V[:, ::-1]
        if not lam[-1] > 0.0:
            raise ValueError(f"{c}: patch covariance not positive definite (smallest eigenvalue {lam[-1]:.3e})")
        W[k], xbar[k] = (V / np.sqrt(lam)).T, P.mean(axis=0)
        lams.append(lam)
    out = {"W": W, "xbar": xbar, "eigenvalues": np.concatenate(lams), "channels": tuple(wc)}
    print_whitening(out, "fitted")
    return out


def load_whitening(path):
    """The per-channel whitening stored by the first call for this configuration; refuses another configuration's."""
    with np.load(path) as f:
        if not {"whiten_W", "whiten_xbar", "whiten_eigenvalues", "whitened_channels"} <= set(f.files):
            sys.exit(f"{path} has no v039 whitening; refusing to mix settings. Change VERSION.")
        stored = tuple(str(c) for c in f["whitened_channels"])
        if stored != tuple(whitened_channels()):
            sys.exit(f"{path}: whitened channels {stored}, configuration {CURRENT['name']} needs "
                     f"{whitened_channels()}; refusing to mix settings.")
        out = {"W": f["whiten_W"], "xbar": f["whiten_xbar"], "eigenvalues": f["whiten_eigenvalues"], "channels": stored}
    print_whitening(out, f"loaded from {Path(path).name}")
    return out


def print_whitening(w, how):
    lam = np.asarray(w["eigenvalues"])
    parts = [f"{c}: eigenvalues {lam[9 * k]:.4e} to {lam[9 * k + 8]:.4e} (ratio {lam[9 * k] / lam[9 * k + 8]:.3e})"
             for k, c in enumerate(w["channels"])]
    raw = [c for c in m.INPUTS if c not in w["channels"]]
    print(f"v039 whitening ({how}) of the 3x3 patches, per channel: " + "; ".join(parts)
          + (f"; raw (identity): {', '.join(raw)}" if raw else ""), flush=True)


def whitening_weights(whiten):
    """Kernel (3, 3, C, 9 C) and bias of the fixed first layer: outputs 9k .. 9k + 8 = W_k (x_k - xbar_k) for input
    channel k (INPUTS order), x_k its 9 patch values in the order m = 3 a + c for kernel index [a, c] = [di + 1, dj + 1]."""
    W, xbar = np.asarray(whiten["W"], np.float64), np.asarray(whiten["xbar"], np.float64)
    C = len(m.INPUTS)
    if W.shape != (C, 9, 9) or xbar.shape != (C, 9):
        raise ValueError(f"whitening shapes {W.shape}, {xbar.shape}; expected ({C}, 9, 9), ({C}, 9)")
    kernel = np.zeros((3, 3, C, 9 * C))
    bias = np.zeros(9 * C)
    for k in range(C):
        kernel[:, :, k, 9 * k:9 * k + 9] = W[k].T.reshape(3, 3, 9)
        bias[9 * k:9 * k + 9] = -W[k] @ xbar[k]
    return kernel, bias


_write_or_check = m.write_or_check_config_files


def write_or_check_config_files(cfg_dir, config, norm_arrays):
    """v034's, with the whitened channels in normalization_constants.npz and correct descriptions in config.json."""
    wc = list(whitened_channels())
    config = dict(config)
    config["whitening"] = dict(config["whitening"], whitened_channels=wc, construction=(
        "per input channel k: x~_k = W_k (x_k - xbar_k), W_k = Lambda_k^(-1/2) V_k^T from the covariance of its 9 "
        "normalised 3x3 patch values over random interior patches of the training blocks (pooled over the training "
        "runs; the cells of v034's fit_whitening); W_k = I, xbar_k = 0 for channels not in whitened_channels; fixed "
        "float64 layer"))
    config["architecture"] = dict(config["architecture"], first_layer=(
        f"fixed float64 layer: 9 values per input channel, whitened for {wc}, the raw 3x3 patch for the others; "
        "then a 1x1 convolution"))
    norm_arrays = dict(norm_arrays, whitened_channels=np.array(wc))
    return _write_or_check(cfg_dir, config, norm_arrays)


m.select_config = select_config
m.fit_whitening = fit_whitening
m.load_whitening = load_whitening
m.whitening_weights = whitening_weights
m.write_or_check_config_files = write_or_check_config_files
m.select_config("Q_c_wbq")


def main(argv=None):
    m.main(sys.argv[1:] if argv is None else argv)


if __name__ == "__main__":
    main()
