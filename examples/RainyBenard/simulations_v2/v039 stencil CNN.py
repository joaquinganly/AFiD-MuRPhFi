# ============================================================
# v039 - Q_c from (b, q) with separately whitened 3 x 3 patches (agreed with the user 2026-12-08; changelog.txt):
#   Q_c_wbq : b, q -> Q_c   b patch and q patch whitened, each with its own transform
#   Q_c_wb  : b, q -> Q_c   b patch whitened, q patch raw (z-scored only)
#   Q_c_wq  : b, q -> Q_c   q patch whitened, b patch raw (z-scored only)
# With v034 Q_c_C3 (b, q -> Q_c, neither whitened; 6945 trainable parameters) they form a 2 x 2 design:
# whitening of b x whitening of q.
# Added 2026-12-09 (user's request; changelog.txt):
#   Q_c_wbqz: b, q, z -> Q_c   b and q patches whitened as in Q_c_wbq (the same cells, so the same transforms), z
#             passed as its centre value only (CENTRE_CHANNELS): on the uniform grid the 9 values of its 3 x 3 patch are
#             z_i + p dz (p = -1, 0, 1), which span only {1, p}, so their covariance is singular and has no inverse
#             square root; the centre value carries the same information. Tests whether the missing height explains
#             the gap to (b, q - q_s) -> Q_c (v034 Q_c_C4): q_s = exp(alpha (b - beta z)) needs z. 6977 trainable
#             parameters.
#   Q_c_wbs : b, s -> Q_c (s = q - q_s, "q_minus_qs")   b patch and s patch whitened, each with its own transform
#             (added 2026-12-09, user's request): the counterpart of v034 Q_c_C4 (b, s raw) with whitened inputs;
#             6945 trainable parameters, as C4.
#
# Imports "v034 stencil CNN.py" (as v038 does) and changes only the following; everything else (data, split, the
# layers after the first one, padding, z-scoring from the training frames, run weights sigma^2 / mean(y^2) so that
# the loss is the mean relative MSE over runs, Adam, learning rate held 50 epochs then ReduceLROnPlateau and
# EarlyStopping, seeds 42-44, model selection, output files) is v034's code, unchanged:
#   - VERSION "v039", OUT_DIR simulations_v2/v039, CONFIGS as above, WHITEN_CONFIGS = all of them;
#   - the fixed float64 first layer outputs 9 values per patch channel k (the input channels not in CENTRE_CHANNELS,
#     INPUTS order), outputs 9k .. 9k + 8:
#       whitened channel:  x~_k = W_k (x_k - xbar_k),  W_k = Lambda_k^(-1/2) V_k^T,
#       raw channel:       x_k (W_k = I, xbar_k = 0; as v035's PATCH_CHANNELS),
#     then the centre value of each channel in CENTRE_CHANNELS; x_k the 9 normalised patch values in the order
#     m = 3 (di + 1) + (dj + 1), Lambda_k, V_k the eigen-decomposition of their covariance over WHITEN_CELLS random
#     interior patches per training run (training blocks, pooled). The cells are drawn exactly as v034's fit_whitening
#     draws them (same seed WHITEN_SEED, same order), and the same cells serve every whitened channel, so the b
#     transform equals v034's. The first trainable layer is then a 1 x 1 convolution: for (b, q) the same function
#     class and receptive field as Q_c_C3's 3 x 3 convolution, since each W_k is invertible (decorrelating inputs:
#     LeCun, Bottou, Orr & Mueller 1998, sec. 4.3), and the same number of trainable parameters (6945);
#   - normalization_constants.npz: whiten_W (P, 9, 9), whiten_xbar (P, 9) for the P patch channels in INPUTS order
#     (identity and 0 for a raw channel), whiten_eigenvalues (9 per whitened channel, concatenated in INPUTS order),
#     whitened_channels; config.json: the whitening and first-layer descriptions name the whitened channels (and the
#     centre-value channels, if any). v034's log line "Whitening of the 3x3 b patch ... eigenvalues X to Y" refers here
#     to the concatenated list; the line printed just before it by this script gives each channel's range.
# Usage : python "v039 stencil CNN.py" <config> [seed ...]   (configs above; seeds from 42, 43, 44)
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

WHITENED = {"Q_c_wbq": ("b", "q"), "Q_c_wb": ("b",), "Q_c_wq": ("q",), "Q_c_wbqz": ("b", "q"),
            "Q_c_wbs": ("b", "q_minus_qs")}
INPUTS_OF = {"Q_c_wbqz": ("b", "q", "z"), "Q_c_wbs": ("b", "q_minus_qs")}    # default ("b", "q")
CENTRE_CHANNELS = ("z",)                            # passed as their centre value, no patch

m.VERSION = "v039"
m.OUT_DIR = SCRIPT_DIR / "v039"
m.CONFIGS = {name: {"inputs": INPUTS_OF.get(name, ("b", "q")), "target": "Q_c"} for name in WHITENED}
m.WHITEN_CONFIGS = tuple(m.CONFIGS)
CURRENT = {"name": None}
_select_config = m.select_config


def select_config(name):
    """v034's select_config, which also records the configuration name."""
    _select_config(name)
    CURRENT["name"] = name


def whitened_channels():
    if CURRENT["name"] not in WHITENED:
        raise RuntimeError(f"configuration {CURRENT['name']!r} has no whitening entry; call select_config first")
    return WHITENED[CURRENT["name"]]


def patch_channels():
    return [c for c in m.INPUTS if c not in CENTRE_CHANNELS]


def centre_channels():
    return [c for c in m.INPUTS if c in CENTRE_CHANNELS]


def fit_whitening(runs):
    """Per-channel whitening (header): W (P, 9, 9), xbar (P, 9) over the patch channels, eigenvalues of the whitened
    channels (descending, concatenated in INPUTS order), channels. The patch cells are drawn exactly as v034's
    fit_whitening draws them."""
    chans = m.field_channels()
    if patch_channels() != chans:
        raise ValueError(f"inputs {m.INPUTS}: v039 needs field channels and {CENTRE_CHANNELS} only")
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
    raw = [c for c in patch_channels() if c not in w["channels"]]
    print(f"v039 whitening ({how}) of the 3x3 patches, per channel: " + "; ".join(parts)
          + (f"; raw (identity): {', '.join(raw)}" if raw else "")
          + (f"; centre value only: {', '.join(centre_channels())}" if centre_channels() else ""), flush=True)


def whitening_weights(whiten):
    """Kernel (3, 3, C, 9 P + n_centre) and bias of the fixed first layer: outputs 9k .. 9k + 8 = W_k (x_k - xbar_k)
    for patch channel k (INPUTS order), x_k its 9 patch values in the order m = 3 a + c for kernel index
    [a, c] = [di + 1, dj + 1]; then the centre value of each centre channel (INPUTS order)."""
    W, xbar = np.asarray(whiten["W"], np.float64), np.asarray(whiten["xbar"], np.float64)
    patch, centre = patch_channels(), centre_channels()
    P = len(patch)
    if W.shape != (P, 9, 9) or xbar.shape != (P, 9):
        raise ValueError(f"whitening shapes {W.shape}, {xbar.shape}; expected ({P}, 9, 9), ({P}, 9)")
    kernel = np.zeros((3, 3, len(m.INPUTS), 9 * P + len(centre)))
    bias = np.zeros(9 * P + len(centre))
    for k, c in enumerate(patch):
        kernel[:, :, m.INPUTS.index(c), 9 * k:9 * k + 9] = W[k].T.reshape(3, 3, 9)
        bias[9 * k:9 * k + 9] = -W[k] @ xbar[k]
    for j, c in enumerate(centre):
        kernel[1, 1, m.INPUTS.index(c), 9 * P + j] = 1.0
    return kernel, bias


_write_or_check = m.write_or_check_config_files


def write_or_check_config_files(cfg_dir, config, norm_arrays):
    """v034's, with the whitened channels in normalization_constants.npz and correct descriptions in config.json."""
    wc = list(whitened_channels())
    centre = centre_channels()
    extra = f"; centre value only (no patch) for {centre}" if centre else ""
    config = dict(config)
    config["whitening"] = dict(config["whitening"], whitened_channels=wc, construction=(
        "per input channel k: x~_k = W_k (x_k - xbar_k), W_k = Lambda_k^(-1/2) V_k^T from the covariance of its 9 "
        "normalised 3x3 patch values over random interior patches of the training blocks (pooled over the training "
        "runs; the cells of v034's fit_whitening); W_k = I, xbar_k = 0 for channels not in whitened_channels; fixed "
        "float64 layer" + extra))
    config["architecture"] = dict(config["architecture"], first_layer=(
        f"fixed float64 layer: 9 values per input channel, whitened for {wc}, the raw 3x3 patch for the others"
        + extra + "; then a 1x1 convolution"))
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
