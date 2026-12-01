# ============================================================
# v038 - two more Q_d configurations of the v034 whitened 3x3 stencil CNN (agreed with the user
#        2026-12-01; changelog.txt):
#   Q_d_noRa : b                  -> Q_d   no Ra information: can the network infer kappa = (Ra Pr)^(-1/2)
#                                          from the b field alone? Reference: the exact Laplacian times the
#                                          single constant c* that minimises the training loss ("v038 evaluate.py").
#   Q_d_RaPr : b, log10_Ra, Pr    -> Q_d   Pr = 1 in every run, so Pr is a constant input and carries no
#                                          information beyond v034 Q_d_a (b, log10_Ra -> Q_d); expected to match
#                                          Q_d_a within the spread of the seeds.
#
# Imports "v034 stencil CNN.py" and changes only the following; everything else (data, split, whitening of
# the 3 x 3 b patch, architecture, padding, z-scoring from the training frames, run weights sigma^2 / mean(y^2)
# so that the loss is the mean relative MSE over runs, Adam, learning rate held 50 epochs then
# ReduceLROnPlateau and EarlyStopping, seeds 42-44, model selection, output files) is v034's code, unchanged:
#   - VERSION "v038", OUT_DIR simulations_v2/v038, CONFIGS and WHITEN_CONFIGS as above;
#   - a new input channel "Pr" (source: bou.in of each run, like log10_Ra). It enters as its raw value, not
#     z-scored: over the training runs it is constant (standard deviation 0), and v034's _mean_std would
#     replace the zero standard deviation by 1 and subtract the mean, giving a channel that is 0 everywhere
#     and carries nothing. Raw, it is 1 everywhere: a constant input, which acts like a bias of the first
#     trainable layer. config.json records this under "raw_inputs".
# Usage : python "v038 stencil CNN.py" <config> [seed ...]   (configs Q_d_noRa, Q_d_RaPr; seeds from 42, 43, 44)
# Output: simulations_v2/v038/<config>/ (as v034: config, normalisation constants incl. the whitening,
#         summary; seed_<s>/ best model, history, loss plots).
# ============================================================
import importlib.util
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
m = sys.modules.get("v034")
if m is None:
    _spec = importlib.util.spec_from_file_location("v034", SCRIPT_DIR / "v034 stencil CNN.py")
    m = importlib.util.module_from_spec(_spec)
    sys.modules["v034"] = m
    _spec.loader.exec_module(m)
pp = m.pp
if getattr(m, "_modified_by", None):
    raise RuntimeError(f"the v034 module in this process was already modified by {m._modified_by}; "
                       f"import one wrapper only")
m._modified_by = "v038"

RAW_PARAMS = ("Pr",)          # parameter channels passed as their raw value (constant over the training runs)

m.VERSION = "v038"
m.OUT_DIR = SCRIPT_DIR / "v038"
m.CONFIGS = {
    "Q_d_noRa": {"inputs": ("b",),                    "target": "Q_d"},
    "Q_d_RaPr": {"inputs": ("b", "log10_Ra", "Pr"),   "target": "Q_d"},
}
m.WHITEN_CONFIGS = tuple(m.CONFIGS)
m.CHANNELS["Pr"] = {"source": "param", "wall": None}
m.select_config("Q_d_noRa")


def add_pr(run):
    """Adds the parameter channel "Pr" (from bou.in, already read by v034's load_run) to a run."""
    run["params"]["Pr"] = float(run["pr"])
    return run


_load_run = m.load_run


def load_run(label):
    """v034's load_run, with params["Pr"]."""
    return add_pr(_load_run(label))


_fit_input_norm = m.fit_input_norm


def fit_input_norm(runs):
    """v034's z-score constants, except (mean 0, std 1) for RAW_PARAMS: those channels keep their raw value."""
    norm = _fit_input_norm(runs)
    for c in RAW_PARAMS:
        if c in norm:
            norm[c] = (0.0, 1.0)
    return norm


_write_or_check = m.write_or_check_config_files


def write_or_check_config_files(cfg_dir, config, norm_arrays):
    """v034's, with a "raw_inputs" entry in config.json."""
    raw = {c: "raw value from bou.in (constant over the training runs, so its z-score is undefined); "
              "input_norm (0, 1)" for c in RAW_PARAMS if c in config["inputs"]}
    config = dict(config, raw_inputs=raw)
    return _write_or_check(cfg_dir, config, norm_arrays)


m.load_run = load_run
m.fit_input_norm = fit_input_norm
m.write_or_check_config_files = write_or_check_config_files


def main(argv=None):
    m.main(sys.argv[1:] if argv is None else argv)


if __name__ == "__main__":
    main()
