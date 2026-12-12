# ============================================================
# v041 - v040 with log10 Ra as a fourth input (agreed with the user 2026-12-12; changelog.txt): the whole source term
# Q = Q_d + Q_c from (b, q, q_s, log10 Ra), raw and with whitened 3 x 3 patches. Q_d = kappa Lap b needs
# kappa = (Ra Pr)^(-1/2) (Pr = 1; Vallis, Parker & Tobias 2019), which v040 did not give the network (v038: b -> Q_d
# without Ra, best validation loss 4.6e-2 to 4.8e-2, against 8.2e-4 for v034 Q_d_a with log10 Ra; changelog
# 2026-12-02). With it, v041 Q_wb (b*, q, q_s, log10 Ra) and v035 Q_a (b*, s, log10 Ra) differ only in q, q_s given
# instead of s = q - q_s; v040 against v041 isolates the Ra input.
#   Q_raw   : b,  q,  q_s,  log10 Ra -> Q   no whitening; trainable 3 x 3 convolution over the four channels (v034)
#   Q_wb    : b*, q,  q_s,  log10 Ra -> Q   b patch whitened
#   Q_wbq   : b*, q*, q_s,  log10 Ra -> Q   b and q patches whitened, each with its own transform
#   Q_wbqqs : b*, q*, q_s*, log10 Ra -> Q   b, q and q_s patches whitened, each with its own transform
# (* = whitened 3 x 3 patch, x~_k = W_k (x_k - xbar_k), W_k = Lambda_k^(-1/2) V_k^T; Kessy, Lewin & Strimmer 2018.)
# log10 Ra is z-scored over the training frames and constant over a run (v034). In the whitened configurations it
# enters the fixed first layer as its centre value only: added to v039's CENTRE_CHANNELS, as z in v039 Q_c_wbqz (its
# 3 x 3 patch is 9 equal values, so the patch covariance is singular). Trainable parameters 28 x 32 + 32 + 6337 = 7265.
# In Q_raw the 3 x 3 convolution sees the constant map, so its 9 weights per filter act only through their sum:
# 3 x 3 x 4 x 32 + 32 + 6337 = 7521 trainable parameters, 256 of them redundant (the same function class as a centre
# value).
#
# Imports "v040 stencil CNN.py" (which imports v039 and v034) and changes only VERSION "v041", OUT_DIR
# simulations_v2/v041, the inputs of every configuration (log10_Ra appended) and v039's CENTRE_CHANNELS (log10_Ra
# added). Everything else is v040's (q_s derived from b; configuration names and whitened channels; config writer),
# v039's (per-channel whitening on v034's whitening cells, so the b, q, q_s transforms equal v040's) and v034's (data,
# split, loss, schedule, model selection, outputs).
# Usage : python "v041 stencil CNN.py" <config> [seed ...]   (configs above; seeds from 42, 43, 44)
# Output: simulations_v2/v041/<config>/ (as v034).
# ============================================================
import importlib.util
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
v40 = sys.modules.get("v040")
if v40 is None:
    _spec = importlib.util.spec_from_file_location("v040", SCRIPT_DIR / "v040 stencil CNN.py")
    v40 = importlib.util.module_from_spec(_spec)
    sys.modules["v040"] = v40
    _spec.loader.exec_module(v40)
v39, m = v40.v39, v40.m
if getattr(m, "_modified_by", None) != "v040":
    raise RuntimeError("the v034 module in this process was already modified by another wrapper; import one only")
m._modified_by = "v041"

INPUTS = tuple(v40.INPUTS) + ("log10_Ra",)
m.VERSION = "v041"
m.OUT_DIR = SCRIPT_DIR / "v041"
m.CONFIGS = {name: {"inputs": INPUTS, "target": "Q"} for name in m.CONFIGS}
v39.CENTRE_CHANNELS = tuple(v39.CENTRE_CHANNELS) + ("log10_Ra",)
m.select_config("Q_raw")


def main(argv=None):
    m.main(sys.argv[1:] if argv is None else argv)


if __name__ == "__main__":
    main()
