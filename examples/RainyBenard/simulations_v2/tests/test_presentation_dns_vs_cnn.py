"""Test of diagnostics/presentation_dns_vs_cnn.py (TensorFlow on the CPU; plain script, no pytest).
The statistics, binning and the evaluation-frame check are copied unchanged from diagnostics/v034_dns_vs_cnn.py
and tested by tests/test_v034_dns_vs_cnn.py; the real run checks its errors against per_run_errors.csv.
Checked here: the names '(inputs) -> target'; the zoom window as y-intervals (wrap-around, exact cover of the
window's columns); the five-panel snapshot figure on synthetic fields (panel titles, two colour bars, no
configuration or version names in the titles); the profile filter.
Usage (from simulations_v2/): python tests/test_presentation_dns_vs_cnn.py diagnostics/presentation_dns_vs_cnn.py
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import importlib.util
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

script = Path(sys.argv[1]).resolve()
spec = importlib.util.spec_from_file_location("presentation_dns_vs_cnn", script)
dv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dv)
dv.load_stack("qc")
T = dv.T

# ---------- names ----------
assert dv.name_tex("Q_c_C4") == r"$(b,\,q-q_s)\to Q_c$", dv.name_tex("Q_c_C4")
assert dv.name_tex("Q_c_C1") == r"$(b,\,q,\,z)\to Q_c$", dv.name_tex("Q_c_C1")
assert dv.name_plain("Q_c_C4") == "(b, q - q_s) -> Q_c", dv.name_plain("Q_c_C4")
T.CONFIGS["_one"] = {"inputs": ("b",), "target": "Q_d"}
T.CONFIGS["_three"] = {"inputs": ("b", "log10_Ra", "Pr"), "target": "Q_d"}
assert dv.name_tex("_one") == r"$b\to Q_d$"
assert dv.name_tex("_three") == r"$(b,\,\log_{10}\mathrm{Ra},\,\mathrm{Pr})\to Q_d$"
assert all(dv.name_tex(n).endswith(r"\to Q_c$") for n in dv.FAMILIES["Q_c"])
assert set(dv.PROFILE_CONFIGS["Q_c"]) == {"Q_c_C2", "Q_c_C4"} and set(dv.PROFILE_CONFIGS["Q_c"]) <= set(dv.FAMILIES["Q_c"])
print("Names passed")

# ---------- zoom window as y-intervals ----------
T.NZ, T.NY = 8, 16
dv.ZOOM_W = 1.0                                   # ly = 2: 8 columns per unit length, nw = 8
assert len(dv.zoom_cols(1, 2.0)) == 8
assert dv.window_segments(1, 8, 2.0) == [(1.625, 2.0), (0.0, 0.625)], dv.window_segments(1, 8, 2.0)
assert dv.window_segments(8, 8, 2.0) == [(0.5, 1.5)]
assert dv.window_segments(4, 8, 2.0) == [(0.0, 1.0)]
assert dv.window_segments(12, 8, 2.0) == [(1.0, 2.0)]
for j0 in range(16):                               # the intervals cover exactly the window's columns
    centres = (dv.zoom_cols(j0, 2.0) + 0.5) * 2.0 / 16
    segs = dv.window_segments(j0, 8, 2.0)
    assert all(any(a < c < b for a, b in segs) for c in centres), (j0, segs)
    assert abs(sum(b - a for a, b in segs) - 1.0) < 1e-12, (j0, segs)
print("Zoom window passed")

# ---------- five-panel snapshot on synthetic fields ----------
rng = np.random.default_rng(3)
tmp = Path(tempfile.mkdtemp())
for fam, n in (("Q_c", "Q_c_C4"), ("Q_d", "_three")):
    dv.SNAP_CONFIG[fam] = n
    dns = rng.standard_normal((T.NZ, T.NY)).astype(np.float32)
    if fam == "Q_c":
        dns = np.maximum(dns, 0.0)
    r = {"meta": {"ly": 2.0}, "frames": {"t_star": 5, "t_quiet": 7}, "j0": {5: 1, 7: 9},
         "dns_snaps": {fam: {5: dns, 7: dns}},
         fam: {"cnn": {n: {dv.SNAP_SEED: {"snaps": {5: dns + 0.1, 7: dns - 0.1}}}}}}
    qs, qhs = dv.QSYM[fam]
    for which in ("t_star", "t_quiet"):
        p = tmp / f"{fam}_{which}.png"
        info = dv.plot_snapshots(r, "Ra_8.7e6_Pr_1", fam, which, p)
        assert p.stat().st_size > 0
        tt = info["titles"]
        assert len(tt) == 5 and info["n_cbar"] == 2, info
        assert tt[0].startswith(f"DNS: ${qs}$") and tt[2] == f"DNS: ${qs}$", tt
        assert tt[1].startswith(dv.name_tex(n)) and tt[3].startswith(dv.name_tex(n)), tt
        assert tt[4].startswith(f"${qhs}-{qs}$"), tt
        assert not re.search(r"v0\d\d|Q_c_C|Q_d_[ab]\b|RaPr|noRa|_three", " ".join(tt)), tt
shutil.rmtree(tmp)
print("Snapshot figure passed")
print("ALL PRESENTATION DNS-VS-CNN TESTS PASSED")
