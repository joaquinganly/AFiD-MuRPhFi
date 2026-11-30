"""Tests for simulations_v2/coarse_grain.py.  Run:  python simulations_v2/tests/test_coarse_grain.py
1. The frame blocks, stride and run lists equal those of "v034 stencil CNN.py" (306 frames per run).
2. r = 1: the filter is the identity, so every closure term and subgrid flux is 0.
3. Fields constant in y: the filter changes nothing, so the closure terms are 0 to round-off.
4. Random b, q and a discretely divergence-free velocity (from a streamfunction on the cell corners), r = 2, 4, 8:
   Pi_adv equals -div(tau) (direct definition vs subgrid-flux form), the coarse velocity is divergence-free
   (W D_h = D_H), the box sums of Pi_adv and Pi_diff vanish, and W F_h = F_H + Pi.
5. A y-Fourier mode of b, theta = 2 pi n / ny: Pi_diff = kappa (lambda_h - lambda_H) (b_bar - <b>_y), with the
   eigenvalues of the three-point stencils lambda_h = -(4/dy^2) sin^2(theta/2), lambda_H = -(4/(r dy)^2) sin^2(r theta/2).
6. Condensation, b constant in y and s = q - q_s = a (-1)^j: half of the fine cells condense, the coarse cell is
   exactly at saturation (s_hat = 0), so Pi_cond = (gamma/tau) a/2.
7. process() end to end on a synthetic run folder (movie with non-zero w on the walls): keys, shapes, float32 values
   against coarse_frame, profiles, provenance, report(), refusal to overwrite.
8. A NaN in one frame of the movie stops the run before anything is written.
9. b constant in y with a y-varying divergence-free flow: Pi_adv = Pi_diff = 0 in exact arithmetic while the fluxes
   are O(1) (the quiet frames of the 2026-11-30 run); the checks, divided by the operand sizes, stay at round-off."""
import ast
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import coarse_grain as cg  # noqa: E402
import postprocess as pp  # noqa: E402

H = {"alpha": 3.0, "beta": 2.0, "gamma": 2.0, "tau": 0.1}
KAPPA = 1e-3
PI_KEYS = ("Pi_adv", "Pi_diff", "Pi_cond", "tau_z", "tau_y")


def grid(nz, ny, ly=2.0):
    dz, dy = 1.0 / nz, ly / ny
    return ((np.arange(nz) + 0.5) * dz)[:, None], dz, dy


def random_flow(rng, nz, ny, zc, dz, dy):
    """b, q random (q - q_s of both signs); w_edge, v from psi on the cell corners (psi = 0 on the walls):
    w_{k,j} = (psi_{k,j+1} - psi_{k,j})/dy, v_{i,j} = -(psi_{i+1,j} - psi_{i,j})/dz, so D_h = 0 and w = 0 on walls."""
    b = rng.uniform(0.0, 1.0, (nz, ny))
    q = pp.saturation(b, zc, H["alpha"], H["beta"]) * (1.0 + rng.normal(0.0, 0.2, (nz, ny)))
    psi = rng.normal(size=(nz + 1, ny))
    psi[0] = psi[-1] = 0.0
    return b, q, (np.roll(psi, -1, axis=1) - psi) / dy, -(psi[1:] - psi[:-1]) / dz


def amax(x):
    return float(np.max(np.abs(x)))


def test_constants_match_v034():
    names = ("TRAIN_FRAMES", "VAL_FRAMES", "STRIDE", "TRAIN_RUNS", "TEST_RUNS")
    vals = {}
    for node in ast.parse((HERE / "v034 stencil CNN.py").read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id in names:
            vals[node.targets[0].id] = ast.literal_eval(node.value)
    assert set(vals) == set(names), sorted(vals)
    assert tuple(vals["TRAIN_FRAMES"]) == cg.TRAIN_FRAMES and tuple(vals["VAL_FRAMES"]) == cg.VAL_FRAMES
    assert vals["STRIDE"] == cg.STRIDE
    assert list(vals["TRAIN_RUNS"]) == cg.TRAIN_RUNS and list(vals["TEST_RUNS"]) == cg.TEST_RUNS
    fr = cg.frame_list()
    assert len(fr) == 306 and fr[0] == 25 and fr[241] == 748 and fr[242] == 811 and fr[-1] == 1000


def test_r1_is_identity():
    rng = np.random.default_rng(1)
    nz, ny = 16, 64
    zc, dz, dy = grid(nz, ny)
    b, q, w, v = random_flow(rng, nz, ny, zc, dz, dy)
    c, WF, chk = cg.coarse_frame(b, q, w, v, zc, dz, dy, KAPPA, H, 1)
    for key in ("Pi_adv", "Pi_diff", "tau_z", "tau_y"):
        assert not np.any(c[key]), key
    assert amax(c["Pi_cond"]) <= 1e-14 * amax(c["cond_H"])
    for key, ref in (("b", b), ("q", q), ("w", w), ("v", v)):
        np.testing.assert_array_equal(c[key], ref)
    assert chk["chk_adv"] == chk["chk_sum_adv"] == chk["chk_sum_diff"] == 0.0 and chk["chk_div"] <= 1e-14


def test_y_constant_fields():
    rng = np.random.default_rng(2)
    nz, ny = 16, 64
    zc, dz, dy = grid(nz, ny)
    b = np.repeat(rng.uniform(0.0, 1.0, (nz, 1)), ny, axis=1)
    q = pp.saturation(b, zc, H["alpha"], H["beta"]) * np.repeat(1.0 + rng.normal(0.0, 0.2, (nz, 1)), ny, axis=1)
    wz = rng.normal(size=(nz + 1, 1))
    wz[0] = wz[-1] = 0.0
    w, v = np.repeat(wz, ny, axis=1), np.repeat(rng.normal(size=(nz, 1)), ny, axis=1)
    f = cg.fine_terms(b, q, w, v, zc, dz, dy, KAPPA, H)
    scale = max(amax(f[k]) for k in ("adv", "dif", "con", "Fz", "Fy"))
    for r in (2, 4, 8):
        c, _, _ = cg.coarse_frame(b, q, w, v, zc, dz, dy, KAPPA, H, r)
        for key in PI_KEYS:
            assert amax(c[key]) <= 1e-13 * scale, (r, key, amax(c[key]) / scale)


def test_random_flow_identities():
    rng = np.random.default_rng(3)
    nz, ny = 16, 64
    zc, dz, dy = grid(nz, ny)
    b, q, w, v = random_flow(rng, nz, ny, zc, dz, dy)
    assert amax(cg.divergence(w, v, dz, dy)) <= 1e-12 * amax((w[1:] - w[:-1]) / dz)
    f = cg.fine_terms(b, q, w, v, zc, dz, dy, KAPPA, H)
    for r in (2, 4, 8):
        c, WF, chk = cg.coarse_frame(b, q, w, v, zc, dz, dy, KAPPA, H, r)
        assert max(chk.values()) <= 1e-12, (r, chk)
        D_H = cg.divergence(c["w"], c["v"], dz, r * dy)
        assert amax(D_H) <= 1e-12 * amax((w[1:] - w[:-1]) / dz), r
        F_H = c["adv_H"] + c["diff_H"] + c["cond_H"]
        assert amax(WF - (F_H + c["Pi_adv"] + c["Pi_diff"] + c["Pi_cond"])) <= 1e-12 * amax(WF), r
        assert amax(c["tau_z"][[0, -1]]) == 0.0                   # no subgrid flux through the walls
        for key, fk in (("Pi_adv", "adv"), ("Pi_diff", "dif"), ("Pi_cond", "con")):   # not vacuous: closure O(1)
            assert amax(c[key]) > 1e-2 * amax(cg.box(f[fk], r)), (r, key)


def test_fourier_mode_diffusion():
    nz, ny, n, r = 8, 64, 3, 8
    zc, dz, dy = grid(nz, ny)
    theta = 2 * np.pi * n / ny
    cz = np.linspace(0.1, 0.9, nz)[:, None]
    b = cz + 0.3 * np.sin(theta * np.arange(ny) + 0.4)[None, :]
    zero = np.zeros((nz, ny))
    c, _, _ = cg.coarse_frame(b, zero, np.zeros((nz + 1, ny)), zero, zc, dz, dy, KAPPA, H, r)
    lam_h = -4.0 / dy ** 2 * np.sin(theta / 2) ** 2
    lam_H = -4.0 / (r * dy) ** 2 * np.sin(r * theta / 2) ** 2
    expect = KAPPA * (lam_h - lam_H) * (cg.box(b, r) - cz)
    assert amax(c["Pi_diff"] - expect) <= 1e-10 * amax(expect), amax(c["Pi_diff"] - expect) / amax(expect)
    assert amax(c["Pi_adv"]) == 0.0


def test_condensation_half_saturated():
    nz, ny, r, a = 8, 32, 4, 0.05
    zc, dz, dy = grid(nz, ny)
    b = np.repeat(np.linspace(0.1, 0.9, nz)[:, None], ny, axis=1)
    q = pp.saturation(b, zc, H["alpha"], H["beta"]) + a * (-1.0) ** np.arange(ny)[None, :]
    zero = np.zeros((nz, ny))
    c, _, _ = cg.coarse_frame(b, q, np.zeros((nz + 1, ny)), zero, zc, dz, dy, KAPPA, H, r)
    expect = H["gamma"] / H["tau"] * a / 2
    assert amax(c["s_hat"]) <= 1e-12 and amax(c["Pi_cond"] - expect) <= 1e-12 * expect


def test_checks_when_pi_vanishes():
    rng = np.random.default_rng(6)
    nz, ny = 16, 64
    zc, dz, dy = grid(nz, ny)
    _, q, w, v = random_flow(rng, nz, ny, zc, dz, dy)
    b = np.repeat(rng.uniform(0.0, 1.0, (nz, 1)), ny, axis=1)
    f = cg.fine_terms(b, q, w, v, zc, dz, dy, KAPPA, H)
    for r in (2, 4, 8):
        c, _, chk = cg.coarse_frame(b, q, w, v, zc, dz, dy, KAPPA, H, r)
        assert amax(c["Pi_adv"]) <= 1e-13 * f["flux_scale"] and amax(c["Pi_diff"]) <= 1e-13 * amax(f["dif"]), r
        assert max(chk.values()) <= 1e-12, (r, chk)


def make_run(root, label, nz, ny, ly, nt, rng):
    """A synthetic run folder (format as in test_postprocess.py); returns the fine fields per frame (walls zeroed),
    the grid and the largest |w| written on the walls."""
    run = root / label
    (run / "outputdir" / "flowmov").mkdir(parents=True)
    (run / "bou.in").write_text(f"NXM NYM NZM NSST\n{nz} {ny} 1 3\nALX3 YLEN ZLEN\n1.0 {ly} 0.1\n"
                                "RAYT PRAT\n1e6 1.0\nTOUT TFRAME SAVE_3D\n1.0 1.0 6000.0\n")
    (run / "humid.in").write_text("alpha (a)\n3.0\n\nbeta (b)\n2.0\n\ngamma (g)\n2.0\n\ntau (t)\n0.1\n\n"
                                  "Diffusive scale for tau? (.true. / .false.)\n.false.\n")
    xc = np.linspace(0.0, 1.0, nz + 1)
    zc = (0.5 * (xc[1:] + xc[:-1]))[:, None]
    with h5py.File(run / "outputdir" / "cordin_info.h5", "w") as f:
        f["xc"], f["xm"], f["ym"] = xc, zc[:, 0], (np.arange(ny) + 0.5) * ly / ny
    fine, w_wall = [], 0.0
    with h5py.File(run / "outputdir" / "flowmov" / "movie_zcut.h5", "w") as f:
        for n in range(nt):
            b, q, w, v = random_flow(rng, nz, ny, zc, 1.0 / nz, ly / ny)
            w_file = w.copy()
            w_file[[0, -1]] = rng.normal(0.0, 0.1, (2, ny))          # the script must set these to 0
            w_wall = max(w_wall, amax(w_file[[0, -1]]))
            for var, x in (("temp", b), ("qhum", q), ("vx", w_file), ("vy", v)):
                f[f"{var}/{n:05d}"] = x.T                            # movie arrays are (ny, nz)
            fine.append((b, q, w, v))
    return fine, (zc, 1.0 / nz, ly / ny), w_wall


def test_process_end_to_end(tmp):
    nz, ny, ly, label, frames, ratios = 8, 32, 2.0, "Ra_1e6_Pr_1", [0, 2, 3], (2, 4)
    fine, (zc, dz, dy), w_wall = make_run(tmp / "runs", label, nz, ny, ly, 4, np.random.default_rng(4))
    out_root = tmp / "coarse"
    stats = cg.process(label, runs_dir=tmp / "runs", out_root=out_root, ratios=ratios, frames=frames)
    out = out_root / label
    scalars = {"frames", "z", "r", "dz", "dy_coarse", "ra", "pr", "kappa", "alpha", "beta", "gamma", "tau", "w_wall",
               "sum_Pi_cond", "sum_W_cond", "b_min", "div_fine", *cg.CHECKS,
               *(f"prof_{t}" for t in cg.PROFILE_TERMS), *(f"rms_{t}" for t in cg.PROFILE_TERMS)}
    for r in ratios:
        N = ny // r
        with np.load(out / f"coarse_r{r}.npz") as d:
            assert set(d.files) == set(cg.FIELD_KEYS) | scalars, sorted(set(d.files) ^ (set(cg.FIELD_KEYS) | scalars))
            prof = {t: np.zeros(nz) for t in ("Pi_adv", "Pi_cond", "WF")}
            for m, fr in enumerate(frames):
                c, WF, _ = cg.coarse_frame(*fine[fr], zc, dz, dy, KAPPA, H, r)
                for key in cg.FIELD_KEYS:
                    rows = nz + 1 if key in cg.FACE_KEYS else nz
                    assert d[key].dtype == np.float32 and d[key].shape == (len(frames), rows, N), key
                    np.testing.assert_array_equal(d[key][m], c[key].astype(np.float32))
                for t, x in (("Pi_adv", c["Pi_adv"]), ("Pi_cond", c["Pi_cond"]), ("WF", WF)):
                    prof[t] += np.sum(x * x, axis=1)
            for t in prof:
                np.testing.assert_allclose(d[f"prof_{t}"], np.sqrt(prof[t] / (len(frames) * N)), rtol=1e-12)
            np.testing.assert_array_equal(d["frames"], frames)
            assert float(d["r"]) == r and float(d["kappa"]) == KAPPA and float(d["dy_coarse"]) == r * dy
            assert float(d["w_wall"]) == w_wall and float(d["div_fine"]) <= 1e-12
            assert max(float(d[k]) for k in cg.CHECKS) <= 1e-12
            assert float(d["rms_Pi_adv"]) == stats[r]["rms_Pi_adv"]
    text = (out / "coarse.txt").read_text()
    assert "max |w| on the wall faces" in text and not list(out.glob("*.partial"))
    cg.report(out_root)                                     # summary table and profile figure
    rep = out_root / "report"
    assert label in (rep / "summary.txt").read_text() and (rep / "coarse_profiles.png").stat().st_size > 0
    try:
        cg.report(out_root)
    except SystemExit:
        pass
    else:
        raise AssertionError("existing report was not refused")
    assert cg.process(label, runs_dir=tmp / "runs", out_root=out_root, ratios=ratios, frames=frames) is None
    (out / "coarse.txt").unlink()                           # incomplete: refused, not overwritten
    try:
        cg.process(label, runs_dir=tmp / "runs", out_root=out_root, ratios=ratios, frames=frames)
    except FileExistsError:
        pass
    else:
        raise AssertionError("incomplete output was not refused")


def test_process_rejects_nan(tmp):
    label = "Ra_1e6_Pr_1"
    make_run(tmp / "runs", label, 8, 32, 2.0, 2, np.random.default_rng(5))
    with h5py.File(tmp / "runs" / label / "outputdir" / "flowmov" / "movie_zcut.h5", "r+") as f:
        a = f["vy/00001"][()]
        a[3, 2] = np.nan
        f["vy/00001"][...] = a
    try:
        cg.process(label, runs_dir=tmp / "runs", out_root=tmp / "coarse", ratios=(2,), frames=[0, 1])
    except ValueError as e:
        assert "non-finite" in str(e), e
    else:
        raise AssertionError("a frame with NaN was not refused")
    assert not (tmp / "coarse").exists()


if __name__ == "__main__":
    tests = [test_constants_match_v034, test_r1_is_identity, test_y_constant_fields, test_random_flow_identities,
             test_fourier_mode_diffusion, test_condensation_half_saturated, test_checks_when_pi_vanishes,
             lambda: test_process_end_to_end(Path(tempfile.mkdtemp())),
             lambda: test_process_rejects_nan(Path(tempfile.mkdtemp()))]
    names = ["test_constants_match_v034", "test_r1_is_identity", "test_y_constant_fields",
             "test_random_flow_identities", "test_fourier_mode_diffusion", "test_condensation_half_saturated",
             "test_checks_when_pi_vanishes", "test_process_end_to_end", "test_process_rejects_nan"]
    failed = 0
    for name, fn in zip(names, tests):
        try:
            fn()
            print(f"PASS {name}", flush=True)
        except Exception as e:
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}", flush=True)
    sys.exit(1 if failed else 0)
