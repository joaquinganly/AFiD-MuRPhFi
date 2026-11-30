"""Closed-form (Taylor-expansion) references for the closure terms of coarse_grain.py, computed from coarse fields only
(Steps 2b and 2c; agreed with the user 2026-11-30; changelog.txt). [math]

Box filter over r fine columns: the fine-cell centres sit at offsets eta_m = (m - (r - 1)/2) dy, m = 0 .. r - 1, from
the coarse-cell centre; their variance is sigma2 = (r^2 - 1) dy^2 / 12 (variance of r equally spaced points).

Subgrid vertical flux on z-face k (coarse_grain.py tau_z):
  tau^z = W(w b^f) - w_bar W(b^f) = cov_j(w, b^f) over the r columns,  b^f = (b_{k-1} + b_k)/2
  (exact, because W(b^f) = (b_bar_{k-1} + b_bar_k)/2). With f(y_J + eta) = f + f' eta + O(eta^2),
  cov(w, b^f) = sigma2 w' b^f' + O(eta^4): the gradient model, the leading term of the Taylor expansion (equation
  discovery on filtered DNS recovers it: Jakhar et al. 2024, JAMES 16, e2023MS003874). Closed form:
  tau^z_GM = sigma2 D_y(w_bar) D_y(b_bar^f),   D_y f_J = (f_{J+1} - f_{J-1}) / (2 r dy).
Subgrid horizontal flux on coarse y-face J (fine face rJ; v is not averaged; coarse_grain.py tau_y):
  tau^y = v_{rJ} [ (b_{rJ-1} + b_{rJ})/2 - (b_bar_{J-1} + b_bar_J)/2 ].
  Taylor about the face position y_f: (b_{rJ-1} + b_{rJ})/2 = b + b'' dy^2/8 + ...; the fine centres averaged into
  b_bar_{J-1}, b_bar_J have offsets from y_f with mean -r dy/2, +r dy/2 and variance sigma2, so
  (b_bar_{J-1} + b_bar_J)/2 = b + (b''/2)(sigma2 + r^2 dy^2/4) + ...; the difference is -(r^2 - 1) dy^2 b''/6:
  tau^y_GM = -2 sigma2 v^H_J D_yy(b_bar)_J,   D_yy(b_bar)_J = (b_bar_{J+1} - b_bar_J - b_bar_{J-1} + b_bar_{J-2}) / (2 (r dy)^2)
  (the mean of the coarse second differences at J - 1 and J, i.e. centred on the face).
  Pi_adv_GM = -[(tau^z_{k+1} - tau^z_k)/dz + (tau^y_{J+1} - tau^y_J)/(r dy)]   (the divergence of coarse_grain.py).
Diffusion: for a y-Fourier mode exp(i k y), k = theta/dy, Pi_diff/kappa = (lambda_h - lambda_H) b_bar' exactly, with
  lambda_h = -(4/dy^2) sin^2(theta/2), lambda_H = -(4/(r dy)^2) sin^2(r theta/2) (three-point stencils); expanding,
  lambda_h - lambda_H = -sigma2 k^4 + O(k^6), so
  Pi_diff_T / kappa = -sigma2 D_y^4(b_bar),   D_y^4 b_J = (b_{J+2} - 4 b_{J+1} + 6 b_J - 4 b_{J-1} + b_{J-2}) / (r dy)^4
  (a hyperdiffusion: it damps the short coarse modes that the coarse Laplacian under-damps).
Arrays: (..., rows, N), N = ny / r columns, y periodic (last axis), z the second-to-last axis; float64.
"""
import numpy as np


def sigma2(r, dy):
    return (r * r - 1) * dy * dy / 12.0


def _d_y(f, r, dy):
    return (np.roll(f, -1, axis=-1) - np.roll(f, 1, axis=-1)) / (2.0 * r * dy)


def tau_z_gradient(w_bar, b_bar, r, dy):
    """w_bar on the z-faces (..., nz + 1, N), zero on the walls; b_bar (..., nz, N)."""
    pad = [(0, 0)] * (b_bar.ndim - 2) + [(1, 1), (0, 0)]
    bp = np.pad(b_bar, pad)
    bf = 0.5 * (bp[..., :-1, :] + bp[..., 1:, :])
    return sigma2(r, dy) * _d_y(w_bar, r, dy) * _d_y(bf, r, dy)


def tau_y_gradient(v_h, b_bar, r, dy):
    """v_h on the coarse y-faces (face J between columns J - 1 and J), b_bar (..., nz, N)."""
    d2 = (np.roll(b_bar, -1, axis=-1) - b_bar - np.roll(b_bar, 1, axis=-1) + np.roll(b_bar, 2, axis=-1)) \
        / (2.0 * (r * dy) ** 2)
    return -2.0 * sigma2(r, dy) * v_h * d2


def pi_adv_gradient(w_bar, v_h, b_bar, r, dz, dy):
    tz, ty = tau_z_gradient(w_bar, b_bar, r, dy), tau_y_gradient(v_h, b_bar, r, dy)
    return -((tz[..., 1:, :] - tz[..., :-1, :]) / dz + (np.roll(ty, -1, axis=-1) - ty) / (r * dy))


def pi_diff_taylor(b_bar, r, dy):
    """Pi_diff / kappa."""
    d4 = (np.roll(b_bar, -2, axis=-1) - 4.0 * np.roll(b_bar, -1, axis=-1) + 6.0 * b_bar
          - 4.0 * np.roll(b_bar, 1, axis=-1) + np.roll(b_bar, 2, axis=-1)) / (r * dy) ** 4
    return -sigma2(r, dy) * d4
