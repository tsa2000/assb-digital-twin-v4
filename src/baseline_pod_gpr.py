"""Fair POD(24) + ARD Matern-3/2 GPR baseline (global and electrolyte-stratified)."""

import numpy as np
from joblib import Parallel, delayed
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel


def _fit_predict_mode(P_tr, coeff_col, P_te, n_restarts=1, seed=42):
    d = P_tr.shape[1]
    kernel = (
        ConstantKernel(1.0, (1e-3, 1e3))
        * Matern(length_scale=np.ones(d), length_scale_bounds=(1e-2, 1e2), nu=1.5)
        + WhiteKernel(noise_level=1e-4, noise_level_bounds=(1e-7, 1e-1))
    )
    gpr = GaussianProcessRegressor(
        kernel=kernel,
        normalize_y=True,
        n_restarts_optimizer=n_restarts,
        random_state=seed,
    )
    gpr.fit(P_tr, coeff_col)
    return gpr.predict(P_te)


def fit_predict_pod_ard_gpr(P_tr, Y_tr, P_te, n_modes=24, n_restarts=1, n_jobs=-1):
    """Global POD + ARD-GPR over all 5 normalized inputs."""
    n_tr, nx, ny = Y_tr.shape
    Y_flat = Y_tr.reshape(n_tr, -1)
    mean_vec = Y_flat.mean(axis=0)
    _, S, Vt = np.linalg.svd(Y_flat - mean_vec, full_matrices=False)
    r = min(n_modes, len(S))
    energy_pct = float(np.sum(S[:r] ** 2) / (np.sum(S ** 2) + 1e-12) * 100.0)
    modes = Vt[:r]
    coeffs = (Y_flat - mean_vec) @ modes.T

    cols = Parallel(n_jobs=n_jobs)(
        delayed(_fit_predict_mode)(P_tr, coeffs[:, m], P_te, n_restarts, 42 + m)
        for m in range(r)
    )
    c_pred = np.column_stack(cols)
    Y_pred = (mean_vec + c_pred @ modes).reshape(len(P_te), nx, ny)
    return Y_pred, energy_pct


def fit_predict_stratified_pod_ard_gpr(P_tr, Y_tr, P_te, el_col=3, n_modes=24, n_restarts=1, n_jobs=-1):
    """Electrolyte-stratified POD + ARD-GPR (fits LPSC and LLZO independently on 4 continuous inputs)."""
    n_te = len(P_te)
    nx, ny = Y_tr.shape[1], Y_tr.shape[2]
    Y_pred = np.zeros((n_te, nx, ny), dtype=np.float64)
    feat_cols = [j for j in range(P_tr.shape[1]) if j != el_col]

    for el_val in [0.0, 1.0]:
        tr_mask = np.isclose(P_tr[:, el_col], el_val)
        te_mask = np.isclose(P_te[:, el_col], el_val)
        if not np.any(te_mask):
            continue
        sub_pred, _ = fit_predict_pod_ard_gpr(
            P_tr[tr_mask][:, feat_cols],
            Y_tr[tr_mask],
            P_te[te_mask][:, feat_cols],
            n_modes=n_modes,
            n_restarts=n_restarts,
            n_jobs=n_jobs,
        )
        Y_pred[te_mask] = sub_pred
    return Y_pred
