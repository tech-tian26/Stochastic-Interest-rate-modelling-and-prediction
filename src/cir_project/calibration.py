from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import ncx2

from .data import MATURITY_YEARS
from .model import CIRParams, EPS, reconstruct_yield_curve, transition_moments


def _valid_params(x) -> CIRParams | None:
    kappa, theta, sigma = np.asarray(x, dtype=float)
    if kappa <= 0 or theta <= 0 or sigma <= 0:
        return None
    if not np.all(np.isfinite(x)):
        return None
    return CIRParams(kappa, theta, sigma)


def calibrate_ols(short_rate: pd.Series, dt: float = 1 / 252) -> CIRParams:
    """OLS calibration from the Euler approximation dr=kappa(theta-r)dt+sigma sqrt(r)dW."""

    r = short_rate.dropna().to_numpy(dtype=float)
    x = r[:-1]
    y = np.diff(r) / dt
    design = np.column_stack([np.ones_like(x), x])
    alpha, beta = np.linalg.lstsq(design, y, rcond=None)[0]
    kappa = max(-beta, 1e-6)
    theta = max(alpha / kappa, 1e-6)
    residual = y - (alpha + beta * x)
    sigma = np.sqrt(np.mean((residual * dt) ** 2 / np.maximum(x * dt, EPS)))
    return CIRParams(float(kappa), float(theta), float(max(sigma, 1e-6)))


def cir_transition_loglik(params: CIRParams, r: np.ndarray, dt: float) -> float:
    kappa, theta, sigma = params.kappa, params.theta, params.sigma
    r0 = np.maximum(r[:-1], EPS)
    r1 = np.maximum(r[1:], EPS)
    exp_kdt = np.exp(-kappa * dt)
    c = sigma**2 * (1.0 - exp_kdt) / (4.0 * kappa)
    df = 4.0 * kappa * theta / np.maximum(sigma**2, EPS)
    nc = 4.0 * kappa * exp_kdt * r0 / np.maximum(sigma**2 * (1.0 - exp_kdt), EPS)
    density = ncx2.pdf(r1 / np.maximum(c, EPS), df, nc) / np.maximum(c, EPS)
    return float(np.sum(np.log(np.maximum(density, EPS))))


def calibrate_mle(short_rate: pd.Series, dt: float = 1 / 252, start: CIRParams | None = None) -> CIRParams:
    r = short_rate.dropna().to_numpy(dtype=float)
    if start is None:
        start = calibrate_ols(short_rate, dt)

    def objective(x):
        params = _valid_params(x)
        if params is None:
            return 1e12
        return -cir_transition_loglik(params, r, dt)

    result = minimize(
        objective,
        x0=np.array([start.kappa, start.theta, start.sigma]),
        method="Nelder-Mead",
        options={"maxiter": 4000, "xatol": 1e-9, "fatol": 1e-9},
    )
    if not result.success:
        result = minimize(
            objective,
            x0=np.array([start.kappa, start.theta, start.sigma]),
            bounds=[(1e-5, 20.0), (1e-5, 0.50), (1e-5, 2.0)],
            method="L-BFGS-B",
        )
    params = _valid_params(result.x)
    return params if params is not None else start


def calibrate_gmm(short_rate: pd.Series, dt: float = 1 / 252, start: CIRParams | None = None) -> CIRParams:
    r = short_rate.dropna().to_numpy(dtype=float)
    x = r[:-1]
    y = r[1:]
    if start is None:
        start = calibrate_ols(short_rate, dt)

    def moments(x_params):
        params = _valid_params(x_params)
        if params is None:
            return np.ones(4) * 1e6
        mean, var = transition_moments(params, x, dt)
        resid = y - mean
        instruments = np.column_stack([np.ones_like(x), x])
        m1 = np.mean(instruments * resid[:, None], axis=0)
        m2 = np.mean(instruments * (resid**2 - var)[:, None], axis=0)
        return np.r_[m1, m2]

    def objective(x_params):
        m = moments(x_params)
        scale = np.array([0.01, 0.0005, 0.0001, 0.00001])
        return float(np.sum((m / scale) ** 2))

    result = minimize(
        objective,
        np.array([start.kappa, start.theta, start.sigma]),
        bounds=[(1e-5, 20.0), (1e-5, 0.50), (1e-5, 2.0)],
        method="L-BFGS-B",
    )
    params = _valid_params(result.x)
    return params if params is not None else start


def calibrate_cross_sectional_risk_neutral(
    train_curve: pd.DataFrame,
    short_col: str = "3M",
    maturities: list[str] | None = None,
    start: CIRParams | None = None,
) -> CIRParams:
    """Fit risk-neutral CIR parameters to training yield curves using only 3M as state."""

    if maturities is None:
        maturities = [c for c in train_curve.columns if c != short_col]
    taus = np.array([MATURITY_YEARS[c] for c in maturities], dtype=float)
    r = train_curve[short_col].to_numpy(dtype=float)
    actual = train_curve[maturities].to_numpy(dtype=float)
    if start is None:
        start = calibrate_mle(train_curve[short_col])

    weights = 1.0 / np.sqrt(taus)

    def objective(x):
        params = _valid_params(x)
        if params is None:
            return 1e12
        pred = reconstruct_yield_curve(r, taus, params)
        residual = (pred - actual) * weights
        return float(np.mean(residual**2))

    result = minimize(
        objective,
        np.array([start.kappa, start.theta, start.sigma]),
        bounds=[(1e-5, 20.0), (1e-5, 0.50), (1e-5, 2.0)],
        method="L-BFGS-B",
    )
    params = _valid_params(result.x)
    return params if params is not None else start


def calibration_summary(params_by_method: dict[str, CIRParams]) -> pd.DataFrame:
    rows = []
    for method, p in params_by_method.items():
        rows.append(
            {
                "method": method,
                "kappa": p.kappa,
                "theta": p.theta,
                "sigma": p.sigma,
                "feller_margin": p.feller_margin(),
                "feller_ok": p.satisfies_feller(),
            }
        )
    return pd.DataFrame(rows)

