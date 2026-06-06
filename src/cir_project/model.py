from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import ncx2


EPS = 1e-12


@dataclass(frozen=True)
class CIRParams:
    """Physical or risk-neutral CIR parameters."""

    kappa: float
    theta: float
    sigma: float

    def feller_margin(self) -> float:
        return 2.0 * self.kappa * self.theta - self.sigma**2

    def satisfies_feller(self) -> bool:
        return self.feller_margin() >= 0.0


def _as_array(x):
    return np.asarray(x, dtype=float)


def cir_ab(params: CIRParams, tau):
    """Return CIR zero-coupon bond A(tau), B(tau)."""

    tau = _as_array(tau)
    kappa, theta, sigma = params.kappa, params.theta, params.sigma
    gamma = np.sqrt(kappa**2 + 2.0 * sigma**2)
    exp_gt = np.exp(gamma * tau)
    denominator = (gamma + kappa) * (exp_gt - 1.0) + 2.0 * gamma
    b_tau = 2.0 * (exp_gt - 1.0) / np.maximum(denominator, EPS)
    a_base = 2.0 * gamma * np.exp((kappa + gamma) * tau / 2.0) / np.maximum(denominator, EPS)
    a_tau = a_base ** (2.0 * kappa * theta / np.maximum(sigma**2, EPS))
    return a_tau, b_tau


def cir_bond_price(r_t, tau, params: CIRParams):
    """CIR zero-coupon price P(t,T)=A(tau) exp(-B(tau) r_t)."""

    r_t = _as_array(r_t)
    tau = _as_array(tau)
    a_tau, b_tau = cir_ab(params, tau)
    return a_tau * np.exp(-np.outer(r_t, b_tau)) if r_t.ndim == 1 else a_tau * np.exp(-b_tau * r_t)


def cir_yield(r_t, tau, params: CIRParams):
    """Continuously compounded CIR yield y(t,T)=-log(P(t,T))/tau."""

    tau = _as_array(tau)
    price = np.maximum(cir_bond_price(r_t, tau, params), EPS)
    return -np.log(price) / np.maximum(tau, EPS)


def reconstruct_yield_curve(short_rates, maturities, params: CIRParams):
    """Reconstruct all maturities from short-rate proxy and CIR parameters only."""

    short_rates = np.maximum(_as_array(short_rates), EPS)
    maturities = _as_array(maturities)
    return cir_yield(short_rates, maturities, params)


def simulate_euler(params: CIRParams, r0: float, dt: float, n_steps: int, n_paths: int, seed: int | None = None):
    rng = np.random.default_rng(seed)
    paths = np.empty((n_steps + 1, n_paths), dtype=float)
    paths[0] = r0
    shocks = rng.standard_normal((n_steps, n_paths))
    for i in range(n_steps):
        r = paths[i]
        drift = params.kappa * (params.theta - r) * dt
        diffusion = params.sigma * np.sqrt(np.maximum(r, 0.0)) * np.sqrt(dt) * shocks[i]
        paths[i + 1] = r + drift + diffusion
    return paths


def simulate_full_truncation(params: CIRParams, r0: float, dt: float, n_steps: int, n_paths: int, seed: int | None = None):
    rng = np.random.default_rng(seed)
    paths = np.empty((n_steps + 1, n_paths), dtype=float)
    paths[0] = max(r0, EPS)
    shocks = rng.standard_normal((n_steps, n_paths))
    for i in range(n_steps):
        r_pos = np.maximum(paths[i], 0.0)
        drift = params.kappa * (params.theta - r_pos) * dt
        diffusion = params.sigma * np.sqrt(r_pos) * np.sqrt(dt) * shocks[i]
        paths[i + 1] = np.maximum(paths[i] + drift + diffusion, EPS)
    return paths


def simulate_exact(params: CIRParams, r0: float, dt: float, n_steps: int, n_paths: int, seed: int | None = None):
    """Exact CIR transition simulation using the non-central chi-square law."""

    rng = np.random.default_rng(seed)
    paths = np.empty((n_steps + 1, n_paths), dtype=float)
    paths[0] = max(r0, EPS)
    kappa, theta, sigma = params.kappa, params.theta, params.sigma
    exp_kdt = np.exp(-kappa * dt)
    c = sigma**2 * (1.0 - exp_kdt) / (4.0 * kappa)
    df = 4.0 * kappa * theta / np.maximum(sigma**2, EPS)
    for i in range(n_steps):
        nc = 4.0 * kappa * exp_kdt * paths[i] / np.maximum(sigma**2 * (1.0 - exp_kdt), EPS)
        paths[i + 1] = c * rng.noncentral_chisquare(df, nc, size=n_paths)
    return paths


def transition_moments(params: CIRParams, r_t, dt: float):
    r_t = np.maximum(_as_array(r_t), EPS)
    kappa, theta, sigma = params.kappa, params.theta, params.sigma
    exp_kdt = np.exp(-kappa * dt)
    mean = theta + (r_t - theta) * exp_kdt
    variance = (
        r_t * sigma**2 * exp_kdt * (1.0 - exp_kdt) / kappa
        + theta * sigma**2 * (1.0 - exp_kdt) ** 2 / (2.0 * kappa)
    )
    return mean, np.maximum(variance, EPS)

