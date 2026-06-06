from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "CIR_Yield_Curve_Reconstruction.ipynb"


def md(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.strip().splitlines(True)}


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.strip().splitlines(True),
    }


cells = [
    md(
        r"""
# CIR Short-Rate Yield Curve Reconstruction from the 3M Rate

This notebook implements an end-to-end research workflow for the Cox-Ingersoll-Ross short-rate model. The modelling constraint is deliberately severe:

> During prediction, only the 3-month yield is observable. Every other maturity must be reconstructed from the CIR bond-pricing equations and calibrated parameters.

That restriction is important. It prevents the common but invalid shortcut of using the whole yield curve as input while claiming to forecast the curve from a one-factor short-rate model.
"""
    ),
    md(
        r"""
## 1. Project Architecture

The project is organized as a research notebook backed by reusable Python modules:

| Path | Purpose |
|---|---|
| `data/raw/yield_curve.csv` | Expected historical yield curve input |
| `src/cir_project/data.py` | Loading, canonicalization, cleaning, missing values, outliers, stationarity |
| `src/cir_project/model.py` | CIR parameters, bond pricing, yield formula, transition moments, simulations |
| `src/cir_project/calibration.py` | OLS, exact-transition MLE, GMM, and cross-sectional risk-neutral calibration |
| `src/cir_project/evaluation.py` | RMSE, MAE, R-squared, MAPE, bias, rolling error |
| `src/cir_project/extensions.py` | CIR++ deterministic-shift extension |
| `src/cir_project/visualization.py` | Research plots |
| `notebooks/CIR_Yield_Curve_Reconstruction.ipynb` | Main research artifact |

The notebook is the deliverable, but the mathematical and numerical functions live in modules so they can be tested, reused, and discussed in interviews without being trapped in notebook state.
"""
    ),
    md(
        r"""
## 2. Mathematical Workflow

The CIR short-rate process is

$$
dr_t = \kappa(\theta-r_t)\,dt + \sigma \sqrt{r_t}\,dW_t.
$$

The terms have distinct economic meanings:

- $r_t$ is the instantaneous short rate. In this project the observed 3M yield is used as its proxy.
- $\kappa>0$ is the speed of mean reversion. Larger $\kappa$ pulls rates back toward the long-run level faster.
- $\theta>0$ is the long-run mean under the chosen measure.
- $\sigma>0$ controls stochastic volatility.
- $\sqrt{r_t}$ makes volatility state-dependent: rate volatility falls as rates approach zero.
- $W_t$ is a Brownian motion under either the physical measure $\mathbb{P}$ for time-series dynamics or the risk-neutral measure $\mathbb{Q}$ for pricing.

The Feller condition

$$
2\kappa\theta \ge \sigma^2
$$

is sufficient for the boundary at zero to be unattainable. If it fails, exact CIR dynamics remain non-negative, but the process can touch zero. Euler discretization can still become negative because the numerical scheme is not the continuous-time process.

Compared with Vasicek,

$$
dr_t = a(b-r_t)\,dt + \eta\,dW_t,
$$

CIR is superior when positive nominal rates are structurally required because Vasicek has Gaussian transitions and therefore assigns positive probability to negative rates. CIR pays for positivity with less tractable estimation and only one stochastic driver, which is not enough to represent level, slope, and curvature shocks simultaneously.
"""
    ),
    md(
        r"""
## 3. Required Equations

For a zero-coupon bond with maturity $\tau=T-t$:

$$
P(t,T) = A(\tau)\exp[-B(\tau)r_t],
$$

where

$$
\gamma = \sqrt{\kappa^2 + 2\sigma^2},
$$

$$
B(\tau)=\frac{2(e^{\gamma\tau}-1)}
{(\gamma+\kappa)(e^{\gamma\tau}-1)+2\gamma},
$$

and

$$
A(\tau)=
\left[
\frac{2\gamma e^{(\kappa+\gamma)\tau/2}}
{(\gamma+\kappa)(e^{\gamma\tau}-1)+2\gamma}
\right]^{2\kappa\theta/\sigma^2}.
$$

The continuously compounded yield is

$$
y(t,T)=-\frac{1}{\tau}\log P(t,T).
$$

The exact transition is non-central chi-square:

$$
r_{t+\Delta} = c\,\chi'^2_d(\lambda),
$$

with

$$
c = \frac{\sigma^2(1-e^{-\kappa\Delta})}{4\kappa}, \quad
d = \frac{4\kappa\theta}{\sigma^2}, \quad
\lambda = \frac{4\kappa e^{-\kappa\Delta}r_t}{\sigma^2(1-e^{-\kappa\Delta})}.
$$

These equations drive simulation, likelihood-based calibration, and yield reconstruction.
"""
    ),
    md(
        r"""
## 4. Calibration Strategy

We estimate parameters in four complementary ways:

1. **OLS from Euler dynamics.** Fast and interpretable, but approximate and fragile under low rates.
2. **Exact-transition MLE.** Uses the non-central chi-square transition density. Statistically cleaner for the short-rate time series.
3. **GMM.** Matches conditional mean and variance moments. More robust to distributional misspecification, but sensitive to weighting.
4. **Cross-sectional risk-neutral calibration.** Fits the CIR yield formula to training curves using the 3M yield as the only state variable.

The conceptual split matters. Time-series calibration estimates physical dynamics. Bond pricing requires risk-neutral dynamics. A one-factor notebook that ignores this distinction can produce good-looking but incoherent results.
"""
    ),
    md(
        r"""
## 5. Evaluation Methodology

The no-cheating prediction rule is:

$$
\hat{y}_{t,\tau}=f_{\text{CIR}}(r^{3M}_t,\tau;\hat{\kappa},\hat{\theta},\hat{\sigma})
$$

for every maturity except 3M. The prediction function never receives 6M, 1Y, 10Y, or any other target maturity as an input.

We evaluate in-sample and out-of-sample with:

- RMSE,
- MAE,
- $R^2$,
- MAPE,
- bias.

We also inspect residual heatmaps, maturity-wise error, rolling RMSE, and predicted-versus-actual plots. The target out-of-sample $R^2>0.85$ is ambitious for a one-factor model, especially at long maturities; failure to hit it is a model diagnosis, not merely an implementation failure.
"""
    ),
    md(
        r"""
## 6. Extension Strategy: CIR++

The chosen advanced extension is CIR++. The base CIR model often fails because one state variable cannot fit the initial or historical term-structure shape. CIR++ adds a deterministic shift:

$$
r_t^{++}=x_t+\phi(t),
$$

where $x_t$ follows CIR and $\phi$ is a deterministic correction. In this implementation we use maturity-specific deterministic yield shifts estimated on the training set:

$$
\hat{s}_\tau = \frac{1}{N}\sum_t \left(y_{t,\tau}^{\text{actual}} - y_{t,\tau}^{\text{CIR}}\right).
$$

This is intentionally conservative. It tests whether the base model mostly suffers from a stable term-structure bias. It can improve fit, but it also introduces overfitting risk and does not solve missing stochastic slope or curvature factors.
"""
    ),
    code(
        r"""
import sys
from pathlib import Path

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from cir_project.data import (
    MATURITY_COLUMNS,
    MATURITY_YEARS,
    generate_synthetic_curve,
    load_yield_curve,
    preprocess_yields,
    stationarity_table,
    train_test_split_time,
)
from cir_project.model import (
    CIRParams,
    reconstruct_yield_curve,
    simulate_euler,
    simulate_full_truncation,
    simulate_exact,
)
from cir_project.calibration import (
    calibrate_ols,
    calibrate_mle,
    calibrate_gmm,
    calibrate_cross_sectional_risk_neutral,
    calibration_summary,
)
from cir_project.evaluation import regression_metrics, aggregate_metrics, rolling_rmse
from cir_project.extensions import fit_cir_plus_plus, predict_cir_plus_plus
from cir_project.visualization import (
    plot_missingness,
    plot_yield_curves,
    plot_predicted_vs_actual,
    plot_residual_heatmap,
)

sns.set_theme(style="whitegrid", context="notebook")
np.random.seed(42)
"""
    ),
    md(
        r"""
## 7. Data Loading

Set `DATA_PATH` to the real historical yield curve CSV. If the file is absent, the notebook creates synthetic data only so that the full pipeline can be executed as a smoke test. Synthetic data must not be reported as empirical evidence.
"""
    ),
    code(
        r"""
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "yield_curve.csv"

if DATA_PATH.exists():
    raw = load_yield_curve(DATA_PATH)
    data_source = f"Loaded real data from {DATA_PATH}"
else:
    raw = generate_synthetic_curve()
    data_source = "Synthetic smoke-test data generated because data/raw/yield_curve.csv was not found."

print(data_source)
display(raw.head())
display(raw.tail())
print(raw.shape)
"""
    ),
    md(
        r"""
## 8. Data Cleaning and Diagnostics

The preprocessing pipeline performs:

- date sorting and duplicate-date removal,
- business-day alignment,
- percent-to-decimal conversion when needed,
- time interpolation,
- forward/backward fill,
- conservative outlier clipping,
- positivity clipping for model compatibility.

The diagnostics are not cosmetic. CIR calibration is highly sensitive to low-rate observations, stale values, bad date alignment, and isolated outliers.
"""
    ),
    code(
        r"""
fig, ax = plt.subplots(figsize=(10, 4))
plot_missingness(raw, ax=ax)
plt.show()

clean, report = preprocess_yields(raw)
print(report)
display(clean.describe().T)
"""
    ),
    code(
        r"""
fig, axes = plt.subplots(2, 2, figsize=(15, 9))
clean.plot(ax=axes[0, 0], linewidth=1)
axes[0, 0].set_title("Cleaned Yield Time Series")
axes[0, 0].set_ylabel("Yield")

clean.rolling(63).mean().plot(ax=axes[0, 1], linewidth=1)
axes[0, 1].set_title("63-Day Rolling Mean")

clean.rolling(63).std().plot(ax=axes[1, 0], linewidth=1)
axes[1, 0].set_title("63-Day Rolling Volatility")

sns.heatmap(clean.corr(), annot=True, fmt=".2f", cmap="vlag", center=0, ax=axes[1, 1])
axes[1, 1].set_title("Maturity Correlation Matrix")
plt.tight_layout()
plt.show()

display(stationarity_table(clean))
"""
    ),
    code(
        r"""
plot_yield_curves(clean)
plt.show()
"""
    ),
    md(
        r"""
## 9. Simulation Engine

Euler-Maruyama is easy to derive:

$$
r_{t+\Delta}=r_t+\kappa(\theta-r_t)\Delta+\sigma\sqrt{r_t}\sqrt{\Delta}Z.
$$

But it can produce negative rates. Full truncation replaces the square-root state by $\max(r_t,0)$ and clips the next state. Exact simulation uses the true non-central chi-square transition and is preferred when available.
"""
    ),
    code(
        r"""
demo_params = CIRParams(kappa=0.7, theta=0.035, sigma=0.10)
r0 = float(clean["3M"].iloc[0])
dt = 1 / 252
n_steps = 252
n_paths = 50

paths_euler = simulate_euler(demo_params, r0, dt, n_steps, n_paths, seed=1)
paths_trunc = simulate_full_truncation(demo_params, r0, dt, n_steps, n_paths, seed=1)
paths_exact = simulate_exact(demo_params, r0, dt, n_steps, n_paths, seed=1)

fig, axes = plt.subplots(1, 3, figsize=(16, 4), sharey=True)
for ax, paths, title in zip(
    axes,
    [paths_euler, paths_trunc, paths_exact],
    ["Euler-Maruyama", "Full Truncation", "Exact Transition"],
):
    ax.plot(paths[:, :15], alpha=0.55)
    ax.set_title(title)
    ax.set_xlabel("Trading Day")
    ax.set_ylabel("Short Rate")
plt.tight_layout()
plt.show()

print("Euler negative observations:", int((paths_euler < 0).sum()))
print("Feller margin:", demo_params.feller_margin())
"""
    ),
    md(
        r"""
## 10. Parameter Calibration

The 3M yield is used as a proxy for $r_t$. This is imperfect: a 3M yield is an average expected short rate plus risk/liquidity premia, not the mathematical instantaneous rate. The approximation is common, but it should be named explicitly.
"""
    ),
    code(
        r"""
train, test = train_test_split_time(clean, test_size=0.2)
short_col = "3M"
target_maturities = [c for c in MATURITY_COLUMNS if c != short_col]

ols_params = calibrate_ols(train[short_col], dt=dt)
mle_params = calibrate_mle(train[short_col], dt=dt, start=ols_params)
gmm_params = calibrate_gmm(train[short_col], dt=dt, start=mle_params)
rn_params = calibrate_cross_sectional_risk_neutral(train, short_col=short_col, start=mle_params)

params_by_method = {
    "OLS physical": ols_params,
    "MLE physical": mle_params,
    "GMM physical": gmm_params,
    "Cross-sectional Q": rn_params,
}
summary = calibration_summary(params_by_method)
display(summary)
"""
    ),
    md(
        r"""
The physical calibrations describe short-rate dynamics. The cross-sectional calibration is more appropriate for reconstructing the curve because the CIR bond-pricing formula is a risk-neutral pricing equation. In an ideal arbitrage-free implementation we would explicitly model the market price of risk; here we estimate effective risk-neutral parameters directly from the training curve.
"""
    ),
    md(
        r"""
## 11. Yield Curve Reconstruction

The following prediction function enforces the critical constraint. It takes a DataFrame only to obtain the date index and the 3M column. The target maturities are reconstructed from the CIR formula.
"""
    ),
    code(
        r"""
def predict_base_cir(curve_frame: pd.DataFrame, params: CIRParams) -> pd.DataFrame:
    taus = np.array([MATURITY_YEARS[c] for c in target_maturities], dtype=float)
    pred = reconstruct_yield_curve(curve_frame[short_col].to_numpy(), taus, params)
    return pd.DataFrame(pred, index=curve_frame.index, columns=target_maturities)

pred_train_base = predict_base_cir(train, rn_params)
pred_test_base = predict_base_cir(test, rn_params)

display(pred_test_base.head())
"""
    ),
    md(
        r"""
## 12. Base CIR Evaluation

We evaluate only the maturities reconstructed from the 3M input: 6M through 30Y.
"""
    ),
    code(
        r"""
train_metrics_base = regression_metrics(train[target_maturities], pred_train_base)
test_metrics_base = regression_metrics(test[target_maturities], pred_test_base)

print("In-sample average metrics")
display(aggregate_metrics(train_metrics_base).to_frame("base_cir_train"))
display(train_metrics_base)

print("Out-of-sample average metrics")
display(aggregate_metrics(test_metrics_base).to_frame("base_cir_test"))
display(test_metrics_base)
"""
    ),
    code(
        r"""
plot_predicted_vs_actual(test[target_maturities], pred_test_base, "Base CIR: Out-of-Sample Predicted vs Actual")
plt.show()

plot_residual_heatmap(test[target_maturities], pred_test_base, "Base CIR Residuals: Predicted - Actual")
plt.show()

rolling_error = rolling_rmse(test[target_maturities], pred_test_base, window=63)
rolling_error.plot(figsize=(12, 5), title="Base CIR 63-Day Rolling RMSE")
plt.ylabel("RMSE")
plt.show()
"""
    ),
    md(
        r"""
## 13. CIR++ Extension

CIR++ adds a deterministic correction to reduce stable term-structure bias. In this notebook the correction is estimated maturity by maturity on the training set and then frozen out of sample.
"""
    ),
    code(
        r"""
cirpp_fit = fit_cir_plus_plus(train, rn_params, short_col=short_col)
pred_train_pp = predict_cir_plus_plus(train, cirpp_fit, short_col=short_col)
pred_test_pp = predict_cir_plus_plus(test, cirpp_fit, short_col=short_col)

print("Estimated CIR++ deterministic yield shifts")
display(cirpp_fit.shift_by_maturity.to_frame("shift"))

train_metrics_pp = regression_metrics(train[target_maturities], pred_train_pp)
test_metrics_pp = regression_metrics(test[target_maturities], pred_test_pp)

comparison = pd.concat(
    [
        aggregate_metrics(test_metrics_base).rename("Base CIR OOS"),
        aggregate_metrics(test_metrics_pp).rename("CIR++ OOS"),
    ],
    axis=1,
)
display(comparison)
display(test_metrics_pp)
"""
    ),
    code(
        r"""
plot_predicted_vs_actual(test[target_maturities], pred_test_pp, "CIR++: Out-of-Sample Predicted vs Actual")
plt.show()

plot_residual_heatmap(test[target_maturities], pred_test_pp, "CIR++ Residuals: Predicted - Actual")
plt.show()
"""
    ),
    md(
        r"""
## 14. Parameter Sensitivity

The parameters affect the curve differently:

- higher $\theta$ lifts the long-run level,
- higher $\kappa$ changes how quickly long maturities detach from the current short rate,
- higher $\sigma$ increases convexity effects in bond pricing.
"""
    ),
    code(
        r"""
taus = np.array([MATURITY_YEARS[c] for c in MATURITY_COLUMNS])
base_r = float(test[short_col].iloc[-1])

scenarios = {
    "baseline": rn_params,
    "high kappa": CIRParams(rn_params.kappa * 1.5, rn_params.theta, rn_params.sigma),
    "high theta": CIRParams(rn_params.kappa, rn_params.theta * 1.25, rn_params.sigma),
    "high sigma": CIRParams(rn_params.kappa, rn_params.theta, rn_params.sigma * 1.5),
}

fig, ax = plt.subplots(figsize=(10, 5))
for label, p in scenarios.items():
    ax.plot(MATURITY_COLUMNS, reconstruct_yield_curve([base_r], taus, p).ravel(), marker="o", label=label)
ax.set_title("CIR Parameter Sensitivity at One Short-Rate State")
ax.set_ylabel("Yield")
ax.legend()
plt.show()
"""
    ),
    md(
        r"""
## 15. Critical Quantitative Analysis

A one-factor CIR model is elegant but structurally underpowered.

**Why it fails in practice.** A single state variable mostly captures the level of the yield curve. Real curves move through level, slope, curvature, liquidity premia, inflation expectations, policy surprises, and term premia. Long maturities can rally while front-end rates rise; one Brownian shock cannot represent that.

**Yield curve shape limitations.** CIR produces a restricted family of monotone or mildly curved term structures. It cannot flexibly match humps, inversions, or segmented central-bank expectations without parameter contortions.

**Market crises.** During crises, liquidity preference, collateral scarcity, flight-to-quality flows, and policy interventions dominate smooth diffusion assumptions. The square-root diffusion has no jump channel and no regime state.

**Negative-rate environments.** CIR enforces non-negativity. That is useful in normal positive-rate regimes but wrong for markets where policy rates or sovereign yields go negative.

**Calibration instability.** Short-rate data alone can identify physical dynamics weakly, especially when rates are persistent and the sample covers only one monetary regime. Cross-sectional calibration can fit average curves but may produce parameters with poor time-series meaning.

**Overfitting risk.** CIR++ improves fit by adding deterministic shifts. That correction may be stable, or it may simply memorize a historical average spread between the 3M proxy and each maturity.

The right interpretation is not “CIR predicts the whole curve from 3M.” The honest interpretation is “CIR imposes a theoretically disciplined one-factor reconstruction, and the residuals reveal what one-factor short-rate theory cannot explain.”
"""
    ),
    md(
        r"""
## 16. Final Conclusions Template

After running on real data, report:

1. Whether the Feller condition holds and what that implies.
2. Which calibration method is most stable.
3. Whether out-of-sample $R^2>0.85$ is achieved by maturity.
4. Which maturities are hardest to reconstruct.
5. Whether errors are level-dependent, maturity-dependent, or regime-dependent.
6. Whether CIR++ improves out-of-sample performance enough to justify added flexibility.
7. Why remaining residuals are economically meaningful rather than merely numerical noise.
"""
    ),
    code(
        r"""
hardest = test_metrics_base.sort_values("rmse", ascending=False).head(3)
best_r2 = test_metrics_base.sort_values("r2", ascending=False).head(3)

print("Hardest maturities under base CIR by OOS RMSE:")
display(hardest)

print("Best maturities under base CIR by OOS R-squared:")
display(best_r2)

print("Base CIR average OOS R-squared:", aggregate_metrics(test_metrics_base)["r2"])
print("CIR++ average OOS R-squared:", aggregate_metrics(test_metrics_pp)["r2"])
"""
    ),
]


notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        "colab": {"provenance": []},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}


NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
NOTEBOOK.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
print(f"Wrote {NOTEBOOK}")

