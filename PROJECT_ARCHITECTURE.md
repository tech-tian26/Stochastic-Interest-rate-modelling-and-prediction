# CIR Project Architecture

## Objective

Implement, calibrate, evaluate, and extend a CIR short-rate model on historical yield curve data while reconstructing all non-3M maturities using only the 3M yield as the prediction-time observable.

## End-to-End Pipeline

1. Load historical daily yields for `3M, 6M, 9M, 1Y, 2Y, 5Y, 10Y, 20Y, 30Y`.
2. Canonicalize maturity column names and parse dates.
3. Diagnose missing values, outliers, rolling moments, stationarity, and cross-maturity dependence.
4. Clean the panel through interpolation, forward/backward fill, conservative clipping, and positivity enforcement.
5. Treat the 3M yield as a proxy for the instantaneous short rate.
6. Estimate physical CIR parameters using OLS, exact-transition MLE, and GMM.
7. Estimate effective risk-neutral CIR parameters through cross-sectional training-curve reconstruction.
8. Reconstruct 6M through 30Y from only the 3M input and fitted parameters.
9. Evaluate in-sample and out-of-sample RMSE, MAE, R-squared, MAPE, and bias.
10. Add CIR++ deterministic shifts, compare performance, and discuss overfitting risk.

## Core Equations

Short-rate dynamics:

```text
dr_t = kappa(theta - r_t)dt + sigma sqrt(r_t)dW_t
```

Feller condition:

```text
2 kappa theta >= sigma^2
```

Zero-coupon bond:

```text
P(t,T) = A(tau) exp(-B(tau) r_t)
```

Continuously compounded yield:

```text
y(t,T) = -log(P(t,T)) / tau
```

Prediction-time reconstruction:

```text
y_hat(t,tau) = f_CIR(y_3M(t), tau; kappa, theta, sigma)
```

## Calibration Design

- OLS: fast Euler approximation, useful baseline.
- MLE: exact non-central chi-square transition likelihood.
- GMM: conditional mean and variance moment matching.
- Cross-sectional risk-neutral calibration: minimizes training yield reconstruction error using 3M as the only state.

## Evaluation Design

Report metrics by maturity and aggregate averages. Residual plots should be interpreted economically: long-maturity errors are evidence of missing slope, curvature, and term-premium factors, not only numerical error.

## Extension Design

The implemented extension is CIR++, using deterministic maturity shifts estimated on the training set. It captures stable average term-structure bias while preserving the no-cheating prediction rule.

