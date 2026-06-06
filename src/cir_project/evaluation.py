from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(actual: pd.DataFrame, predicted: pd.DataFrame) -> pd.DataFrame:
    rows = []
    actual, predicted = actual.align(predicted, join="inner", axis=0)
    for col in actual.columns:
        y = actual[col].to_numpy(dtype=float)
        yhat = predicted[col].to_numpy(dtype=float)
        mask = np.isfinite(y) & np.isfinite(yhat)
        y, yhat = y[mask], yhat[mask]
        rows.append(
            {
                "maturity": col,
                "rmse": float(np.sqrt(mean_squared_error(y, yhat))),
                "mae": float(mean_absolute_error(y, yhat)),
                "r2": float(r2_score(y, yhat)),
                "mape": float(np.mean(np.abs((y - yhat) / np.maximum(np.abs(y), 1e-8)))),
                "bias": float(np.mean(yhat - y)),
            }
        )
    return pd.DataFrame(rows)


def aggregate_metrics(metric_table: pd.DataFrame) -> pd.Series:
    return metric_table[["rmse", "mae", "r2", "mape", "bias"]].mean()


def rolling_rmse(actual: pd.DataFrame, predicted: pd.DataFrame, window: int = 63) -> pd.DataFrame:
    residual = actual - predicted
    return np.sqrt((residual**2).rolling(window).mean())

