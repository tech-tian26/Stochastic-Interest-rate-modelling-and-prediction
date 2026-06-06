from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import adfuller


MATURITY_COLUMNS = ["3M", "6M", "9M", "1Y", "2Y", "5Y", "10Y", "20Y", "30Y"]
MATURITY_YEARS = {
    "3M": 0.25,
    "6M": 0.50,
    "9M": 0.75,
    "1Y": 1.00,
    "2Y": 2.00,
    "5Y": 5.00,
    "10Y": 10.00,
    "20Y": 20.00,
    "30Y": 30.00,
}


@dataclass
class PreprocessReport:
    original_shape: tuple[int, int]
    cleaned_shape: tuple[int, int]
    percent_converted: bool
    missing_before: dict[str, int]
    missing_after: dict[str, int]
    clipped_outliers: dict[str, int]


def canonicalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    mapping = {}
    for col in df.columns:
        key = str(col).strip().upper().replace(" ", "").replace("_", "")
        aliases = {
            "DATE": "Date",
            "TIMEPERIOD": "Date",
            "3MO": "3M",
            "3MONTH": "3M",
            "3M": "3M",
            "6MO": "6M",
            "6MONTH": "6M",
            "6M": "6M",
            "9MO": "9M",
            "9MONTH": "9M",
            "9M": "9M",
            "1YR": "1Y",
            "1YEAR": "1Y",
            "1Y": "1Y",
            "2YR": "2Y",
            "2YEAR": "2Y",
            "2Y": "2Y",
            "5YR": "5Y",
            "5YEAR": "5Y",
            "5Y": "5Y",
            "10YR": "10Y",
            "10YEAR": "10Y",
            "10Y": "10Y",
            "20YR": "20Y",
            "20YEAR": "20Y",
            "20Y": "20Y",
            "30YR": "30Y",
            "30YEAR": "30Y",
            "30Y": "30Y",
        }
        mapping[col] = aliases.get(key, col)
    return df.rename(columns=mapping)


def load_yield_curve(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_csv(path)
    df = canonicalize_columns(df)
    if "Date" not in df.columns:
        raise ValueError("Dataset must contain a date column.")
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values("Date").set_index("Date")
    missing = [col for col in MATURITY_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing maturity columns: {missing}")
    df = df[MATURITY_COLUMNS].apply(pd.to_numeric, errors="coerce")
    return df


def generate_synthetic_curve(n_days: int = 1800, seed: int = 7) -> pd.DataFrame:
    """Create a realistic-looking demo dataset for smoke tests when real data is absent."""

    from .model import CIRParams, reconstruct_yield_curve, simulate_exact

    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-01", periods=n_days)
    params = CIRParams(kappa=0.65, theta=0.035, sigma=0.10)
    short = simulate_exact(params, 0.018, 1 / 252, n_days - 1, 1, seed=seed).ravel()
    maturities = np.array([MATURITY_YEARS[c] for c in MATURITY_COLUMNS])
    base = reconstruct_yield_curve(short, maturities, params)
    slope_noise = rng.normal(0, 0.0015, size=(n_days, 1)) * np.log1p(maturities)
    measurement_noise = rng.normal(0, 0.0008, size=base.shape)
    curve = np.maximum(base + slope_noise + measurement_noise, 0.0001)
    return pd.DataFrame(curve, index=dates, columns=MATURITY_COLUMNS)


def preprocess_yields(
    df: pd.DataFrame,
    interpolation: str = "time",
    outlier_method: str = "iqr",
    clip_outliers: bool = True,
) -> tuple[pd.DataFrame, PreprocessReport]:
    original_shape = df.shape
    df = df.copy().sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df = df.asfreq("B")
    missing_before = df.isna().sum().to_dict()
    percent_converted = bool(np.nanmedian(df.to_numpy()) > 1.0)
    if percent_converted:
        df = df / 100.0
    df = df.interpolate(method=interpolation, limit_direction="both").ffill().bfill()
    clipped = {col: 0 for col in df.columns}
    if clip_outliers:
        for col in df.columns:
            series = df[col].copy()
            if outlier_method == "zscore":
                z = np.abs(stats.zscore(series, nan_policy="omit"))
                mask = z > 4.0
                lo, hi = series[~mask].quantile([0.005, 0.995])
            else:
                q1, q3 = series.quantile([0.25, 0.75])
                iqr = q3 - q1
                lo, hi = q1 - 3.0 * iqr, q3 + 3.0 * iqr
                mask = (series < lo) | (series > hi)
            clipped[col] = int(mask.sum())
            df[col] = series.clip(lower=lo, upper=hi)
    df = df.clip(lower=1e-6)
    report = PreprocessReport(
        original_shape=original_shape,
        cleaned_shape=df.shape,
        percent_converted=percent_converted,
        missing_before=missing_before,
        missing_after=df.isna().sum().to_dict(),
        clipped_outliers=clipped,
    )
    return df, report


def stationarity_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        x = df[col].dropna()
        if len(x) < 30:
            rows.append({"maturity": col, "adf_stat": np.nan, "p_value": np.nan, "n_obs": len(x)})
            continue
        stat, p_value, *_ = adfuller(x, autolag="AIC")
        rows.append({"maturity": col, "adf_stat": stat, "p_value": p_value, "n_obs": len(x)})
    return pd.DataFrame(rows)


def train_test_split_time(df: pd.DataFrame, test_size: float = 0.2):
    split = int(len(df) * (1.0 - test_size))
    return df.iloc[:split].copy(), df.iloc[split:].copy()

