from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import MATURITY_YEARS
from .model import CIRParams, reconstruct_yield_curve


@dataclass
class CIRPlusPlusFit:
    base_params: CIRParams
    maturities: list[str]
    shift_by_maturity: pd.Series


def fit_cir_plus_plus(train_curve: pd.DataFrame, base_params: CIRParams, short_col: str = "3M") -> CIRPlusPlusFit:
    """Fit deterministic maturity shifts to correct average base-CIR term-structure bias."""

    maturities = [c for c in train_curve.columns if c != short_col]
    taus = np.array([MATURITY_YEARS[c] for c in maturities], dtype=float)
    pred = pd.DataFrame(
        reconstruct_yield_curve(train_curve[short_col].to_numpy(), taus, base_params),
        index=train_curve.index,
        columns=maturities,
    )
    shift = (train_curve[maturities] - pred).mean(axis=0)
    return CIRPlusPlusFit(base_params=base_params, maturities=maturities, shift_by_maturity=shift)


def predict_cir_plus_plus(curve_like: pd.DataFrame, fit: CIRPlusPlusFit, short_col: str = "3M") -> pd.DataFrame:
    taus = np.array([MATURITY_YEARS[c] for c in fit.maturities], dtype=float)
    base = pd.DataFrame(
        reconstruct_yield_curve(curve_like[short_col].to_numpy(), taus, fit.base_params),
        index=curve_like.index,
        columns=fit.maturities,
    )
    return base.add(fit.shift_by_maturity, axis=1)

