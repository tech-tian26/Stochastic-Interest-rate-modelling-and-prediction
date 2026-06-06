from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_missingness(df: pd.DataFrame, ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))
    sns.heatmap(df.isna(), cbar=False, ax=ax)
    ax.set_title("Missing Value Map")
    ax.set_xlabel("Maturity")
    ax.set_ylabel("Date")
    return ax


def plot_yield_curves(df: pd.DataFrame, dates=None, ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 5))
    if dates is None:
        dates = df.index[np.linspace(0, len(df) - 1, min(8, len(df))).astype(int)]
    x = np.arange(len(df.columns))
    for date in dates:
        row = df.loc[date]
        ax.plot(x, row.values, marker="o", label=str(pd.Timestamp(date).date()))
    ax.set_xticks(x)
    ax.set_xticklabels(df.columns)
    ax.set_title("Yield Curve Evolution")
    ax.set_ylabel("Yield")
    ax.legend(fontsize=8)
    return ax


def plot_predicted_vs_actual(actual: pd.DataFrame, predicted: pd.DataFrame, title: str):
    n = len(actual.columns)
    fig, axes = plt.subplots(int(np.ceil(n / 3)), 3, figsize=(15, 3.4 * int(np.ceil(n / 3))), sharex=True)
    axes = np.ravel(axes)
    for i, col in enumerate(actual.columns):
        axes[i].plot(actual.index, actual[col], label="Actual", linewidth=1.2)
        axes[i].plot(predicted.index, predicted[col], label="Predicted", linewidth=1.0)
        axes[i].set_title(col)
        axes[i].grid(alpha=0.25)
    for ax in axes[n:]:
        ax.axis("off")
    axes[0].legend()
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_residual_heatmap(actual: pd.DataFrame, predicted: pd.DataFrame, title: str):
    residual = predicted - actual
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.heatmap(residual.T, cmap="coolwarm", center=0, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Date index")
    ax.set_ylabel("Maturity")
    return fig

