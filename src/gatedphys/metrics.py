"""Error metrics and confidence intervals."""

from __future__ import annotations

import numpy as np
from scipy import stats


def regression_metrics(y_hat: np.ndarray, y: np.ndarray, scale: np.ndarray) -> dict[str, float]:
    """RMSE-type metrics, averaged over outputs.

    nrmse: RMSE / scale per output, `scale` the task's target sd, so splits
    and models of a task are on one scale. nbias: mean error / scale. r2:
    1 - SSE / SST on this split.
    """
    y_hat = np.atleast_2d(y_hat.T).T
    y = np.atleast_2d(y.T).T
    err = y_hat - y
    rmse = np.sqrt(np.mean(err**2, axis=0))
    sst = np.sum((y - y.mean(0)) ** 2, axis=0)
    r2 = 1 - np.sum(err**2, axis=0) / np.maximum(sst, 1e-12)
    return {
        "rmse": float(rmse.mean()),
        "nrmse": float(np.mean(rmse / scale)),
        "mae": float(np.mean(np.abs(err))),
        "nbias": float(np.mean(err.mean(0) / scale)),
        "r2": float(r2.mean()),
        "n": len(y),
    }


def mean_ci(values: np.ndarray | list[float], level: float = 0.95) -> tuple[float, float]:
    """Mean and half-width of the Student-t interval over seeds."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan")
    if v.size == 1:
        return float(v[0]), float("nan")
    half = stats.t.ppf(0.5 + level / 2, v.size - 1) * v.std(ddof=1) / np.sqrt(v.size)
    return float(v.mean()), float(half)
