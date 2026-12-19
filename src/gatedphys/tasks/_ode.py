"""Helpers shared by the one-step ODE tasks: a vectorised NumPy RK4 for the
ground truth, and the task mixin that turns an `ODEPhysics` into a residual."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch

from ..physics import ODEPhysics, Physics
from .base import Predictor, Task


def rk4_path(
    f: Callable[[np.ndarray, float], np.ndarray], y0: np.ndarray, t_end: float, h: float, every: int
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate dy/dt = f(y, t) for a batch of states y0 (m, k) with step h,
    keeping every `every`-th step. Returns times (T,) and states (T, m, k)."""
    n = round(t_end / h)
    y = y0.astype(float).copy()
    out, ts = [y.copy()], [0.0]
    for i in range(n):
        t = i * h
        k1 = f(y, t)
        k2 = f(y + 0.5 * h * k1, t + 0.5 * h)
        k3 = f(y + 0.5 * h * k2, t + 0.5 * h)
        k4 = f(y + h * k3, t + h)
        y = y + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        if (i + 1) % every == 0:
            out.append(y.copy())
            ts.append((i + 1) * h)
    return np.asarray(ts), np.stack(out)


class OneStepODETask(Task):
    """Residual of one-step tasks: the trapezoid residual of the prior's ODE
    at the predicted end state, times dt so it has the units of the state."""

    def residual(self, fn: Predictor, x: torch.Tensor, physics: Physics) -> torch.Tensor | None:
        if not isinstance(physics, ODEPhysics):
            return None
        return physics.step_residual(fn(x), x) * physics.dt
