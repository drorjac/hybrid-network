"""Inverse problem: recover the damping ratio and natural frequency of an
oscillator whose spring stiffens at large amplitude.

Truth:  x'' + 2 zeta w x' + w^2 x + beta x^3 = 0, zeta = 0.08, w = 2.5,
        beta = 3 (hidden from every model).
Prior:  x'' + 2 zeta w x' + w^2 x = 0 with zeta and w learnable, started at
        zeta = 0.2, w = 1.8.

Input: position and velocity; target: both dt = 0.2 later. The score that
matters here is the recovered (zeta, w). The cubic term is negligible for
|x| < 0.4 (prior holds) and large above it. The OOD split holds
trajectories with amplitude 1.2-2 (training: 0.1-1.2).
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pandas as pd
import torch

from ..data import TaskData, split_by_unit
from ..physics import ODEPhysics, PhysicalParameter, Physics
from ..symbolic import Library, polynomial_features
from ._ode import OneStepODETask, rk4_path
from .base import register

ZETA, W, BETA = 0.08, 2.5, 3.0
DT = 0.2


def _prior_rhs(s, x, tau, p):
    q, v = s[:, 0], s[:, 1]
    w = p["omega"]
    return torch.stack([v, -2 * p["zeta"] * w * v - w**2 * q], dim=1)


def _duffing_rhs(s, x, tau, p):
    f = _prior_rhs(s, x, tau, p)
    return torch.stack([f[:, 0], f[:, 1] - p["beta"] * s[:, 0] ** 3], dim=1)


def _quadratic_rhs(s, x, tau, p):
    f = _prior_rhs(s, x, tau, p)
    q = s[:, 0]
    return torch.stack([f[:, 0], f[:, 1] - p["beta2"] * q * q.abs()], dim=1)


@register
class OscillatorInverse(OneStepODETask):
    name = "oscillator_inverse"
    summary = "Recover zeta and omega of an oscillator with hidden cubic stiffness."
    prior = "Linear damped oscillator, zeta and omega learnable."
    breaks = "Large displacement (|x| > 0.4), where the cubic spring acts."
    ood = "Trajectories with initial amplitude 1.2-2 (training: 0.1-1.2)."
    true_parameters: ClassVar[dict[str, float]] = {"zeta": ZETA, "omega": W}
    true_terms: ClassVar[dict[str, dict[str, float]]] = {"v": {"x^3": -BETA}}
    library_status = "oracle"

    n_traj, t_end, noise = 150, 16.0, 0.005

    def build(self) -> TaskData:
        rng = self.rng()
        m = self.n_traj
        amp = rng.uniform(0.1, 2.0, m)
        ph = rng.uniform(0, 2 * np.pi, m)
        y0 = np.stack([amp * np.cos(ph), -W * amp * np.sin(ph)], axis=1)

        def f(y, t):
            q, v = y[:, 0], y[:, 1]
            return np.stack([v, -2 * ZETA * W * v - W**2 * q - BETA * q**3], axis=1)

        every = 40
        ts, ys = rk4_path(f, y0, self.t_end, DT / every, every)
        ys = ys + rng.normal(0, self.noise, ys.shape)
        T = len(ts)
        x = ys[:-1].reshape(-1, 2)
        y = ys[1:].reshape(-1, 2)
        traj = np.broadcast_to(np.arange(m)[None, :], (T - 1, m)).reshape(-1)
        meta = pd.DataFrame(
            {
                "unit": traj,
                "series": traj,
                "time": np.broadcast_to(ts[:-1, None], (T - 1, m)).reshape(-1),
                "regime": np.where(np.abs(x[:, 0]) < 0.4, "prior holds", "prior breaks"),
            }
        )
        is_ood = amp[traj] > 1.2
        idx_id = np.flatnonzero(~is_ood)
        sp = split_by_unit(traj[idx_id], seed=self.split_seed)
        splits = {k: idx_id[v] for k, v in sp.items()}
        splits["ood"] = np.flatnonzero(is_ood)
        return TaskData(x, y, splits, meta, ["x", "v"], ["x_next", "v_next"])

    @staticmethod
    def _params() -> dict[str, PhysicalParameter]:
        return {
            "zeta": PhysicalParameter(0.2, learnable=True, positive=True),
            "omega": PhysicalParameter(1.8, learnable=True, positive=True),
        }

    def physics(self) -> ODEPhysics:
        return ODEPhysics(_prior_rhs, [0, 1], DT, self._params(), substeps=10)

    def physics_branches(self) -> dict[str, Physics]:
        duff = {**self._params(), "beta": PhysicalParameter(1.0, learnable=True, positive=True)}
        quad = {**self._params(), "beta2": PhysicalParameter(1.0, learnable=True, positive=True)}
        return {
            "prior": self.physics(),
            "duffing": ODEPhysics(_duffing_rhs, [0, 1], DT, duff, substeps=10),
            "quadratic": ODEPhysics(_quadratic_rhs, [0, 1], DT, quad, substeps=10),
        }

    def library(self) -> Library:
        """Degree-3 polynomial in (x, v) in the v equation."""
        return Library(polynomial_features([0, 1], ["x", "v"], 3), "rhs", [1], ["v"])

    def true_map(self, x: np.ndarray) -> np.ndarray:
        """RK4 of the true field from each input state over dt, 40 substeps."""
        s = np.asarray(x, float)[:, :2].copy()
        h = DT / 40

        def f(y):
            q, v = y[:, 0], y[:, 1]
            return np.stack([v, -2 * ZETA * W * v - W**2 * q - BETA * q**3], axis=1)

        for _ in range(40):
            k1 = f(s)
            k2 = f(s + 0.5 * h * k1)
            k3 = f(s + 0.5 * h * k2)
            k4 = f(s + h * k3)
            s = s + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        return s
