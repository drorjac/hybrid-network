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
from ..physics import ODEPhysics, PhysicalParameter
from ._ode import OneStepODETask, rk4_path
from .base import register

ZETA, W, BETA = 0.08, 2.5, 3.0
DT = 0.2


def _prior_rhs(s, x, tau, p):
    q, v = s[:, 0], s[:, 1]
    w = p["omega"]
    return torch.stack([v, -2 * p["zeta"] * w * v - w**2 * q], dim=1)


@register
class OscillatorInverse(OneStepODETask):
    name = "oscillator_inverse"
    summary = "Recover zeta and omega of an oscillator with hidden cubic stiffness."
    prior = "Linear damped oscillator, zeta and omega learnable."
    breaks = "Large displacement (|x| > 0.4), where the cubic spring acts."
    ood = "Trajectories with initial amplitude 1.2-2 (training: 0.1-1.2)."
    true_parameters: ClassVar[dict[str, float]] = {"zeta": ZETA, "omega": W}

    n_traj, t_end, noise = 150, 16.0, 0.005

    def build(self) -> TaskData:
        rng = np.random.default_rng(0)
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
        sp = split_by_unit(traj[idx_id], seed=0)
        splits = {k: idx_id[v] for k, v in sp.items()}
        splits["ood"] = np.flatnonzero(is_ood)
        return TaskData(x, y, splits, meta, ["x", "v"], ["x_next", "v_next"])

    def physics(self) -> ODEPhysics:
        params = {
            "zeta": PhysicalParameter(0.2, learnable=True, positive=True),
            "omega": PhysicalParameter(1.8, learnable=True, positive=True),
        }
        return ODEPhysics(_prior_rhs, [0, 1], DT, params, substeps=10)
