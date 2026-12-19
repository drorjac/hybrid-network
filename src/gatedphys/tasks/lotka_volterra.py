"""Predator and prey with a carrying capacity and seasons the prior lacks.

Truth:  u' = a u (1 - u / K)(1 + eps sin(2 pi t / P)) - b u v
        v' = d u v - c v
Prior:  u' = a u - b u v,  v' = d u v - c v   (classic Lotka-Volterra)

Input: prey u, predator v, and the season as cos and sin of 2 pi t / P.
Target: (u, v) dt = 0.5 later. The logistic factor matters when the prey
is abundant, so the prior holds at low prey density (u < 3) and fails above
it. The OOD split holds trajectories started from larger populations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from ..data import TaskData, split_by_unit
from ..physics import ODEPhysics, PhysicalParameter
from ._ode import OneStepODETask, rk4_path
from .base import register

A, B, C, D, K, EPS, P = 1.0, 0.5, 0.6, 0.2, 30.0, 0.2, 12.0
DT = 0.5


def _prior_rhs(s, x, tau, p):
    u, v = s[:, 0], s[:, 1]
    return torch.stack([p["a"] * u - p["b"] * u * v, p["d"] * u * v - p["c"] * v], dim=1)


@register
class LotkaVolterra(OneStepODETask):
    name = "lotka_volterra"
    summary = "Predator-prey one step of 0.5, with unmodelled carrying capacity and seasonal growth."
    prior = "Classic Lotka-Volterra with the true rates."
    breaks = "Abundant prey (u > 3), where the logistic limit acts."
    ood = "Trajectories started from prey 6-10 (training: 0.5-6)."

    n_traj, t_end, noise = 200, 40.0, 0.01

    def build(self) -> TaskData:
        rng = np.random.default_rng(0)
        m = self.n_traj
        u0 = rng.uniform(0.5, 10.0, m)
        y0 = np.stack([u0, rng.uniform(0.5, 4.0, m)], axis=1)
        t_off = rng.uniform(0, P, m)

        def f(y, t):
            u, v = y[:, 0], y[:, 1]
            season = 1 + EPS * np.sin(2 * np.pi * (t + t_off) / P)
            return np.stack([A * u * (1 - u / K) * season - B * u * v, D * u * v - C * v], axis=1)

        every = 50
        ts, ys = rk4_path(f, y0, self.t_end, DT / every, every)
        ys = np.clip(ys * (1 + rng.normal(0, self.noise, ys.shape)), 1e-4, None)
        T = len(ts)
        tt = ts[:-1, None] + t_off[None, :]
        x = np.stack(
            [ys[:-1, :, 0], ys[:-1, :, 1], np.cos(2 * np.pi * tt / P), np.sin(2 * np.pi * tt / P)], axis=-1
        ).reshape(-1, 4)
        y = ys[1:].reshape(-1, 2)
        traj = np.broadcast_to(np.arange(m)[None, :], (T - 1, m)).reshape(-1)
        meta = pd.DataFrame(
            {
                "unit": traj,
                "series": traj,
                "time": np.broadcast_to(ts[:-1, None], (T - 1, m)).reshape(-1),
                "regime": np.where(x[:, 0] < 3.0, "prior holds", "prior breaks"),
            }
        )
        is_ood = u0[traj] > 6.0
        idx_id = np.flatnonzero(~is_ood)
        sp = split_by_unit(traj[idx_id], seed=0)
        splits = {k: idx_id[v] for k, v in sp.items()}
        splits["ood"] = np.flatnonzero(is_ood)
        return TaskData(
            x,
            y,
            splits,
            meta,
            ["prey", "predator", "cos_season", "sin_season"],
            ["prey_next", "predator_next"],
        )

    def physics(self) -> ODEPhysics:
        params = {k: PhysicalParameter(v) for k, v in {"a": A, "b": B, "c": C, "d": D}.items()}
        return ODEPhysics(_prior_rhs, [0, 1], DT, params, substeps=10)
