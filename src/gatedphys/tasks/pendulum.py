"""Driven pendulum with friction the prior does not know.

Truth:  theta'' = -w0^2 sin(theta) - gamma theta' - c_d theta'|theta'|
                  - mu tanh(theta' / 0.05) + A cos(Omega t)
Prior:  the same without the drag c_d and the Coulomb term mu.

Input: theta (wrapped to [-pi, pi]), omega, drive amplitude A, and the drive
phase as cos and sin of Omega t. Target: theta and omega dt later. Drag
grows with omega^2, so the prior holds for slow swings and fails for fast
ones; the OOD split holds trajectories with a stronger drive than any seen
in training.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from ..data import TaskData, split_by_unit
from ..physics import ODEPhysics, PhysicalParameter
from ._ode import OneStepODETask, rk4_path
from .base import register

W0_SQ, GAMMA, C_D, MU, OMEGA = 4.0, 0.1, 0.3, 0.03, 1.5
DT = 0.25


def _prior_rhs(s, x, tau, p):
    th, om = s[:, 0], s[:, 1]
    amp, c, sn = x[:, 2], x[:, 3], x[:, 4]
    w = OMEGA * tau
    drive = amp * (c * np.cos(w) - sn * np.sin(w))
    dom = -p["w0_sq"] * torch.sin(th) - p["gamma"] * om + drive
    return torch.stack([om, dom], dim=1)


@register
class Pendulum(OneStepODETask):
    name = "pendulum"
    summary = "Driven pendulum, one step of 0.25 s, with unmodelled drag and Coulomb friction."
    prior = "Driven pendulum with linear damping only."
    breaks = "Fast swings (|omega| > 1 rad/s), where quadratic drag dominates."
    ood = "Trajectories with drive amplitude 1.3-2.0 (training: 0-1.3)."

    n_traj, t_end, noise = 240, 30.0, 0.005

    def build(self) -> TaskData:
        rng = np.random.default_rng(0)
        m = self.n_traj
        amp = rng.uniform(0.0, 2.0, m)
        y0 = np.stack([rng.uniform(-np.pi, np.pi, m), rng.uniform(-2, 2, m)], axis=1)

        def f(y, t):
            th, om = y[:, 0], y[:, 1]
            dom = (
                -W0_SQ * np.sin(th)
                - GAMMA * om
                - C_D * om * np.abs(om)
                - MU * np.tanh(om / 0.05)
                + amp * np.cos(OMEGA * t)
            )
            return np.stack([om, dom], axis=1)

        every = 25
        ts, ys = rk4_path(f, y0, self.t_end, DT / every, every)  # (T, m, 2)
        ys = ys + rng.normal(0, self.noise, ys.shape)
        T = len(ts)
        th0, om0 = ys[:-1, :, 0], ys[:-1, :, 1]
        wrapped = (th0 + np.pi) % (2 * np.pi) - np.pi
        th1 = wrapped + (ys[1:, :, 0] - th0)
        tt = np.broadcast_to(ts[:-1, None], (T - 1, m))
        A = np.broadcast_to(amp[None, :], (T - 1, m))
        x = np.stack([wrapped, om0, A, np.cos(OMEGA * tt), np.sin(OMEGA * tt)], axis=-1).reshape(-1, 5)
        y = np.stack([th1, ys[1:, :, 1]], axis=-1).reshape(-1, 2)
        traj = np.broadcast_to(np.arange(m)[None, :], (T - 1, m)).reshape(-1)
        meta = pd.DataFrame(
            {
                "unit": traj,
                "series": traj,
                "time": tt.reshape(-1),
                "regime": np.where(np.abs(x[:, 1]) < 1.0, "prior holds", "prior breaks"),
            }
        )
        is_ood = amp[traj] > 1.3
        idx_id = np.flatnonzero(~is_ood)
        sp = split_by_unit(traj[idx_id], seed=0)
        splits = {k: idx_id[v] for k, v in sp.items()}
        splits["ood"] = np.flatnonzero(is_ood)
        return TaskData(
            x,
            y,
            splits,
            meta,
            ["theta", "omega", "A", "cos_phase", "sin_phase"],
            ["theta_next", "omega_next"],
        )

    def physics(self) -> ODEPhysics:
        params = {"w0_sq": PhysicalParameter(W0_SQ), "gamma": PhysicalParameter(GAMMA)}
        return ODEPhysics(_prior_rhs, [0, 1], DT, params, substeps=10)
