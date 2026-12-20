"""Driven pendulum with friction the prior does not know, and three variants.

Truth:  theta'' = -w0^2 sin(theta) - gamma theta' - c_d theta'|theta'|
                  - mu tanh(theta' / 0.05) - m_mag theta exp(-theta^2 / (2 0.3^2))
                  + A cos(Omega t)
Prior:  the same with gamma only (no drag, Coulomb or magnet term).

| task                    | c_d | mu   | m_mag | prior gamma              |
|-------------------------|-----|------|-------|--------------------------|
| pendulum                | 0.3 | 0.03 | 0     | 0.1 known                |
| pendulum_drag           | 0.3 | 0    | 0     | 0.1 known                |
| pendulum_drag_inverse   | 0.3 | 0    | 0     | learnable, start 0.3     |
| pendulum_magnet         | 0   | 0    | 2.0   | 0.1 known                |

The magnet term acts on the wrapped angle: a restoring force localised
near the bottom, which no library term or expert contains.

Input: theta (wrapped to [-pi, pi]), omega, drive amplitude A, and the drive
phase as cos and sin of Omega t. Target: theta and omega dt later. Drag
grows with omega^2, so the prior holds for slow swings and fails for fast
ones; the OOD split holds trajectories with a stronger drive than any seen
in training.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pandas as pd
import torch

from ..data import TaskData, split_by_unit
from ..physics import ODEPhysics, PhysicalParameter, Physics
from ..symbolic import Feature, Library
from ._ode import OneStepODETask, rk4_path
from .base import register

W0_SQ, GAMMA, C_D, MU, OMEGA = 4.0, 0.1, 0.3, 0.03, 1.5
DT = 0.25
MAG_W = 0.3


def _drive(x, tau):
    amp, c, sn = x[:, 2], x[:, 3], x[:, 4]
    w = OMEGA * tau
    return amp * (c * np.cos(w) - sn * np.sin(w))


def _prior_rhs(s, x, tau, p):
    th, om = s[:, 0], s[:, 1]
    dom = -p["w0_sq"] * torch.sin(th) - p["gamma"] * om + _drive(x, tau)
    return torch.stack([om, dom], dim=1)


def _small_angle_rhs(s, x, tau, p):
    th, om = s[:, 0], s[:, 1]
    dom = -p["w0_sq"] * th - p["gamma"] * om + _drive(x, tau)
    return torch.stack([om, dom], dim=1)


def _coulomb_rhs(s, x, tau, p):
    f = _prior_rhs(s, x, tau, p)
    return torch.stack([f[:, 0], f[:, 1] - p["mu"] * torch.tanh(s[:, 1] / 0.1)], dim=1)


def _wrap(th):
    return (th + np.pi) % (2 * np.pi) - np.pi


def pendulum_library() -> Library:
    """Ten candidate terms in the omega equation (DESIGN_V2 6.3)."""

    def om(s):
        return s[:, 1]

    def th(s):
        return s[:, 0]

    feats = [
        Feature("omega", lambda s, x, t, p: om(s)),
        Feature("omega^2", lambda s, x, t, p: om(s) ** 2),
        Feature("omega^3", lambda s, x, t, p: om(s) ** 3),
        Feature("omega|omega|", lambda s, x, t, p: om(s) * om(s).abs()),
        Feature("tanh(omega/0.1)", lambda s, x, t, p: torch.tanh(om(s) / 0.1)),
        Feature("sin(theta)", lambda s, x, t, p: torch.sin(th(s))),
        Feature("cos(theta)", lambda s, x, t, p: torch.cos(th(s))),
        Feature("omega cos(theta)", lambda s, x, t, p: om(s) * torch.cos(th(s))),
        Feature("sin(2 theta)", lambda s, x, t, p: torch.sin(2 * th(s))),
        Feature("theta", lambda s, x, t, p: th(s)),
    ]
    return Library(feats, "rhs", [1], ["omega"])


@register
class Pendulum(OneStepODETask):
    name = "pendulum"
    summary = "Driven pendulum, one step of 0.25 s, with unmodelled drag and Coulomb friction."
    prior = "Driven pendulum with linear damping only."
    breaks = "Fast swings (|omega| > 1 rad/s), where quadratic drag dominates."
    ood = "Trajectories with drive amplitude 1.3-2.0 (training: 0-1.3)."
    library_status = "partial"

    n_traj, t_end, noise = 240, 30.0, 0.005
    c_d: ClassVar[float] = C_D
    mu: ClassVar[float] = MU
    m_mag: ClassVar[float] = 0.0
    learn_gamma: ClassVar[bool] = False
    gamma0: ClassVar[float] = GAMMA

    def _true_domega(self, th, om, drive):
        dom = -W0_SQ * np.sin(th) - GAMMA * om
        if self.c_d:
            dom = dom - self.c_d * om * np.abs(om)
        if self.mu:
            dom = dom - self.mu * np.tanh(om / 0.05)
        if self.m_mag:
            tw = _wrap(th)
            dom = dom - self.m_mag * tw * np.exp(-(tw**2) / (2 * MAG_W**2))
        return dom + drive

    def _regime(self, x: np.ndarray) -> np.ndarray:
        return np.where(np.abs(x[:, 1]) < 1.0, "prior holds", "prior breaks")

    def build(self) -> TaskData:
        rng = self.rng()
        m = self.n_traj
        amp = rng.uniform(0.0, 2.0, m)
        y0 = np.stack([rng.uniform(-np.pi, np.pi, m), rng.uniform(-2, 2, m)], axis=1)

        def f(y, t):
            th, om = y[:, 0], y[:, 1]
            return np.stack([om, self._true_domega(th, om, amp * np.cos(OMEGA * t))], axis=1)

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
        meta = pd.DataFrame({"unit": traj, "series": traj, "time": tt.reshape(-1), "regime": self._regime(x)})
        is_ood = amp[traj] > 1.3
        idx_id = np.flatnonzero(~is_ood)
        sp = split_by_unit(traj[idx_id], seed=self.split_seed)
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

    def _params(self) -> dict[str, PhysicalParameter]:
        gamma = PhysicalParameter(self.gamma0, learnable=self.learn_gamma, positive=self.learn_gamma)
        return {"w0_sq": PhysicalParameter(W0_SQ), "gamma": gamma}

    def physics(self) -> ODEPhysics:
        return ODEPhysics(_prior_rhs, [0, 1], DT, self._params(), substeps=10)

    def physics_branches(self) -> dict[str, Physics]:
        coulomb = {**self._params(), "mu": PhysicalParameter(0.05, learnable=True, positive=True)}
        return {
            "prior": self.physics(),
            "small_angle": ODEPhysics(_small_angle_rhs, [0, 1], DT, self._params(), substeps=10),
            "coulomb": ODEPhysics(_coulomb_rhs, [0, 1], DT, coulomb, substeps=10),
        }

    def library(self) -> Library:
        return pendulum_library()

    def true_map(self, x: np.ndarray) -> np.ndarray:
        """RK4 of the true field from each input state over dt, 40 substeps."""
        x = np.asarray(x, float)
        s = x[:, :2].copy()
        h = DT / 40

        def f(s, tau):
            return np.stack([s[:, 1], self._true_domega(s[:, 0], s[:, 1], _drive(x, tau))], axis=1)

        for i in range(40):
            t = i * h
            k1 = f(s, t)
            k2 = f(s + 0.5 * h * k1, t + 0.5 * h)
            k3 = f(s + 0.5 * h * k2, t + 0.5 * h)
            k4 = f(s + h * k3, t + h)
            s = s + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        return s


@register
class PendulumDrag(Pendulum):
    name = "pendulum_drag"
    summary = "Driven pendulum with unmodelled quadratic drag only; the drag term is in the library."
    prior = "Driven pendulum with linear damping only."
    library_status = "oracle"
    true_terms: ClassVar[dict[str, dict[str, float]]] = {"omega": {"omega|omega|": -C_D}}
    mu = 0.0


@register
class PendulumDragInverse(PendulumDrag):
    name = "pendulum_drag_inverse"
    summary = "The drag pendulum with the linear damping gamma unknown (starts at 0.3, true 0.1)."
    prior = "Driven pendulum with linear damping, gamma learnable."
    true_parameters: ClassVar[dict[str, float]] = {"gamma": GAMMA}
    learn_gamma = True
    gamma0 = 0.3


@register
class PendulumMagnet(Pendulum):
    name = "pendulum_magnet"
    summary = "Driven pendulum with a localised magnetic restoring force near the bottom, in no library."
    prior = "Driven pendulum with linear damping only."
    breaks = "Near the bottom (|theta| < 0.6), where the magnet acts."
    library_status = "unseen"
    c_d = 0.0
    mu = 0.0
    m_mag = 2.0

    def _regime(self, x: np.ndarray) -> np.ndarray:
        return np.where(np.abs(x[:, 0]) < 0.6, "prior breaks", "prior holds")
