"""1-D heat equation with a heater the prior does not know (the PINN task).

Truth:  u_t = D u_xx + q(x, t) on [0, 1] x [0, 1], u(0, t) = u(1, t) = 0,
        u(x, 0) = sin(pi x) + 0.5 sin(3 pi x),
        q = Q exp(-((x - 0.7) / 0.05)^2) for t >= 0.3, else 0.
Prior:  the analytic solution without q,
        u = exp(-D pi^2 t) sin(pi x) + 0.5 exp(-9 D pi^2 t) sin(3 pi x).

Observations: 16 sensors, every 0.005 time units, noise sd 0.01. Input
(x, t), target u. Training data cover t < 0.6; the OOD split is t >= 0.6,
an extrapolation in time. The PINN residual is u_t - D u_xx plus the
boundary and initial conditions, at points drawn over the whole domain
(they need no labels, so drawing them in the extrapolation window is fair).
"""

from __future__ import annotations

import functools
from typing import ClassVar

import numpy as np
import pandas as pd
import torch

from ..data import TaskData, split_by_unit
from ..physics import CallablePhysics, PhysicalParameter, Physics
from ..symbolic import Feature, Library
from .base import Predictor, Task, register

D_TRUE, Q, T_ON, X_SRC, W_SRC = 0.1, 2.0, 0.3, 0.7, 0.05
T_SPLIT = 0.6


def u0(x):
    return np.sin(np.pi * x) + 0.5 * np.sin(3 * np.pi * x)


def solve_truth(
    q_amp: float = Q, nx: int = 201, t_end: float = 1.0, every_t: float = 0.005
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Explicit finite differences, returns grid x, times t, u (T, nx)."""
    xg = np.linspace(0, 1, nx)
    dx = xg[1] - xg[0]
    h = 0.4 * dx**2 / D_TRUE
    n_out = round(t_end / every_t)
    per = int(np.ceil(every_t / h))
    h = every_t / per
    u = u0(xg)
    q = q_amp * np.exp(-(((xg - X_SRC) / W_SRC) ** 2))
    out = [u.copy()]
    t = 0.0
    for _ in range(n_out):
        for _ in range(per):
            lap = np.zeros_like(u)
            lap[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / dx**2
            u = u + h * (D_TRUE * lap + (q if t >= T_ON else 0.0))
            u[0] = u[-1] = 0.0
            t += h
        out.append(u.copy())
    return xg, np.arange(n_out + 1) * every_t, np.stack(out)


def _prior(x: torch.Tensor, p: dict[str, torch.Tensor]) -> torch.Tensor:
    pos, t = x[:, 0], x[:, 1]
    k = p["D"] * np.pi**2
    return torch.exp(-k * t) * torch.sin(np.pi * pos) + 0.5 * torch.exp(-9 * k * t) * torch.sin(
        3 * np.pi * pos
    )


def _one_mode(x: torch.Tensor, p: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.exp(-p["D"] * np.pi**2 * x[:, 1]) * torch.sin(np.pi * x[:, 0])


def _uniform_source(x: torch.Tensor, p: dict[str, torch.Tensor]) -> torch.Tensor:
    pos, t = x[:, 0], x[:, 1]
    D = p["D"]
    out = _prior(x, p)
    for n in (1, 3, 5, 7):
        k = D * n**2 * np.pi**2
        out = out + 4 * p["s"] / (D * n**3 * np.pi**3) * (1 - torch.exp(-k * t)) * torch.sin(n * np.pi * pos)
    return out


def _heat_mode(z: torch.Tensor, x: torch.Tensor, tau: float, p: dict, j: int) -> torch.Tensor:
    dt = torch.relu(x[:, 1] - T_ON)
    return torch.sin(j * np.pi * x[:, 0]) * (1 - torch.exp(-p["D"] * j**2 * np.pi**2 * dt))


def heat_library() -> Library:
    """g_j = sin(j pi x)(1 - exp(-D j^2 pi^2 (t - 0.3)_+)), j = 1..12: the
    modes switched on with the heater (oracle switch-on time)."""

    feats = [Feature(f"g{j}", functools.partial(_heat_mode, j=j)) for j in range(1, 13)]
    return Library(feats, "output", [0], ["u"])


@register
class Heat(Task):
    name = "heat"
    summary = "1-D heat equation from 16 noisy sensors, with an unmodelled heater from t = 0.3."
    prior = "Pure diffusion, analytic solution, D known."
    breaks = "Near the heater once it is on (t >= 0.3), and everywhere its heat diffuses to."
    ood = "Times t >= 0.6, beyond the training window."

    learn_D = False
    q_amp = Q
    library_status = "oracle"
    _truth: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    def build(self) -> TaskData:
        rng = self.rng()
        xg, tg, U = solve_truth(self.q_amp)
        sensors = np.linspace(0.04, 0.96, 16)
        Us = np.stack([np.interp(sensors, xg, row) for row in U])  # (T, 16)
        tt, ss = np.meshgrid(tg, sensors, indexing="ij")
        x = np.stack([ss.ravel(), tt.ravel()], axis=1)
        y = Us.ravel() + rng.normal(0, 0.01, Us.size)
        block = np.floor(tt.ravel() / 0.05).astype(int)
        meta = pd.DataFrame(
            {
                "unit": block,
                "series": np.round(ss.ravel(), 3),
                "time": tt.ravel(),
                "regime": np.where((tt.ravel() < T_ON) | (self.q_amp == 0), "prior holds", "prior breaks"),
            }
        )
        early = np.flatnonzero(tt.ravel() < T_SPLIT)
        sp = split_by_unit(block[early], seed=self.split_seed)
        splits = {k: early[v] for k, v in sp.items()}
        splits["ood"] = np.flatnonzero(tt.ravel() >= T_SPLIT)
        return TaskData(x, y, splits, meta, ["x", "t"], ["u"])

    def _d(self) -> PhysicalParameter:
        return PhysicalParameter(0.05 if self.learn_D else D_TRUE, learnable=self.learn_D, positive=True)

    def physics(self) -> Physics:
        return CallablePhysics(_prior, {"D": self._d()})

    def physics_branches(self) -> dict[str, Physics]:
        return {
            "prior": self.physics(),
            "one_mode": CallablePhysics(_one_mode, {"D": self._d()}),
            "uniform_source": CallablePhysics(
                _uniform_source, {"D": self._d(), "s": PhysicalParameter(0.0, learnable=True)}
            ),
        }

    def library(self) -> Library:
        return heat_library()

    def true_map(self, x: np.ndarray) -> np.ndarray:
        """The noise-free solution at the sensor inputs (on the solver's time grid)."""
        if self._truth is None:
            self._truth = solve_truth(self.q_amp)
        xg, tg, U = self._truth
        x = np.asarray(x, float)
        ti = np.clip(np.round(x[:, 1] / (tg[1] - tg[0])).astype(int), 0, len(tg) - 1)
        out = np.empty(len(x))
        for i in np.unique(ti):
            sel = ti == i
            out[sel] = np.interp(x[sel, 0], xg, U[i])
        return out[:, None]

    def residual(self, fn: Predictor, x: torch.Tensor, physics: Physics) -> torch.Tensor:
        n = x.shape[0]
        u = fn(x)[:, 0]
        g = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
        u_x, u_t = g[:, 0], g[:, 1]
        u_xx = torch.autograd.grad(u_x.sum(), x, create_graph=True)[0][:, 0]
        pde = u_t - physics.p("D") * u_xx
        # boundary and initial conditions on a quarter of the points each
        m = max(1, n // 4)
        tb = x[:m, 1:2].detach()
        xb = torch.cat([torch.zeros_like(tb), tb], 1), torch.cat([torch.ones_like(tb), tb], 1)
        bc = torch.cat([fn(xb[0])[:, 0], fn(xb[1])[:, 0]])
        xi = x[:m, 0:1].detach()
        ic = fn(torch.cat([xi, torch.zeros_like(xi)], 1))[:, 0] - torch.as_tensor(
            u0(xi.numpy()[:, 0]), dtype=x.dtype
        )
        return torch.cat([pde, bc, ic])[:, None]

    def collocation(self, data: TaskData, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(0, 1, size=(n, 2)).astype(np.float32)


@register
class HeatInverse(Heat):
    name = "heat_inverse"
    summary = "The heat task with the diffusivity D unknown (starts at 0.05, true 0.1)."
    prior = "Pure diffusion with a learnable D."
    true_parameters: ClassVar[dict[str, float]] = {"D": D_TRUE}
    learn_D = True


@register
class HeatExact(Heat):
    name = "heat_exact"
    summary = "Control: the heat task without the heater, so the prior is exact."
    prior = "Pure diffusion, analytic solution, D known (exact here)."
    breaks = "Nowhere: this is the control where the prior is right."
    q_amp = 0.0
