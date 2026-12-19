"""Five model families behind one interface.

Every model maps raw inputs `x` (n, d_in) to a `Prediction` whose `y` has
the raw units of the target. Networks see standardised inputs and predict
standardised outputs; the scales are buffers set from the training split by
`set_scales`.

physics   y = P(x; theta)
nn        y = f(x)
residual  y = P(x; theta) + f([x, P])
gated     y = g P + (1 - g) f(x),  g = sigmoid(h([x, P, f]))
pinn      y = f(x), trained with a physics residual on collocation points
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn

from .physics import Physics

Tensor = torch.Tensor

FAMILIES = ("physics", "nn", "residual", "gated", "pinn")


@dataclass
class ModelConfig:
    """Architecture options. Defaults are the benchmark's.

    hidden, layers: width and depth of every MLP.
    gate_hidden: width of the gate's hidden layer.
    gate_inputs: what the gate sees: "all" (x and both branch outputs),
        "x" (inputs only), "preds" (branch outputs only), or "fixed" (no
        gate: a constant blend `gate_fixed`).
    gate_per_output: one gate per output instead of one per sample.
    aux_weight: weight of each branch's own loss in the gated model, so
        neither branch stops learning when the gate saturates.
    physics_weight: weight of the task's physics residual in the loss. The
        PINN family uses `pinn_weight` when this is None; other families
        use 0.
    n_colloc: collocation points per step for the residual.
    """

    hidden: int = 64
    layers: int = 2
    gate_hidden: int = 16
    gate_inputs: str = "all"
    gate_fixed: float = 0.5
    gate_per_output: bool = False
    aux_weight: float = 0.1
    physics_weight: float | None = None
    pinn_weight: float = 1.0
    n_colloc: int = 256


class Prediction(NamedTuple):
    y: Tensor
    physics: Tensor | None = None
    network: Tensor | None = None
    gate: Tensor | None = None


def mlp(d_in: int, d_out: int, hidden: int, layers: int, zero_last: bool = False) -> nn.Sequential:
    mods: list[nn.Module] = []
    d = d_in
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), nn.SiLU()]
        d = hidden
    last = nn.Linear(d, d_out)
    if zero_last:
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
    mods.append(last)
    return nn.Sequential(*mods)


class HybridModel(nn.Module):
    """Base class. `physics` is kept by every family, so learnable physical
    parameters exist (and can be fitted through the residual) even when the
    prediction does not use the prior."""

    family = "base"
    x_mu: Tensor
    x_sd: Tensor
    y_mu: Tensor
    y_sd: Tensor

    def __init__(self, physics: Physics, d_in: int, d_out: int, cfg: ModelConfig):
        super().__init__()
        self.physics = physics
        self.cfg = cfg
        self.d_in, self.d_out = d_in, d_out
        self.register_buffer("x_mu", torch.zeros(d_in))
        self.register_buffer("x_sd", torch.ones(d_in))
        self.register_buffer("y_mu", torch.zeros(d_out))
        self.register_buffer("y_sd", torch.ones(d_out))

    def set_scales(self, x: Tensor, y: Tensor) -> None:
        with torch.no_grad():
            self.x_mu.copy_(x.mean(0))
            self.x_sd.copy_(x.std(0).clamp_min(1e-6))
            self.y_mu.copy_(y.mean(0))
            self.y_sd.copy_(y.std(0).clamp_min(1e-6))

    def xs(self, x: Tensor) -> Tensor:
        return (x - self.x_mu) / self.x_sd

    def ys(self, y: Tensor) -> Tensor:
        return (y - self.y_mu) / self.y_sd

    def unscale(self, z: Tensor) -> Tensor:
        return self.y_mu + self.y_sd * z

    @property
    def physics_weight(self) -> float:
        w = self.cfg.physics_weight
        if w is None:
            return self.cfg.pinn_weight if self.family == "pinn" else 0.0
        return float(w)

    def forward(self, x: Tensor) -> Prediction:  # pragma: no cover - abstract
        raise NotImplementedError

    def predict(self, x: Tensor) -> Tensor:
        return self.forward(x).y


class PhysicsOnly(HybridModel):
    family = "physics"

    def forward(self, x: Tensor) -> Prediction:
        p = self.physics(x)
        return Prediction(p, physics=p)


class NNOnly(HybridModel):
    family = "nn"

    def __init__(self, physics: Physics, d_in: int, d_out: int, cfg: ModelConfig):
        super().__init__(physics, d_in, d_out, cfg)
        self.net = mlp(d_in, d_out, cfg.hidden, cfg.layers)

    def forward(self, x: Tensor) -> Prediction:
        d = self.unscale(self.net(self.xs(x)))
        return Prediction(d, network=d)


class PINN(NNOnly):
    """A network trained with the task's physics residual in the loss."""

    family = "pinn"


def _clip_std(z: Tensor) -> Tensor:
    # a prior can be far off where it breaks; keep network inputs bounded
    return z.clamp(-10.0, 10.0)


class ResidualHybrid(HybridModel):
    """The prior plus a learned correction. The correction starts at zero,
    so training starts from the prior."""

    family = "residual"

    def __init__(self, physics: Physics, d_in: int, d_out: int, cfg: ModelConfig):
        super().__init__(physics, d_in, d_out, cfg)
        self.net = mlp(d_in + d_out, d_out, cfg.hidden, cfg.layers, zero_last=True)

    def forward(self, x: Tensor) -> Prediction:
        p = self.physics(x)
        z = torch.cat([self.xs(x), _clip_std(self.ys(p))], dim=1)
        corr = self.y_sd * self.net(z)
        return Prediction(p + corr, physics=p, network=corr)


class GatedHybrid(HybridModel):
    """g P + (1 - g) f, with a learned gate g in [0, 1] that weighs the prior."""

    family = "gated"

    def __init__(self, physics: Physics, d_in: int, d_out: int, cfg: ModelConfig):
        super().__init__(physics, d_in, d_out, cfg)
        self.net = mlp(d_in, d_out, cfg.hidden, cfg.layers)
        n_g = d_out if cfg.gate_per_output else 1
        g_in = {"all": d_in + 2 * d_out, "x": d_in, "preds": 2 * d_out + d_out}.get(cfg.gate_inputs, 0)
        self.gate = (
            nn.Sequential(nn.Linear(g_in, cfg.gate_hidden), nn.Tanh(), nn.Linear(cfg.gate_hidden, n_g))
            if g_in
            else None
        )

    def gate_value(self, x: Tensor, p: Tensor, d: Tensor) -> Tensor:
        if self.gate is None:
            return torch.full((x.shape[0], 1), self.cfg.gate_fixed, device=x.device)
        ps, ds = _clip_std(self.ys(p)), self.ys(d)
        if self.cfg.gate_inputs == "x":
            z = self.xs(x)
        elif self.cfg.gate_inputs == "preds":
            z = torch.cat([ps, ds, ps - ds], dim=1)
        else:
            z = torch.cat([self.xs(x), ps, ds], dim=1)
        return torch.sigmoid(self.gate(z))

    def forward(self, x: Tensor) -> Prediction:
        p = self.physics(x)
        d = self.unscale(self.net(self.xs(x)))
        g = self.gate_value(x, p, d)
        return Prediction(g * p + (1 - g) * d, physics=p, network=d, gate=g)


_CLASSES: dict[str, type[HybridModel]] = {
    "physics": PhysicsOnly,
    "nn": NNOnly,
    "residual": ResidualHybrid,
    "gated": GatedHybrid,
    "pinn": PINN,
}


def make_model(
    family: str, physics: Physics, d_in: int, d_out: int, cfg: ModelConfig | None = None
) -> HybridModel:
    """A model of `family` around `physics`."""
    if family not in _CLASSES:
        raise ValueError(f"unknown family {family!r}; choose from {FAMILIES}")
    return _CLASSES[family](physics, d_in, d_out, cfg or ModelConfig())


def n_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
