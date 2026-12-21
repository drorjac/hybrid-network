"""Seven model families behind one interface.

Every model maps raw inputs `x` (n, d_in) to a `Prediction` whose `y` has
the raw units of the target. Networks see standardised inputs and predict
standardised outputs; the scales are buffers set from the training split by
`set_scales`.

physics   y = P(x; theta)
nn        y = f(x)
residual  y = P(x; theta) + f([x, P])
gated     y = g P + (1 - g) f(x),  g = sigmoid(h([x, P, f]))
pinn      y = f(x), trained with a physics residual on collocation points
symres    y = M(x) + alpha kappa(x) f([x, M]),  M = P + sparse symbolic term
mixture   y = sum_k pi_k(x) E_k(x) + alpha kappa(x) f([x, Ebar])

The last two live in `sparse_hybrids` (DESIGN_V2).
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import torch
from torch import nn

from .physics import Physics

if TYPE_CHECKING:
    from .data import TaskData
    from .symbolic import Library

Tensor = torch.Tensor

FAMILIES = ("physics", "nn", "residual", "gated", "pinn", "symres", "mixture")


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

    The remaining fields configure `symres` and `mixture` (DESIGN_V2 1.1):
    lib: "task", "none", "minus" (without the task's true terms) or
        "dense" (all terms, ridge, no selection).
    lib_taus, lib_ridge, lib_rounds: STLSQ thresholds, ridge, rounds.
    lib_max_rows, lib_min_units, lib_folds: stage-A rows, the minimum
        number of training units for a library, and the unit folds.
    stack_folds: unit folds for the out-of-fold stacking of `mixture`.
    lm_iters, rank_rtol, alias_tol: Levenberg-Marquardt iterations, the
        rank tolerance and the aliasing ratio.
    ortho_weight: weight of the projection penalty (0 disables).
    support, support_k, support_q, support_s, support_ref: the kernel.
    shrink: fit alpha on the calibration units (False: alpha = 1).
    use_net: include the network.
    staged: freeze theta and xi after stage A.
    mix_gate: "support", "local" or "global"; mix_convex: the network as a
        convex branch; mix_symbolic: experts with symbolic corrections.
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
    lib: str = "task"
    lib_taus: tuple[float, ...] = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05)
    lib_ridge: float = 1e-5
    lib_rounds: int = 4
    lib_max_rows: int = 6000
    lib_min_units: int = 5
    lib_folds: int = 5
    stack_folds: int = 5
    lm_iters: int = 50
    rank_rtol: float = 1e-8
    alias_tol: float = 1e-3
    ortho_weight: float = 10.0
    support: bool = True
    support_k: int = 10
    support_q: float = 0.99
    support_s: float = 0.5
    support_ref: int = 2048
    shrink: bool = True
    use_net: bool = True
    staged: bool = True
    mix_gate: str = "support"
    mix_convex: bool = False
    mix_symbolic: bool = True


class Prediction(NamedTuple):
    y: Tensor
    physics: Tensor | None = None
    network: Tensor | None = None
    gate: Tensor | None = None
    symbolic: Tensor | None = None  # S(x), output units
    support: Tensor | None = None  # kappa(x), (n, 1)
    weights: Tensor | None = None  # pi(x), (n, K) or (n, K + 1)
    experts: Tensor | None = None  # E_k(x), (n, d_out, K)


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

    # -- hooks of the training loop; no-ops for the first five families --
    def prefit(self, task: Any, data: TaskData, cfg: Any) -> TaskData | None:
        """Work before the training loop; may return the data it should use."""
        return None

    def postfit(self, task: Any, data: TaskData) -> None:
        """Work after the best weights are loaded."""

    def extra_loss(self, x: Tensor, out: Prediction, idx: np.ndarray) -> Tensor:
        """A term added to the training loss of the minibatch rows `idx`."""
        return x.new_zeros(())

    @contextlib.contextmanager
    def rows(self, split: str, idx: np.ndarray | None = None) -> Iterator[None]:
        """Tell `forward` which rows of a split it sees, so it can use
        cached per-row values."""
        yield

    def summary(self) -> dict:
        """Fitted quantities beyond the weights, for the results table."""
        return {}

    def physical_parameters(self) -> dict[str, float]:
        return self.physics.physical_parameters()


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
    family: str,
    physics: Physics,
    d_in: int,
    d_out: int,
    cfg: ModelConfig | None = None,
    branches: Mapping[str, Physics] | None = None,
    library: Library | None = None,
) -> HybridModel:
    """A model of `family` around `physics`. `branches` (alternative priors)
    and `library` (candidate terms) are used by `symres` and `mixture`."""
    if family in ("symres", "mixture"):
        from . import sparse_hybrids

        cls = sparse_hybrids.SymbolicResidualHybrid if family == "symres" else sparse_hybrids.PhysicsMixture
        return cls(physics, d_in, d_out, cfg or ModelConfig(), branches=branches, library=library)
    if family not in _CLASSES:
        raise ValueError(f"unknown family {family!r}; choose from {FAMILIES}")
    return _CLASSES[family](physics, d_in, d_out, cfg or ModelConfig())


def n_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
