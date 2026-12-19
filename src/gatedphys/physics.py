"""Physics priors.

A physics prior is a `torch.nn.Module` that maps raw inputs `x` of shape
(n, d_in) to raw predictions of shape (n, d_out). Three ways to make one:

- subclass `Physics` and write `forward(x)`;
- wrap a function, `CallablePhysics(fn, params)`, where `fn(x, p)` gets the
  current physical parameters as a dict of tensors;
- give an ODE right-hand side, `ODEPhysics(rhs, state_cols, dt, params)`; the
  prior integrates the state in `x[:, state_cols]` over `dt` with RK4.

Physical parameters are declared with `PhysicalParameter`. A learnable one
is trained with the rest of the model, which is how an inverse problem is
set up: the task hides the true value and the fitted value is read back with
`physical_parameters()`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import nn

from .utils import DTYPE

Tensor = torch.Tensor


@dataclass(frozen=True)
class PhysicalParameter:
    """A named physical constant.

    value: initial (or known) value.
    learnable: fit it by gradient descent with the model.
    positive: store log(value), so it stays positive while training.
    bounds: clamp to (low, high) when read.
    """

    value: float
    learnable: bool = False
    positive: bool = False
    bounds: tuple[float, float] | None = None


class Physics(nn.Module):
    """Base class of physics priors. Subclasses implement `forward(x)`."""

    def __init__(self, params: Mapping[str, PhysicalParameter] | None = None):
        super().__init__()
        self._specs: dict[str, PhysicalParameter] = {}
        self.raw = nn.ParameterDict()
        for name, spec in (params or {}).items():
            self.add_parameter(name, spec)

    def add_parameter(self, name: str, spec: PhysicalParameter) -> None:
        v = math.log(spec.value) if spec.positive else spec.value
        self.raw[name] = nn.Parameter(torch.tensor(v, dtype=DTYPE), requires_grad=spec.learnable)
        self._specs[name] = spec

    def p(self, name: str) -> Tensor:
        """The current value of a physical parameter, as a scalar tensor."""
        spec = self._specs[name]
        v = self.raw[name]
        if spec.positive:
            v = torch.exp(v)
        if spec.bounds is not None:
            v = v.clamp(*spec.bounds)
        return v

    def params(self) -> dict[str, Tensor]:
        return {name: self.p(name) for name in self._specs}

    def physical_parameters(self) -> dict[str, float]:
        """Current values of all physical parameters, as floats."""
        return {name: float(v.detach()) for name, v in self.params().items()}

    def learnable_names(self) -> list[str]:
        return [n for n, s in self._specs.items() if s.learnable]

    def forward(self, x: Tensor) -> Tensor:  # pragma: no cover - abstract
        raise NotImplementedError


class CallablePhysics(Physics):
    """A prior from a function `fn(x, p) -> y`, `p` a dict of parameter tensors."""

    def __init__(
        self,
        fn: Callable[[Tensor, dict[str, Tensor]], Tensor],
        params: Mapping[str, PhysicalParameter] | None = None,
    ):
        super().__init__(params)
        self.fn = fn

    def forward(self, x: Tensor) -> Tensor:
        y = self.fn(x, self.params())
        return y if y.ndim == 2 else y[:, None]


# rhs(state, x, tau, p) -> d state / dt; tau is the time since the start of the step
RHS = Callable[[Tensor, Tensor, float, dict[str, Tensor]], Tensor]


class ODEPhysics(Physics):
    """One step of a known ODE: the state `x[:, state_cols]` at the start, the
    state after `dt` as the prediction. Other columns of `x` (forcing, phase,
    controls) reach the right-hand side unchanged. Integrated with `substeps`
    classical RK4 steps."""

    def __init__(
        self,
        rhs: RHS,
        state_cols: Sequence[int],
        dt: float,
        params: Mapping[str, PhysicalParameter] | None = None,
        substeps: int = 10,
    ):
        super().__init__(params)
        self.rhs = rhs
        self.state_cols = list(state_cols)
        self.dt = float(dt)
        self.substeps = int(substeps)

    def f(self, s: Tensor, x: Tensor, tau: float) -> Tensor:
        return self.rhs(s, x, tau, self.params())

    def forward(self, x: Tensor) -> Tensor:
        s = x[:, self.state_cols]
        h = self.dt / self.substeps
        p = self.params()
        for i in range(self.substeps):
            t = i * h
            k1 = self.rhs(s, x, t, p)
            k2 = self.rhs(s + 0.5 * h * k1, x, t + 0.5 * h, p)
            k3 = self.rhs(s + 0.5 * h * k2, x, t + 0.5 * h, p)
            k4 = self.rhs(s + h * k3, x, t + h, p)
            s = s + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        return s

    def step_residual(self, y: Tensor, x: Tensor) -> Tensor:
        """Residual of the trapezoid rule for a candidate end state `y`:
        (y - s0) / dt - (f(s0, 0) + f(y, dt)) / 2. Zero (to O(dt^2)) when `y`
        follows the ODE; used as the PINN loss of one-step tasks."""
        s0 = x[:, self.state_cols]
        return (y - s0) / self.dt - 0.5 * (self.f(s0, x, 0.0) + self.f(y, x, self.dt))
