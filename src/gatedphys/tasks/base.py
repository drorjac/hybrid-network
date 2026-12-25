"""The `Task` interface and the task registry."""

from __future__ import annotations

from collections.abc import Callable
from typing import ClassVar

import numpy as np
import torch

from ..data import TaskData
from ..physics import Physics

Tensor = torch.Tensor
Predictor = Callable[[Tensor], Tensor]


class Task:
    """A benchmark problem: data with fixed splits, a physics prior, and
    optionally a physics residual.

    Subclasses set the class attributes and implement `build()` and
    `physics()`. `load()` caches the data, so repeated calls are cheap.
    """

    name: ClassVar[str] = "task"
    kind: ClassVar[str] = "simulated"  # or "real"
    summary: ClassVar[str] = ""
    prior: ClassVar[str] = ""  # what the physics prior assumes
    breaks: ClassVar[str] = ""  # where and why the prior fails
    ood: ClassVar[str] = ""  # what the out-of-distribution split holds
    #: true values of hidden physical parameters, for inverse problems
    true_parameters: ClassVar[dict[str, float]] = {}

    def __init__(self) -> None:
        self._data: TaskData | None = None

    # -- to implement -------------------------------------------------------
    def build(self) -> TaskData:
        raise NotImplementedError

    def physics(self) -> Physics:
        """A fresh physics prior (fresh learnable parameters)."""
        raise NotImplementedError

    # -- optional -----------------------------------------------------------
    def residual(self, fn: Predictor, x: Tensor, physics: Physics) -> Tensor | None:
        """The physics residual of predictor `fn` at collocation inputs `x`,
        in the units of the target. None when the task has none."""
        return None

    def collocation(self, data: TaskData, n: int, rng: np.random.Generator) -> np.ndarray:
        """Unlabelled inputs for the residual. Default: rows of the training
        inputs. A task may sample its whole input domain instead."""
        tr = data.splits["train"]
        return data.x[rng.choice(tr, size=min(n, len(tr)), replace=len(tr) < n)]

    def available(self) -> bool:
        """False when the task's data are not on this machine."""
        return True

    # -- provided -----------------------------------------------------------
    def load(self) -> TaskData:
        if self._data is None:
            self._data = self.build()
        return self._data

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"


_REGISTRY: dict[str, type[Task]] = {}


def register(cls: type[Task]) -> type[Task]:
    """Class decorator: add a task to the registry under `cls.name`."""
    if cls.name in _REGISTRY and _REGISTRY[cls.name] is not cls:
        raise ValueError(f"task {cls.name!r} is already registered")
    _REGISTRY[cls.name] = cls
    return cls


def get(name: str) -> Task:
    """A new instance of the registered task `name`."""
    try:
        return _REGISTRY[name]()
    except KeyError:
        raise KeyError(f"unknown task {name!r}; known: {sorted(_REGISTRY)}") from None


def names(kind: str | None = None) -> list[str]:
    """Registered task names, optionally only "simulated" or "real"."""
    return [n for n, c in _REGISTRY.items() if kind is None or c.kind == kind]
