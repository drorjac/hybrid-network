"""The `Task` interface and the task registry."""

from __future__ import annotations

import zlib
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import torch

from ..data import TaskData
from ..physics import Physics

if TYPE_CHECKING:
    from ..symbolic import Library

Tensor = torch.Tensor
Predictor = Callable[[Tensor], Tensor]


def _name_key(name: str) -> int:
    """A stable integer from a task name (CRC-32), the same on every run."""
    return zlib.crc32(name.encode())


class Task:
    """A benchmark problem: data with fixed splits, a physics prior, and
    optionally a physics residual.

    Subclasses set the class attributes and implement `build()` and
    `physics()`. `load()` caches the data, so repeated calls are cheap.

    `data_seed` sets every random draw of a simulated task and the seed of
    its unit-level split. At `data_seed = 0` a task draws from
    `default_rng(0)` and splits with seed 0, which reproduces the data of
    the first benchmark. A non-zero seed spawns three independent streams
    from `SeedSequence([crc32(name), data_seed])`: the simulation, the
    split and the model seed of every variant on that dataset (protocol
    amendment 1, A3). Real-data tasks accept only `data_seed = 0`.
    """

    name: ClassVar[str] = "task"
    kind: ClassVar[str] = "simulated"  # or "real"
    summary: ClassVar[str] = ""
    prior: ClassVar[str] = ""  # what the physics prior assumes
    breaks: ClassVar[str] = ""  # where and why the prior fails
    ood: ClassVar[str] = ""  # what the out-of-distribution split holds
    #: true values of hidden physical parameters, for inverse problems
    true_parameters: ClassVar[dict[str, float]] = {}
    #: true library terms, {target: {feature: coefficient}}, for recovery scores
    true_terms: ClassVar[dict[str, dict[str, float]]] = {}
    #: "oracle", "partial", "generic" or "unseen" (DESIGN_V2 6.3)
    library_status: ClassVar[str] = "generic"
    #: input columns of the default library; None: the first min(d_in, 6)
    library_cols: ClassVar[tuple[int, ...] | None] = None

    def __init__(self, data_seed: int = 0) -> None:
        if self.kind == "real" and data_seed != 0:
            raise ValueError(f"{self.name} is a real-data task; only data_seed = 0 exists")
        self.data_seed = int(data_seed)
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

    def physics_branches(self) -> dict[str, Physics]:
        """Alternative priors for the mixture family, the task's own first."""
        return {"prior": self.physics()}

    def library(self) -> Library | None:
        """Candidate terms for the symbolic correction. None: the default
        library of `symbolic.default_library`."""
        return None

    def true_map(self, x: np.ndarray) -> np.ndarray | None:
        """The noise-free target at inputs `x`, when the task can compute it."""
        return None

    # -- provided -----------------------------------------------------------
    def _streams(self) -> list[np.random.SeedSequence]:
        return np.random.SeedSequence([_name_key(self.name), self.data_seed]).spawn(3)

    def rng(self) -> np.random.Generator:
        """The generator of the task's simulation draws."""
        if self.data_seed == 0:
            return np.random.default_rng(0)
        return np.random.default_rng(self._streams()[0])

    @property
    def split_seed(self) -> int | np.random.SeedSequence:
        """The seed of the unit-level train/val/test split."""
        return 0 if self.data_seed == 0 else self._streams()[1]

    @property
    def model_seed(self) -> int | None:
        """The model seed shared by every variant on this dataset; None at
        `data_seed = 0`, where the job's own seed is used."""
        if self.data_seed == 0:
            return None
        return int(self._streams()[2].generate_state(1)[0] % 2**31)

    def load(self) -> TaskData:
        if self._data is None:
            self._data = self.build()
        return self._data

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r}, data_seed={self.data_seed})"


_REGISTRY: dict[str, type[Task]] = {}


def register(cls: type[Task]) -> type[Task]:
    """Class decorator: add a task to the registry under `cls.name`."""
    if cls.name in _REGISTRY and _REGISTRY[cls.name] is not cls:
        raise ValueError(f"task {cls.name!r} is already registered")
    _REGISTRY[cls.name] = cls
    return cls


def get(name: str, **kwargs: Any) -> Task:
    """A new instance of the registered task `name`; `kwargs` (for example
    `data_seed`) go to its constructor."""
    try:
        cls = _REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown task {name!r}; known: {sorted(_REGISTRY)}") from None
    return cls(**kwargs)


def names(kind: str | None = None) -> list[str]:
    """Registered task names, optionally only "simulated" or "real"."""
    return [n for n, c in _REGISTRY.items() if kind is None or c.kind == kind]
