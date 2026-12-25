"""Benchmark configuration as a dataclass, read from YAML.

Example (`configs/benchmark.yaml`)::

    out: results/benchmark
    seeds: [0, 1, 2, 3, 4]
    curve_seeds: [0, 1, 2]
    suites: [main, pinn, gate, curves]
    tasks: all            # or a list of names; tasks without data are skipped
    workers: 7
    device: cpu           # or auto, gpu, cuda, mps
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class BenchConfig:
    out: str = "results/benchmark"
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    curve_seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    suites: list[str] = field(default_factory=lambda: ["main", "pinn", "gate", "curves"])
    tasks: list[str] | str = "all"
    workers: int | None = None
    device: str = "cpu"

    @classmethod
    def from_yaml(cls, path: str | Path) -> BenchConfig:
        raw = yaml.safe_load(Path(path).read_text()) or {}
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"unknown keys in {path}: {sorted(unknown)}")
        return cls(**raw)

    def task_names(self) -> list[str]:
        from . import tasks

        names = tasks.names() if self.tasks == "all" else list(self.tasks)
        return [n for n in names if tasks.get(n).available()]
