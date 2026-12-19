"""Benchmark tasks. `get(name)` returns a task, `names()` lists them.

Importing this package registers every built-in task.
"""

from . import battery_sim, heat, lotka_volterra, oscillator, pendulum, rain_sensor  # noqa: F401
from .base import Task, get, names, register

__all__ = ["Task", "get", "names", "register"]
