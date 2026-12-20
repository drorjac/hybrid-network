"""Benchmark tasks. `get(name)` returns a task, `names()` lists them.

Importing this package registers every built-in task.
"""

from . import (  # noqa: F401
    battery_sim,
    cml,
    heat,
    lotka_volterra,
    nasa_battery,
    oscillator,
    pendulum,
    rain_sensor,
    real_gas,
    solar,
)
from .base import Task, get, names, register

__all__ = ["Task", "get", "names", "register"]
