"""gatedphys: hybrid physics + ML models and a benchmark for them."""

from . import config, tasks
from .api import compare
from .data import TaskData
from .models import FAMILIES, ModelConfig, Prediction, make_model
from .physics import CallablePhysics, ODEPhysics, PhysicalParameter, Physics
from .training import FitResult, TrainConfig, build_model, fit

__version__ = "0.2.0"

__all__ = [
    "FAMILIES",
    "CallablePhysics",
    "FitResult",
    "ModelConfig",
    "ODEPhysics",
    "PhysicalParameter",
    "Physics",
    "Prediction",
    "TaskData",
    "TrainConfig",
    "build_model",
    "compare",
    "config",
    "fit",
    "make_model",
    "tasks",
]
