"""One trainer for every model family.

Loss, in standardised target units (target minus mean, over its sd):

    L = MSE(y_hat, y)
      + aux_weight * [MSE(P, y) + MSE(f, y)]          gated family only
      + physics_weight * mean(residual(x_c) / sd_y)^2 when the task has one

      + model.extra_loss(...)                         symres projection penalty

Adam on minibatches drawn with replacement, `steps_per_epoch` steps an
epoch, early stopping on the validation MSE; the best weights are kept.
`symres` and `mixture` run stage A in `model.prefit` and stop on half of
the validation units; `model.postfit` fits their shrinkage.
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from .data import SPLITS, TaskData
from .metrics import regression_metrics
from .models import HybridModel, ModelConfig, make_model
from .tasks.base import Task
from .utils import as_tensor, get_logger, seed_everything

log = get_logger("training")


@dataclass
class TrainConfig:
    """Optimisation options. Defaults are the benchmark's."""

    seed: int = 0
    lr: float = 3e-3
    weight_decay: float = 0.0
    batch_size: int = 256
    max_epochs: int = 200
    patience: int = 25
    steps_per_epoch: int = 50
    grad_clip: float = 5.0
    train_fraction: float = 1.0


@dataclass
class FitResult:
    model: HybridModel
    metrics: dict[str, dict[str, float]]
    predictions: dict[str, dict[str, np.ndarray]]
    physical_parameters: dict[str, float]
    epochs: int
    seconds: float
    history: list[float] = field(default_factory=list)
    extras: dict = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)


def build_model(family: str, task: Task, cfg: ModelConfig | None = None, seed: int = 0) -> HybridModel:
    """A model of `family` for `task`, with a fresh physics prior. The
    initial weights are drawn with `seed`."""
    data = task.load()
    seed_everything(seed)
    if family in ("symres", "mixture"):
        from .symbolic import default_library

        lib = task.library()
        if lib is None:
            lib = default_library(task)
        return make_model(
            family,
            task.physics(),
            data.x.shape[1],
            data.y.shape[1],
            cfg,
            branches=task.physics_branches(),
            library=lib,
        )
    return make_model(family, task.physics(), data.x.shape[1], data.y.shape[1], cfg)


def _mse(a: torch.Tensor, b: torch.Tensor, sd: torch.Tensor) -> torch.Tensor:
    return (((a - b) / sd) ** 2).mean()


def _loss(model: HybridModel, task: Task, x, y, xc, idx: np.ndarray | None = None) -> torch.Tensor:
    out = model(x)
    sd = model.y_sd
    loss = _mse(out.y, y, sd)
    if model.family == "gated" and model.cfg.aux_weight > 0:
        aux = _mse(out.network, y, sd)
        if model.physics.learnable_names():
            aux = aux + _mse(out.physics, y, sd)
        loss = loss + model.cfg.aux_weight * aux
    w = model.physics_weight
    if w > 0 and xc is not None:
        r = task.residual(model.predict, xc, model.physics)
        if r is not None:
            loss = loss + w * ((r / sd) ** 2).mean()
    if idx is not None:
        loss = loss + model.extra_loss(x, out, idx)
    return loss


@torch.no_grad()
def predict_split(model: HybridModel, x: np.ndarray, batch: int = 8192) -> dict[str, np.ndarray]:
    """Prediction and its parts for every row of `x`."""
    model.eval()
    parts: dict[str, list[np.ndarray]] = {}
    for i in range(0, len(x), batch):
        out = model(as_tensor(x[i : i + batch]))
        for k, v in out._asdict().items():
            if v is not None:
                parts.setdefault(k, []).append(v.numpy())
    return {k: np.concatenate(v) for k, v in parts.items()}


def evaluate(model: HybridModel, data: TaskData) -> tuple[dict, dict]:
    metrics, preds = {}, {}
    for split in SPLITS:
        if split not in data.splits or len(data.splits[split]) == 0:
            continue
        x, y, _ = data.part(split)
        p = predict_split(model, x)
        m: dict[str, Any] = regression_metrics(p["y"], y, data.y_scale)
        if "gate" in p:
            m["gate_mean"] = float(p["gate"].mean())
        if "support" in p:
            m["support_mean"] = float(p["support"].mean())
        if "weights" in p:
            names = getattr(model, "branch_names", None) or [str(i) for i in range(p["weights"].shape[1])]
            w = p["weights"].mean(0)
            m["branch_weights"] = json.dumps({n: float(v) for n, v in zip(names, w, strict=False)})
        metrics[split] = m
        preds[split] = p
    return metrics, preds


def fit(
    model: HybridModel, task: Task, cfg: TrainConfig | None = None, data: TaskData | None = None
) -> FitResult:
    """Train `model` on `task` (or on `data`, e.g. a subsampled copy) and
    score it on every split."""
    cfg = cfg or TrainConfig()
    seed_everything(cfg.seed)
    data = data or task.load()
    if cfg.train_fraction < 1.0:
        data = data.with_train_fraction(cfg.train_fraction, cfg.seed)
    xtr, ytr, _ = data.part("train")
    Xtr, Ytr = as_tensor(xtr), as_tensor(ytr)
    model.set_scales(Xtr, Ytr)
    t0 = time.perf_counter()
    data_fit = model.prefit(task, data, cfg) or data
    t_a = time.perf_counter() - t0
    xva, yva, _ = data_fit.part("val")
    Xva, Yva = as_tensor(xva), as_tensor(yva)

    params = [p for p in model.parameters() if p.requires_grad]
    history: list[float] = []
    epochs = 0
    if params:
        opt = torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        rng = np.random.default_rng(cfg.seed)
        best, best_state, bad = np.inf, None, 0
        use_res = model.physics_weight > 0
        for epoch in range(cfg.max_epochs):
            model.train()
            # an epoch is a fixed number of steps, so small and large tasks
            # get the same optimisation budget
            for _ in range(cfg.steps_per_epoch):
                idx = rng.integers(0, len(Xtr), size=min(cfg.batch_size, len(Xtr)))
                xc = None
                if use_res:
                    xc = as_tensor(task.collocation(data, model.cfg.n_colloc, rng)).requires_grad_(True)
                with model.rows("train", idx):
                    loss = _loss(model, task, Xtr[idx], Ytr[idx], xc, idx)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
                opt.step()
            model.eval()
            with torch.no_grad(), model.rows("val"):
                v = float(_mse(model.predict(Xva), Yva, model.y_sd))
            history.append(v)
            epochs = epoch + 1
            if v < best - 1e-6 or not np.isfinite(best):
                best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                if bad >= cfg.patience:
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
    model.postfit(task, data)
    seconds = time.perf_counter() - t0
    t1 = time.perf_counter()
    metrics, preds = evaluate(model, data)
    timings = {"stage_a": t_a, "stage_b": seconds - t_a, "evaluate": time.perf_counter() - t1}
    log.info(
        "%s %s seed=%d epochs=%d test nrmse=%.4f",
        task.name,
        model.family,
        cfg.seed,
        epochs,
        metrics["test"]["nrmse"],
    )
    return FitResult(
        model,
        metrics,
        preds,
        model.physical_parameters(),
        epochs,
        seconds,
        history,
        extras=model.summary(),
        timings=timings,
    )
