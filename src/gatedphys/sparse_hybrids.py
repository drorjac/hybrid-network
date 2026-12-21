"""The symbolic residual hybrid and the support-aware mixture (DESIGN_V2 Section 5).

symres   y = M(x) + alpha kappa(x) f([x, M(x)]),  M = P + S
mixture  y = sum_k pi_k(x) E_k(x) + alpha kappa(x) f([x, Ebar(x)]),
         pi = kappa softmax(h) + (1 - kappa) w_bar

Stage A (`prefit`) fits M, or each expert E_k = P_k + S_k, without the
network and freezes it. Stage B is the ordinary training loop, with early
stopping on the stopping half of the validation units. Stage C
(`postfit`) fits alpha on the calibration half. The support kernel kappa
is fixed after stage A. Both classes construct and run before `prefit`
(empty library, kappa = 1, alpha = 1, one expert).
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Iterator, Mapping
from dataclasses import replace
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize
from torch import nn

from .data import TaskData
from .inner import InnerSplits
from .models import HybridModel, ModelConfig, Prediction, _clip_std, mlp
from .physics import Physics
from .support import SupportKernel
from .symbolic import (
    IdentifyResult,
    Library,
    SymbolicPhysics,
    apply_result,
    flatten_terms,
    identify_rows,
    make_folds,
    make_symbolic,
    tangent,
)
from .utils import DTYPE, get_logger

log = get_logger("sparse_hybrids")

Tensor = torch.Tensor
CHUNK = 8192


def resolve_library(library: Library | None, cfg: ModelConfig, task: Any) -> Library | None:
    """The library a variant uses: none, the task's, or the task's without
    its true terms ("minus")."""
    if library is None or cfg.lib == "none":
        return None
    if cfg.lib == "minus":
        true = set(flatten_terms(getattr(task, "true_terms", {}) or {}))
        return library.without(true)
    return library


def fit_alpha(f: Tensor, resid: Tensor, sd: Tensor) -> float:
    """clip_[0,1] <f, r> / ||f||^2 in standardised units; 0 for a vanishing
    denominator (T3.4)."""
    fs, rs = f / sd, resid / sd
    den = float((fs**2).sum())
    if den < 1e-12:
        return 0.0
    return float(min(max(float((fs * rs).sum()) / den, 0.0), 1.0))


class _StagedModel(HybridModel):
    """Shared parts: the kernel, per-row caches, alpha and the inner splits."""

    alpha: Tensor

    def __init__(self, physics: Physics, d_in: int, d_out: int, cfg: ModelConfig):
        super().__init__(physics, d_in, d_out, cfg)
        self.kernel = SupportKernel(cfg.support_k, cfg.support_q, cfg.support_s, cfg.support_ref)
        self.register_buffer("alpha", torch.ones(()))
        self._cache: dict[str, dict[str, Tensor]] = {}
        self._rows: tuple[str, np.ndarray | None] | None = None
        self.inner: InnerSplits | None = None
        self.alpha_fallback = False
        self._library_orig: Library | None = None

    @contextlib.contextmanager
    def rows(self, split: str, idx: np.ndarray | None = None) -> Iterator[None]:
        prev = self._rows
        self._rows = (split, idx)
        try:
            yield
        finally:
            self._rows = prev

    def _cached(self, name: str, n: int) -> Tensor | None:
        if self._rows is None:
            return None
        split, idx = self._rows
        c = self._cache.get(split, {}).get(name)
        if c is None:
            return None
        c = c if idx is None else c[torch.as_tensor(idx)]
        return c if len(c) == n else None

    def kappa_np(self, x: np.ndarray) -> np.ndarray:
        """kappa at raw inputs, (n, 1)."""
        xs = (np.asarray(x, float) - self.x_mu.numpy()) / self.x_sd.numpy()
        return self.kernel(xs)

    def _kappa(self, x: Tensor) -> Tensor:
        if not self.cfg.support:
            return x.new_ones(x.shape[0], 1)
        c = self._cached("kappa", x.shape[0])
        if c is not None:
            return c
        return torch.as_tensor(self.kappa_np(x.detach().numpy()), dtype=x.dtype)

    def _fit_kernel(self, data: TaskData, seed: int) -> None:
        xtr = data.x[data.splits["train"]]
        self.kernel.fit((xtr - self.x_mu.numpy()) / self.x_sd.numpy(), seed)

    def _split_rows(self, data: TaskData) -> dict[str, np.ndarray]:
        assert self.inner is not None
        return {"train": data.splits["train"], "val": self.inner.stop, "cal": self.inner.cal}

    def _shrink(self, data: TaskData) -> None:
        """alpha on the calibration rows, computed with alpha = 1."""
        assert self.inner is not None
        if self.inner.fallback or len(self.inner.cal) == 0:
            self.alpha_fallback = True
            self.alpha.fill_(1.0)
            return
        if not self.cfg.shrink:
            self.alpha.fill_(1.0)
            return
        cal = self.inner.cal
        x = torch.as_tensor(data.x[cal])
        y = torch.as_tensor(data.y[cal])
        self.alpha.fill_(1.0)
        with torch.no_grad(), self.rows("cal"):
            out = self(x)
        assert out.network is not None
        base = out.y - out.network
        self.alpha.fill_(fit_alpha(out.network, y - base, self.y_sd))


class SymbolicResidualHybrid(_StagedModel):
    """Prior plus sparse symbolic term, frozen after stage A, plus a
    support-gated, shrunk residual network."""

    family = "symres"
    physics: SymbolicPhysics

    def __init__(
        self,
        physics: Physics,
        d_in: int,
        d_out: int,
        cfg: ModelConfig,
        branches: Mapping[str, Physics] | None = None,
        library: Library | None = None,
    ):
        sp = physics if isinstance(physics, SymbolicPhysics) else make_symbolic(physics, library)
        super().__init__(sp, d_in, d_out, cfg)
        self._library_orig = library
        self.net = mlp(d_in + d_out, d_out, cfg.hidden, cfg.layers, zero_last=True) if cfg.use_net else None
        self.stage_a: IdentifyResult | None = None
        self._A: Tensor | None = None
        self._G_pinv: Tensor | None = None
        self._Xtr: Tensor | None = None
        self._step = 0
        self._refresh_every = 0
        self.projection_share = float("nan")

    def forward(self, x: Tensor) -> Prediction:
        P = self._cached("P", x.shape[0])
        M = self._cached("M", x.shape[0])
        if P is None or M is None:
            P, M = self.physics.evaluate_parts(x)
        S = M - P
        if self.net is None:
            return Prediction(M, physics=P, symbolic=S)
        k = self._kappa(x)
        z = torch.cat([self.xs(x), _clip_std(self.ys(M))], dim=1)
        corr = self.alpha * k * self.y_sd * self.net(z)
        return Prediction(M + corr, physics=P, network=corr, symbolic=S, support=k)

    # -- stage A -------------------------------------------------------
    def prefit(self, task: Any, data: TaskData, cfg: Any) -> TaskData:
        seed = int(getattr(cfg, "seed", 0))
        self.inner = InnerSplits.make(data, self.cfg.lib_folds, seed)
        lib = resolve_library(self._library_orig, self.cfg, task)
        units = data.meta["unit"].to_numpy()
        res = identify_rows(
            self.physics, data.x, data.y, units, data.splits["train"], self.inner.folds, self.cfg, seed, lib
        )
        apply_result(self.physics, res)
        self.stage_a = res
        staged = self.cfg.staged
        for p in self.physics.base.raw.values():
            p.requires_grad_(p.requires_grad and not staged)
        self.physics.xi.requires_grad_(not staged and bool(self.physics.mask.any()))
        self._fit_kernel(data, seed)
        for split, rows in self._split_rows(data).items():
            x = torch.as_tensor(data.x[rows])
            c: dict[str, Tensor] = {"kappa": torch.as_tensor(self.kappa_np(data.x[rows]), dtype=DTYPE)}
            if staged:
                with torch.no_grad():
                    P, M = self.physics.evaluate_parts(x)
                c.update(P=P, M=M)
            self._cache[split] = c
        self._Xtr = torch.as_tensor(data.x[data.splits["train"]])
        self._refresh_every = 10 * int(getattr(cfg, "steps_per_epoch", 50))
        self._step = 0
        if self.net is not None and self.cfg.ortho_weight > 0:
            self._refresh_tangent()
        return replace(data, splits={**data.splits, "val": self.inner.stop})

    def _tangent_cols(self) -> tuple[list[str], np.ndarray]:
        names = list(self.physics.learnable_names())
        cols = np.flatnonzero(self.physics.mask.numpy().ravel())
        return names, cols

    def tangent_rows(self, x: Tensor) -> Tensor:
        """Tangent of the parametric part on rows `x`, over the learnable raw
        parameters and the active xi, divided by y_sd: (n, d_out, q)."""
        names, cols = self._tangent_cols()
        parts = []
        for i in range(0, len(x), CHUNK):
            xb = x[i : i + CHUNK].double()
            with torch.no_grad():
                parts.append(tangent(self.physics, xb, cols, names).float())
        A = torch.cat(parts) if parts else x.new_zeros(0, self.d_out, 0)
        return A / self.y_sd[None, :, None]

    def _refresh_tangent(self) -> None:
        assert self._Xtr is not None
        A = self.tangent_rows(self._Xtr)
        if A.shape[-1] == 0:
            self._A, self._G_pinv = None, None
            return
        Af = A.double().reshape(-1, A.shape[-1])
        G = Af.T @ Af / A.shape[0]
        self._A = A
        self._G_pinv = torch.linalg.pinv(G, rtol=self.cfg.rank_rtol).float()

    def extra_loss(self, x: Tensor, out: Prediction, idx: np.ndarray) -> Tensor:
        if self._A is None or self._G_pinv is None or out.network is None or self.cfg.ortho_weight == 0:
            return x.new_zeros(())
        if self.training and not self.cfg.staged:
            self._step += 1
            if self._refresh_every and self._step % self._refresh_every == 0:
                self._refresh_tangent()
                assert self._A is not None and self._G_pinv is not None
        g = out.network / self.y_sd
        A = self._A[torch.as_tensor(idx)]
        c = torch.einsum("ndq,nd->q", A, g) / x.shape[0]
        return self.cfg.ortho_weight * (c @ self._G_pinv @ c)

    # -- stage C -------------------------------------------------------
    def postfit(self, task: Any, data: TaskData) -> None:
        if self.net is None or self.inner is None:
            return
        self._shrink(data)
        # share of the correction in the tangent span, on the training rows
        if self._Xtr is None:
            return
        a = float(self.alpha)
        self.alpha.fill_(1.0)
        with torch.no_grad(), self.rows("train"):
            g = (self(self._Xtr).network / self.y_sd).double().reshape(-1)
        self.alpha.fill_(a)
        A = self._A if self._A is not None else self.tangent_rows(self._Xtr)
        if A.shape[-1] == 0 or float((g**2).sum()) == 0:
            self.projection_share = 0.0
            return
        Af = A.double().reshape(-1, A.shape[-1])
        coef = torch.linalg.lstsq(Af, g[:, None]).solution
        proj = Af @ coef
        self.projection_share = float((proj**2).sum() / (g**2).sum())

    def summary(self) -> dict:
        out: dict[str, Any] = self.stage_a.summary() if self.stage_a is not None else {}
        out.update(
            alpha=float(self.alpha),
            alpha_fallback=self.alpha_fallback,
            projection_share=self.projection_share,
        )
        return out


class PhysicsMixture(_StagedModel):
    """Experts (priors with their own symbolic corrections), a support-aware
    local gate that falls back to cross-fitted stacking weights, and a
    support-gated residual network."""

    family = "mixture"
    w_bar: Tensor

    def __init__(
        self,
        physics: Physics,
        d_in: int,
        d_out: int,
        cfg: ModelConfig,
        branches: Mapping[str, Physics] | None = None,
        library: Library | None = None,
    ):
        br = dict(branches) if branches else {"prior": physics}
        lib = library if cfg.mix_symbolic else None
        experts = [make_symbolic(b, lib) for b in br.values()]
        super().__init__(experts[0], d_in, d_out, cfg)
        self.experts = nn.ModuleList(experts)
        self.expert_list: list[SymbolicPhysics] = experts
        self.branch_names = list(br)
        self._library_orig = lib
        K = len(experts)
        self.K = K
        n_w = K + 1 if cfg.mix_convex else K
        self.gate = nn.Sequential(
            nn.Linear(d_in + K * d_out, cfg.gate_hidden), nn.Tanh(), nn.Linear(cfg.gate_hidden, n_w)
        )
        self.net: nn.Module | None
        if cfg.mix_convex:
            self.net = mlp(d_in, d_out, cfg.hidden, cfg.layers)
        elif cfg.use_net:
            self.net = mlp(d_in + d_out, d_out, cfg.hidden, cfg.layers, zero_last=True)
        else:
            self.net = None
        w = torch.zeros(n_w)
        w[0] = 1.0
        self.register_buffer("w_bar", w)
        self.use_gate = cfg.mix_gate != "global" and (cfg.use_net or cfg.mix_convex)
        if not self.use_gate:
            self.gate.requires_grad_(False)
        self.stage_a: list[IdentifyResult] = []
        self.oof_cond = float("nan")

    def _experts(self, x: Tensor) -> Tensor:
        c = self._cached("E", x.shape[0])
        if c is not None:
            return c
        return torch.stack([e(x) for e in self.expert_list], dim=-1)

    def forward(self, x: Tensor) -> Prediction:
        E = self._experts(x)
        n, K = x.shape[0], self.K
        local = self.cfg.mix_gate == "local"
        k = x.new_ones(n, 1) if local else self._kappa(x)
        wb = self.w_bar.expand(n, -1)
        if self.use_gate:
            z = torch.cat([self.xs(x)] + [_clip_std(self.ys(E[..., j])) for j in range(K)], dim=1)
            pi = k * torch.softmax(self.gate(z), dim=-1) + (1 - k) * wb
        else:
            pi = wb
        if self.cfg.mix_convex:
            assert self.net is not None
            f = self.unscale(self.net(self.xs(x)))
            y = (E * pi[:, None, :K]).sum(-1) + pi[:, K : K + 1] * f
            return Prediction(
                y, physics=E[..., 0], network=f, gate=pi[:, :1], support=k, weights=pi, experts=E
            )
        Ebar = (E * pi[:, None, :]).sum(-1)
        if self.net is None:
            return Prediction(Ebar, physics=E[..., 0], gate=pi[:, :1], support=k, weights=pi, experts=E)
        corr = self.alpha * k * self.y_sd * self.net(torch.cat([self.xs(x), _clip_std(self.ys(Ebar))], dim=1))
        return Prediction(
            Ebar + corr, physics=E[..., 0], network=corr, gate=pi[:, :1], support=k, weights=pi, experts=E
        )

    # -- stage A -------------------------------------------------------
    def prefit(self, task: Any, data: TaskData, cfg: Any) -> TaskData:
        seed = int(getattr(cfg, "seed", 0))
        mc = self.cfg
        self.inner = InnerSplits.make(data, mc.lib_folds, seed)
        lib = resolve_library(self._library_orig, mc, task)
        units = data.meta["unit"].to_numpy()
        train = data.splits["train"]
        self.stage_a = []
        for e in self.expert_list:
            res = identify_rows(e, data.x, data.y, units, train, self.inner.folds, mc, seed, lib)
            self.stage_a.append(res)
        n_units = len(np.unique(units[train]))
        if n_units >= mc.lib_min_units and self.K > 1:
            w = self._stack(data, units, train, lib, seed)
        else:
            w = np.eye(self.K)[0]
        for e, res in zip(self.expert_list, self.stage_a, strict=True):
            apply_result(e, res)
        for p in self.experts.parameters():
            p.requires_grad_(False)
        wb = np.append(w, 0.0) if mc.mix_convex else w
        with torch.no_grad():
            self.w_bar.copy_(torch.as_tensor(wb, dtype=DTYPE))
            last = self.gate[-1]
            assert isinstance(last, nn.Linear)
            last.bias.copy_(torch.log(self.w_bar + 1e-3))
        self._fit_kernel(data, seed)
        for split, rows in self._split_rows(data).items():
            x = torch.as_tensor(data.x[rows])
            with torch.no_grad():
                E = torch.stack([e(x) for e in self.expert_list], dim=-1)
            self._cache[split] = {"kappa": torch.as_tensor(self.kappa_np(data.x[rows]), dtype=DTYPE), "E": E}
        return replace(data, splits={**data.splits, "val": self.inner.stop})

    def oof_predictions(
        self, data: TaskData, units: np.ndarray, train: np.ndarray, lib: Library | None, seed: int
    ) -> np.ndarray:
        """Out-of-fold expert predictions on the training rows, (n_train,
        d_out, K). For each fold, the whole stage A of each expert is rerun
        on the training units outside the fold, with inner folds from those
        units only, from the prior's initial values (protocol amendment 1,
        A4), so a held-out unit has no influence on its own prediction."""
        assert self.inner is not None
        mc = self.cfg
        pos = np.full(len(data.x), -1)
        pos[train] = np.arange(len(train))
        oof = np.zeros((len(train), self.d_out, self.K))
        folds = (
            self.inner.folds
            if mc.stack_folds == mc.lib_folds
            else make_folds(train, units, mc.stack_folds, seed)
        )
        for f in folds:
            comp = np.setdiff1d(train, f)
            folds_in = make_folds(comp, units, mc.lib_folds, seed)
            xf = torch.as_tensor(data.x[f], dtype=torch.float64)
            for j, e in enumerate(self.expert_list):
                r = identify_rows(e, data.x, data.y, units, comp, folds_in, mc, seed, lib)
                raw = {n: torch.tensor(v, dtype=torch.float64) for n, v in r.raw.items()}
                with torch.no_grad():
                    if r.library is not None and r.xi.size:
                        xi = torch.as_tensor(r.xi, dtype=torch.float64)
                        pred = e.evaluate(xf, raw=raw, xi=xi, library=r.library)
                    else:
                        pred = e.evaluate(xf, raw=raw)
                oof[pos[f], :, j] = pred.numpy()
        return oof

    def _stack(
        self, data: TaskData, units: np.ndarray, train: np.ndarray, lib: Library | None, seed: int
    ) -> np.ndarray:
        """Stacking weights on the simplex from the out-of-fold predictions."""
        oof = self.oof_predictions(data, units, train, lib, seed)
        y = data.y[train].astype(float)
        sd = np.maximum(y.std(0, ddof=1), 1e-6)
        Es = (oof / sd[None, :, None]).reshape(-1, self.K)
        ys = (y / sd).reshape(-1)
        Es = np.where(np.isfinite(Es), Es, 1e6)
        self.oof_cond = float(np.linalg.cond(Es))

        w0 = np.full(self.K, 1.0 / self.K)
        # the risk is scaled by its value at the start, so the optimiser's
        # absolute tolerance is relative to the problem
        r0 = max(float(np.mean((ys - Es @ w0) ** 2)), 1e-300)

        def risk(w: np.ndarray) -> float:
            return float(np.mean((ys - Es @ w) ** 2)) / r0

        def grad(w: np.ndarray) -> np.ndarray:
            return -2 * Es.T @ (ys - Es @ w) / len(ys) / r0

        sol = minimize(
            risk,
            w0,
            jac=grad,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * self.K,
            constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
            options={"ftol": 1e-12, "maxiter": 500},
        )
        w = np.clip(sol.x, 0.0, 1.0)
        return w / w.sum()

    # -- stage C -------------------------------------------------------
    def postfit(self, task: Any, data: TaskData) -> None:
        if self.inner is None or self.net is None or self.cfg.mix_convex:
            return
        self._shrink(data)

    def physical_parameters(self) -> dict[str, float]:
        out: dict[str, float] = {}
        best: dict[str, tuple[float, float]] = {}
        w = self.w_bar.numpy()
        for j, (name, e) in enumerate(zip(self.branch_names, self.expert_list, strict=True)):
            for k, v in e.physical_parameters().items():
                out[f"{name}.{k}"] = v
                if k not in best or w[j] > best[k][0]:
                    best[k] = (float(w[j]), v)
        out.update({k: v for k, (_, v) in best.items()})
        return out

    def summary(self) -> dict:
        names = self.branch_names + (["network"] if self.cfg.mix_convex else [])
        w = self.w_bar.numpy()
        j = int(np.argmax(w[: self.K]))
        best = self.stage_a[j].summary() if self.stage_a else {}
        return {
            "w_bar": {n: float(v) for n, v in zip(names, w, strict=True)},
            "oof_cond": self.oof_cond,
            "experts": {n: r.summary() for n, r in zip(self.branch_names, self.stage_a, strict=False)},
            "best_expert": self.branch_names[j],
            "terms": best.get("terms", {}),
            "support": best.get("support", []),
            "n_units": best.get("n_units", math.nan),
            "cond": best.get("cond", math.nan),
            "rank_T": best.get("rank_T", 0),
            "alpha": float(self.alpha),
            "alpha_fallback": self.alpha_fallback,
        }
