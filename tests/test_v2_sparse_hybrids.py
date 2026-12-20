import time
from dataclasses import replace
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

import gatedphys as gp
from gatedphys.data import split_by_unit
from gatedphys.models import Prediction
from gatedphys.symbolic import Library, polynomial_features
from gatedphys.tasks.base import Task


class Bend(Task):
    """y = 2 x + 0.8 x^2 (+ a kink above 0.6); priors s x, s x + c x^2, s sin(x)."""

    name = "test_bend"
    true_terms: ClassVar[dict[str, dict[str, float]]] = {"y": {"x^2": 0.8}}

    def build(self):
        rng = np.random.default_rng(0)
        x = rng.uniform(-1, 1, (600, 1)).astype(np.float32)
        y = (
            2 * x[:, 0]
            + 0.8 * x[:, 0] ** 2
            + 0.6 * np.clip(x[:, 0] - 0.6, 0, None)
            + rng.normal(0, 0.01, 600)
        )
        unit = np.arange(600) // 10
        meta = pd.DataFrame({"unit": unit, "regime": "all"})
        idd = np.flatnonzero(x[:, 0] < 0.85)
        sp = split_by_unit(unit[idd], seed=0)
        splits = {k: idd[v] for k, v in sp.items()}
        splits["ood"] = np.flatnonzero(x[:, 0] >= 0.85)
        return gp.TaskData(x, y, splits, meta, ["x"], ["y"])

    def physics(self):
        return gp.CallablePhysics(lambda x, p: p["s"] * x, {"s": gp.PhysicalParameter(1.0, learnable=True)})

    def physics_branches(self):
        quad = gp.CallablePhysics(
            lambda x, p: p["s"] * x + p["c"] * x**2,
            {"s": gp.PhysicalParameter(1.0, learnable=True), "c": gp.PhysicalParameter(0.0, learnable=True)},
        )
        sine = gp.CallablePhysics(
            lambda x, p: p["s"] * torch.sin(x), {"s": gp.PhysicalParameter(1.0, learnable=True)}
        )
        return {"prior": self.physics(), "quad": quad, "sine": sine}

    def library(self):
        return Library(polynomial_features([0], ["x"], 3, source="x"), "output", [0], ["y"])


@pytest.fixture(scope="module")
def bend():
    return Bend()


def _prefit(task, variant, seed=0):
    from gatedphys.bench.runner import variant_spec

    fam, cfg = variant_spec(variant)
    m = gp.build_model(fam, task, cfg, seed=seed)
    d = task.load()
    tr = d.splits["train"]
    m.set_scales(torch.as_tensor(d.x[tr]), torch.as_tensor(d.y[tr]))
    d_fit = m.prefit(task, d, gp.TrainConfig(seed=seed))
    return m, d, d_fit


def _randomise(net):
    torch.manual_seed(1)
    for p in net.parameters():
        nn.init.normal_(p, std=0.3)


def test_symres_starts_at_M_and_reduces_to_M(bend):
    m, d, d_fit = _prefit(bend, "symres")
    assert np.array_equal(d_fit.splits["val"], m.inner.stop)
    assert "y:x^2" in m.stage_a.support
    x = torch.as_tensor(d.x)
    with torch.no_grad():
        out = m(x)
        torch.testing.assert_close(out.y, m.physics(x))
        _randomise(m.net)
        m.alpha.fill_(0.0)
        torch.testing.assert_close(m(x).y, m.physics(x))
        m.alpha.fill_(1.0)
        far = x + 100 * m.x_sd
        o = m(far)
        assert (o.y - m.physics(far)).abs().max() < 1e-6
        assert o.support.max() < 1e-6


def test_mixture_weights_on_simplex_and_fall_back(bend):
    m, d, _ = _prefit(bend, "mixture")
    _randomise(m.gate)
    x = torch.as_tensor(d.x)
    with torch.no_grad():
        out = m(x)
    w = out.weights
    assert torch.all(w >= 0) and torch.allclose(w.sum(1), torch.ones(len(w)))
    wb = m.w_bar
    # Proposition 4: ||pi - w_bar||_1 <= 2 kappa, and pi -> w_bar as kappa -> 0
    gaps = []
    for s in (0.0, 3.0, 6.0, 12.0, 100.0):
        with torch.no_grad():
            o = m(x[:50] + s * m.x_sd)
        gap = (o.weights - wb).abs().sum(1)
        assert torch.all(gap <= 2 * o.support[:, 0] + 1e-6)
        gaps.append(float(gap.max()))
    assert gaps[-1] < 1e-6 and gaps[0] > gaps[-1]


def test_mixture_largest_weight_on_the_right_expert(bend):
    m, _, _ = _prefit(bend, "mixture:nosym")
    w = dict(zip(m.branch_names, m.w_bar.tolist(), strict=True))
    assert max(w, key=w.get) == "quad"


def test_mixture_stack_and_convex_formulas(bend):
    m, d, _ = _prefit(bend, "mixture:stack")
    x = torch.as_tensor(d.x[:100])
    with torch.no_grad():
        out = m(x)
        E = out.experts
        torch.testing.assert_close(out.y, (E * m.w_bar).sum(-1))
    assert not any(p.requires_grad for p in m.parameters())
    m, d, _ = _prefit(bend, "mixture:convex")
    _randomise(m.net)
    with torch.no_grad():
        out = m(x)
        f = m.unscale(m.net(m.xs(x)))
        K = m.K
        expect = (out.experts * out.weights[:, None, :K]).sum(-1) + out.weights[:, K : K + 1] * f
        torch.testing.assert_close(out.y, expect)
    assert m.w_bar[-1] == 0


def test_projection_penalty_properties(bend):
    m, _d, _ = _prefit(bend, "symres")
    n = 64
    g = torch.randn(n, 1, generator=torch.Generator().manual_seed(0))
    a1 = torch.randn(n, 1, generator=torch.Generator().manual_seed(1))
    a1 = a1 - a1.mean()
    idx = np.arange(n)
    x = torch.zeros(n, 1)

    def penalty(A, net):
        m._A = A
        Af = A.double().reshape(-1, A.shape[-1])
        m._G_pinv = torch.linalg.pinv(Af.T @ Af / n, rtol=1e-8).float()
        return float(m.extra_loss(x, Prediction(net, network=net * m.y_sd), idx))

    A = a1[:, None, :]
    orth = g - a1 * (a1 * g).sum() / (a1**2).sum()
    assert abs(penalty(A, orth)) < 1e-6
    assert penalty(A, a1) > 1.0
    A2 = torch.cat([A, A], dim=-1)
    assert penalty(A2, g) == pytest.approx(penalty(A, g), rel=1e-4)


def test_postfit_alpha_zero_when_anti_correlated(bend):
    m, d, _ = _prefit(bend, "symres")

    def truth(xx):
        v = xx[:, :1]
        return 2 * v + 0.8 * v**2 + 0.6 * torch.relu(v - 0.6)

    def anti(xx):
        M = m.physics(xx)
        r = truth(xx) - M
        return Prediction(M - r, network=-r)

    # a network equal to minus the residual of M
    m.forward = anti  # type: ignore[method-assign]
    m.postfit(bend, d)
    assert float(m.alpha) == 0.0


def test_alpha_uses_only_calibration_rows_and_never_hurts(bend):
    m, d, _ = _prefit(bend, "symres")
    _randomise(m.net)
    m.postfit(bend, d)
    a = float(m.alpha)
    poisoned = replace(d, y=d.y.copy())
    keep = np.zeros(len(d.y), bool)
    keep[m.inner.cal] = True
    poisoned.y[~keep] = 1e3
    m.postfit(bend, poisoned)
    assert float(m.alpha) == a
    cal = m.inner.cal
    x, y = torch.as_tensor(d.x[cal]), torch.as_tensor(d.y[cal])
    with torch.no_grad(), m.rows("cal"):
        mse_a = float(((m(x).y - y) ** 2).mean())
        m.alpha.fill_(0.0)
        mse_0 = float(((m(x).y - y) ** 2).mean())
    assert mse_a <= mse_0 + 1e-12


def test_alpha_fallback_with_one_validation_unit(bend):
    m, d, _ = _prefit(bend, "symres")
    m.inner.cal = m.inner.cal[:0]
    m.inner.fallback = True
    m.postfit(bend, d)
    assert float(m.alpha) == 1.0 and m.summary()["alpha_fallback"]


def test_out_of_fold_prediction_ignores_its_own_unit(bend):
    m, d, _ = _prefit(bend, "mixture")
    units = d.meta["unit"].to_numpy()
    train = d.splits["train"]
    lib = m._library_orig
    a = m.oof_predictions(d, units, train, lib, 0)
    f0 = m.inner.folds[0]
    poisoned = replace(d, y=d.y.copy())
    poisoned.y[f0] = poisoned.y[f0] + 5.0
    b = m.oof_predictions(poisoned, units, train, lib, 0)
    pos = np.searchsorted(train, f0)
    np.testing.assert_allclose(a[pos], b[pos])
    rest = np.setdiff1d(np.arange(len(train)), pos)
    assert not np.allclose(a[rest], b[rest])


@pytest.mark.parametrize("variant", ["symres", "mixture", "symres:joint", "symres:nonet", "symres:dense"])
def test_end_to_end_fit_is_fast(bend, variant):
    from gatedphys.bench.runner import variant_spec

    fam, cfg = variant_spec(variant)
    t0 = time.perf_counter()
    res = gp.fit(gp.build_model(fam, bend, cfg), bend, gp.TrainConfig(seed=0, max_epochs=20))
    assert time.perf_counter() - t0 < 30
    assert np.isfinite(res.metrics["ood"]["nrmse"]) and res.metrics["test"]["nrmse"] < 0.2
    assert "support_mean" in res.metrics["test"] or variant == "symres:nonet"


@pytest.mark.slow
def test_stage_a_pendulum_drag_support():
    m, _, _ = _prefit(gp.tasks.get("pendulum_drag"), "symres:nonet")
    assert m.stage_a.support == ("omega:omega|omega|",)
    assert m.stage_a.terms["omega"]["omega|omega|"] == pytest.approx(-0.3, rel=0.05)


def test_mixture_real_gas_weights_vdw():
    m, _, _ = _prefit(gp.tasks.get("real_gas"), "mixture:stack")
    w = dict(zip(m.branch_names, m.w_bar.tolist(), strict=True))
    assert max(w, key=w.get) == "vdw"


@pytest.mark.xfail(
    reason="discovery proposes a five-term collinear support; see docs/design_v2_deviations.md"
)
def test_stage_a_real_gas_support():
    m, _, _ = _prefit(gp.tasks.get("real_gas"), "symres:nonet")
    assert set(m.stage_a.support) == {"p:r^2", "p:tau r^2", "p:tau r^3"}
