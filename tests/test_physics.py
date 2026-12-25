import math

import numpy as np
import pytest
import torch

import gatedphys as gp


def decay(s, x, tau, p):
    return -p["k"] * s


def test_rk4_matches_exponential():
    phys = gp.ODEPhysics(decay, [0], dt=0.5, params={"k": gp.PhysicalParameter(1.3)}, substeps=10)
    x = torch.tensor([[1.0], [2.0]])
    y = phys(x)
    assert torch.allclose(y, x * math.exp(-1.3 * 0.5), rtol=1e-6)


def test_step_residual_small_for_exact_and_large_for_wrong():
    phys = gp.ODEPhysics(decay, [0], dt=0.1, params={"k": gp.PhysicalParameter(1.0)})
    x = torch.tensor([[1.0]])
    exact = x * math.exp(-0.1)
    assert phys.step_residual(exact, x).abs().item() < 1e-3
    assert phys.step_residual(x, x).abs().item() > 0.5


def test_positive_and_bounded_parameters():
    phys = gp.CallablePhysics(
        lambda x, p: p["a"] * x,
        {"a": gp.PhysicalParameter(0.5, learnable=True, positive=True, bounds=(0.1, 0.9))},
    )
    assert phys.physical_parameters()["a"] == pytest.approx(0.5)
    assert phys.learnable_names() == ["a"]
    with torch.no_grad():
        phys.raw["a"].fill_(math.log(5.0))
    assert phys.p("a").item() == pytest.approx(0.9)


def test_callable_physics_returns_2d():
    phys = gp.CallablePhysics(lambda x, p: x[:, 0] * 2)
    assert phys(torch.ones(3, 2)).shape == (3, 1)


def test_fixed_parameters_are_not_trained():
    phys = gp.CallablePhysics(lambda x, p: p["a"] * x, {"a": gp.PhysicalParameter(2.0)})
    assert not any(p.requires_grad for p in phys.parameters())
    np.testing.assert_allclose(phys(torch.ones(1, 1)).numpy(), [[2.0]])
