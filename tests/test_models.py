import pytest
import torch

import gatedphys as gp


@pytest.fixture
def phys():
    return gp.CallablePhysics(lambda x, p: x[:, :2] * 3)


@pytest.mark.parametrize("family", gp.FAMILIES)
def test_output_shape(phys, family):
    m = gp.make_model(family, phys, 4, 2)
    out = m(torch.randn(7, 4))
    assert out.y.shape == (7, 2)


def test_residual_starts_at_physics(phys):
    m = gp.make_model("residual", phys, 4, 2)
    x = torch.randn(5, 4)
    assert torch.allclose(m(x).y, phys(x))


def test_gate_is_a_convex_weight(phys):
    m = gp.make_model("gated", phys, 4, 2)
    out = m(torch.randn(50, 4))
    assert ((out.gate >= 0) & (out.gate <= 1)).all()
    assert torch.allclose(out.y, out.gate * out.physics + (1 - out.gate) * out.network)


@pytest.mark.parametrize("inputs", ["all", "x", "preds"])
def test_gate_inputs(phys, inputs):
    m = gp.make_model("gated", phys, 4, 2, gp.ModelConfig(gate_inputs=inputs))
    assert m(torch.randn(3, 4)).gate.shape == (3, 1)


def test_fixed_gate(phys):
    m = gp.make_model("gated", phys, 4, 2, gp.ModelConfig(gate_inputs="fixed", gate_fixed=0.25))
    assert torch.allclose(m(torch.randn(3, 4)).gate, torch.full((3, 1), 0.25))


def test_gate_per_output(phys):
    m = gp.make_model("gated", phys, 4, 2, gp.ModelConfig(gate_per_output=True))
    assert m(torch.randn(3, 4)).gate.shape == (3, 2)


def test_physics_weight_defaults(phys):
    assert gp.make_model("pinn", phys, 4, 2).physics_weight == 1.0
    assert gp.make_model("nn", phys, 4, 2).physics_weight == 0.0
    assert gp.make_model("gated", phys, 4, 2, gp.ModelConfig(physics_weight=0.5)).physics_weight == 0.5


def test_unknown_family(phys):
    with pytest.raises(ValueError):
        gp.make_model("transformer", phys, 4, 2)
