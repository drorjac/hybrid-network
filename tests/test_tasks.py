import numpy as np
import pytest
import torch

import gatedphys as gp

SIMULATED = gp.tasks.names("simulated")


@pytest.fixture(scope="module", params=SIMULATED)
def task(request):
    return gp.tasks.get(request.param)


def test_registry():
    assert {"pendulum", "heat", "lotka_volterra", "battery_sim", "rain_sensor", "oscillator_inverse"} <= set(
        SIMULATED
    )
    with pytest.raises(KeyError):
        gp.tasks.get("nope")


def test_splits_are_disjoint_and_nonempty(task):
    d = task.load()
    sets = [set(d.splits[s].tolist()) for s in ("train", "val", "test", "ood")]
    assert all(sets)
    for i in range(4):
        for j in range(i + 1, 4):
            assert not sets[i] & sets[j]


def test_units_do_not_cross_id_splits(task):
    d = task.load()
    u = d.meta["unit"].to_numpy()
    tr, te = set(u[d.splits["train"]]), set(u[d.splits["test"]])
    assert not tr & te


def test_both_regimes_present(task):
    regimes = set(task.load().meta["regime"])
    if task.name == "heat_exact":
        assert regimes == {"prior holds"}
    else:
        assert any("holds" in r for r in regimes) and any("breaks" in r for r in regimes)


def test_physics_is_finite_and_shaped(task):
    d = task.load()
    x = torch.as_tensor(d.x[:256])
    y = task.physics()(x)
    assert y.shape == (len(x), d.y.shape[1])
    assert torch.isfinite(y).all()


def test_residual_shape(task):
    d = task.load()
    x = torch.as_tensor(task.collocation(d, 32, np.random.default_rng(0))).requires_grad_(True)
    m = gp.build_model("pinn", task)
    m.set_scales(torch.as_tensor(d.x), torch.as_tensor(d.y))
    r = task.residual(m.predict, x, m.physics)
    assert r is not None and r.ndim == 2 and torch.isfinite(r).all()


@pytest.mark.parametrize("name", gp.tasks.names("real"))
def test_real_tasks_load_when_available(name):
    t = gp.tasks.get(name)
    if not t.available():
        pytest.skip("data not on this machine")
    d = t.load()
    assert len(d.splits["ood"]) > 0
    assert torch.isfinite(t.physics()(torch.as_tensor(d.x[:128]))).all()
