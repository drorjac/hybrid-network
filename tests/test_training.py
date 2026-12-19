import numpy as np
import pytest

import gatedphys as gp


def test_inverse_problem_recovers_slope(line_task):
    m = gp.build_model("physics", line_task)
    res = gp.fit(m, line_task, gp.TrainConfig(seed=0, max_epochs=60, lr=0.05))
    # the kink above x = 0.5 biases the fit up a little; it stays near 2
    assert res.physical_parameters["s"] == pytest.approx(2.0, abs=0.25)


@pytest.mark.parametrize("family", gp.FAMILIES)
def test_every_family_trains(line_task, family):
    res = gp.fit(gp.build_model(family, line_task), line_task, gp.TrainConfig(seed=0, max_epochs=15))
    assert set(res.metrics) == {"train", "val", "test", "ood"}
    assert np.isfinite(res.metrics["test"]["nrmse"])
    assert res.metrics["test"]["nrmse"] < 1.0


def test_gated_beats_wrong_physics_where_it_breaks(line_task):
    phys = gp.fit(gp.build_model("physics", line_task), line_task, gp.TrainConfig(seed=0, max_epochs=40))
    gated = gp.fit(gp.build_model("gated", line_task), line_task, gp.TrainConfig(seed=0, max_epochs=40))
    assert gated.metrics["test"]["nrmse"] < phys.metrics["test"]["nrmse"]
    assert "gate_mean" in gated.metrics["test"]


def test_seed_reproducible(line_task):
    a = gp.fit(gp.build_model("nn", line_task, seed=3), line_task, gp.TrainConfig(seed=3, max_epochs=5))
    b = gp.fit(gp.build_model("nn", line_task, seed=3), line_task, gp.TrainConfig(seed=3, max_epochs=5))
    assert a.metrics["test"]["nrmse"] == b.metrics["test"]["nrmse"]


def test_train_fraction_keeps_whole_units(line_task):
    data = line_task.load()
    small = data.with_train_fraction(0.25, seed=0)
    units = data.meta["unit"].to_numpy()
    kept = set(units[small.splits["train"]])
    assert len(kept) == round(0.25 * len(set(units[data.splits["train"]])))
    # every sample of a kept unit is kept
    assert np.isin(
        data.splits["train"][np.isin(units[data.splits["train"]], list(kept))], small.splits["train"]
    ).all()
    assert np.array_equal(small.splits["test"], data.splits["test"])
