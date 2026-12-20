import numpy as np
import pandas as pd
import pytest
import torch

import gatedphys as gp
from gatedphys.data import TaskData, split_by_unit
from gatedphys.inner import InnerSplits
from gatedphys.support import SupportKernel


def test_inner_splits_disjoint_whole_units_no_test_rows():
    d = gp.tasks.get("oscillator_inverse").load()
    inner = InnerSplits.make(d, 5, seed=3)
    units = d.meta["unit"].to_numpy()
    parts = [*inner.folds, inner.stop, inner.cal]
    allrows = np.concatenate(parts)
    assert len(allrows) == len(set(allrows.tolist()))
    assert set(np.concatenate(inner.folds).tolist()) == set(d.splits["train"].tolist())
    assert set(inner.stop.tolist()) | set(inner.cal.tolist()) == set(d.splits["val"].tolist())
    forbidden = set(d.splits["test"].tolist()) | set(d.splits["ood"].tolist())
    assert not forbidden & set(allrows.tolist())
    for i, a in enumerate(parts):
        for b in parts[i + 1 :]:
            assert not set(units[a]) & set(units[b])
    assert len(inner.cal) > 0 and not inner.fallback


def test_inner_splits_seeded():
    d = gp.tasks.get("oscillator_inverse").load()
    a, b, c = InnerSplits.make(d, 5, 0), InnerSplits.make(d, 5, 0), InnerSplits.make(d, 5, 1)
    assert all(np.array_equal(x, y) for x, y in zip(a.folds, b.folds, strict=True))
    assert np.array_equal(a.cal, b.cal) and not np.array_equal(a.cal, c.cal)


def test_one_validation_unit_falls_back():
    n = 400
    units = np.arange(n) // 20
    meta = pd.DataFrame({"unit": units})
    splits = {
        "train": np.flatnonzero(units < 15),
        "val": np.flatnonzero(units == 15),
        "test": np.flatnonzero(units >= 16),
    }
    d = TaskData(np.zeros((n, 1)), np.zeros(n), splits, meta)
    inner = InnerSplits.make(d, 5, 0)
    assert inner.fallback and len(inner.cal) == 0 and np.array_equal(inner.stop, splits["val"])


@pytest.fixture(scope="module")
def blob():
    rng = np.random.default_rng(0)
    return rng.normal(size=(1500, 3))


def test_kernel_ones_before_fit():
    assert np.all(SupportKernel()(np.zeros((4, 3))) == 1.0)


def test_kernel_on_training_rows_and_far_away(blob):
    k = SupportKernel()
    k.fit(blob, seed=0)
    assert (k(blob)[:, 0] == 1.0).mean() >= 0.98
    # three times the radius beyond the data
    far = np.zeros((1, 3))
    far[0, 0] = np.abs(blob[:, 0]).max() + 3 * k.radius + 1e-3
    d = k.distance(far)[0]
    assert d >= 3 * k.radius
    assert k(far)[0, 0] < 0.05


def test_kernel_monotone_along_ray(blob):
    k = SupportKernel()
    k.fit(blob, seed=0)
    ray = np.outer(np.linspace(0, 12, 60), np.array([1.0, 0.5, -0.2]))
    v = k(ray)[:, 0]
    assert np.all(np.diff(v) <= 1e-12) and v[-1] < 1e-6


def test_kernel_sklearn_and_numpy_agree(blob):
    pytest.importorskip("sklearn")
    a = SupportKernel()
    a.fit(blob, 0)
    b = SupportKernel()
    b.fit(blob, 0)
    b._nn = None
    q = np.random.default_rng(1).normal(scale=2, size=(300, 3))
    np.testing.assert_allclose(a.distance(q), b.distance(q), atol=1e-9)


def test_cached_kappa_equals_on_the_fly(line_task):
    m = gp.build_model("symres", line_task)
    data = line_task.load()
    xtr = torch.as_tensor(data.x[data.splits["train"]])
    m.set_scales(xtr, torch.as_tensor(data.y[data.splits["train"]]))
    m.prefit(line_task, data, gp.TrainConfig(seed=0))
    idx = np.arange(0, len(xtr), 7)
    with m.rows("train", idx):
        cached = m._kappa(xtr[idx])
    fresh = m._kappa(xtr[idx])
    torch.testing.assert_close(cached, fresh)


def test_split_by_unit_accepts_seed_sequence():
    u = np.repeat(np.arange(30), 4)
    a = split_by_unit(u, seed=np.random.SeedSequence(5))
    b = split_by_unit(u, seed=np.random.SeedSequence(5))
    assert all(np.array_equal(a[k], b[k]) for k in a)
