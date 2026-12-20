import hashlib
import sys

import numpy as np
import pytest
import torch

import gatedphys as gp
from gatedphys.symbolic import flatten_terms

NEW = ("pendulum_drag", "pendulum_drag_inverse", "pendulum_magnet", "real_gas")

# recorded before the V2 changes (sha256 of x, y, splits and regimes)
HASHES = {
    "battery_sim": "4d0f5ce64ea84e73",
    "heat": "c84d89bb9e49426e",
    "heat_inverse": "c84d89bb9e49426e",
    "heat_exact": "bef47a46ed981d04",
    "lotka_volterra": "dfd091a2c8e46257",
    "oscillator_inverse": "0efc4261c07bc18f",
    "pendulum": "7f53ea0b8edcc9b1",
    "rain_sensor": "f8419dd7ed9feef7",
}


def data_hash(d) -> str:
    m = hashlib.sha256()
    m.update(np.ascontiguousarray(d.x).tobytes())
    m.update(np.ascontiguousarray(d.y).tobytes())
    for s in ("train", "val", "test", "ood"):
        m.update(np.asarray(d.splits[s], np.int64).tobytes())
    m.update("|".join(map(str, d.meta["regime"])).encode())
    return m.hexdigest()[:16]


@pytest.mark.skipif(sys.platform != "darwin", reason="hashes recorded on macOS; libm may differ by an ulp")
@pytest.mark.parametrize("name", sorted(HASHES))
def test_data_unchanged_at_seed_zero(name):
    assert data_hash(gp.tasks.get(name).load()) == HASHES[name]


@pytest.mark.parametrize("name", NEW)
def test_new_tasks_build(name):
    t = gp.tasks.get(name)
    d = t.load()
    sets = [set(d.splits[s].tolist()) for s in ("train", "val", "test", "ood")]
    assert all(sets)
    for i in range(4):
        for j in range(i + 1, 4):
            assert not sets[i] & sets[j]
    u = d.meta["unit"].to_numpy()
    assert not set(u[d.splits["train"]]) & set(u[d.splits["test"]])
    regimes = set(d.meta["regime"])
    assert {"prior holds", "prior breaks"} <= regimes
    lib = t.library()
    assert lib is not None
    assert set(flatten_terms(t.true_terms)) <= set(lib.flat_names())
    x = torch.as_tensor(d.x[:64])
    br = t.physics_branches()
    torch.testing.assert_close(br["prior"](x), t.physics()(x))
    assert all(torch.isfinite(b(x)).all() for b in br.values())


def test_pendulum_ood_and_magnet_regime():
    for name in ("pendulum_drag", "pendulum_magnet"):
        d = gp.tasks.get(name).load()
        assert (d.x[d.splits["ood"], 2] > 1.3).all() and (d.x[d.splits["train"], 2] <= 1.3).all()
    d = gp.tasks.get("pendulum_magnet").load()
    breaks = d.meta["regime"].to_numpy() == "prior breaks"
    assert (np.abs(d.x[breaks, 0]) < 0.6).all()


def test_real_gas_whole_isotherms_and_density_split():
    d = gp.tasks.get("real_gas").load()
    u = d.meta["unit"].to_numpy()
    ood, idd = d.splits["ood"], np.concatenate([d.splits[s] for s in ("train", "val", "test")])
    assert (d.x[ood, 1] > 2500).all() and (d.x[idd, 1] <= 2500).all()
    assert not set(u[ood]) & set(u[idd])
    assert len(set(u[ood])) == 20 and len(set(u[idd])) == 60


def test_true_map_matches_noise_free_data():
    t = gp.tasks.get("pendulum_drag")
    d = t.load()
    x, y = d.x[:500], d.y[:500]
    assert np.abs(t.true_map(x) - y).mean() < 0.02
    t = gp.tasks.get("heat_inverse")
    d = t.load()
    assert np.abs(t.true_map(d.x[:400]) - d.y[:400]).std() < 0.02


def test_seed_override_changes_data_and_keeps_rules():
    for name in ("pendulum", "real_gas", "heat"):
        a, b = gp.tasks.get(name).load(), gp.tasks.get(name, data_seed=1001).load()
        assert not np.array_equal(a.y, b.y)
        if name == "pendulum":
            assert not np.array_equal(a.x, b.x)
            assert (b.x[b.splits["ood"], 2] > 1.3).all()
        if name == "real_gas":
            assert (b.x[b.splits["ood"], 1] > 2500).all()
        if name == "heat":
            assert (b.x[b.splits["ood"], 1] >= 0.6).all()
    c = gp.tasks.get("pendulum", data_seed=1001).load()
    np.testing.assert_array_equal(c.x, gp.tasks.get("pendulum", data_seed=1001).load().x)


def test_default_seed_reproduces_old_stream():
    t = gp.tasks.get("oscillator_inverse")
    assert t.rng().random() == np.random.default_rng(0).random()
    assert t.split_seed == 0 and t.model_seed is None


def test_streams_independent_across_tasks_and_seeds():
    import zlib

    a = gp.tasks.get("pendulum", data_seed=1001)
    b = gp.tasks.get("pendulum_drag", data_seed=1001)
    c = gp.tasks.get("pendulum", data_seed=1002)
    draws = [t.rng().random(5) for t in (a, b, c)]
    assert not np.allclose(draws[0], draws[1]) and not np.allclose(draws[0], draws[2])
    ss = np.random.SeedSequence([zlib.crc32(b"pendulum"), 1001]).spawn(3)
    np.testing.assert_array_equal(draws[0], np.random.default_rng(ss[0]).random(5))
    assert a.model_seed == int(ss[2].generate_state(1)[0] % 2**31)


def test_real_tasks_reject_data_seed():
    with pytest.raises(ValueError):
        gp.tasks.get("nasa_battery", data_seed=1)
